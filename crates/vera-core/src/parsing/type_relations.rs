//! Extract explicit type relations from declaration chunks.
//!
//! This module focuses on explicit declarations only: trait/interface
//! conformance, class inheritance, mixins, and similar header-level
//! relationships. It intentionally does not attempt semantic inference for
//! languages where implementations are implicit (for example Go interfaces).

use std::collections::HashSet;

use crate::types::{Chunk, Language, SymbolType};

use super::extractor::RawSymbol;
use super::languages::tree_sitter_grammar_for_path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TypeRelationKind {
    Conforms,
    Extends,
}

impl TypeRelationKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Conforms => "conforms",
            Self::Extends => "extends",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "conforms" => Some(Self::Conforms),
            "extends" => Some(Self::Extends),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawTypeRelation {
    pub owner: String,
    pub target: String,
    pub line: u32,
    pub kind: TypeRelationKind,
}

pub fn extract_type_relations(chunks: &[Chunk]) -> Vec<RawTypeRelation> {
    let mut relations = Vec::new();
    let mut seen = HashSet::new();

    for chunk in chunks {
        for relation in extract_chunk_relations(chunk) {
            let key = format!(
                "{}:{}:{}:{}",
                relation.line,
                relation.owner.to_ascii_lowercase(),
                relation.target.to_ascii_lowercase(),
                relation.kind.as_str()
            );
            if seen.insert(key) {
                relations.push(relation);
            }
        }
    }

    relations
}

/// Extract explicit type relations directly from an already-parsed tree and
/// symbol table (zero extra tree-sitter parses during indexing).
pub(crate) fn extract_type_relations_from_tree(
    tree: &tree_sitter::Tree,
    source: &str,
    language: Language,
    symbols: &[RawSymbol],
) -> Vec<RawTypeRelation> {
    if !language_has_explicit_type_relations(language) {
        return Vec::new();
    }

    let mut relations = Vec::new();
    let mut seen = HashSet::new();

    for symbol in symbols {
        if !symbol_may_have_type_relations(
            language,
            Some(symbol.symbol_type),
            symbol.name.as_deref(),
        ) {
            continue;
        }
        let line_start = symbol.start_row as u32 + 1;
        let extracted = if language == Language::Python {
            let Some(owner) = relation_owner_from_name(symbol.name.as_deref()) else {
                continue;
            };
            let Some(node) = tree
                .root_node()
                .descendant_for_byte_range(symbol.start_byte, symbol.end_byte)
            else {
                continue;
            };
            python_relations_from_node(node, source.as_bytes(), line_start, &owner)
        } else {
            let Some(slice) = source.get(symbol.start_byte..symbol.end_byte) else {
                continue;
            };
            extract_relations_from_slice(
                language,
                Some(symbol.symbol_type),
                symbol.name.as_deref(),
                line_start,
                slice,
            )
        };

        for relation in extracted {
            let key = format!(
                "{}:{}:{}:{}",
                relation.line,
                relation.owner.to_ascii_lowercase(),
                relation.target.to_ascii_lowercase(),
                relation.kind.as_str()
            );
            if seen.insert(key) {
                relations.push(relation);
            }
        }
    }

    relations
}

fn language_has_explicit_type_relations(language: Language) -> bool {
    matches!(
        language,
        Language::Rust
            | Language::ObjectiveC
            | Language::Haskell
            | Language::Ruby
            | Language::Python
            | Language::CSharp
            | Language::Kotlin
            | Language::Swift
            | Language::Cpp
            | Language::Dart
            | Language::TypeScript
            | Language::JavaScript
            | Language::Java
            | Language::Php
            | Language::Scala
            | Language::Groovy
            | Language::DLang
            | Language::PowerShell
            | Language::Matlab
    )
}

fn is_rust_impl_name(name: &str) -> bool {
    let trimmed = name.trim();
    trimmed == "impl"
        || trimmed.starts_with("impl ")
        || trimmed.starts_with("impl<")
        || trimmed.starts_with("unsafe impl ")
        || trimmed.starts_with("unsafe impl<")
}

fn symbol_may_have_type_relations(
    language: Language,
    symbol_type: Option<SymbolType>,
    symbol_name: Option<&str>,
) -> bool {
    if !language_has_explicit_type_relations(language) {
        return false;
    }
    match language {
        Language::Rust => {
            symbol_type == Some(SymbolType::Trait)
                || (symbol_type == Some(SymbolType::Block)
                    && symbol_name.is_some_and(is_rust_impl_name))
        }
        Language::Python | Language::Ruby => symbol_type == Some(SymbolType::Class),
        Language::ObjectiveC => {
            matches!(symbol_type, Some(SymbolType::Class | SymbolType::Interface))
        }
        Language::Haskell => {
            symbol_name.is_some()
                && matches!(
                    symbol_type,
                    Some(SymbolType::Block | SymbolType::Class | SymbolType::Struct)
                )
        }
        _ => matches!(
            symbol_type,
            Some(
                SymbolType::Class
                    | SymbolType::Struct
                    | SymbolType::Enum
                    | SymbolType::Interface
                    | SymbolType::Trait
            )
        ),
    }
}

fn extract_chunk_relations(chunk: &Chunk) -> Vec<RawTypeRelation> {
    if !symbol_may_have_type_relations(
        chunk.language,
        chunk.symbol_type,
        chunk.symbol_name.as_deref(),
    ) {
        return Vec::new();
    }

    if chunk.language == Language::Python {
        let Some(owner) = relation_owner(chunk) else {
            return Vec::new();
        };
        return python_relations(chunk, &owner);
    }

    extract_relations_from_slice(
        chunk.language,
        chunk.symbol_type,
        chunk.symbol_name.as_deref(),
        chunk.line_start,
        &chunk.content,
    )
}

fn extract_relations_from_slice(
    language: Language,
    symbol_type: Option<SymbolType>,
    symbol_name: Option<&str>,
    line_start: u32,
    content: &str,
) -> Vec<RawTypeRelation> {
    let stripped = strip_leading_comments_and_attrs(content, language);
    if stripped.is_empty() {
        return Vec::new();
    }

    match language {
        Language::Rust => {
            let header = declaration_header(stripped, &['{', ';']);
            rust_relations(symbol_type, symbol_name, line_start, &header)
        }
        Language::ObjectiveC => {
            let Some(owner) = relation_owner_from_name(symbol_name) else {
                return Vec::new();
            };
            objective_c_relations(stripped, line_start, &owner)
        }
        Language::Haskell => {
            let Some(owner) = relation_owner_from_name(symbol_name) else {
                return Vec::new();
            };
            haskell_relations(stripped, line_start, &owner)
        }
        Language::Ruby => {
            let Some(owner) = relation_owner_from_name(symbol_name) else {
                return Vec::new();
            };
            let header = stripped
                .lines()
                .map(str::trim)
                .find(|line| !line.is_empty())
                .unwrap_or_default();
            ruby_relations(line_start, header, &owner)
        }
        Language::CSharp | Language::Kotlin | Language::Swift | Language::Cpp | Language::Dart => {
            let Some(owner) = relation_owner_from_name(symbol_name) else {
                return Vec::new();
            };
            let header = declaration_header(stripped, &['{', ';']);
            colon_relations(symbol_type, line_start, &header, &owner)
        }
        _ => {
            let Some(owner) = relation_owner_from_name(symbol_name) else {
                return Vec::new();
            };
            let header = declaration_header(stripped, &['{', ';']);
            generic_relations(line_start, &header, &owner)
        }
    }
}

fn relation_owner(chunk: &Chunk) -> Option<String> {
    relation_owner_from_name(chunk.symbol_name.as_deref())
}

fn relation_owner_from_name(name: Option<&str>) -> Option<String> {
    let name = name?.trim();
    if name.is_empty() || is_rust_impl_name(name) {
        return None;
    }
    simple_name(name)
}

/// Skip leading blank lines, doc/block comments, and attribute/decorator lines
/// so chunk-prefixed doc comments never obscure the declaration header.
fn strip_leading_comments_and_attrs(content: &str, language: Language) -> &str {
    let mut rest = content;
    let mut in_block_comment = false;
    let hash_comments = matches!(
        language,
        Language::Ruby | Language::Python | Language::PowerShell
    );
    let dash_comments = language == Language::Haskell;
    let percent_comments = language == Language::Matlab;

    while !rest.is_empty() {
        let line_end = rest.find('\n').map_or(rest.len(), |idx| idx + 1);
        let line = &rest[..line_end];
        let trimmed = line.trim();

        if in_block_comment {
            let closer = if dash_comments { "-}" } else { "*/" };
            if trimmed.contains(closer) {
                in_block_comment = false;
            }
            rest = &rest[line_end..];
            continue;
        }

        if trimmed.is_empty() {
            rest = &rest[line_end..];
            continue;
        }
        if hash_comments && trimmed.starts_with('#') {
            rest = &rest[line_end..];
            continue;
        }
        if dash_comments {
            if trimmed.starts_with("--") {
                rest = &rest[line_end..];
                continue;
            }
            if trimmed.starts_with("{-") {
                if !trimmed.contains("-}") {
                    in_block_comment = true;
                }
                rest = &rest[line_end..];
                continue;
            }
        }
        if percent_comments && trimmed.starts_with('%') {
            rest = &rest[line_end..];
            continue;
        }
        if !hash_comments && !dash_comments && !percent_comments {
            if trimmed.starts_with("//") {
                rest = &rest[line_end..];
                continue;
            }
            if trimmed.starts_with("/*") {
                if let Some(close) = trimmed.find("*/") {
                    let leading = line.len().saturating_sub(line.trim_start().len());
                    rest = &rest[leading + close + 2..];
                } else {
                    in_block_comment = true;
                    rest = &rest[line_end..];
                }
                continue;
            }
        }
        if is_leading_attribute_line(trimmed, language) {
            let leading = line.len().saturating_sub(line.trim_start().len());
            if let Some(after_attr) = strip_leading_attribute_prefix(trimmed, language) {
                let consumed = leading + (trimmed.len() - after_attr.len());
                rest = &rest[consumed..];
                continue;
            }
            rest = &rest[line_end..];
            continue;
        }
        break;
    }

    rest
}

/// Strip a single leading balanced attribute/annotation token on a line
/// (e.g. `#[...]`, `[[...]]`, `[...]`, `@Ident(...)`), returning the remainder
/// of the line so same-line declarations like `@Deprecated class Child` or
/// `[Serializable] class Child` keep their declaration header.
fn strip_leading_attribute_prefix(trimmed: &str, language: Language) -> Option<&str> {
    let bytes = trimmed.as_bytes();
    let (open_idx, open, close) = match language {
        Language::Rust | Language::Php if trimmed.starts_with("#[") => (1, b'[', b']'),
        Language::Cpp if trimmed.starts_with("[[") => {
            let mut depth = 0usize;
            for (i, &b) in bytes.iter().enumerate() {
                match b {
                    b'[' => depth += 1,
                    b']' => {
                        depth = depth.saturating_sub(1);
                        if depth == 0 {
                            return Some(&trimmed[i + 1..]);
                        }
                    }
                    _ => {}
                }
            }
            return None;
        }
        Language::CSharp if trimmed.starts_with('[') => (0, b'[', b']'),
        Language::Java
        | Language::Kotlin
        | Language::TypeScript
        | Language::JavaScript
        | Language::Dart
        | Language::Scala
        | Language::Groovy
            if trimmed.starts_with('@') =>
        {
            let mut i = 1;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'_' | b'.'))
            {
                i += 1;
            }
            if i == 1 {
                return None;
            }
            if bytes.get(i) == Some(&b'(') {
                let mut depth = 0usize;
                for (j, &b) in bytes[i..].iter().enumerate() {
                    match b {
                        b'(' => depth += 1,
                        b')' => {
                            depth = depth.saturating_sub(1);
                            if depth == 0 {
                                return Some(&trimmed[i + j + 1..]);
                            }
                        }
                        _ => {}
                    }
                }
                return None;
            }
            return Some(&trimmed[i..]);
        }
        _ => return None,
    };

    let mut depth = 0usize;
    for (offset, &b) in bytes[open_idx..].iter().enumerate() {
        if b == open {
            depth += 1;
        } else if b == close {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(&trimmed[open_idx + offset + 1..]);
            }
        }
    }
    None
}

fn is_leading_attribute_line(trimmed: &str, language: Language) -> bool {
    match language {
        Language::Rust | Language::Php => trimmed.starts_with("#["),
        Language::CSharp => trimmed.starts_with('['),
        Language::Cpp => trimmed.starts_with("[["),
        Language::Java
        | Language::Kotlin
        | Language::TypeScript
        | Language::JavaScript
        | Language::Dart
        | Language::Scala
        | Language::Groovy => trimmed.starts_with('@'),
        _ => false,
    }
}

/// Extract a declaration header up to the first top-level terminator (`{` or `;`),
/// stripping inline comments and normalizing whitespace across multi-line headers.
fn declaration_header(stripped: &str, terminators: &[char]) -> String {
    let mut header = String::new();
    let mut angle = 0i32;
    let mut paren = 0i32;
    let mut bracket = 0i32;

    for raw_line in stripped.lines() {
        let line = raw_line.split("//").next().unwrap_or(raw_line);
        for ch in line.chars() {
            if angle == 0 && paren == 0 && bracket == 0 && terminators.contains(&ch) {
                return normalize_header(&header);
            }
            match ch {
                '<' => angle += 1,
                '>' => angle = (angle - 1).max(0),
                '(' => paren += 1,
                ')' => paren = (paren - 1).max(0),
                '[' => bracket += 1,
                ']' => bracket = (bracket - 1).max(0),
                _ => {}
            }
            header.push(ch);
        }
        header.push(' ');
    }
    normalize_header(&header)
}

fn normalize_header(value: &str) -> String {
    value
        .replace("{ ... }", "")
        .replace(" = ...", "")
        .replace(" ...", "")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn rust_relations(
    symbol_type: Option<SymbolType>,
    symbol_name: Option<&str>,
    line_start: u32,
    header: &str,
) -> Vec<RawTypeRelation> {
    if symbol_type == Some(SymbolType::Trait) {
        // Tolerate visibility/modifiers before `trait` (e.g. `pub trait`,
        // `pub unsafe trait`) by matching the keyword at a word boundary.
        let trait_body = header.strip_prefix("trait ").or_else(|| {
            header
                .find(" trait ")
                .map(|idx| &header[idx + " trait ".len()..])
        });
        let Some(body) = trait_body else {
            return Vec::new();
        };
        let Some(owner) = relation_owner_from_name(symbol_name) else {
            return Vec::new();
        };
        let before_where = body.split(" where ").next().unwrap_or(body);
        if let Some(idx) = top_level_single_colon_index(before_where) {
            let clause = before_where[idx + 1..].trim();
            return build_relations(
                line_start,
                &owner,
                split_targets(clause, &['+', ',']),
                TypeRelationKind::Extends,
            );
        }
        return Vec::new();
    }

    let header = header.strip_prefix("unsafe ").unwrap_or(header).trim();
    let Some(rest) = header.strip_prefix("impl ").or_else(|| {
        header
            .strip_prefix("impl<")
            .map(|_| &header["impl".len()..])
    }) else {
        return Vec::new();
    };

    let mut body = rest.trim();
    if body.starts_with('<')
        && let Some(end) = matching_delimiter(body, 0, '<', '>')
    {
        body = body[end + 1..].trim();
    }

    let Some(idx) = top_level_keyword_index(body, " for ") else {
        return Vec::new();
    };
    let target = body[..idx].trim();
    let owner = body[idx + " for ".len()..]
        .split(" where ")
        .next()
        .unwrap_or("")
        .trim();
    let Some(owner) = simple_name(owner) else {
        return Vec::new();
    };
    let Some(target) = simple_name(target) else {
        return Vec::new();
    };
    vec![RawTypeRelation {
        owner,
        target,
        line: line_start,
        kind: TypeRelationKind::Conforms,
    }]
}

fn generic_relations(line_start: u32, header: &str, owner: &str) -> Vec<RawTypeRelation> {
    let mut relations = Vec::new();

    if let Some(clause) = clause_after(header, " extends ", &[" implements ", " with "]) {
        relations.extend(build_relations(
            line_start,
            owner,
            split_targets(&clause, &[',']),
            TypeRelationKind::Extends,
        ));
    }

    if let Some(clause) = clause_after(header, " implements ", &[" extends ", " with "]) {
        relations.extend(build_relations(
            line_start,
            owner,
            split_targets(&clause, &[',']),
            TypeRelationKind::Conforms,
        ));
    }

    if let Some(clause) = clause_after(header, " with ", &[" implements "]) {
        relations.extend(build_relations(
            line_start,
            owner,
            split_targets_with_keyword(&clause, " with "),
            TypeRelationKind::Conforms,
        ));
    }

    relations
}

fn colon_relations(
    symbol_type: Option<SymbolType>,
    line_start: u32,
    header: &str,
    owner: &str,
) -> Vec<RawTypeRelation> {
    // A colon inside `where Element: Equatable` constrains a parameter; it
    // does not say what the owner conforms to.
    let declaration = top_level_keyword_index(header, " where ").map_or(header, |i| &header[..i]);
    let Some(idx) = top_level_single_colon_index(declaration) else {
        return generic_relations(line_start, header, owner);
    };

    let clause = declaration[idx + 1..].trim();
    if clause.is_empty() {
        return generic_relations(line_start, header, owner);
    }

    let targets = split_targets(clause, &[',']);
    if targets.is_empty() {
        return generic_relations(line_start, header, owner);
    }

    let mut relations = Vec::new();
    for (index, target) in targets.into_iter().enumerate() {
        let kind = colon_relation_kind(symbol_type, index);
        if let Some(target) = simple_name(&target) {
            relations.push(RawTypeRelation {
                owner: owner.to_string(),
                target,
                line: line_start,
                kind,
            });
        }
    }

    relations.extend(generic_relations(line_start, header, owner));
    dedupe_relations(relations)
}

fn colon_relation_kind(symbol_type: Option<SymbolType>, index: usize) -> TypeRelationKind {
    match symbol_type {
        Some(SymbolType::Interface | SymbolType::Trait) => TypeRelationKind::Extends,
        Some(SymbolType::Struct | SymbolType::Enum) => TypeRelationKind::Conforms,
        Some(SymbolType::Class) if index == 0 => TypeRelationKind::Extends,
        _ => TypeRelationKind::Conforms,
    }
}

fn objective_c_relations(stripped: &str, line_start: u32, owner: &str) -> Vec<RawTypeRelation> {
    let mut header_lines = Vec::new();
    for line in stripped.lines() {
        let trimmed = line.split("//").next().unwrap_or(line).trim();
        if trimmed.is_empty() {
            if !header_lines.is_empty() {
                break;
            }
            continue;
        }
        if !header_lines.is_empty()
            && (trimmed.starts_with('-')
                || trimmed.starts_with('+')
                || trimmed.starts_with('@')
                || trimmed.starts_with('{'))
        {
            break;
        }
        header_lines.push(trimmed.split('{').next().unwrap_or(trimmed).trim());
        if trimmed.contains('{') || trimmed.contains('>') {
            break;
        }
    }
    let header = header_lines.join(" ");
    if header.is_empty() {
        return Vec::new();
    }

    let mut relations = Vec::new();
    if let Some(idx) = top_level_single_colon_index(&header) {
        let rest = header[idx + 1..].trim();
        let base = rest.split('<').next().unwrap_or("").trim();
        if let Some(target) = simple_name(base) {
            relations.push(RawTypeRelation {
                owner: owner.to_string(),
                target,
                line: line_start,
                kind: TypeRelationKind::Extends,
            });
        }
    }

    if let Some(start) = header.find('<')
        && let Some(end) = header[start + 1..].find('>')
    {
        let protocols = &header[start + 1..start + 1 + end];
        relations.extend(build_relations(
            line_start,
            owner,
            split_targets(protocols, &[',']),
            TypeRelationKind::Conforms,
        ));
    }

    relations
}

fn ruby_relations(line_start: u32, header: &str, owner: &str) -> Vec<RawTypeRelation> {
    let Some(idx) = top_level_keyword_index(header, " < ") else {
        return Vec::new();
    };
    build_relations(
        line_start,
        owner,
        vec![header[idx + " < ".len()..].to_string()],
        TypeRelationKind::Extends,
    )
}

fn python_relations(chunk: &Chunk, owner: &str) -> Vec<RawTypeRelation> {
    let Some(grammar) = tree_sitter_grammar_for_path(Language::Python, &chunk.file_path) else {
        return Vec::new();
    };

    let Ok(Some(tree)) = super::with_parser(&grammar, |parser| parser.parse(&chunk.content, None))
    else {
        return Vec::new();
    };
    python_relations_from_node(
        tree.root_node(),
        chunk.content.as_bytes(),
        chunk.line_start,
        owner,
    )
}

fn python_relations_from_node(
    root: tree_sitter::Node<'_>,
    source: &[u8],
    line_start: u32,
    owner: &str,
) -> Vec<RawTypeRelation> {
    let Some(class_definition) = find_python_class_definition(root) else {
        return Vec::new();
    };
    let Some(superclasses) = class_definition.child_by_field_name("superclasses") else {
        return Vec::new();
    };

    let mut cursor = superclasses.walk();
    let targets = superclasses
        .named_children(&mut cursor)
        .filter(|base| base.kind() != "keyword_argument")
        .filter_map(|base| base.utf8_text(source).ok())
        .filter_map(python_superclass_name)
        .collect();

    build_relations(line_start, owner, targets, TypeRelationKind::Extends)
}

/// Iterative single-cursor search for the first `class_definition` node
/// (avoids unbounded stack recursion on deeply nested decorator expressions).
fn find_python_class_definition(root: tree_sitter::Node<'_>) -> Option<tree_sitter::Node<'_>> {
    let mut cursor = root.walk();
    loop {
        let node = cursor.node();
        if node.kind() == "class_definition" {
            return Some(node);
        }
        if cursor.goto_first_child() {
            continue;
        }
        while !cursor.goto_next_sibling() {
            if !cursor.goto_parent() {
                return None;
            }
        }
    }
}

fn python_superclass_name(text: &str) -> Option<String> {
    let base = text.split_once('[').map_or(text, |(base, _)| base);
    simple_name(base)
}

fn haskell_relations(stripped: &str, line_start: u32, owner: &str) -> Vec<RawTypeRelation> {
    let header = stripped
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or_default();
    let Some(body) = header.strip_prefix("instance ") else {
        return Vec::new();
    };
    let body = body
        .split(" where")
        .next()
        .unwrap_or(body)
        .split(" => ")
        .last()
        .unwrap_or(body)
        .trim();
    let Some(target) = body.split_whitespace().next().and_then(simple_name) else {
        return Vec::new();
    };
    vec![RawTypeRelation {
        owner: owner.to_string(),
        target,
        line: line_start,
        kind: TypeRelationKind::Conforms,
    }]
}

fn build_relations(
    line: u32,
    owner: &str,
    targets: Vec<String>,
    kind: TypeRelationKind,
) -> Vec<RawTypeRelation> {
    targets
        .into_iter()
        .filter_map(|target| {
            let target = simple_name(&target)?;
            (target != owner).then_some(RawTypeRelation {
                owner: owner.to_string(),
                target,
                line,
                kind,
            })
        })
        .collect()
}

fn dedupe_relations(relations: Vec<RawTypeRelation>) -> Vec<RawTypeRelation> {
    let mut deduped = Vec::new();
    let mut seen = HashSet::new();
    for relation in relations {
        let key = format!(
            "{}:{}:{}",
            relation.owner.to_ascii_lowercase(),
            relation.target.to_ascii_lowercase(),
            relation.kind.as_str()
        );
        if seen.insert(key) {
            deduped.push(relation);
        }
    }
    deduped
}

fn clause_after(header: &str, keyword: &str, stop_keywords: &[&str]) -> Option<String> {
    let start = top_level_keyword_index(header, keyword)? + keyword.len();
    let rest = &header[start..];
    let mut end = rest.len();
    for stop in stop_keywords {
        if let Some(idx) = top_level_keyword_index(rest, stop) {
            end = end.min(idx);
        }
    }
    Some(rest[..end].trim().to_string())
}

fn split_targets(text: &str, separators: &[char]) -> Vec<String> {
    let mut parts = Vec::new();
    let mut current = String::new();
    let mut angle = 0i32;
    let mut paren = 0i32;
    let mut bracket = 0i32;
    let mut brace = 0i32;

    for ch in text.chars() {
        match ch {
            '<' => angle += 1,
            '>' => angle = (angle - 1).max(0),
            '(' => paren += 1,
            ')' => paren = (paren - 1).max(0),
            '[' => bracket += 1,
            ']' => bracket = (bracket - 1).max(0),
            '{' => brace += 1,
            '}' => brace = (brace - 1).max(0),
            _ => {}
        }
        if angle == 0 && paren == 0 && bracket == 0 && brace == 0 && separators.contains(&ch) {
            let part = current.trim();
            if !part.is_empty() {
                parts.push(part.to_string());
            }
            current.clear();
            continue;
        }
        current.push(ch);
    }

    let tail = current.trim();
    if !tail.is_empty() {
        parts.push(tail.to_string());
    }
    parts
}

fn split_targets_with_keyword(text: &str, keyword: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    while let Some(idx) = top_level_keyword_index(&text[start..], keyword) {
        let split = start + idx;
        let part = text[start..split].trim();
        if !part.is_empty() {
            parts.extend(split_targets(part, &[',']));
        }
        start = split + keyword.len();
    }
    let tail = text[start..].trim();
    if !tail.is_empty() {
        parts.extend(split_targets(tail, &[',']));
    }
    parts
}

fn top_level_keyword_index(text: &str, keyword: &str) -> Option<usize> {
    if keyword.is_empty() || text.len() < keyword.len() {
        return None;
    }

    let mut angle = 0i32;
    let mut paren = 0i32;
    let mut bracket = 0i32;
    let mut brace = 0i32;
    let bytes = text.as_bytes();
    let needle = keyword.as_bytes();
    let mut idx = 0usize;

    while idx + needle.len() <= bytes.len() {
        match bytes[idx] as char {
            '<' => angle += 1,
            '>' => angle = (angle - 1).max(0),
            '(' => paren += 1,
            ')' => paren = (paren - 1).max(0),
            '[' => bracket += 1,
            ']' => bracket = (bracket - 1).max(0),
            '{' => brace += 1,
            '}' => brace = (brace - 1).max(0),
            _ => {}
        }
        if angle == 0
            && paren == 0
            && bracket == 0
            && brace == 0
            && &bytes[idx..idx + needle.len()] == needle
        {
            return Some(idx);
        }
        idx += 1;
    }
    None
}

/// Find the first top-level single `:` (skipping `::` scope operators).
fn top_level_single_colon_index(text: &str) -> Option<usize> {
    let mut angle = 0i32;
    let mut paren = 0i32;
    let mut bracket = 0i32;
    let mut brace = 0i32;
    let bytes = text.as_bytes();
    for (idx, ch) in text.char_indices() {
        if ch == ':' && angle == 0 && paren == 0 && bracket == 0 && brace == 0 {
            let prev_colon = idx > 0 && bytes[idx - 1] == b':';
            let next_colon = bytes.get(idx + 1) == Some(&b':');
            if !prev_colon && !next_colon {
                return Some(idx);
            }
        }
        match ch {
            '<' => angle += 1,
            '>' => angle = (angle - 1).max(0),
            '(' => paren += 1,
            ')' => paren = (paren - 1).max(0),
            '[' => bracket += 1,
            ']' => bracket = (bracket - 1).max(0),
            '{' => brace += 1,
            '}' => brace = (brace - 1).max(0),
            _ => {}
        }
    }
    None
}

fn top_level_char_index(text: &str, target: char) -> Option<usize> {
    let mut angle = 0i32;
    let mut paren = 0i32;
    let mut bracket = 0i32;
    let mut brace = 0i32;
    for (idx, ch) in text.char_indices() {
        // Check before updating depth so openers like '<' are found at depth 0.
        if ch == target && angle == 0 && paren == 0 && bracket == 0 && brace == 0 {
            return Some(idx);
        }
        match ch {
            '<' => angle += 1,
            '>' => angle = (angle - 1).max(0),
            '(' => paren += 1,
            ')' => paren = (paren - 1).max(0),
            '[' => bracket += 1,
            ']' => bracket = (bracket - 1).max(0),
            '{' => brace += 1,
            '}' => brace = (brace - 1).max(0),
            _ => {}
        }
    }
    None
}

fn matching_delimiter(text: &str, start: usize, open: char, close: char) -> Option<usize> {
    let mut depth = 0i32;
    for (idx, ch) in text.char_indices().skip(start) {
        if ch == open {
            depth += 1;
        } else if ch == close {
            depth -= 1;
            if depth == 0 {
                return Some(idx);
            }
        }
    }
    None
}

fn simple_name(text: &str) -> Option<String> {
    let cleaned = text
        .trim()
        .trim_end_matches(';')
        .trim_end_matches(',')
        .trim_end_matches('{')
        .trim_end_matches('}')
        .trim_end_matches(')')
        .trim_end_matches('(')
        .trim();
    if cleaned.is_empty() {
        return None;
    }

    // Strip generic parameters (e.g. "IComparable<Foo>" -> "IComparable")
    // before extracting the identifier to avoid returning the type argument.
    let base = match top_level_char_index(cleaned, '<') {
        Some(idx) => cleaned[..idx].trim_end(),
        None => cleaned,
    };

    let mut end = None;
    for (idx, ch) in base.char_indices().rev() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            end = Some(idx + ch.len_utf8());
            break;
        }
    }
    let end = end?;

    let mut start = end;
    for (idx, ch) in base[..end].char_indices().rev() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            start = idx;
        } else {
            break;
        }
    }

    let name = base[start..end].trim();
    (!name.is_empty()).then_some(name.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn class_chunk(language: Language, symbol_name: &str, content: &str) -> Chunk {
        Chunk {
            id: "test:0".to_string(),
            file_path: "test".to_string(),
            line_start: 1,
            line_end: content.lines().count() as u32,
            content: content.to_string(),
            language,
            symbol_type: Some(SymbolType::Class),
            symbol_name: Some(symbol_name.to_string()),
            part_index: None,
        }
    }

    #[test]
    fn rust_trait_impl_relations() {
        let chunk = Chunk {
            id: "test:0".to_string(),
            file_path: "lib.rs".to_string(),
            line_start: 1,
            line_end: 3,
            content: "impl std::fmt::Display for User {\n    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { todo!() }\n}\n".to_string(),
            language: Language::Rust,
            symbol_type: Some(SymbolType::Block),
            symbol_name: Some("impl std::fmt::Display for User".to_string()),
            part_index: None,
        };

        let relations = extract_type_relations(&[chunk]);
        assert_eq!(relations.len(), 1);
        assert_eq!(relations[0].owner, "User");
        assert_eq!(relations[0].target, "Display");
        assert_eq!(relations[0].kind, TypeRelationKind::Conforms);
    }

    #[test]
    fn tier0_blocks_do_not_extract_type_relations() {
        let chunk = Chunk {
            id: "test:0".to_string(),
            file_path: "Data/Point.hs".to_string(),
            line_start: 1,
            line_end: 2,
            content: "data Point = Point Float Float\nadd x y = x + y\n".to_string(),
            language: Language::Haskell,
            symbol_type: Some(SymbolType::Block),
            symbol_name: None,
            part_index: None,
        };

        assert!(extract_type_relations(&[chunk]).is_empty());
    }

    #[test]
    fn typescript_class_relations() {
        let chunk = class_chunk(
            Language::TypeScript,
            "Repo",
            "class Repo extends BaseRepo implements Loader, Saver {\n  run() {}\n}\n",
        );

        let relations = extract_type_relations(&[chunk]);
        assert_eq!(relations.len(), 3);
        assert!(
            relations
                .iter()
                .any(|r| r.target == "BaseRepo" && r.kind == TypeRelationKind::Extends)
        );
        assert!(
            relations
                .iter()
                .any(|r| r.target == "Loader" && r.kind == TypeRelationKind::Conforms)
        );
        assert!(
            relations
                .iter()
                .any(|r| r.target == "Saver" && r.kind == TypeRelationKind::Conforms)
        );
    }

    #[test]
    fn swift_where_clause_is_not_a_conformance() {
        let relations = colon_relations(
            Some(SymbolType::Class),
            1,
            "class Cache<Key> where Key: Hashable",
            "Cache",
        );
        assert!(relations.is_empty(), "{relations:?}");
        let relations = colon_relations(
            Some(SymbolType::Class),
            1,
            "class Cache<Key>: Store where Key: Hashable",
            "Cache",
        );
        let found: Vec<_> = relations
            .iter()
            .map(|r| (r.target.as_str(), r.kind))
            .collect();
        assert_eq!(found, [("Store", TypeRelationKind::Extends)]);
    }

    #[test]
    fn csharp_colon_relations() {
        let chunk = class_chunk(
            Language::CSharp,
            "Worker",
            "public class Worker : BackgroundService, IDisposable, ILoggerProvider {\n}\n",
        );

        let relations = extract_type_relations(&[chunk]);
        assert_eq!(relations.len(), 3);
        assert!(
            relations
                .iter()
                .any(|r| r.target == "BackgroundService" && r.kind == TypeRelationKind::Extends)
        );
        assert!(
            relations
                .iter()
                .filter(|r| r.kind == TypeRelationKind::Conforms)
                .count()
                == 2
        );
    }

    #[test]
    fn objective_c_relations() {
        let chunk = class_chunk(
            Language::ObjectiveC,
            "Calculator",
            "@interface Calculator : NSObject <NSCopying, NSSecureCoding>\n- (NSInteger)add:(NSInteger)a b:(NSInteger)b;\n@end\n",
        );

        let relations = extract_type_relations(&[chunk]);
        assert_eq!(relations.len(), 3);
        assert!(
            relations
                .iter()
                .any(|r| r.target == "NSObject" && r.kind == TypeRelationKind::Extends)
        );
        assert!(
            relations
                .iter()
                .any(|r| r.target == "NSCopying" && r.kind == TypeRelationKind::Conforms)
        );
        assert!(
            relations
                .iter()
                .any(|r| r.target == "NSSecureCoding" && r.kind == TypeRelationKind::Conforms)
        );
    }

    #[test]
    fn implicit_languages_do_not_guess_relations() {
        let chunk = Chunk {
            id: "test:0".to_string(),
            file_path: "repo.go".to_string(),
            line_start: 1,
            line_end: 5,
            content: "type Repository interface {\n    Save() error\n}\n".to_string(),
            language: Language::Go,
            symbol_type: Some(SymbolType::Interface),
            symbol_name: Some("Repository".to_string()),
            part_index: None,
        };

        assert!(extract_type_relations(&[chunk]).is_empty());
    }

    #[test]
    fn generic_type_targets_resolve_correctly() {
        let chunk = class_chunk(
            Language::CSharp,
            "Foo",
            "public class Foo : IComparable<Foo>, IDisposable {\n}\n",
        );

        let relations = extract_type_relations(&[chunk]);
        assert_eq!(relations.len(), 2);
        assert!(
            relations
                .iter()
                .any(|r| r.target == "IComparable" && r.kind == TypeRelationKind::Extends)
        );
        assert!(
            relations
                .iter()
                .any(|r| r.target == "IDisposable" && r.kind == TypeRelationKind::Conforms)
        );
        // Must NOT produce a self-referential Foo->Foo relation
        assert!(relations.iter().all(|r| r.target != "Foo"));
    }

    #[test]
    fn kotlin_function_return_type_is_not_a_relation() {
        let chunk = Chunk {
            id: "test:0".to_string(),
            file_path: "Api.kt".to_string(),
            line_start: 1,
            line_end: 3,
            content: "fun load(): String {\n    return \"x\"\n}\n".to_string(),
            language: Language::Kotlin,
            symbol_type: Some(SymbolType::Function),
            symbol_name: Some("load".to_string()),
            part_index: None,
        };

        assert!(extract_type_relations(&[chunk]).is_empty());
    }

    #[test]
    fn where_in_a_default_value_does_not_hide_the_superclass() {
        let text = "class Query(val sql: String = \"a where b\") : Base() {\n}\n";
        let relations = extract_type_relations(&[class_chunk(Language::Kotlin, "Query", text)]);
        assert!(relations.iter().any(|r| r.target == "Base"));
    }

    #[test]
    fn kotlin_class_colon_relations_still_work() {
        let chunk = class_chunk(Language::Kotlin, "Foo", "class Foo : Bar, Baz {\n}\n");

        let relations = extract_type_relations(&[chunk]);
        assert_eq!(relations.len(), 2);
        assert!(
            relations
                .iter()
                .any(|r| r.target == "Bar" && r.kind == TypeRelationKind::Extends)
        );
        assert!(
            relations
                .iter()
                .any(|r| r.target == "Baz" && r.kind == TypeRelationKind::Conforms)
        );
    }

    #[test]
    fn cpp_constructor_initializer_is_not_a_relation() {
        let chunk = Chunk {
            id: "test:0".to_string(),
            file_path: "foo.cpp".to_string(),
            line_start: 1,
            line_end: 1,
            content: "Foo() : member_(1) {}\n".to_string(),
            language: Language::Cpp,
            symbol_type: Some(SymbolType::Method),
            symbol_name: Some("Foo".to_string()),
            part_index: None,
        };

        assert!(extract_type_relations(&[chunk]).is_empty());
    }

    #[test]
    fn rust_pub_trait_extends_relation() {
        let chunk = Chunk {
            id: "test:0".to_string(),
            file_path: "lib.rs".to_string(),
            line_start: 1,
            line_end: 3,
            content: "pub trait Child: Parent + Send {\n    fn child(&self);\n}\n".to_string(),
            language: Language::Rust,
            symbol_type: Some(SymbolType::Trait),
            symbol_name: Some("Child".to_string()),
            part_index: None,
        };

        let relations = extract_type_relations(&[chunk]);
        assert_eq!(relations.len(), 2);
        assert!(
            relations
                .iter()
                .all(|r| r.owner == "Child" && r.kind == TypeRelationKind::Extends)
        );
        assert!(relations.iter().any(|r| r.target == "Parent"));
        assert!(relations.iter().any(|r| r.target == "Send"));
    }

    #[test]
    fn split_chunk_part_suffix_resolves_owner() {
        let chunk = Chunk {
            id: "test:0".to_string(),
            file_path: "test".to_string(),
            line_start: 1,
            line_end: 2,
            content: "public class HugeClass : Base {\n}\n".to_string(),
            language: Language::CSharp,
            symbol_type: Some(SymbolType::Class),
            symbol_name: Some("HugeClass".to_string()),
            part_index: Some(1),
        };

        let relations = extract_type_relations(&[chunk]);
        assert_eq!(relations.len(), 1);
        assert_eq!(relations[0].owner, "HugeClass");
        assert_eq!(relations[0].target, "Base");
    }

    #[test]
    fn python_class_inheritance_relations() {
        let chunk = class_chunk(
            Language::Python,
            "User",
            "class User(AdminBase):\n    pass\n",
        );

        let relations = extract_type_relations(&[chunk]);

        assert_eq!(relations.len(), 1);
        assert_eq!(relations[0].owner, "User");
        assert_eq!(relations[0].target, "AdminBase");
        assert_eq!(relations[0].kind, TypeRelationKind::Extends);
    }

    #[test]
    fn python_multiple_inheritance_relations() {
        let chunk = class_chunk(
            Language::Python,
            "User",
            "class User(AdminBase, Protocol):\n    pass\n",
        );

        let relations = extract_type_relations(&[chunk]);

        assert_eq!(relations.len(), 2);
        assert!(relations.iter().all(|relation| {
            relation.owner == "User" && relation.kind == TypeRelationKind::Extends
        }));
        assert!(
            relations
                .iter()
                .any(|relation| relation.target == "AdminBase")
        );
        assert!(
            relations
                .iter()
                .any(|relation| relation.target == "Protocol")
        );
    }

    #[test]
    fn python_plain_class_has_no_relations() {
        let chunk = class_chunk(Language::Python, "User", "class User:\n    pass\n");

        assert!(extract_type_relations(&[chunk]).is_empty());
    }

    #[test]
    fn documented_generic_unsafe_multiline_rust_impls_extract_relations() {
        let chunks = vec![
            Chunk {
                id: "lib.rs:0".to_string(),
                file_path: "lib.rs".to_string(),
                line_start: 1,
                line_end: 5,
                content: "/// Formats user.\nimpl<T>\n    std::fmt::Display for User<T>\nwhere T: Clone {\n}\n".to_string(),
                language: Language::Rust,
                symbol_type: Some(SymbolType::Block),
                symbol_name: Some("impl<T> std::fmt::Display for User<T>".to_string()),
                part_index: None,
            },
            Chunk {
                id: "lib.rs:1".to_string(),
                file_path: "lib.rs".to_string(),
                line_start: 6,
                line_end: 8,
                content: "/// Marker impl.\nunsafe impl Send for Handle {}\n".to_string(),
                language: Language::Rust,
                symbol_type: Some(SymbolType::Block),
                symbol_name: Some("unsafe impl Send for Handle".to_string()),
                part_index: None,
            },
        ];

        let relations = extract_type_relations(&chunks);
        assert_eq!(relations.len(), 2, "{relations:?}");
        assert!(relations.iter().any(|r| {
            r.owner == "User" && r.target == "Display" && r.kind == TypeRelationKind::Conforms
        }));
        assert!(relations.iter().any(|r| {
            r.owner == "Handle" && r.target == "Send" && r.kind == TypeRelationKind::Conforms
        }));
    }

    #[test]
    fn documented_objc_and_haskell_relations_survive_leading_comments() {
        let objc = class_chunk(
            Language::ObjectiveC,
            "Calculator",
            "/// Performs arithmetic.\n@interface Calculator : NSObject <NSCopying>\n@end\n",
        );
        let objc_rels = extract_type_relations(&[objc]);
        assert!(
            objc_rels
                .iter()
                .any(|r| r.target == "NSObject" && r.kind == TypeRelationKind::Extends)
        );
        assert!(
            objc_rels
                .iter()
                .any(|r| r.target == "NSCopying" && r.kind == TypeRelationKind::Conforms)
        );

        let hs = Chunk {
            id: "show.hs:0".to_string(),
            file_path: "show.hs".to_string(),
            line_start: 1,
            line_end: 3,
            content: "-- Display instance.\ninstance Show Point where\n  show _ = \"Point\"\n"
                .to_string(),
            language: Language::Haskell,
            symbol_type: Some(SymbolType::Block),
            symbol_name: Some("Point".to_string()),
            part_index: None,
        };
        let hs_rels = extract_type_relations(&[hs]);
        assert_eq!(hs_rels.len(), 1);
        assert_eq!(hs_rels[0].target, "Show");
    }

    #[test]
    fn comments_functions_and_markdown_do_not_emit_false_relations() {
        let chunks = vec![
            Chunk {
                id: "app.ts:0".to_string(),
                file_path: "app.ts".to_string(),
                line_start: 1,
                line_end: 3,
                content: "// Helper that implements retry with backoff\nfunction retry() {}\n"
                    .to_string(),
                language: Language::TypeScript,
                symbol_type: Some(SymbolType::Function),
                symbol_name: Some("retry".to_string()),
                part_index: None,
            },
            Chunk {
                id: "README.md:0".to_string(),
                file_path: "README.md".to_string(),
                line_start: 1,
                line_end: 2,
                content: "# Architecture with Plugins\nService extends Base with Logging\n"
                    .to_string(),
                language: Language::Markdown,
                symbol_type: Some(SymbolType::Block),
                symbol_name: Some("Architecture with Plugins".to_string()),
                part_index: None,
            },
            Chunk {
                id: "lib.rs:0".to_string(),
                file_path: "lib.rs".to_string(),
                line_start: 1,
                line_end: 2,
                content: "/// Returns a trait object: dyn Display\nfn render() {}\n".to_string(),
                language: Language::Rust,
                symbol_type: Some(SymbolType::Function),
                symbol_name: Some("render".to_string()),
                part_index: None,
            },
        ];

        assert!(extract_type_relations(&chunks).is_empty());
    }
}
