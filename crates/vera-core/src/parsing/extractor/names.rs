//! Symbol-name extraction from tree-sitter nodes.

/// Node kinds whose text is a usable symbol name in the extract_name fallback.
const PRIMARY_NAME_KINDS: &[&str] = &[
    "identifier",
    "type_identifier",
    "property_identifier",
    "simple_identifier",
    "word",
    "constant",
];

/// Superset of PRIMARY_NAME_KINDS accepted by name_from_node (adds
/// field_identifier plus the generic `name`/`variable` wrapper kinds).
const NAME_KINDS: &[&str] = &[
    "identifier",
    "type_identifier",
    "property_identifier",
    "field_identifier",
    "simple_identifier",
    "word",
    "constant",
    "name",
    "variable",
];

/// Extract the name of a symbol from a tree-sitter node.
///
/// Looks for the first `name` or `identifier`-type child node.
pub(crate) fn extract_name(node: &tree_sitter::Node<'_>, source: &[u8]) -> Option<String> {
    if node.kind() == "impl_item" {
        return extract_impl_name(node, source);
    }

    // Fortran containers carry their names on their header child rather than
    // directly on the body node.
    let header_kind = match node.kind() {
        "module" => Some("module_statement"),
        "program" => Some("program_statement"),
        _ => None,
    };
    if let Some(header_kind) = header_kind {
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            if child.kind() == header_kind {
                let mut header_cursor = child.walk();
                for name in child.children(&mut header_cursor) {
                    if name.kind() == "name" {
                        return name.utf8_text(source).ok().map(str::to_string);
                    }
                }
            }
        }
    }

    // HCL block name (second child that is an identifier or string_lit)
    if node.kind() == "block" {
        let mut cursor = node.walk();
        let mut found_type = false;
        for child in node.children(&mut cursor) {
            if !found_type && child.kind() == "identifier" {
                found_type = true;
                continue;
            }
            if found_type && (child.kind() == "string_lit" || child.kind() == "identifier") {
                return child
                    .utf8_text(source)
                    .ok()
                    .map(|s| s.trim_matches('"').to_string());
            }
        }
    }

    // Try common name field patterns
    for field in &["name", "declarator"] {
        if let Some(child) = node.child_by_field_name(field) {
            return name_from_node(&child, source);
        }
    }

    // Protobuf names
    if node.kind() == "message"
        || node.kind() == "enum"
        || node.kind() == "service"
        || node.kind() == "rpc"
        || node.kind().ends_with("_definition")
    {
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            if child.kind().ends_with("_name") {
                let mut inner = child.walk();
                for c in child.children(&mut inner) {
                    if c.kind() == "identifier" {
                        return c.utf8_text(source).ok().map(|s| s.to_string());
                    }
                }
                return child.utf8_text(source).ok().map(|s| s.to_string());
            }
        }
    }
    // Dart: method_signature -> function_signature -> name
    if node.kind() == "method_signature" {
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            if child.kind() == "function_signature"
                && let Some(name_child) = child.child_by_field_name("name")
            {
                return name_from_node(&name_child, source);
            }
        }
    }
    // Fallback: look for first identifier child
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if PRIMARY_NAME_KINDS.contains(&child.kind()) {
            return Some(child.utf8_text(source).ok()?.to_string());
        }
    }
    None
}

fn extract_impl_name(node: &tree_sitter::Node<'_>, source: &[u8]) -> Option<String> {
    let body = node.child_by_field_name("body");
    let header_end = body
        .map(|body| body.start_byte())
        .unwrap_or_else(|| node.end_byte());
    let header_bytes = source.get(node.start_byte()..header_end)?;
    let raw = std::str::from_utf8(header_bytes).ok()?;
    let raw = if body.is_some() {
        raw
    } else {
        raw.split('{').next().unwrap_or(raw)
    };
    let normalized = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut header = normalized.as_str();
    if let Some((prefix, _)) = header.split_once(" where ") {
        header = prefix.trim();
    }
    if let Some(prefix) = header.strip_suffix(" where") {
        header = prefix.trim_end();
    }
    if !(header.starts_with("impl") || header.starts_with("unsafe impl")) {
        return None;
    }
    (!header.is_empty()).then_some(header.to_string())
}

/// Drop `/* ... */` comments, which may sit inside `operator /* eq */ ==`.
fn without_block_comments(text: &str) -> String {
    let mut kept = String::new();
    let mut rest = text;
    while let Some(start) = rest.find("/*") {
        kept.push_str(&rest[..start]);
        kept.push(' ');
        rest = rest[start..]
            .find("*/")
            .map_or("", |end| &rest[start + end + 2..]);
    }
    kept + rest
}

/// Maximum declarator nesting depth walked iteratively before giving up.
const MAX_DECLARATOR_DEPTH: usize = 64;

/// Extract a name string from a node, handling qualified names and nested
/// pointer/reference declarators iteratively without unbounded stack recursion.
///
/// A qualified name yields its last segment (`Clock::Advance` is `Advance`,
/// `M.setup` is `setup`), the form call sites are recorded under.
fn name_from_node(node: &tree_sitter::Node<'_>, source: &[u8]) -> Option<String> {
    let mut current = *node;
    for _ in 0..MAX_DECLARATOR_DEPTH {
        let kind = current.kind();
        if NAME_KINDS.contains(&kind) {
            return Some(current.utf8_text(source).ok()?.to_string());
        }
        // Swift `extension Outer.Inner` names its type as a path of segments.
        if kind == "user_type" {
            let mut cursor = current.walk();
            let segments = current.children(&mut cursor);
            current = segments.filter(|c| c.kind() == "type_identifier").last()?;
            continue;
        }
        let last_segment = match kind {
            // C++ `Clock::Advance`, `Take<int>`; Ruby `Active::Blob`.
            "qualified_identifier" | "template_function" | "scope_resolution" => Some("name"),
            // Lua `M.setup` and `M:setup`.
            "dot_index_expression" => Some("field"),
            "method_index_expression" => Some("method"),
            _ => None,
        };
        if let Some(field) = last_segment {
            current = current.child_by_field_name(field)?;
            continue;
        }
        // C++ `~Clock`, `operator==`; Ruby `name=`, `==`.
        if matches!(
            kind,
            "destructor_name" | "operator_name" | "setter" | "operator"
        ) {
            let text = current.utf8_text(source).ok()?;
            // `operator ==` and `operator==` are one name; `operator new` needs its space.
            let mut name = String::new();
            for word in without_block_comments(text).split_whitespace() {
                let joins_words = name.ends_with(|ch: char| ch.is_ascii_alphanumeric())
                    && word.starts_with(|ch: char| ch.is_ascii_alphanumeric());
                if joins_words {
                    name.push(' ');
                }
                name.push_str(word);
            }
            return Some(name);
        }
        if !kind.contains("declarator") {
            return None;
        }
        if let Some(inner) = current.child_by_field_name("declarator") {
            current = inner;
            continue;
        }
        let mut cursor = current.walk();
        // C++ `reference_declarator` holds its declarator without a field name.
        let inner = current.children(&mut cursor).find(|child| {
            matches!(child.kind(), "identifier" | "field_identifier")
                || (kind == "reference_declarator" && child.is_named() && !child.is_extra())
        });
        current = inner?;
    }
    None
}
