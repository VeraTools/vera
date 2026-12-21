//! AST symbol extraction rules per language.
//!
//! Defines which tree-sitter node types correspond to which [`SymbolType`]
//! for each supported language. Walks the AST to extract top-level symbols.

use crate::types::Language;
use crate::types::SymbolType;

pub(crate) mod classify;
pub(crate) mod names;
mod special_forms;

use classify::{classify_node, container_body_kinds};
use names::extract_name;
use special_forms::*;

/// A raw symbol extracted from the AST before chunking.
#[derive(Debug, Clone)]
pub struct RawSymbol {
    /// Name of the symbol (e.g., function name, class name).
    pub name: Option<String>,
    /// Type of symbol.
    pub symbol_type: SymbolType,
    /// 0-based byte offset of the symbol start in the source.
    pub start_byte: usize,
    /// 0-based byte offset of the symbol end in the source.
    pub end_byte: usize,
    /// 0-based start row in the source.
    pub start_row: usize,
    /// 0-based end row in the source.
    pub end_row: usize,
}

impl RawSymbol {
    /// Build a symbol spanning the given node.
    fn at(node: &tree_sitter::Node<'_>, name: Option<String>, symbol_type: SymbolType) -> Self {
        Self {
            name,
            symbol_type,
            start_byte: node.start_byte(),
            end_byte: node.end_byte(),
            start_row: node.start_position().row,
            end_row: node.end_position().row,
        }
    }
}

/// Maps a tree-sitter node kind to a [`SymbolType`] for the given language.
///
/// Returns `None` if the node kind is not a top-level symbol we extract.
/// Extract top-level symbols from a parsed tree.
///
/// Walks the AST, identifying nodes that match the language's extraction rules.
/// Returns symbols sorted by their position in the source.
pub fn extract_symbols(tree: &tree_sitter::Tree, source: &[u8], lang: Language) -> Vec<RawSymbol> {
    let mut symbols = Vec::new();
    let mut cursor = tree.root_node().walk();
    collect_symbols_cursor(&mut cursor, source, lang, &mut symbols, 1);
    symbols.sort_by_key(|s| s.start_byte);
    symbols
}

/// Extract reStructuredText heading titles from the AST.
///
/// Returns a sorted list of `(start_row, title_text)` pairs. Rows are 0-based.
pub fn extract_rst_section_titles(tree: &tree_sitter::Tree, source: &[u8]) -> Vec<(u32, String)> {
    let mut titles = Vec::new();
    let mut cursor = tree.root_node().walk();
    loop {
        let node = cursor.node();
        if node.kind() == "title"
            && let Ok(text) = node.utf8_text(source)
        {
            let title = text.split_whitespace().collect::<Vec<_>>().join(" ");
            if !title.is_empty() {
                titles.push((node.start_position().row as u32, title));
            }
        }
        if cursor.goto_first_child() {
            continue;
        }
        while !cursor.goto_next_sibling() {
            if !cursor.goto_parent() {
                titles.sort_by_key(|(row, _)| *row);
                titles.dedup_by(|a, b| a.0 == b.0);
                return titles;
            }
        }
    }
}

const MAX_CONTAINER_DEPTH: usize = 16;

/// Iterates siblings using a single `TreeCursor`, avoiding per-level cursor
/// allocation. Delegates to [`collect_symbols`] for per-node logic.
fn collect_symbols_cursor(
    cursor: &mut tree_sitter::TreeCursor,
    source: &[u8],
    lang: Language,
    symbols: &mut Vec<RawSymbol>,
    depth: usize,
) {
    collect_symbols_cursor_nested(cursor, source, lang, symbols, depth, 0);
}

fn collect_symbols_cursor_nested(
    cursor: &mut tree_sitter::TreeCursor,
    source: &[u8],
    lang: Language,
    symbols: &mut Vec<RawSymbol>,
    depth: usize,
    container_depth: usize,
) {
    if depth > 6 || container_depth > MAX_CONTAINER_DEPTH {
        return;
    }
    if !cursor.goto_first_child() {
        return;
    }
    loop {
        collect_symbols_nested(cursor.node(), source, lang, symbols, depth, container_depth);
        if !cursor.goto_next_sibling() {
            break;
        }
    }
    cursor.goto_parent();
}

/// Recursively collect symbols from AST nodes.
///
/// `depth` limits how deep we recurse to avoid extracting deeply nested items
/// as top-level symbols. We go up to depth 6 to handle patterns like:
/// - export_statement > function_declaration (TS/JS)
/// - decorated_definition > function_definition (Python)
/// - impl_item > function_item (Rust methods)
/// - source_file > document > definition > type_system_definition >
///   type_definition > object_type_definition (GraphQL)
fn collect_symbols_nested(
    node: tree_sitter::Node<'_>,
    source: &[u8],
    lang: Language,
    symbols: &mut Vec<RawSymbol>,
    depth: usize,
    container_depth: usize,
) {
    if depth > 6 {
        return;
    }

    // Anonymous nodes are punctuation and keywords, never symbols. Several
    // classification tables use a bare keyword as the node kind of the
    // construct it introduces (Ruby `class`, Fortran `module`), so walking into
    // a container would otherwise record its own keyword token a second time.
    if !node.is_named() {
        return;
    }

    let kind = node.kind();

    // Handle Go type_declaration → recurse into type_spec children
    if lang == Language::Go && kind == "type_declaration" {
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            if child.kind() == "type_spec" {
                let sym_type = refine_go_type_spec(&child, source);
                let name = extract_name(&child, source);
                symbols.push(RawSymbol::at(&child, name, sym_type));
            }
        }
        return;
    }

    // Handle R binary_operator (x <- function() { ... }) as named function
    if lang == Language::R
        && kind == "binary_operator"
        && let Some(rhs) = node.child_by_field_name("rhs")
        && rhs.kind() == "function_definition"
    {
        let name = extract_name(&node, source);
        symbols.push(RawSymbol::at(&node, name, SymbolType::Function));
        return;
    }

    // Handle TS/JS function-valued bindings: the name lives on the declarator,
    // and a function initializer makes the binding a function, not a variable.
    if (lang == Language::TypeScript || lang == Language::JavaScript)
        && matches!(kind, "lexical_declaration" | "variable_declaration")
        && let Some(sym) = extract_js_function_binding(&node, source)
    {
        symbols.push(sym);
        return;
    }

    // Handle Lua function-valued assignments such as `M.setup = function() ... end`.
    if lang == Language::Lua
        && matches!(kind, "assignment_statement" | "variable_declaration")
        && let Some(sym) = extract_lua_function_binding(&node, source)
    {
        symbols.push(sym);
        return;
    }

    // Handle Zig variable_declaration -> struct_declaration
    if lang == Language::Zig && kind == "variable_declaration" {
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            if child.kind() == "struct_declaration" {
                let name = extract_name(&node, source);
                symbols.push(RawSymbol::at(&node, name, SymbolType::Struct));
                return;
            }
        }
    }

    // Handle Scheme S-expressions: (define (name ...) ...)
    if lang == Language::Scheme
        && kind == "list"
        && let Some(sym) = extract_sexp_define(&node, source, SCHEME_DEFINE_KINDS)
    {
        symbols.push(sym);
        return;
    }

    // Handle Racket S-expressions: (define (name ...) ...), (module ...), (struct ...)
    if lang == Language::Racket
        && kind == "list"
        && let Some(sym) = extract_sexp_define(&node, source, RACKET_DEFINE_KINDS)
    {
        symbols.push(sym);
        return;
    }

    // Handle Clojure S-expressions: (defn name ...), (ns name), (defmacro name ...), (def name ...)
    if lang == Language::Clojure
        && kind == "list_lit"
        && let Some(sym) = extract_lisp_define(&node, source, CLOJURE_DEFINE_KINDS)
    {
        symbols.push(sym);
        return;
    }

    // Handle Common Lisp: defun has defun_header with name; defclass via list_lit
    if lang == Language::CommonLisp
        && kind == "defun"
        && let Some(sym) = extract_commonlisp_defun(&node, source)
    {
        symbols.push(sym);
        return;
    }
    if lang == Language::CommonLisp
        && kind == "list_lit"
        && let Some(sym) = extract_lisp_define(&node, source, COMMONLISP_DEFINE_KINDS)
    {
        symbols.push(sym);
        return;
    }

    // Handle Elixir calls
    if lang == Language::Elixir
        && kind == "call"
        && let Some(target) = node.child_by_field_name("target")
        && let Ok(text) = target.utf8_text(source)
    {
        let sym_type = match text {
            "defmodule" => Some(SymbolType::Module),
            "def" | "defp" | "defmacro" => Some(SymbolType::Function),
            _ => None,
        };
        if let Some(st) = sym_type {
            let name = extract_elixir_name(&node, source);
            symbols.push(RawSymbol::at(&node, name, st));
            if text == "defmodule"
                && let Some(do_block) = get_elixir_do_block(&node)
            {
                let mut cursor = do_block.walk();
                collect_symbols_cursor(&mut cursor, source, lang, symbols, depth + 1);
            }
            return;
        }
    }

    if let Some(mut sym_type) = classify_node(lang, kind) {
        // Refine HCL blocks
        if lang == Language::Hcl && kind == "block" {
            let mut cursor = node.walk();
            for child in node.children(&mut cursor) {
                if child.kind() == "identifier" {
                    if let Ok(text) = child.utf8_text(source) {
                        sym_type = match text {
                            "resource" | "data" => SymbolType::Struct,
                            "variable" | "output" => SymbolType::TypeAlias,
                            "module" => SymbolType::Module,
                            _ => SymbolType::Struct,
                        };
                    }
                    break;
                }
            }
        }

        // Refine Kotlin and Swift class_declaration
        if (lang == Language::Kotlin || lang == Language::Swift) && kind == "class_declaration" {
            let mut cursor = node.walk();
            for child in node.children(&mut cursor) {
                let ckind = child.kind();
                if ckind == "enum" || ckind == "enum_class_body" {
                    sym_type = SymbolType::Enum;
                } else if ckind == "interface" {
                    sym_type = SymbolType::Interface;
                } else if ckind == "struct" {
                    sym_type = SymbolType::Struct;
                }
            }
        }

        // For Rust impl and trait blocks, extract methods inside but also keep
        // the whole block
        if lang == Language::Rust && (kind == "impl_item" || kind == "trait_item") {
            extract_rust_block_methods(node, source, lang, symbols, sym_type);
            return;
        }

        // Bash dispatchers commonly put their branches in a case statement;
        // keep the function and expose each case arm as a named child symbol.
        if lang == Language::Bash && kind == "function_definition" {
            extract_bash_case_items(&node, source, symbols);
            return;
        }

        // A Rust `mod name { ... }` is a container, not a leaf. Record the
        // module, then keep walking so the items declared inside it are
        // extracted as symbols of their own instead of being swallowed by the
        // module's span. `mod name;` has no body and simply yields nothing more.
        //
        // Descend into the `declaration_list` rather than the `mod_item`, the
        // way `extract_rust_block_methods` does: recursing from the `mod_item`
        // spends one depth level on the module and a second on its body list,
        // so three levels of nesting would exhaust the shared budget before
        // reaching the items inside.
        if lang == Language::Rust && kind == "mod_item" {
            let name = extract_name(&node, source);
            symbols.push(RawSymbol::at(&node, name, sym_type));
            if let Some(body) = node.child_by_field_name("body") {
                let mut cursor = body.walk();
                collect_symbols_cursor(&mut cursor, source, lang, symbols, depth + 1);
            }
            return;
        }

        // For Python classes, extract methods as separate chunks instead of
        // keeping the entire class body as a single chunk.
        if lang == Language::Python && kind == "class_definition" {
            extract_python_class_methods(node, source, symbols);
            return;
        }

        // A container spans its body, so stopping here would swallow every
        // symbol declared inside it. Record the container under its own
        // `sym_type`, then keep walking so the items in its body become
        // symbols of their own. Reset non-container `depth` while bounding
        // `container_depth` so classes inside nested namespaces keep their methods.
        if container_body_kinds(lang).contains(&kind) {
            let name = extract_name(&node, source);
            symbols.push(RawSymbol::at(&node, name, sym_type));
            let body = node.child_by_field_name("body").unwrap_or(node);
            let mut cursor = body.walk();
            collect_symbols_cursor_nested(
                &mut cursor,
                source,
                lang,
                symbols,
                0,
                container_depth + 1,
            );
            return;
        }

        let mut end_byte = node.end_byte();
        let mut end_row = node.end_position().row;

        if lang == Language::Dart
            && (kind == "function_signature" || kind == "method_signature")
            && let Some(next_sibling) = node.next_sibling()
            && next_sibling.kind() == "function_body"
        {
            end_byte = next_sibling.end_byte();
            end_row = next_sibling.end_position().row;
        }

        let name = extract_name(&node, source);
        symbols.push(RawSymbol {
            name,
            symbol_type: sym_type,
            start_byte: node.start_byte(),
            end_byte,
            start_row: node.start_position().row,
            end_row,
        });
        return;
    }

    // Recurse into children for wrapper nodes
    let mut cursor = node.walk();
    collect_symbols_cursor_nested(
        &mut cursor,
        source,
        lang,
        symbols,
        depth + 1,
        container_depth,
    );
}

#[cfg(test)]
mod container_tests;

#[cfg(test)]
mod tests;
