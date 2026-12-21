//! Special-form extractors for languages whose grammars need custom
//! handling (lisp defines, elixir do-blocks, go type specs, class methods).

use super::RawSymbol;
use super::classify::classify_node;
use super::names::extract_name;
use crate::types::{Language, SymbolType};

/// Keyword-to-symbol-type table for Scheme `list` define forms.
pub(super) const SCHEME_DEFINE_KINDS: &[(&[&str], SymbolType)] =
    &[(&["define", "define-syntax"], SymbolType::Function)];

/// Keyword-to-symbol-type table for Racket `list` define/module/struct forms.
pub(super) const RACKET_DEFINE_KINDS: &[(&[&str], SymbolType)] = &[
    (&["define", "define-syntax"], SymbolType::Function),
    (&["module", "module*", "module+"], SymbolType::Module),
    (&["struct"], SymbolType::Struct),
];

/// Extract a symbol from a Scheme/Racket `list` node matching `keyword_types`.
///
/// AST: `list` → first `symbol` child is the keyword → next meaningful child is
/// either a `list` (procedure: name is its first `symbol`) or a `symbol`
/// (variable/module/struct name).
pub(super) fn extract_sexp_define(
    node: &tree_sitter::Node<'_>,
    source: &[u8],
    keyword_types: &[(&[&str], SymbolType)],
) -> Option<RawSymbol> {
    let mut cursor = node.walk();
    let children: Vec<_> = node.children(&mut cursor).collect();

    let first_sym = children.iter().find(|c| c.kind() == "symbol")?;
    let keyword = first_sym.utf8_text(source).ok()?;
    let sym_type = keyword_types
        .iter()
        .find_map(|(keywords, ty)| keywords.contains(&keyword).then_some(*ty))?;

    let next = children
        .iter()
        .skip_while(|c| c.start_byte() <= first_sym.start_byte())
        .find(|c| c.kind() != "(" && c.kind() != ")");

    let name = match next {
        Some(next) if next.kind() == "list" => {
            let mut inner_cursor = next.walk();
            next.children(&mut inner_cursor)
                .find(|c| c.kind() == "symbol")
                .and_then(|c| c.utf8_text(source).ok().map(str::to_string))
        }
        Some(next) if next.kind() == "symbol" => next.utf8_text(source).ok().map(str::to_string),
        _ => None,
    };

    Some(RawSymbol::at(node, name, sym_type))
}

/// Keyword-to-symbol-type table for Clojure `list_lit` define forms.
pub(super) const CLOJURE_DEFINE_KINDS: &[(&[&str], SymbolType)] = &[
    (&["defn", "defmacro", "defn-"], SymbolType::Function),
    (&["ns"], SymbolType::Module),
    (&["def", "defonce"], SymbolType::Variable),
];

/// Keyword-to-symbol-type table for Common Lisp `list_lit` define forms.
pub(super) const COMMONLISP_DEFINE_KINDS: &[(&[&str], SymbolType)] = &[
    (&["defclass"], SymbolType::Class),
    (
        &["defvar", "defparameter", "defconstant"],
        SymbolType::Variable,
    ),
    (&["defpackage"], SymbolType::Module),
    (
        &["defmacro", "defgeneric", "defmethod"],
        SymbolType::Function,
    ),
];

/// Extract a symbol from a Lisp `list_lit` define form.
///
/// AST: `list_lit` → first `sym_lit` child text is the keyword → second
/// `sym_lit` is the name.
pub(super) fn extract_lisp_define(
    node: &tree_sitter::Node<'_>,
    source: &[u8],
    keyword_types: &[(&[&str], SymbolType)],
) -> Option<RawSymbol> {
    let mut cursor = node.walk();
    let sym_lits: Vec<_> = node
        .children(&mut cursor)
        .filter(|c| c.kind() == "sym_lit")
        .collect();

    if sym_lits.len() < 2 {
        return None;
    }

    let keyword = sym_lits[0].utf8_text(source).ok()?;
    let sym_type = keyword_types
        .iter()
        .find_map(|(keywords, ty)| keywords.contains(&keyword).then_some(*ty))?;

    let name = sym_lits[1].utf8_text(source).ok().map(|s| s.to_string());

    Some(RawSymbol::at(node, name, sym_type))
}

/// Extract a symbol from a Common Lisp `defun` node.
///
/// CL AST: `defun` → `defun_header` child → `sym_lit` child is the name.
pub(super) fn extract_commonlisp_defun(
    node: &tree_sitter::Node<'_>,
    source: &[u8],
) -> Option<RawSymbol> {
    let mut cursor = node.walk();
    let name = node
        .children(&mut cursor)
        .find(|c| c.kind() == "defun_header")
        .and_then(|header| {
            let mut hcursor = header.walk();
            header
                .children(&mut hcursor)
                .find(|c| c.kind() == "sym_lit")
                .and_then(|s| s.utf8_text(source).ok().map(|t| t.to_string()))
        });

    Some(RawSymbol::at(node, name, SymbolType::Function))
}

pub(super) fn extract_elixir_name(node: &tree_sitter::Node<'_>, source: &[u8]) -> Option<String> {
    let mut cursor = node.walk();
    let mut args = None;
    for child in node.children(&mut cursor) {
        if child.kind() == "arguments" {
            args = Some(child);
            break;
        }
    }

    if let Some(args_node) = args
        && args_node.named_child_count() > 0
        && let Some(first_arg) = args_node.named_child(0)
    {
        if first_arg.kind() == "call"
            && let Some(target) = first_arg.child_by_field_name("target")
        {
            return target.utf8_text(source).ok().map(|s| s.to_string());
        }
        let mut inner_cursor = first_arg.walk();
        for child in first_arg.children(&mut inner_cursor) {
            if child.kind() == "identifier" || child.kind() == "alias" {
                return child.utf8_text(source).ok().map(|s| s.to_string());
            }
        }
        return first_arg.utf8_text(source).ok().map(|s| s.to_string());
    }
    None
}

pub(super) fn get_elixir_do_block<'a>(
    node: &tree_sitter::Node<'a>,
) -> Option<tree_sitter::Node<'a>> {
    let mut cursor = node.walk();
    node.children(&mut cursor)
        .find(|child| child.kind() == "do_block")
}

/// Extract function-valued `const`, `let`, and `var` bindings as named function
/// symbols.
///
/// The name sits on the `variable_declarator`, not on the declaration itself,
/// so the generic name lookup finds nothing and the symbol is stored unnamed.
/// That is what makes function-valued bindings such as React components and
/// utilities unreachable from `structural definitions`.
///
/// `let` and `var` bindings are covered too: the reported symptom was about
/// `const` because that is the dominant style, but the missing name is a
/// property of the declarator, not of the keyword, so scoping this to `const`
/// would leave the same bug in place for the other two.
///
/// Returns `None` for anything else, including multi-declarator statements,
/// destructuring patterns and bindings to plain values, so those keep their
/// existing chunk shape.
///
/// The symbol spans the declaration node, which is what every other declaration
/// kind in this extractor does. `export` is part of the enclosing
/// `export_statement`, so it sits outside that span exactly as it already does
/// for `export`-ed functions, classes and interfaces. Chunk content is expanded
/// to whole lines afterwards, so a single-line `export const f = ...` still reads
/// with its `export`, while a declaration split across lines does not.
pub(super) fn extract_js_function_binding(
    node: &tree_sitter::Node<'_>,
    source: &[u8],
) -> Option<RawSymbol> {
    let mut cursor = node.walk();
    let mut declarators = node
        .children(&mut cursor)
        .filter(|child| child.kind() == "variable_declarator");
    let declarator = declarators.next()?;
    if declarators.next().is_some() {
        return None;
    }

    let value = declarator.child_by_field_name("value")?;
    if !matches!(
        value.kind(),
        "arrow_function" | "function_expression" | "generator_function"
    ) {
        return None;
    }

    let name = extract_name(&declarator, source)?;
    Some(RawSymbol::at(node, Some(name), SymbolType::Function))
}

/// Extract a Lua function-valued assignment as a named function symbol.
pub(super) fn extract_lua_function_binding(
    node: &tree_sitter::Node<'_>,
    source: &[u8],
) -> Option<RawSymbol> {
    let assignment = if node.kind() == "variable_declaration" {
        let mut cursor = node.walk();
        node.named_children(&mut cursor)
            .find(|child| child.kind() == "assignment_statement")?
    } else {
        *node
    };

    let mut cursor = assignment.walk();
    let children: Vec<_> = assignment.named_children(&mut cursor).collect();
    let [variable_list, expression_list] = children.as_slice() else {
        return None;
    };
    if variable_list.kind() != "variable_list" || expression_list.kind() != "expression_list" {
        return None;
    }

    let mut variable_cursor = variable_list.walk();
    let variables: Vec<_> = variable_list.named_children(&mut variable_cursor).collect();
    let [variable] = variables.as_slice() else {
        return None;
    };

    let mut value_cursor = expression_list.walk();
    let values: Vec<_> = expression_list.named_children(&mut value_cursor).collect();
    let [value] = values.as_slice() else {
        return None;
    };
    if value.kind() != "function_definition" {
        return None;
    }

    let name = match variable.kind() {
        "identifier" => variable.utf8_text(source).ok()?.to_string(),
        "dot_index_expression" => variable
            .child_by_field_name("field")?
            .utf8_text(source)
            .ok()?
            .to_string(),
        "method_index_expression" => variable
            .child_by_field_name("method")?
            .utf8_text(source)
            .ok()?
            .to_string(),
        _ => return None,
    };

    Some(RawSymbol::at(node, Some(name), SymbolType::Function))
}

/// Extract Bash `case` arms inside a function as named function symbols.
///
/// Bash dispatchers commonly put most of their useful behavior in a large
/// `case` statement. Keeping each arm as a child symbol gives those branches
/// their own names and spans while the enclosing function remains indexable.
pub(super) fn extract_bash_case_items(
    function_node: &tree_sitter::Node<'_>,
    source: &[u8],
    symbols: &mut Vec<RawSymbol>,
) {
    let function_name = extract_name(function_node, source);
    symbols.push(RawSymbol::at(
        function_node,
        function_name.clone(),
        SymbolType::Function,
    ));

    let mut cursor = function_node.walk();
    if !cursor.goto_first_child() {
        return;
    }

    loop {
        let node = cursor.node();
        // The generic extractor treats a function definition as a leaf;
        // do not descend into nested functions or attribute their case arms to the parent.
        let descend = if node.is_named() && node.kind() != "function_definition" {
            if node.kind() == "case_statement" {
                let mut item_cursor = node.walk();
                for item in node
                    .named_children(&mut item_cursor)
                    .filter(|child| child.kind() == "case_item")
                {
                    let mut value_cursor = item.walk();
                    let Some(pattern) = item
                        .children_by_field_name("value", &mut value_cursor)
                        .next()
                        .and_then(|value| value.utf8_text(source).ok())
                        .and_then(bash_case_pattern_name)
                    else {
                        continue;
                    };

                    let name = function_name
                        .as_deref()
                        .map(|parent| format!("{parent} {pattern}"))
                        .unwrap_or(pattern);
                    symbols.push(RawSymbol::at(&item, Some(name), SymbolType::Function));
                }
            }
            true
        } else {
            false
        };

        if descend && cursor.goto_first_child() {
            continue;
        }
        while !cursor.goto_next_sibling() {
            if !cursor.goto_parent() || cursor.node().id() == function_node.id() {
                return;
            }
        }
    }
}

/// Convert the first Bash case pattern into a readable symbol-name fragment.
fn bash_case_pattern_name(text: &str) -> Option<String> {
    let text = text.trim();
    if text.len() >= 2
        && matches!(
            (text.as_bytes().first(), text.as_bytes().last()),
            (Some(b'\''), Some(b'\'')) | (Some(b'"'), Some(b'"'))
        )
    {
        let text = &text[1..text.len() - 1];
        return (!text.is_empty()).then(|| text.to_string());
    }
    (!text.is_empty()).then(|| text.to_string())
}

/// Refine a Go `type_spec` into the correct `SymbolType` based on its `type`
/// field without matching substrings against the declared type's own name.
pub(super) fn refine_go_type_spec(node: &tree_sitter::Node<'_>, _source: &[u8]) -> SymbolType {
    match node.child_by_field_name("type").map(|child| child.kind()) {
        Some("struct_type") => SymbolType::Struct,
        Some("interface_type") => SymbolType::Interface,
        _ => SymbolType::TypeAlias,
    }
}

/// Extract individual methods from a Rust `impl` or `trait` block as separate
/// symbols, keeping the block itself indexable as `container_type`.
pub(super) fn extract_rust_block_methods(
    block_node: tree_sitter::Node<'_>,
    source: &[u8],
    lang: Language,
    symbols: &mut Vec<RawSymbol>,
    container_type: SymbolType,
) {
    let name = extract_name(&block_node, source);
    symbols.push(RawSymbol::at(&block_node, name, container_type));

    let mut cursor = block_node.walk();

    for child in block_node.children(&mut cursor) {
        if child.kind() == "declaration_list" {
            let mut inner_cursor = child.walk();
            for item in child.children(&mut inner_cursor) {
                if item.kind() == "function_item" {
                    let name = extract_name(&item, source);
                    symbols.push(RawSymbol::at(&item, name, SymbolType::Method));
                } else if let Some(sym_type) = classify_node(lang, item.kind()) {
                    let name = extract_name(&item, source);
                    symbols.push(RawSymbol::at(&item, name, sym_type));
                }
            }
        }
    }
}

/// Extract methods from a Python `class_definition` as separate symbols.
///
/// Similar to how Rust `impl` methods are extracted: the class body is
/// walked for `function_definition` nodes (methods) which become individual
/// [`Method`] chunks, while the class itself remains indexable as a full
/// [`Class`] symbol for definition-oriented queries.
pub(super) fn extract_python_class_methods(
    class_node: tree_sitter::Node<'_>,
    source: &[u8],
    symbols: &mut Vec<RawSymbol>,
) {
    let name = extract_name(&class_node, source);
    symbols.push(RawSymbol::at(&class_node, name, SymbolType::Class));

    // The class body is a `block` child.
    let mut cursor = class_node.walk();
    for child in class_node.children(&mut cursor) {
        if child.kind() == "block" {
            let mut inner_cursor = child.walk();
            for item in child.children(&mut inner_cursor) {
                // Direct function_definition in class body = method.
                if item.kind() == "function_definition" {
                    let name = extract_name(&item, source);
                    symbols.push(RawSymbol::at(&item, name, SymbolType::Method));
                }
                // Decorated methods: decorated_definition > function_definition
                else if item.kind() == "decorated_definition" {
                    let mut dec_cursor = item.walk();
                    for dec_child in item.children(&mut dec_cursor) {
                        if dec_child.kind() == "function_definition" {
                            let name = extract_name(&dec_child, source);
                            symbols.push(RawSymbol {
                                name,
                                symbol_type: SymbolType::Method,
                                // Use the decorated_definition range to include
                                // the decorator in the chunk.
                                start_byte: item.start_byte(),
                                end_byte: item.end_byte(),
                                start_row: item.start_position().row,
                                end_row: item.end_position().row,
                            });
                        }
                    }
                }
            }
        }
    }
}
