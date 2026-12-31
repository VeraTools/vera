//! Extract call-site references from tree-sitter ASTs.
//!
//! Walks the AST looking for function/method call expressions and records
//! the callee name, source file, and line number. These lightweight edges
//! power `vera references`, `vera impact`, and `vera dead-code`.
//!
//! # Naming convention for dotted callees
//!
//! A callee is stored under its **rightmost segment**. `obj.method()` records
//! `method`, and JSX follows the same rule, so `<Icons.Arrow />` records
//! `Arrow` rather than `Icons.Arrow`.
//!
//! This is what makes a reference link to a definition. Definitions are
//! indexed under their bare declared name — a component reached as
//! `Icons.Arrow` is declared somewhere as `export function Arrow` — and
//! `find_callers` matches the callee against that name. Storing the full
//! member path would leave the reference matching no definition, which is the
//! invisibility that indexing JSX call sites exists to fix.
//!
//! A lowercase root does not change this: `<icons.Arrow />` is a member
//! expression, and a member expression is always a value lookup — the
//! intrinsic test never applies to one.
//!
//! For *bare* tags there are two intrinsic forms, not one: a name starting
//! with a lowercase ASCII letter (`<div />`), and any name containing a hyphen
//! whatever its case (`<My-element />`, `<my-element />`), which is the
//! custom-element form. Both are host elements and stay out of the call graph.
//! See `is_jsx_host_element`.
//!
//! The trade-off is deliberate: two components sharing a final segment
//! (`Icons.Arrow` and `Shapes.Arrow`) collapse onto one name. Separating them
//! needs import and module resolution, which this layer does not do — it reads
//! one file at a time with no cross-file symbol table.

use crate::types::Language;

/// A raw reference (call site) extracted from the AST.
#[derive(Debug, Clone)]
pub struct RawReference {
    /// Name of the called symbol (e.g., function or method name).
    pub callee: String,
    /// Name of the enclosing symbol that contains this call (if known).
    pub caller: Option<String>,
    /// Receiver the call was made through, when the call site is a member
    /// expression: `state.add_url_rule()` records `state`. Plain calls and
    /// receivers that are not simple identifier paths record `None`.
    ///
    /// This is the only evidence this layer has for telling two definitions of
    /// the same name apart, since it never resolves imports or types.
    pub qualifier: Option<String>,
    /// 1-based line number of the call site.
    pub line: u32,
}

/// Longest receiver text worth storing. Real receivers are short names or
/// short dotted paths; anything longer is an expression this layer cannot use.
const MAX_QUALIFIER_LEN: usize = 64;

/// Validate and normalize a candidate qualifier text.
fn clean_qualifier(receiver: tree_sitter::Node<'_>, source: &[u8]) -> Option<String> {
    let text = receiver.utf8_text(source).ok()?.trim();
    if text.is_empty() || text.len() > MAX_QUALIFIER_LEN {
        return None;
    }
    if text
        .chars()
        .all(|ch| ch.is_alphanumeric() || ch == '_' || ch == '.' || ch == ':' || ch == '$')
    {
        Some(text.to_string())
    } else {
        None
    }
}

/// Unwrap Rust `generic_function` wrappers (e.g. `foo::<T>()` or
/// `iter.collect::<Vec<_>>()`).
fn unwrap_generic_function<'a>(mut node: tree_sitter::Node<'a>) -> tree_sitter::Node<'a> {
    while node.kind() == "generic_function" {
        if let Some(inner) = node.child_by_field_name("function") {
            node = inner;
        } else {
            break;
        }
    }
    node
}

fn qualifier_from_target(target: tree_sitter::Node<'_>, source: &[u8]) -> Option<String> {
    let target = unwrap_generic_function(target);
    let receiver = match target.kind() {
        "field_expression"
        | "member_expression"
        | "attribute"
        | "selector_expression"
        | "member_access_expression"
        | "navigation_expression" => target
            .child_by_field_name("object")
            .or_else(|| target.child_by_field_name("value"))
            .or_else(|| target.child_by_field_name("operand"))
            .or_else(|| target.child(0)),
        "dot_index_expression" | "method_index_expression" => target.child_by_field_name("table"),
        "scoped_identifier" | "qualified_identifier" => target
            .child_by_field_name("path")
            .or_else(|| target.child_by_field_name("scope"))
            .or_else(|| target.child(0)),
        _ => None,
    }?;
    clean_qualifier(receiver, source)
}

/// Extract the receiver of a member call: the object part of `obj.method()`.
///
/// Returns `None` unless the receiver is an identifier or a dotted path of
/// identifiers, so `foo().bar()` and `items[0].bar()` record nothing rather
/// than a fragment that cannot be matched against anything.
fn extract_qualifier(node: &tree_sitter::Node, source: &[u8]) -> Option<String> {
    // Java `method_invocation` (`object`), Ruby `call` (`receiver`), PHP `method_call_expression` (`object`).
    if let Some(receiver) = node
        .child_by_field_name("object")
        .or_else(|| node.child_by_field_name("receiver"))
    {
        return clean_qualifier(receiver, source);
    }
    if let Some(func_node) = node.child_by_field_name("function")
        && let Some(q) = qualifier_from_target(func_node, source)
    {
        return Some(q);
    }
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if let Some(q) = qualifier_from_target(child, source) {
            return Some(q);
        }
    }
    None
}

/// Extract call-site references from a parsed tree.
///
/// Returns a list of `(callee_name, caller_name, line)` tuples representing
/// direct function/method calls found in the source. Does not attempt type
/// resolution or dynamic dispatch analysis.
pub fn extract_references(
    tree: &tree_sitter::Tree,
    source: &[u8],
    lang: Language,
) -> Vec<RawReference> {
    let symbols = super::extractor::extract_symbols(tree, source, lang);
    extract_references_with_symbols(tree, source, lang, &symbols)
}

/// Extract call-site references using pre-computed symbols.
///
/// Use this when symbols have already been extracted (e.g., during unified
/// parsing) to avoid redundant AST walks.
pub fn extract_references_with_symbols(
    tree: &tree_sitter::Tree,
    source: &[u8],
    lang: Language,
    symbols: &[super::extractor::RawSymbol],
) -> Vec<RawReference> {
    let mut refs = Vec::new();
    collect_calls(tree.root_node(), source, lang, symbols, &mut refs);
    refs
}

/// Node kinds that represent function/method calls per language.
fn is_call_node(lang: Language, kind: &str) -> bool {
    match lang {
        Language::Rust => matches!(kind, "call_expression" | "macro_invocation"),
        Language::TypeScript | Language::JavaScript => {
            matches!(kind, "call_expression" | "new_expression") || is_jsx_element_node(kind)
        }
        Language::Python => kind == "call",
        Language::Go => kind == "call_expression",
        Language::Java | Language::CSharp => {
            matches!(
                kind,
                "method_invocation" | "object_creation_expression" | "invocation_expression"
            )
        }
        Language::Kotlin => kind == "call_expression",
        Language::C | Language::Cpp => kind == "call_expression",
        Language::Ruby => matches!(kind, "call" | "method_call"),
        Language::Swift => kind == "call_expression",
        Language::Php => matches!(kind, "function_call_expression" | "method_call_expression"),
        Language::Elixir => kind == "call",
        Language::Scala => matches!(kind, "call_expression" | "apply_expression"),
        Language::Lua | Language::Luau => kind == "function_call",
        Language::Dart => matches!(kind, "function_expression_invocation" | "method_invocation"),
        Language::Zig => kind == "call_expression",
        Language::Haskell => kind == "function_application",
        Language::Perl => kind == "function_call_expression",
        Language::Julia => kind == "call_expression",
        Language::OCaml => kind == "application_expression",
        Language::Groovy => matches!(kind, "method_call_expression" | "function_call"),
        Language::Erlang => matches!(kind, "call" | "function_call"),
        Language::FSharp => kind == "application_expression",
        Language::PowerShell => kind == "command_expression",
        Language::R => kind == "call",
        Language::DLang => kind == "call_expression",
        Language::Elm => kind == "function_call_expr",
        _ => false,
    }
}

/// Whether a node kind is a JSX element tag that names the component it renders.
///
/// `jsx_closing_element` is deliberately excluded so `<Foo></Foo>` records one
/// reference rather than two.
fn is_jsx_element_node(kind: &str) -> bool {
    matches!(kind, "jsx_opening_element" | "jsx_self_closing_element")
}

/// Whether a JSX tag names a host element rather than a component in scope.
///
/// JSX resolves a *bare* tag beginning with a lowercase ASCII letter, such as
/// `<div>`, to an intrinsic element string. Anything else is a value in scope,
/// and only those are call sites; recording host elements would add an edge per
/// HTML tag in the repository.
///
/// The rule mirrors TypeScript's `isIntrinsicJsxName`, which is
/// `first char in a..z || name contains '-'`. Both halves matter:
///
/// - the range is ASCII on purpose. A Unicode-aware lowercase test would call
///   `<éWidget />` a host element and drop a real component reference.
/// - a hyphen makes the tag intrinsic whatever its case, because that is the
///   custom-element form and TypeScript emits `<My-element />` as the string
///   `"My-element"` rather than a value lookup.
///
/// The decision has to come from the tag node, not from the extracted callee.
/// `extract_callee` returns the rightmost identifier, so `<Icons.arrow />` yields
/// `arrow`, and judging that name alone would discard a real component
/// reference. A dotted tag is a member expression on a value in scope whatever
/// the case of its property.
fn is_jsx_host_element(node: &tree_sitter::Node, source: &[u8]) -> bool {
    if !is_jsx_element_node(node.kind()) {
        return false;
    }
    let Some(name) = node.child_by_field_name("name") else {
        return false;
    };
    if name.kind() == "member_expression" {
        return false;
    }
    name.utf8_text(source).is_ok_and(|text| {
        text.starts_with(|ch: char| ch.is_ascii_lowercase()) || text.contains('-')
    })
}

/// Extract the rightmost callee identifier from a call target expression.
fn extract_callee_from_target(target: tree_sitter::Node<'_>, source: &[u8]) -> Option<String> {
    let target = unwrap_generic_function(target);
    match target.kind() {
        "identifier"
        | "simple_identifier"
        | "type_identifier"
        | "field_identifier"
        | "property_identifier"
        | "name" => target.utf8_text(source).ok().map(str::to_string),
        "field_expression"
        | "member_expression"
        | "attribute"
        | "selector_expression"
        | "member_access_expression"
        | "navigation_expression" => {
            if let Some(field) = target
                .child_by_field_name("field")
                .or_else(|| target.child_by_field_name("property"))
                .or_else(|| target.child_by_field_name("attribute"))
                .or_else(|| target.child_by_field_name("name"))
            {
                return extract_callee_from_target(field, source);
            }
            let mut inner = target.walk();
            let mut last_ident = None;
            for field_child in target.children(&mut inner) {
                if field_child.kind() == "navigation_suffix" {
                    // Kotlin `obj.method` puts the method name inside `navigation_suffix`.
                    let mut suffix_cursor = field_child.walk();
                    for suffix_child in field_child.children(&mut suffix_cursor) {
                        if matches!(suffix_child.kind(), "simple_identifier" | "identifier") {
                            last_ident = suffix_child.utf8_text(source).ok().map(str::to_string);
                        }
                    }
                } else if matches!(
                    field_child.kind(),
                    "field_identifier" | "property_identifier" | "identifier" | "simple_identifier"
                ) {
                    last_ident = field_child.utf8_text(source).ok().map(str::to_string);
                }
            }
            last_ident
        }
        // Lua `M.setup()` and `M:setup()`.
        "dot_index_expression" => {
            extract_callee_from_target(target.child_by_field_name("field")?, source)
        }
        "method_index_expression" => {
            extract_callee_from_target(target.child_by_field_name("method")?, source)
        }
        // C++ `Take<int>()` and `box.Take<int>()`.
        "template_function" | "template_method" => {
            extract_callee_from_target(target.child_by_field_name("name")?, source)
        }
        // C++ `box.template Take<int>()` wraps the name after the keyword.
        "dependent_name" => extract_callee_from_target(target.named_child(0)?, source),
        "scoped_identifier" | "qualified_identifier" => {
            if let Some(name) = target.child_by_field_name("name") {
                return extract_callee_from_target(name, source);
            }
            let mut inner = target.walk();
            let mut last_ident = None;
            for sc_child in target.children(&mut inner) {
                if sc_child.kind() == "identifier" || sc_child.kind() == "type_identifier" {
                    last_ident = sc_child.utf8_text(source).ok().map(str::to_string);
                }
            }
            last_ident
        }
        _ => None,
    }
}

/// Extract the callee name from a call node.
///
/// Structured fields (`function`, `method`, `name`, `constructor`) are checked
/// first so receiver-first ASTs (Java `method_invocation`, Ruby `call`, PHP
/// `method_call_expression`) record the method name rather than the receiver.
fn extract_callee(node: &tree_sitter::Node, source: &[u8]) -> Option<String> {
    for field in ["function", "method", "name", "constructor"] {
        if let Some(target) = node.child_by_field_name(field)
            && let Some(callee) = extract_callee_from_target(target, source)
        {
            return Some(callee);
        }
    }

    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if let Some(callee) = extract_callee_from_target(child, source) {
            return Some(callee);
        }
    }
    None
}

/// Find which symbol (from the extracted symbols list) encloses a given byte offset.
fn find_enclosing_symbol(
    symbols: &[super::extractor::RawSymbol],
    byte_offset: usize,
) -> Option<String> {
    symbols
        .iter()
        .filter(|s| s.start_byte <= byte_offset && byte_offset < s.end_byte)
        .min_by_key(|s| s.end_byte - s.start_byte)
        .and_then(|s| s.name.clone())
}

/// Collect call references using a single TreeCursor and an amortized O(1)
/// active-symbol stack (since `symbols` is sorted by `start_byte` and pre-order
/// DFS visits nodes in non-decreasing `start_byte` order).
fn collect_calls(
    root: tree_sitter::Node<'_>,
    source: &[u8],
    lang: Language,
    symbols: &[super::extractor::RawSymbol],
    refs: &mut Vec<RawReference>,
) {
    let mut cursor = root.walk();
    let mut next_symbol = 0usize;
    let mut active: Vec<&super::extractor::RawSymbol> = Vec::new();
    let mut last_offset = 0usize;

    loop {
        let node = cursor.node();
        if is_call_node(lang, node.kind())
            && let Some(callee) = extract_callee(&node, source)
            && !is_jsx_host_element(&node, source)
        {
            let offset = node.start_byte();
            let caller = if offset >= last_offset {
                last_offset = offset;
                while next_symbol < symbols.len() && symbols[next_symbol].start_byte <= offset {
                    if symbols[next_symbol].end_byte > offset {
                        active.push(&symbols[next_symbol]);
                    }
                    next_symbol += 1;
                }
                active.retain(|s| s.end_byte > offset);
                active
                    .iter()
                    .min_by_key(|s| s.end_byte - s.start_byte)
                    .and_then(|s| s.name.clone())
            } else {
                find_enclosing_symbol(symbols, offset)
            };
            refs.push(RawReference {
                callee,
                caller,
                qualifier: extract_qualifier(&node, source),
                line: node.start_position().row as u32 + 1,
            });
        }
        // Depth-first: try child, then sibling, then backtrack.
        if cursor.goto_first_child() {
            continue;
        }
        if cursor.goto_next_sibling() {
            continue;
        }
        loop {
            if !cursor.goto_parent() {
                return;
            }
            if cursor.goto_next_sibling() {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parsing::languages::tree_sitter_grammar_for_path;
    use tree_sitter::Parser;

    fn parse_and_extract(source: &str, lang: Language) -> Vec<RawReference> {
        // An extensionless path resolves to the plain per-language grammar.
        parse_and_extract_for_path(source, "source", lang)
    }

    fn parse_and_extract_for_path(source: &str, path: &str, lang: Language) -> Vec<RawReference> {
        let grammar = tree_sitter_grammar_for_path(lang, path).expect("grammar should exist");
        let mut parser = Parser::new();
        parser.set_language(&grammar).unwrap();
        let tree = parser.parse(source, None).unwrap();
        extract_references(&tree, source.as_bytes(), lang)
    }

    #[test]
    fn rust_function_calls() {
        let source = r#"
fn main() {
    foo();
    bar::baz();
    obj.method();
}

fn foo() {}
"#;
        let refs = parse_and_extract(source, Language::Rust);
        let callees: Vec<&str> = refs.iter().map(|r| r.callee.as_str()).collect();
        assert!(
            callees.contains(&"foo"),
            "should find foo call: {callees:?}"
        );
        assert!(
            refs.iter().any(|r| r.caller.as_deref() == Some("main")),
            "caller should be main"
        );
    }

    #[test]
    fn python_function_calls() {
        let source = r#"
def main():
    foo()
    bar.baz()

def foo():
    pass
"#;
        let refs = parse_and_extract(source, Language::Python);
        let callees: Vec<&str> = refs.iter().map(|r| r.callee.as_str()).collect();
        assert!(
            callees.contains(&"foo"),
            "should find foo call: {callees:?}"
        );
    }

    #[test]
    fn javascript_function_calls() {
        let source = r#"
function main() {
    foo();
    obj.method();
    new Bar();
}

function foo() {}
"#;
        let refs = parse_and_extract(source, Language::JavaScript);
        let callees: Vec<&str> = refs.iter().map(|r| r.callee.as_str()).collect();
        assert!(
            callees.contains(&"foo"),
            "should find foo call: {callees:?}"
        );
    }

    #[test]
    fn go_function_calls() {
        let source = r#"
package main

func main() {
    foo()
    fmt.Println("hello")
}

func foo() {}
"#;
        let refs = parse_and_extract(source, Language::Go);
        let callees: Vec<&str> = refs.iter().map(|r| r.callee.as_str()).collect();
        assert!(
            callees.contains(&"foo"),
            "should find foo call: {callees:?}"
        );
    }

    #[test]
    fn tsx_jsx_elements_are_call_sites() {
        let source = r#"
import { Hello } from "./jsx";

export function App() {
    return (
        <div className="wrap">
            <Hello name="world" />
            <Panel.Header title="hi"></Panel.Header>
            <Icons.arrow />
            <éWidget />
            <My-element />
        </div>
    );
}
"#;
        let refs = parse_and_extract_for_path(source, "src/app.tsx", Language::TypeScript);
        let callees: Vec<&str> = refs.iter().map(|r| r.callee.as_str()).collect();
        assert!(
            callees.contains(&"Hello"),
            "JSX element should be a call site: {callees:?}"
        );
        assert!(
            callees.contains(&"Header"),
            "dotted JSX element should be a call site: {callees:?}"
        );
        assert!(
            callees.contains(&"arrow"),
            "a dotted tag is a value in scope whatever the case of its \
             property, so <Icons.arrow /> is a call site: {callees:?}"
        );
        assert!(
            !callees.contains(&"div"),
            "host elements should not be call sites: {callees:?}"
        );
        assert!(
            callees.contains(&"éWidget"),
            "only ASCII a-z marks an intrinsic tag, so <éWidget /> is a \
             component reference: {callees:?}"
        );
        assert!(
            !callees.contains(&"My-element"),
            "a hyphen makes a tag intrinsic whatever its case, matching \
             TypeScript's isIntrinsicJsxName: {callees:?}"
        );
        assert_eq!(
            refs.iter().filter(|r| r.callee == "Header").count(),
            1,
            "paired tags should record one reference, not two"
        );
        assert!(
            refs.iter()
                .any(|r| r.callee == "Hello" && r.caller.as_deref() == Some("App")),
            "caller should be App: {refs:?}"
        );
    }

    #[test]
    fn jsx_in_javascript_is_a_call_site() {
        let source = "export function App() { return <Hello name=\"world\" />; }\n";
        let refs = parse_and_extract(source, Language::JavaScript);
        let callees: Vec<&str> = refs.iter().map(|r| r.callee.as_str()).collect();
        assert!(
            callees.contains(&"Hello"),
            "JSX element should be a call site: {callees:?}"
        );
    }

    #[test]
    fn empty_source_returns_no_refs() {
        let refs = parse_and_extract("", Language::Rust);
        assert!(refs.is_empty());
    }

    fn qualifier_of<'a>(refs: &'a [RawReference], callee: &str) -> Option<&'a str> {
        refs.iter()
            .find(|r| r.callee == callee)
            .and_then(|r| r.qualifier.as_deref())
    }

    #[test]
    fn python_records_the_call_receiver() {
        let source = "def register(app, state):\n    app.add_url_rule('/')\n    state.add_url_rule('/x')\n    helper()\n";
        let refs = parse_and_extract_for_path(source, "mod.py", Language::Python);
        let receivers: Vec<Option<&str>> = refs
            .iter()
            .filter(|r| r.callee == "add_url_rule")
            .map(|r| r.qualifier.as_deref())
            .collect();
        assert!(receivers.contains(&Some("app")), "{refs:?}");
        assert!(receivers.contains(&Some("state")), "{refs:?}");
        assert_eq!(qualifier_of(&refs, "helper"), None, "{refs:?}");
    }

    #[test]
    fn javascript_records_dotted_receivers() {
        let source = "function run(list) {\n  utils.forEach(list, fn);\n  list.forEach(fn);\n}\n";
        let refs = parse_and_extract_for_path(source, "mod.js", Language::JavaScript);
        let receivers: Vec<Option<&str>> = refs
            .iter()
            .filter(|r| r.callee == "forEach")
            .map(|r| r.qualifier.as_deref())
            .collect();
        assert!(receivers.contains(&Some("utils")), "{refs:?}");
        assert!(receivers.contains(&Some("list")), "{refs:?}");
    }

    #[test]
    fn rust_records_the_path_of_a_scoped_call() {
        let source = "fn main() {\n    helpers::build();\n    value.build();\n    build();\n}\n";
        let refs = parse_and_extract_for_path(source, "main.rs", Language::Rust);
        let receivers: Vec<Option<&str>> = refs
            .iter()
            .filter(|r| r.callee == "build")
            .map(|r| r.qualifier.as_deref())
            .collect();
        assert!(receivers.contains(&Some("helpers")), "{refs:?}");
        assert!(receivers.contains(&Some("value")), "{refs:?}");
        assert!(
            receivers.contains(&None),
            "a bare call has no receiver: {refs:?}"
        );
    }

    #[test]
    fn a_receiver_that_is_not_an_identifier_path_is_dropped() {
        // `build()` here is reached through a call and an index expression.
        // Recording a fragment of either would produce a receiver that can
        // never match a name the caller could pass.
        let source = "fn main() {\n    factory().build();\n    items[0].build();\n}\n";
        let refs = parse_and_extract_for_path(source, "main.rs", Language::Rust);
        for reference in refs.iter().filter(|r| r.callee == "build") {
            assert_eq!(reference.qualifier, None, "{refs:?}");
        }
    }

    #[test]
    fn go_records_the_package_or_variable_receiver() {
        let source =
            "package main\n\nfunc run(r Router) {\n\tfmt.Println(\"x\")\n\tr.Handle(\"/\")\n}\n";
        let refs = parse_and_extract_for_path(source, "main.go", Language::Go);
        assert_eq!(qualifier_of(&refs, "Println"), Some("fmt"), "{refs:?}");
        assert_eq!(qualifier_of(&refs, "Handle"), Some("r"), "{refs:?}");
    }

    #[test]
    fn java_records_method_as_callee_and_receiver_as_qualifier() {
        let source = "class Service {\n    void run(UserRepo repo) {\n        repo.save(42);\n        helper();\n    }\n}\n";
        let refs = parse_and_extract_for_path(source, "Service.java", Language::Java);
        assert!(
            refs.iter().any(|r| r.callee == "save"
                && r.qualifier.as_deref() == Some("repo")
                && r.caller.as_deref() == Some("run")),
            "Java method_invocation must record method name as callee and object as qualifier: {refs:?}"
        );
        assert!(
            !refs.iter().any(|r| r.callee == "repo"),
            "receiver must not be recorded as callee: {refs:?}"
        );
        assert!(
            refs.iter()
                .any(|r| r.callee == "helper" && r.qualifier.is_none()),
            "{refs:?}"
        );
    }

    #[test]
    fn ruby_records_method_as_callee_and_receiver_as_qualifier() {
        let source = "def process(user)\n  user.save\n  helper(1)\nend\n";
        let refs = parse_and_extract_for_path(source, "app.rb", Language::Ruby);
        assert!(
            refs.iter().any(|r| r.callee == "save"
                && r.qualifier.as_deref() == Some("user")
                && r.caller.as_deref() == Some("process")),
            "Ruby call must record method as callee and receiver as qualifier: {refs:?}"
        );
        assert!(
            !refs.iter().any(|r| r.callee == "user"),
            "receiver must not be recorded as callee: {refs:?}"
        );
    }

    #[test]
    fn cpp_records_calls_with_explicit_template_arguments() {
        let source = "int main() {\n  Take<int>();\n  box.Take<int>();\n  box.template Take<int>();\n  \
                      box->template Take<int>();\n  T::template Take<int>();\n}\n";
        let refs = parse_and_extract(source, Language::Cpp);
        let callees: Vec<_> = refs.iter().map(|r| r.callee.as_str()).collect();
        assert_eq!(callees, ["Take"; 5]);
    }

    #[test]
    fn lua_records_dotted_and_method_calls() {
        let source = "function M.cyan(text)\n  return M.color(text)\nend\n\
                      function M:draw()\n  self:clear()\nend\n";
        for lang in [Language::Lua, Language::Luau] {
            let refs = parse_and_extract(source, lang);
            let found: Vec<_> = refs
                .iter()
                .map(|r| {
                    (
                        r.callee.as_str(),
                        r.caller.as_deref(),
                        r.qualifier.as_deref(),
                    )
                })
                .collect();
            assert_eq!(
                found,
                [
                    ("color", Some("cyan"), Some("M")),
                    ("clear", Some("draw"), Some("self")),
                ],
                "{lang}"
            );
        }
    }

    #[test]
    fn rust_turbofish_calls_are_extracted_with_qualifiers() {
        let source = "fn main() {\n    foo::<u32>();\n    iter.collect::<Vec<_>>();\n    std::mem::take::<i32>(&mut x);\n}\n";
        let refs = parse_and_extract_for_path(source, "main.rs", Language::Rust);
        assert!(
            refs.iter()
                .any(|r| r.callee == "foo" && r.qualifier.is_none()),
            "direct turbofish call missing: {refs:?}"
        );
        assert!(
            refs.iter()
                .any(|r| r.callee == "collect" && r.qualifier.as_deref() == Some("iter")),
            "method turbofish call missing: {refs:?}"
        );
        assert!(
            refs.iter()
                .any(|r| r.callee == "take" && r.qualifier.as_deref() == Some("std::mem")),
            "scoped turbofish call missing: {refs:?}"
        );
    }

    #[test]
    fn kotlin_extracts_direct_and_member_calls() {
        let source = "fun run(repo: Repo) {\n    helper()\n    repo.save(1)\n}\n";
        let refs = parse_and_extract_for_path(source, "Main.kt", Language::Kotlin);
        assert!(
            refs.iter()
                .any(|r| r.callee == "helper" && r.caller.as_deref() == Some("run")),
            "Kotlin direct call missing: {refs:?}"
        );
        assert!(
            refs.iter().any(|r| r.callee == "save"
                && r.qualifier.as_deref() == Some("repo")
                && r.caller.as_deref() == Some("run")),
            "Kotlin member call missing: {refs:?}"
        );
    }
}
