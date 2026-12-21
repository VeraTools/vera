//! Corpus-aware file classification used by ranking and filtering.
//!
//! The index stores chunks, not repository-level metadata. This module keeps
//! the higher-level file classification lightweight and deterministic so search
//! can favor source code by default while still supporting docs, runtime
//! extracts, and generated artifacts when explicitly requested.

use crate::types::{Language, SearchScope};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContentClass {
    Source,
    Test,
    Docs,
    Archive,
    Example,
    Bench,
    Config,
    Runtime,
    Generated,
    Unknown,
}

pub fn classify_path(file_path: &str, language: Language) -> ContentClass {
    let path = normalize_path(file_path);
    let tokens = tokenize_path(&path);

    if is_runtime_like_path(&path) {
        return ContentClass::Runtime;
    }
    if is_archive_like_path(&path) {
        return ContentClass::Archive;
    }
    if contains_token(
        &tokens,
        &[
            "test", "tests", "testing", "spec", "specs", "fixture", "fixtures",
        ],
    ) {
        return ContentClass::Test;
    }
    if contains_token(&tokens, &["example", "examples", "demo", "demos", "sample"]) {
        return ContentClass::Example;
    }
    if contains_token(&tokens, &["bench", "benches", "benchmark", "benchmarks"]) {
        return ContentClass::Bench;
    }
    if language == Language::Markdown
        || language == Language::Rst
        || contains_token(
            &tokens,
            &[
                "docs",
                "doc",
                "readme",
                "guide",
                "guides",
                "changelog",
                "history",
                "adr",
            ],
        )
    {
        return ContentClass::Docs;
    }
    if is_generated_like_path(&path) {
        return ContentClass::Generated;
    }
    if language.prefers_file_chunking() {
        return ContentClass::Config;
    }
    if contains_token(
        &tokens,
        &["src", "lib", "app", "apps", "crates", "packages"],
    ) {
        return ContentClass::Source;
    }
    if language != Language::Unknown && !language.is_document_like() {
        return ContentClass::Source;
    }

    ContentClass::Unknown
}

pub fn classify_content(file_path: &str, language: Language, content: &str) -> ContentClass {
    let class = classify_path(file_path, language);
    if matches!(
        class,
        ContentClass::Source | ContentClass::Unknown | ContentClass::Runtime
    ) && is_minified_content(content)
    {
        return ContentClass::Generated;
    }
    class
}

pub fn matches_scope(class: ContentClass, scope: SearchScope, include_generated: bool) -> bool {
    match scope {
        SearchScope::Source => {
            matches!(
                class,
                ContentClass::Source
                    | ContentClass::Test
                    | ContentClass::Example
                    | ContentClass::Bench
                    | ContentClass::Config
                    | ContentClass::Unknown
            ) || (include_generated && matches!(class, ContentClass::Generated))
        }
        SearchScope::Docs => matches!(class, ContentClass::Docs | ContentClass::Archive),
        SearchScope::Runtime => {
            matches!(class, ContentClass::Runtime)
                || (include_generated && matches!(class, ContentClass::Generated))
        }
        SearchScope::All => !matches!(class, ContentClass::Generated) || include_generated,
    }
}

pub fn content_class_label(class: ContentClass) -> &'static str {
    match class {
        ContentClass::Source => "source",
        ContentClass::Test => "test",
        ContentClass::Docs => "docs",
        ContentClass::Archive => "archive",
        ContentClass::Example => "example",
        ContentClass::Bench => "benchmark",
        ContentClass::Config => "config",
        ContentClass::Runtime => "runtime",
        ContentClass::Generated => "generated",
        ContentClass::Unknown => "unknown",
    }
}

pub fn is_generated_like(file_path: &str, content: &str) -> bool {
    classify_path(file_path, Language::Unknown) == ContentClass::Generated
        || is_minified_content(content)
}

pub fn is_minified_content(content: &str) -> bool {
    let mut line_count = 0usize;
    let mut long_lines = 0usize;
    let mut has_source_map = false;
    let mut has_webpack = false;

    for line in content.lines() {
        line_count += 1;
        if line.len() >= 240 {
            long_lines += 1;
        }
        if !has_source_map && has_source_map_directive(line) {
            has_source_map = true;
        }
        if !has_webpack && has_webpack_require(line) {
            has_webpack = true;
        }
    }

    if has_source_map || has_webpack {
        return true;
    }
    if line_count <= 1 {
        return content.len() >= 1_200;
    }

    let avg_line_len = content.len() / line_count;
    long_lines * 2 >= line_count || (avg_line_len >= 180 && long_lines * 3 >= line_count)
}

fn is_unquoted_pos(line: &str, pos: usize) -> bool {
    let prefix = &line[..pos];
    prefix.bytes().filter(|&b| b == b'"').count() % 2 == 0
        && prefix.bytes().filter(|&b| b == b'\'').count() % 2 == 0
}

fn has_webpack_require(line: &str) -> bool {
    for marker in [
        "__webpack_require__(",
        "__webpack_require__.",
        "function __webpack_require__",
    ] {
        if let Some(pos) = line.find(marker)
            && is_unquoted_pos(line, pos)
        {
            return true;
        }
    }
    false
}

fn has_source_map_directive(line: &str) -> bool {
    for marker in [
        "//# sourceMappingURL=",
        "//@ sourceMappingURL=",
        "/*# sourceMappingURL=",
        "/*@ sourceMappingURL=",
    ] {
        if let Some(pos) = line.find(marker) {
            // Accept directives at line start or after whitespace/semicolon,
            // avoiding quoted string literals mentioning the directive text.
            let prefix = &line[..pos];
            let unquoted = is_unquoted_pos(line, pos);
            let at_boundary = prefix.is_empty()
                || prefix.ends_with(|c: char| c.is_ascii_whitespace() || c == ';');
            if unquoted && at_boundary {
                return true;
            }
        }
    }
    false
}

fn directory_tokens(path: &str) -> Vec<&str> {
    let Some((dir_part, _file_name)) = path.rsplit_once('/') else {
        return Vec::new();
    };
    dir_part
        .split('/')
        .filter(|part| !part.is_empty())
        .collect()
}

fn is_runtime_like_path(path: &str) -> bool {
    const DIRECTORY_RUNTIME_MARKERS: &[&str] = &[
        "runtime",
        "bundle",
        "bundles",
        "extracted",
        "extract",
        "installed",
        "unpacked",
        "prebuilt",
        "preload",
        "tmp",
        "temp",
        "cache",
    ];
    if path.contains(".asar") || path.contains("asar.unpacked") {
        return true;
    }
    let dir_tokens = directory_tokens(path);
    contains_token(&dir_tokens, DIRECTORY_RUNTIME_MARKERS)
}

fn is_generated_like_path(path: &str) -> bool {
    const DIRECTORY_GENERATED_MARKERS: &[&str] = &[
        "generated",
        "dist",
        "build",
        "coverage",
        "vendor",
        "binding",
        "bindings",
        "node_modules",
        "target",
        "out",
    ];
    let dir_tokens = directory_tokens(path);
    if contains_token(&dir_tokens, DIRECTORY_GENERATED_MARKERS) {
        return true;
    }

    let file_name = path.rsplit('/').next().unwrap_or(path);
    file_name.ends_with(".min.js")
        || file_name.ends_with(".min.mjs")
        || file_name.ends_with(".min.cjs")
        || file_name.ends_with(".min.css")
        || file_name.ends_with(".pb.go")
        || file_name.ends_with(".pb.rs")
        || file_name.ends_with(".pb.cc")
        || file_name.ends_with(".pb.h")
        || file_name.ends_with("_pb2.py")
        || file_name.ends_with(".g.dart")
        || file_name.ends_with(".freezed.dart")
        || file_name.ends_with(".designer.cs")
        || file_name.contains(".generated.")
}

fn normalize_path(path: &str) -> String {
    path.replace('\\', "/").to_ascii_lowercase()
}

fn tokenize_path(path: &str) -> Vec<&str> {
    path.split(|ch: char| !ch.is_ascii_alphanumeric())
        .filter(|part| !part.is_empty())
        .collect()
}

fn contains_token(tokens: &[&str], expected: &[&str]) -> bool {
    tokens.iter().any(|token| expected.contains(token))
}

fn is_archive_like_path(path: &str) -> bool {
    const DIRECTORY_ARCHIVE_MARKERS: &[&str] = &[
        "archive",
        "archived",
        "legacy",
        "deprecated",
        "backup",
        "backups",
        "old",
    ];
    const TEST_MARKERS: &[&str] = &[
        "test", "tests", "testing", "spec", "specs", "fixture", "fixtures",
    ];

    let components: Vec<&str> = path
        .split('/')
        .filter(|component| !component.is_empty())
        .collect();
    let directories = components
        .get(..components.len().saturating_sub(1))
        .unwrap_or(&[]);

    if directories
        .iter()
        .any(|component| DIRECTORY_ARCHIVE_MARKERS.contains(component))
    {
        return true;
    }

    directories
        .iter()
        .any(|component| matches!(*component, "snapshot" | "snapshots"))
        && directories
            .iter()
            .any(|component| TEST_MARKERS.contains(component))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_archive_docs_before_docs() {
        assert_eq!(
            classify_path("archive/docs/hotkeys.md", Language::Markdown),
            ContentClass::Archive
        );
    }

    #[test]
    fn archive_tokens_in_live_source_filenames_do_not_hide_source() {
        assert_eq!(
            classify_path("src/snapshot_writer.rs", Language::Rust),
            ContentClass::Source
        );
        assert_eq!(
            classify_path("src/legacy_parser.rs", Language::Rust),
            ContentClass::Source
        );
    }

    #[test]
    fn archive_directories_still_classify_as_archive() {
        for path in [
            "archive/docs/hotkeys.md",
            "backups/restore.rs",
            "tests/fixtures/snapshot/case.rs",
        ] {
            assert_eq!(
                classify_path(path, Language::Rust),
                ContentClass::Archive,
                "{path} should remain archive content"
            );
        }
    }

    #[test]
    fn active_snapshot_directories_and_archive_named_sources_stay_source() {
        assert_eq!(
            classify_path("src/snapshots/writer.rs", Language::Rust),
            ContentClass::Source
        );
        assert_eq!(
            classify_path("src/old.rs", Language::Rust),
            ContentClass::Source
        );
    }

    #[test]
    fn classifies_rst_as_docs() {
        assert_eq!(
            classify_path("guide.rst", Language::Rst),
            ContentClass::Docs
        );
    }

    #[test]
    fn classifies_runtime_extracts() {
        assert_eq!(
            classify_path("/tmp/game/runtime/Game.pretty.js", Language::JavaScript),
            ContentClass::Runtime
        );
    }

    #[test]
    fn minified_content_is_generated_like() {
        let content = format!("function x(){{{}}}", "a=1;".repeat(800));
        assert!(is_minified_content(&content));
        assert_eq!(
            classify_content("src/app.js", Language::JavaScript, &content),
            ContentClass::Generated
        );
    }

    #[test]
    fn live_source_files_with_runtime_or_generated_names_stay_source() {
        for path in [
            "crates/vera-mcp/src/tools/runtime.rs",
            "crates/vera-cli/src/helpers/runtime.rs",
            "crates/vera-core/build.rs",
            "src/bundle.ts",
            "src/target.rs",
            "src/out.rs",
            "src/binding.rs",
            "src/extract.rs",
            "src/vendor_client.go",
            "src/temp_store.py",
        ] {
            assert_eq!(
                classify_path(path, Language::Rust),
                ContentClass::Source,
                "{path} should remain source"
            );
        }
        assert_eq!(
            classify_path("dist/app.js", Language::JavaScript),
            ContentClass::Generated
        );
        assert_eq!(
            classify_path("src/app.min.js", Language::JavaScript),
            ContentClass::Generated
        );
        assert_eq!(
            classify_path("proto/service.pb.go", Language::Go),
            ContentClass::Generated
        );
    }

    #[test]
    fn source_code_mentioning_sourcemap_string_is_not_generated() {
        let code = "fn check(s: &str) -> bool {\n    s.contains(\"sourceMappingURL=\")\n}\n";
        assert!(!is_minified_content(code));
        assert_eq!(
            classify_content("crates/vera-core/src/corpus.rs", Language::Rust, code),
            ContentClass::Source
        );
        let with_comment = "var x = 1;\n//# sourceMappingURL=app.js.map\n";
        assert!(is_minified_content(with_comment));
    }
}
