//! Regex pattern search over indexed files.
//!
//! Searches file contents using a regex pattern, returning matches with
//! file paths, line numbers, and surrounding context. Operates on the
//! indexed file list from the metadata store, respecting the same file
//! scope as semantic search.

use std::collections::HashSet;
use std::path::Path;

use anyhow::Result;
use regex::RegexBuilder;

use crate::corpus::{ContentClass, classify_content};
use crate::path_containment::canonical_project_root;
use crate::retrieval::file_scan::{
    IndexedLanguages, allows_class, bounded_byte_snippet, live_content_matches_index,
    sort_files_by_scan_priority, symbol_for_line,
};
use crate::retrieval::ranking::{RankingStage, apply_query_ranking_with_filters};
use crate::types::{Chunk, Language, SearchFilters, SearchResult};

/// Cap per-snippet bytes and aggregate snippet bytes across one regex search
/// to prevent large context/limit values from amplifying memory.
const MAX_SNIPPET_BYTES: usize = 16 * 1024;
const MAX_TOTAL_SNIPPET_BYTES: usize = 4 * 1024 * 1024;
const MAX_CONTEXT_LINES: usize = 50;

/// Search indexed files for a regex pattern.
///
/// Reads the file list from the metadata store, then greps each file.
/// Returns results as `SearchResult` for compatibility with the rest of
/// the pipeline.
pub fn search_regex(
    index_dir: &Path,
    pattern: &str,
    limit: usize,
    case_insensitive: bool,
    context_lines: usize,
    filters: &SearchFilters,
) -> Result<Vec<SearchResult>> {
    let regex = RegexBuilder::new(pattern)
        .case_insensitive(case_insensitive)
        .multi_line(true)
        .crlf(true)
        .build()
        .map_err(|e| anyhow::anyhow!("Invalid regex pattern: {e}"))?;

    let context_lines = context_lines.min(MAX_CONTEXT_LINES);
    let store = super::open_search_metadata(index_dir)?;
    let mut files = store.indexed_files()?;
    let languages = IndexedLanguages::load(&store)?;
    sort_files_by_scan_priority(&mut files, filters, &languages);

    // Resolve the project root (index_dir is .vera/, parent is project root).
    let project_root = canonical_project_root(index_dir)?;
    let root_dir = crate::discovery::open_root_dir(&project_root)?;
    let max_file_size_bytes = super::configured_max_file_size_bytes(&store);

    let mut results = Vec::new();
    let mut total_snippet_bytes: usize = 0;

    for file_rel in &files {
        if results.len() >= limit || total_snippet_bytes >= MAX_TOTAL_SNIPPET_BYTES {
            break;
        }

        let language = languages.language(file_rel);
        if !filters.matches_file(file_rel, language) {
            continue;
        }

        let file_chunks = if filters.symbol_type.is_some() {
            let chunks = store.get_chunks_by_file(file_rel)?;
            if !chunks
                .iter()
                .any(|chunk| filters.matches_symbol_type(chunk.symbol_type))
            {
                continue;
            }
            Some(chunks)
        } else {
            None
        };

        let content = match crate::discovery::read_source_lossy_capped(
            &root_dir,
            Path::new(file_rel),
            max_file_size_bytes,
        ) {
            Ok(c) => c,
            Err(_) => continue,
        };
        let class = classify_content(file_rel, language, &content);

        if !allows_class(filters, class) {
            continue;
        }

        if matches!(filters.include_generated, Some(false))
            && matches!(class, ContentClass::Generated)
        {
            continue;
        }

        // Only attribute stored chunk symbols when the live file still matches
        // the indexed version.
        let fresh_chunks = if file_chunks.is_some()
            && live_content_matches_index(&store, file_rel, language, &content)
        {
            file_chunks.as_deref()
        } else {
            None
        };

        if matches!(class, ContentClass::Generated) {
            let minified = collect_minified_matches(
                &regex,
                file_rel,
                language,
                &content,
                limit - results.len(),
                filters,
                fresh_chunks,
            );
            for item in minified {
                total_snippet_bytes = total_snippet_bytes.saturating_add(item.content.len());
                results.push(item);
                if results.len() >= limit || total_snippet_bytes >= MAX_TOTAL_SNIPPET_BYTES {
                    break;
                }
            }
            continue;
        }

        let lines: Vec<&str> = content.lines().collect();
        if lines.is_empty() {
            continue;
        }
        let line_starts = compute_line_starts(&content);
        let mut seen_line_ranges: HashSet<(usize, usize)> = HashSet::new();

        for found in regex.find_iter(&content) {
            if results.len() >= limit || total_snippet_bytes >= MAX_TOTAL_SNIPPET_BYTES {
                break;
            }
            // With multi_line + crlf enabled, `^$` matches the zero-width EOF
            // position after a trailing `\n`; skip it so it does not clamp onto
            // the last non-empty line.
            if found.start() == content.len() && content.ends_with('\n') {
                continue;
            }

            let start_line_idx = byte_offset_to_line_idx(&line_starts, found.start())
                .min(lines.len().saturating_sub(1));
            let end_byte = if found.end() > found.start() {
                found.end() - 1
            } else {
                found.start()
            };
            let end_line_idx = byte_offset_to_line_idx(&line_starts, end_byte)
                .min(lines.len().saturating_sub(1))
                .max(start_line_idx);

            if !seen_line_ranges.insert((start_line_idx, end_line_idx)) {
                continue;
            }

            let mut ctx_start = start_line_idx.saturating_sub(context_lines);
            let mut ctx_end = end_line_idx
                .saturating_add(context_lines)
                .saturating_add(1)
                .min(lines.len());
            // Trim outer context lines first so long leading context never drops
            // the actual match lines when capping at MAX_SNIPPET_BYTES.
            while ctx_start < start_line_idx || ctx_end > end_line_idx + 1 {
                let len = lines[ctx_start..ctx_end].join("\n").len();
                if len <= MAX_SNIPPET_BYTES {
                    break;
                }
                if ctx_end > end_line_idx + 1 {
                    ctx_end -= 1;
                } else {
                    ctx_start += 1;
                }
            }
            let mut snippet = lines[ctx_start..ctx_end].join("\n");
            if snippet.len() > MAX_SNIPPET_BYTES {
                let boundary = snippet.floor_char_boundary(MAX_SNIPPET_BYTES);
                snippet.truncate(boundary);
                snippet.push_str("...");
            }
            let (symbol_name, symbol_type, part_index) =
                symbol_for_line(fresh_chunks, (start_line_idx + 1) as u32);

            if !filters.matches_symbol_type(symbol_type) {
                continue;
            }

            total_snippet_bytes = total_snippet_bytes.saturating_add(snippet.len());
            results.push(SearchResult {
                file_path: file_rel.clone(),
                line_start: (ctx_start + 1) as u32,
                line_end: ctx_end as u32,
                content: snippet,
                score: 1.0,
                symbol_name,
                symbol_type,
                language,
                part_index,
            });
        }
    }

    let mut results =
        apply_query_ranking_with_filters(pattern, results, RankingStage::Initial, filters);
    results.truncate(limit);
    Ok(results)
}

fn compute_line_starts(content: &str) -> Vec<usize> {
    let mut starts = vec![0usize];
    for (idx, b) in content.bytes().enumerate() {
        if b == b'\n' {
            starts.push(idx + 1);
        }
    }
    starts
}

fn byte_offset_to_line_idx(line_starts: &[usize], byte_offset: usize) -> usize {
    match line_starts.binary_search(&byte_offset) {
        Ok(idx) => idx,
        Err(next) => next.saturating_sub(1),
    }
}

fn collect_minified_matches(
    regex: &regex::Regex,
    file_rel: &str,
    language: Language,
    content: &str,
    limit: usize,
    filters: &SearchFilters,
    file_chunks: Option<&[Chunk]>,
) -> Vec<SearchResult> {
    let mut results = Vec::new();

    for found in regex.find_iter(content) {
        if results.len() >= limit {
            break;
        }
        let (snippet, line_start, line_end) =
            bounded_byte_snippet(content, found.start(), found.end(), 220);
        let (symbol_name, symbol_type, part_index) = symbol_for_line(file_chunks, line_start);
        let result = SearchResult {
            file_path: file_rel.to_string(),
            line_start,
            line_end,
            content: snippet,
            score: 1.0,
            symbol_name,
            symbol_type,
            language,
            part_index,
        };

        if !filters.matches_symbol_type(symbol_type) {
            continue;
        }

        results.push(result);
    }
    results
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Chunk, Language, SymbolType};

    #[test]
    fn invalid_regex_returns_error() {
        let tmp = tempfile::tempdir().unwrap();
        let index_dir = tmp.path().join(".vera");
        std::fs::create_dir_all(&index_dir).unwrap();
        let result = search_regex(
            &index_dir,
            "[invalid",
            10,
            false,
            2,
            &SearchFilters::default(),
        );
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("Invalid regex"));
    }

    #[test]
    fn source_files_are_scanned_before_docs() {
        let tmp = tempfile::tempdir().unwrap();
        let repo_root = tmp.path();
        let index_dir = repo_root.join(".vera");
        std::fs::create_dir_all(index_dir.join("docs")).unwrap_or(());
        std::fs::create_dir_all(repo_root.join("src")).unwrap();
        std::fs::create_dir_all(repo_root.join("docs")).unwrap();
        std::fs::write(
            repo_root.join("src/hotkeys.ts"),
            "export const keybind = true;\n",
        )
        .unwrap();
        std::fs::write(repo_root.join("docs/hotkeys.md"), "keybind docs\n").unwrap();

        let store = crate::retrieval::test_metadata_store(&index_dir.join("metadata.db")).unwrap();
        store
            .insert_chunks(&[
                Chunk {
                    id: "src:0".to_string(),
                    file_path: "src/hotkeys.ts".to_string(),
                    line_start: 1,
                    line_end: 1,
                    content: "export const keybind = true;".to_string(),
                    language: Language::TypeScript,
                    symbol_type: None,
                    symbol_name: None,
                    part_index: None,
                },
                Chunk {
                    id: "docs:0".to_string(),
                    file_path: "docs/hotkeys.md".to_string(),
                    line_start: 1,
                    line_end: 1,
                    content: "keybind docs".to_string(),
                    language: Language::Markdown,
                    symbol_type: None,
                    symbol_name: None,
                    part_index: None,
                },
            ])
            .unwrap();

        let results = search_regex(
            &index_dir,
            "keybind",
            5,
            false,
            0,
            &SearchFilters::default(),
        )
        .unwrap();

        assert_eq!(results[0].file_path, "src/hotkeys.ts");
    }

    #[test]
    fn minified_matches_return_bounded_snippets() {
        let tmp = tempfile::tempdir().unwrap();
        let repo_root = tmp.path();
        let index_dir = repo_root.join(".vera");
        std::fs::create_dir_all(repo_root.join("dist")).unwrap();
        std::fs::create_dir_all(&index_dir).unwrap();

        let content = format!(
            "var a=0;{}targetSymbol();{}",
            "x=1;".repeat(400),
            "y=2;".repeat(400)
        );
        std::fs::write(repo_root.join("dist/app.min.js"), &content).unwrap();

        let store = crate::retrieval::test_metadata_store(&index_dir.join("metadata.db")).unwrap();
        store
            .insert_chunks(&[Chunk {
                id: "dist:0".to_string(),
                file_path: "dist/app.min.js".to_string(),
                line_start: 1,
                line_end: 1,
                content: content.clone(),
                language: Language::JavaScript,
                symbol_type: None,
                symbol_name: None,
                part_index: None,
            }])
            .unwrap();

        let results = search_regex(
            &index_dir,
            "targetSymbol",
            5,
            false,
            0,
            &SearchFilters {
                include_generated: Some(true),
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(results.len(), 1);
        assert!(results[0].content.len() < content.len());
        assert!(results[0].content.contains("targetSymbol"));
    }

    #[test]
    fn content_class_generated_files_survive_runtime_scope_filtering() {
        let tmp = tempfile::tempdir().unwrap();
        let repo_root = tmp.path();
        let index_dir = repo_root.join(".vera");
        std::fs::create_dir_all(&index_dir).unwrap();

        let content = format!("const targetSymbol=1;{}", "a=1;".repeat(400));
        std::fs::write(repo_root.join("app.min.js"), &content).unwrap();

        let store = crate::retrieval::test_metadata_store(&index_dir.join("metadata.db")).unwrap();
        store
            .insert_chunks(&[Chunk {
                id: "app:0".to_string(),
                file_path: "app.min.js".to_string(),
                line_start: 1,
                line_end: 1,
                content: content.clone(),
                language: Language::JavaScript,
                symbol_type: None,
                symbol_name: None,
                part_index: None,
            }])
            .unwrap();

        let results = search_regex(
            &index_dir,
            "targetSymbol",
            5,
            false,
            0,
            &SearchFilters {
                scope: Some(crate::types::SearchScope::Runtime),
                include_generated: Some(true),
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].file_path, "app.min.js");
        assert!(results[0].content.contains("targetSymbol"));
    }

    #[test]
    fn language_and_path_filters_apply_before_limit() {
        let tmp = tempfile::tempdir().unwrap();
        let repo_root = tmp.path();
        let index_dir = repo_root.join(".vera");
        std::fs::create_dir_all(repo_root.join("src")).unwrap();
        std::fs::create_dir_all(repo_root.join("tests")).unwrap();
        std::fs::create_dir_all(&index_dir).unwrap();

        std::fs::write(
            repo_root.join("src/main.rs"),
            "const NEEDLE: &str = \"needle\";\n",
        )
        .unwrap();
        std::fs::write(repo_root.join("tests/helper.py"), "needle = 'needle'\n").unwrap();

        let store = crate::retrieval::test_metadata_store(&index_dir.join("metadata.db")).unwrap();
        store
            .insert_chunks(&[
                Chunk {
                    id: "src:0".to_string(),
                    file_path: "src/main.rs".to_string(),
                    line_start: 1,
                    line_end: 1,
                    content: "const NEEDLE: &str = \"needle\";".to_string(),
                    language: Language::Rust,
                    symbol_type: None,
                    symbol_name: None,
                    part_index: None,
                },
                Chunk {
                    id: "tests:0".to_string(),
                    file_path: "tests/helper.py".to_string(),
                    line_start: 1,
                    line_end: 1,
                    content: "needle = 'needle'".to_string(),
                    language: Language::Python,
                    symbol_type: None,
                    symbol_name: None,
                    part_index: None,
                },
            ])
            .unwrap();

        let results = search_regex(
            &index_dir,
            "needle",
            1,
            false,
            0,
            &SearchFilters {
                language: Some("python".to_string()),
                path_glob: vec!["tests/**".to_string()],
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].file_path, "tests/helper.py");
        assert_eq!(results[0].language, Language::Python);
    }

    #[test]
    fn symbol_type_filter_matches_enclosing_chunk() {
        let tmp = tempfile::tempdir().unwrap();
        let repo_root = tmp.path();
        let index_dir = repo_root.join(".vera");
        std::fs::create_dir_all(repo_root.join("src")).unwrap();
        std::fs::create_dir_all(&index_dir).unwrap();

        let content = "struct TokenConfig {\n    token: String,\n}\n\nfn build_token() {\n    let token = String::new();\n}\n";
        std::fs::write(repo_root.join("src/lib.rs"), content).unwrap();

        let store = crate::retrieval::test_metadata_store(&index_dir.join("metadata.db")).unwrap();
        store
            .insert_chunks(&[
                Chunk {
                    id: "struct:0".to_string(),
                    file_path: "src/lib.rs".to_string(),
                    line_start: 1,
                    line_end: 3,
                    content: "struct TokenConfig {\n    token: String,\n}".to_string(),
                    language: Language::Rust,
                    symbol_type: Some(SymbolType::Struct),
                    symbol_name: Some("TokenConfig".to_string()),
                    part_index: None,
                },
                Chunk {
                    id: "fn:0".to_string(),
                    file_path: "src/lib.rs".to_string(),
                    line_start: 5,
                    line_end: 7,
                    content: "fn build_token() {\n    let token = String::new();\n}".to_string(),
                    language: Language::Rust,
                    symbol_type: Some(SymbolType::Function),
                    symbol_name: Some("build_token".to_string()),
                    part_index: None,
                },
            ])
            .unwrap();

        let results = search_regex(
            &index_dir,
            "token",
            10,
            true,
            0,
            &SearchFilters {
                symbol_type: Some("function".to_string()),
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(results.len(), 2);
        assert!(
            results
                .iter()
                .all(|result| result.symbol_type == Some(SymbolType::Function))
        );
        assert!(
            results
                .iter()
                .all(|result| result.symbol_name.as_deref() == Some("build_token"))
        );
        assert_eq!(results[0].file_path, "src/lib.rs");
    }

    #[test]
    fn stored_paths_outside_the_project_root_are_not_read() {
        let tmp = tempfile::tempdir().unwrap();
        // The canary sits next to the project root, so both escape shapes reach
        // it without the test touching anything outside the temp dir.
        let canary = tmp.path().join("canary.txt");
        std::fs::write(&canary, "CANARY_SECRET lives outside the repository\n").unwrap();

        let repo_root = tmp.path().join("repo");
        let index_dir = repo_root.join(".vera");
        std::fs::create_dir_all(repo_root.join("src")).unwrap();
        std::fs::create_dir_all(&index_dir).unwrap();
        std::fs::write(
            repo_root.join("src/lib.rs"),
            "fn read() { CANARY_SECRET; }\n",
        )
        .unwrap();

        let store = crate::retrieval::test_metadata_store(&index_dir.join("metadata.db")).unwrap();
        store
            .insert_chunks(&[
                Chunk {
                    id: "inside:0".to_string(),
                    file_path: "src/lib.rs".to_string(),
                    line_start: 1,
                    line_end: 1,
                    content: "fn read() { CANARY_SECRET; }".to_string(),
                    language: Language::Rust,
                    symbol_type: None,
                    symbol_name: None,
                    part_index: None,
                },
                Chunk {
                    id: "absolute:0".to_string(),
                    file_path: canary.to_str().unwrap().to_string(),
                    line_start: 1,
                    line_end: 1,
                    content: String::new(),
                    language: Language::Unknown,
                    symbol_type: None,
                    symbol_name: None,
                    part_index: None,
                },
                Chunk {
                    id: "traversal:0".to_string(),
                    file_path: "../canary.txt".to_string(),
                    line_start: 1,
                    line_end: 1,
                    content: String::new(),
                    language: Language::Unknown,
                    symbol_type: None,
                    symbol_name: None,
                    part_index: None,
                },
            ])
            .unwrap();

        let results = search_regex(
            &index_dir,
            "CANARY_SECRET",
            10,
            false,
            0,
            &SearchFilters::default(),
        )
        .unwrap();

        assert!(
            results
                .iter()
                .all(|result| !result.content.contains("outside the repository")),
            "a stored path escaped the project root: {results:?}"
        );
        assert_eq!(
            results
                .iter()
                .map(|result| result.file_path.as_str())
                .collect::<Vec<_>>(),
            vec!["src/lib.rs"]
        );
    }
}
