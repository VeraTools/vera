//! Exact call-graph retrieval helpers.

use std::collections::HashSet;
use std::path::Path;

use anyhow::Result;

use crate::path_containment::canonical_project_root;
use crate::retrieval::file_scan::{
    CachedSourceFile, IndexedLanguages, line_context_snippet, symbol_for_line,
};
use crate::types::{SearchFilters, SearchResult};

/// Call sites found for a symbol, and what the lookup had to leave out.
#[derive(Debug, Default)]
pub struct CallerSearch {
    pub results: Vec<SearchResult>,
    /// Files with recorded call sites that were edited after indexing. The
    /// stored line numbers may no longer match, so their callers are omitted.
    pub changed_files: Vec<String>,
    /// Whether more call sites exist beyond the requested limit.
    pub truncated: bool,
}

impl CallerSearch {
    /// Warning that names the omitted files, or `None` when there are none.
    /// Shared by the CLI and the MCP server so the two agree.
    pub fn changed_files_warning(&self, vera_command: &str) -> Option<String> {
        const MAX_LISTED: usize = 5;
        let total = self.changed_files.len();
        if total == 0 {
            return None;
        }
        let mut listed = self.changed_files[..total.min(MAX_LISTED)].join(", ");
        if total > MAX_LISTED {
            listed.push_str(&format!(" and {} more", total - MAX_LISTED));
        }
        Some(format!(
            "warning: callers in files changed since indexing are not shown: {listed}. Run `{vera_command} update .` to include them."
        ))
    }
}

/// Advice for an empty caller lookup of a qualified name. Calls are stored under
/// the bare callee, so `Cache::flush` never matches and would read as unused.
pub fn qualified_symbol_hint(symbol: &str) -> Option<String> {
    let bare = symbol.rsplit([':', '.', '#']).next()?;
    (bare != symbol && !bare.is_empty()).then(|| {
        format!("note: calls are indexed by bare name. Look up '{bare}' instead of '{symbol}'.")
    })
}

/// Search call sites of `symbol` by name using the persisted call graph.
pub fn search_callers(
    index_dir: &Path,
    symbol: &str,
    limit: usize,
    filters: &SearchFilters,
) -> Result<CallerSearch> {
    search_callers_through(index_dir, symbol, None, limit, filters)
}

/// Search call sites, optionally limited to calls made through one receiver.
///
/// `receiver` is matched against the text before the dot at the call site, so
/// `state.add_url_rule()` and `app.add_url_rule()` can be told apart even
/// though both are stored under the callee name `add_url_rule`.
pub fn search_callers_through(
    index_dir: &Path,
    symbol: &str,
    receiver: Option<&str>,
    limit: usize,
    filters: &SearchFilters,
) -> Result<CallerSearch> {
    if limit == 0 {
        anyhow::bail!("limit must be greater than zero");
    }

    let store = super::open_search_metadata(index_dir)?;
    let languages = IndexedLanguages::load(&store)?;
    let repo_root = canonical_project_root(index_dir)?;
    let root_dir = crate::discovery::open_root_dir(&repo_root)?;
    let max_file_size_bytes = super::configured_max_file_size_bytes(&store);
    let callers = store.find_callers_through(symbol, receiver)?;
    let mut results = Vec::new();
    let mut changed_files: Vec<String> = Vec::new();
    let mut seen: HashSet<(String, u32)> = HashSet::new();
    // 1-entry file cache avoids repeated disk reads and SQLite chunk fetches
    // when consecutive call sites belong to the same file.
    let mut cached_file = CachedSourceFile::default();

    let mut truncated = false;

    for caller in callers {
        let language = languages.language(&caller.file_path);
        if !filters.matches_file(&caller.file_path, language) {
            continue;
        }

        let Some(loaded) = cached_file.load(
            &root_dir,
            &store,
            &caller.file_path,
            language,
            filters,
            max_file_size_bytes,
        )?
        else {
            continue;
        };
        if !loaded.fresh {
            // Stored caller line numbers may no longer align with edited live source.
            if !changed_files.contains(&caller.file_path) {
                changed_files.push(caller.file_path);
            }
            continue;
        }
        let content = &loaded.content;
        let chunks = &loaded.chunks;

        let (snippet, line_start, line_end) = line_context_snippet(content, caller.line, 2);
        let (symbol_name, symbol_type, part_index) = symbol_for_line(Some(chunks), caller.line);
        if !filters.matches_symbol_type(symbol_type) {
            continue;
        }

        // Deduplicate by exact call-site `(file_path, caller.line)` rather than
        // the expanded 2-line context window so nearby distinct callers remain visible.
        if !seen.insert((caller.file_path.clone(), caller.line)) {
            continue;
        }

        if results.len() >= limit {
            truncated = true;
            break;
        }

        results.push(SearchResult {
            file_path: caller.file_path,
            line_start,
            line_end,
            content: snippet,
            language,
            score: 1.0,
            symbol_name,
            symbol_type,
            part_index,
        });
    }

    Ok(CallerSearch {
        results,
        changed_files,
        truncated,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::VeraConfig;
    use crate::embedding::test_helpers::MockProvider;
    use crate::indexing::index_repository;

    async fn index_repo(files: &[(&str, &str)]) -> tempfile::TempDir {
        let dir = tempfile::TempDir::new().unwrap();
        for (path, content) in files {
            let abs = dir.path().join(path);
            if let Some(parent) = abs.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            std::fs::write(abs, content).unwrap();
        }
        let provider = MockProvider::new(8);
        let config = VeraConfig::default();
        index_repository(dir.path(), &provider, &config, "mock-model")
            .await
            .unwrap();
        dir
    }

    fn mixer_content() -> String {
        let mut lines = vec!["import React from 'react';".to_string()];
        lines.push("export function TrackBadge() { return null; }".to_string());
        lines.push("export function TransportBar() { return null; }".to_string());
        lines.push("export const MixerConsole: React.FC = () => {".to_string());
        for i in 0..210 {
            lines.push(format!("  const line{i} = {i};"));
        }
        lines.push("  return null;".to_string());
        lines.push("};".to_string());
        lines.push("export function AudioWorkspace() {".to_string());
        lines.push("  return MixerConsole({});".to_string());
        lines.push("}".to_string());
        lines.join("\n")
    }

    #[tokio::test]
    async fn recovered_cpp_header_uses_indexed_language_in_file_scans() {
        let source = "template<class T> class Box { public: int run() { return helper(); } };\n";
        let dir = index_repo(&[("box.h", source)]).await;
        let index_dir = crate::indexing::index_dir(dir.path());

        for (language, expected_count) in [("cpp", 1), ("c", 0)] {
            let filters = SearchFilters {
                language: Some(language.to_string()),
                ..Default::default()
            };
            let grep = crate::retrieval::regex_search::search_regex(
                &index_dir, "Box", 10, false, 0, &filters,
            )
            .unwrap();
            let callers = search_callers(&index_dir, "helper", 10, &filters)
                .unwrap()
                .results;

            for results in [grep, callers] {
                assert_eq!(results.len(), expected_count, "{language}");
                for result in results {
                    assert_eq!(result.file_path, "box.h");
                    assert_eq!(result.language, crate::types::Language::Cpp);
                }
            }
        }
    }

    #[tokio::test]
    async fn callers_in_changed_files_are_named_instead_of_dropped_silently() {
        let dir = index_repo(&[
            ("a.rs", "fn target() {}\nfn kept() { target(); }\n"),
            (
                "b.rs",
                "fn first() { target(); }\nfn second() { target(); }\n",
            ),
            ("c.rs", "fn unrelated() {}\n"),
        ])
        .await;
        let index_dir = crate::indexing::index_dir(dir.path());
        let search =
            || search_callers(&index_dir, "target", 10, &SearchFilters::default()).unwrap();

        let fresh = search();
        assert_eq!(fresh.results.len(), 3);
        assert!(!fresh.truncated);
        for (limit, truncated) in [(2, true), (3, false)] {
            let limited =
                search_callers(&index_dir, "target", limit, &SearchFilters::default()).unwrap();
            assert_eq!(limited.results.len(), limit);
            assert_eq!(limited.truncated, truncated, "limit {limit}");
        }
        assert_eq!(fresh.changed_files_warning("vera"), None);

        for file in ["b.rs", "c.rs"] {
            let path = dir.path().join(file);
            let source = std::fs::read_to_string(&path).unwrap();
            std::fs::write(&path, format!("// moved\n{source}")).unwrap();
        }
        let stale = search();
        assert_eq!(stale.results.len(), 1);
        assert_eq!(
            stale.changed_files_warning("vera").unwrap(),
            "warning: callers in files changed since indexing are not shown: b.rs. \
             Run `vera update .` to include them."
        );
    }

    #[tokio::test]
    async fn exact_case_callers_come_before_other_cases() {
        let dir = index_repo(&[
            ("a.py", "def build():\n    return Response()\n"),
            ("b.py", "def show():\n    return response()\n"),
        ])
        .await;
        let index_dir = crate::indexing::index_dir(dir.path());
        let callers = |symbol: &str, limit| -> Vec<String> {
            search_callers(&index_dir, symbol, limit, &SearchFilters::default())
                .unwrap()
                .results
                .into_iter()
                .map(|result| result.file_path)
                .collect()
        };

        assert_eq!(callers("response", 1), ["b.py"]);
        assert_eq!(callers("response", 10), ["b.py", "a.py"]);
        assert_eq!(callers("Response", 10), ["a.py", "b.py"]);
    }

    #[test]
    fn qualified_symbols_point_at_the_bare_name() {
        for symbol in ["Cache::flush", "cache.flush", "Cache#flush"] {
            let hint = qualified_symbol_hint(symbol).unwrap();
            assert!(hint.contains("Look up 'flush'"), "{hint}");
        }
        assert_eq!(qualified_symbol_hint("flush"), None);
    }

    #[test]
    fn changed_files_warning_caps_the_listed_files() {
        let search = CallerSearch {
            changed_files: (0..7).map(|i| format!("f{i}.rs")).collect(),
            ..Default::default()
        };
        let warning = search.changed_files_warning("vera").unwrap();
        assert!(warning.contains("f4.rs and 2 more."), "{warning}");
        assert!(!warning.contains("f5.rs"), "{warning}");
    }

    #[tokio::test]
    async fn references_resolve_used_split_symbol() {
        let content = mixer_content();
        let dir = index_repo(&[("src/mixer.tsx", &content)]).await;
        let index_dir = crate::indexing::index_dir(dir.path());

        let store =
            crate::storage::metadata::MetadataStore::open(&index_dir.join("metadata.db")).unwrap();
        let chunks = store.get_chunks_by_symbol_name("MixerConsole").unwrap();
        assert!(chunks.len() >= 2, "MixerConsole must be split");

        let callers = search_callers(&index_dir, "MixerConsole", 10, &SearchFilters::default())
            .unwrap()
            .results;
        assert_eq!(
            callers.len(),
            1,
            "used split symbol should have exactly one caller, got {callers:?}"
        );
        assert_eq!(callers[0].file_path, "src/mixer.tsx");
        // Caller should be attributed to AudioWorkspace with correct part handling.
        assert_eq!(
            callers[0].symbol_name.as_deref(),
            Some("AudioWorkspace"),
            "call site should be attributed to AudioWorkspace"
        );
        // part_index for caller (AudioWorkspace unsplit) should be None.
        assert_eq!(callers[0].part_index, None);
    }

    #[tokio::test]
    async fn dead_code_omits_functions_that_run_without_a_named_call() {
        let dir = index_repo(&[
            (
                "clock.cc",
                "class Clock {};\nClock::Clock(int x) {}\nClock::~Clock() {}\nbool operator==(const Clock& a, const Clock& b) { return true; }\n\
                 void* Clock::operator new(size_t n) { return p; }\nint Clock::Unused() { return 1; }\n",
            ),
            (
                "util.clj",
                "(defn version= [a b] true)\n",
            ),
            // The class is in a header outside the index.
            ("timer.cc", "Timer::Timer(int x) {}\n"),
            // Not a constructor, although a C++ class has the same name.
            ("clock.py", "def Clock():\n    return 1\n"),
            (
                "blob.rb",
                "class Blob\n  def name=(v)\n  end\n  def <=>(other)\n  end\n  def _\n  end\n  def idle\n  end\nend\n",
            ),
        ])
        .await;
        let index_dir = crate::indexing::index_dir(dir.path());
        let store =
            crate::storage::metadata::MetadataStore::open(&index_dir.join("metadata.db")).unwrap();
        let dead: Vec<_> = store
            .find_dead_symbols()
            .unwrap()
            .into_iter()
            .map(|symbol| symbol.symbol_name)
            .collect();
        assert_eq!(dead, ["_", "idle", "Unused", "Clock", "version="]);
    }

    #[tokio::test]
    async fn dead_code_omits_used_split_symbol_and_reports_unused_once() {
        let mixer = mixer_content();
        // Add UnusedPanel split and used.
        let mut unused_lines = vec!["export const UnusedPanel: React.FC = () => {".to_string()];
        for i in 0..210 {
            unused_lines.push(format!("  const u{i} = {i};"));
        }
        unused_lines.push("  return null;".to_string());
        unused_lines.push("};".to_string());
        let unused_content = unused_lines.join("\n");

        let dir = index_repo(&[
            ("src/mixer.tsx", &mixer),
            ("src/unused_panel.tsx", &unused_content),
        ])
        .await;
        let index_dir = crate::indexing::index_dir(dir.path());
        let store =
            crate::storage::metadata::MetadataStore::open(&index_dir.join("metadata.db")).unwrap();
        let dead = store.find_dead_symbols().unwrap();
        let mixer_entries: Vec<_> = dead
            .iter()
            .filter(|d| d.symbol_name == "MixerConsole")
            .collect();
        assert!(
            mixer_entries.is_empty(),
            "used split symbol MixerConsole must be omitted from dead-code, got {mixer_entries:?}"
        );
        let _track_entries: Vec<_> = dead
            .iter()
            .filter(|d| d.symbol_name == "TrackBadge")
            .collect();
        // TrackBadge is not called anywhere, but it's exported; check expected?
        // Instead focus on UnusedPanel which is split and unused.
        let unused_entries: Vec<_> = dead
            .iter()
            .filter(|d| d.symbol_name == "UnusedPanel")
            .collect();
        assert_eq!(
            unused_entries.len(),
            1,
            "unused split symbol must appear exactly once, got {unused_entries:?} (total dead: {dead:?})"
        );
        // Ensure grouping is by (symbol,file) not part.
        let dup_check: Vec<_> = store.get_chunks_by_symbol_name("UnusedPanel").unwrap();
        assert!(
            dup_check.len() >= 2,
            "UnusedPanel should be split into >=2 rows"
        );
    }
}
