use std::collections::HashSet;
use std::path::Path;

use anyhow::Result;

use cap_std::fs::Dir;

use crate::corpus::{ContentClass, classify_content, classify_path};
use crate::storage::metadata::MetadataStore;
use crate::types::{Chunk, Language, SearchFilters, SymbolType};

use super::query_utils::path_depth;

pub(crate) struct IndexedLanguages {
    cpp_headers: HashSet<String>,
}

impl IndexedLanguages {
    pub(crate) fn load(store: &MetadataStore) -> Result<Self> {
        let cpp_headers = store
            .indexed_cpp_headers()?
            .into_iter()
            .filter(|path| language_for_path(path) == Language::C)
            .collect();
        Ok(Self { cpp_headers })
    }

    pub(crate) fn language(&self, file_path: &str) -> Language {
        if self.cpp_headers.contains(file_path) {
            Language::Cpp
        } else {
            language_for_path(file_path)
        }
    }
}

pub(crate) fn language_for_path(file_path: &str) -> Language {
    let path = Path::new(file_path);
    path.file_name()
        .and_then(|name| name.to_str())
        .and_then(Language::from_filename)
        .or_else(|| {
            path.extension()
                .and_then(|ext| ext.to_str())
                .map(Language::from_extension)
        })
        .unwrap_or(Language::Unknown)
}

pub(crate) fn allows_class(filters: &SearchFilters, class: ContentClass) -> bool {
    match filters.scope {
        Some(scope) => {
            crate::corpus::matches_scope(class, scope, filters.include_generated.unwrap_or(true))
        }
        None => true,
    }
}

pub(crate) fn file_scan_priority(class: ContentClass, filters: &SearchFilters) -> u8 {
    match filters.scope {
        Some(crate::types::SearchScope::Docs) => match class {
            ContentClass::Docs => 0,
            ContentClass::Archive => 1,
            ContentClass::Config => 2,
            ContentClass::Source | ContentClass::Unknown => 3,
            ContentClass::Test | ContentClass::Example | ContentClass::Bench => 4,
            ContentClass::Runtime => 5,
            ContentClass::Generated => 6,
        },
        Some(crate::types::SearchScope::Runtime) => match class {
            ContentClass::Runtime => 0,
            ContentClass::Generated => 1,
            ContentClass::Source | ContentClass::Config | ContentClass::Unknown => 2,
            ContentClass::Test | ContentClass::Example | ContentClass::Bench => 3,
            ContentClass::Docs | ContentClass::Archive => 4,
        },
        _ => match class {
            ContentClass::Source => 0,
            ContentClass::Config => 1,
            ContentClass::Unknown => 2,
            ContentClass::Test => 3,
            ContentClass::Example | ContentClass::Bench => 4,
            ContentClass::Docs => 5,
            ContentClass::Archive => 6,
            ContentClass::Runtime => 7,
            ContentClass::Generated => 8,
        },
    }
}

/// Sort files so high-priority classes (per active scope filters) and
/// shallower paths are scanned first; ties break by path for determinism.
pub(crate) fn sort_files_by_scan_priority(
    files: &mut [String],
    filters: &SearchFilters,
    languages: &IndexedLanguages,
) {
    files.sort_by(|left, right| {
        let left_key = (
            file_scan_priority(classify_path(left, languages.language(left)), filters),
            path_depth(left),
        );
        let right_key = (
            file_scan_priority(classify_path(right, languages.language(right)), filters),
            path_depth(right),
        );
        left_key.cmp(&right_key).then_with(|| left.cmp(right))
    });
}

pub(crate) fn live_content_matches_index(
    store: &MetadataStore,
    file_rel: &str,
    _language: Language,
    live_content: &str,
) -> bool {
    match store.get_file_hash(file_rel) {
        Ok(Some(stored)) if !stored.is_empty() => {
            crate::indexing::ingest::content_hash(live_content) == stored
        }
        // Synthetic fixtures without a file_hashes entry retain stored chunk metadata.
        Ok(None) => true,
        // Empty sentinel (dirty file) or hash lookup failure cannot prove freshness.
        Ok(Some(_)) | Err(_) => false,
    }
}

pub(crate) struct LoadedSourceFile {
    pub(crate) content: String,
    pub(crate) chunks: Vec<Chunk>,
    pub(crate) fresh: bool,
}

/// 1-entry cache for filtered source reads and stored chunks shared across
/// caller and type-relation scans.
#[derive(Default)]
pub(crate) struct CachedSourceFile {
    entry: Option<(String, Option<LoadedSourceFile>)>,
}

impl CachedSourceFile {
    #[allow(
        clippy::too_many_arguments,
        reason = "Shared scan helper keeps root, store, filters, and size cap explicit."
    )]
    pub(crate) fn load(
        &mut self,
        root_dir: &Dir,
        store: &MetadataStore,
        file_path: &str,
        language: Language,
        filters: &SearchFilters,
        max_file_size_bytes: u64,
    ) -> Result<Option<&LoadedSourceFile>> {
        let cache_hit = self
            .entry
            .as_ref()
            .is_some_and(|(path, _)| path == file_path);
        if !cache_hit {
            let loaded = match crate::discovery::read_source_lossy_capped(
                root_dir,
                Path::new(file_path),
                max_file_size_bytes,
            ) {
                Ok(content) => {
                    let class = classify_content(file_path, language, &content);
                    let allowed = allows_class(filters, class)
                        && !(matches!(filters.include_generated, Some(false))
                            && matches!(class, ContentClass::Generated));
                    if allowed {
                        let fresh =
                            live_content_matches_index(store, file_path, language, &content);
                        let chunks = if fresh {
                            store.get_chunks_by_file(file_path)?
                        } else {
                            Vec::new()
                        };
                        Some(LoadedSourceFile {
                            content,
                            chunks,
                            fresh,
                        })
                    } else {
                        None
                    }
                }
                Err(e) => {
                    tracing::debug!("skipping {}: {e}", file_path);
                    None
                }
            };
            self.entry = Some((file_path.to_string(), loaded));
        }

        Ok(self.entry.as_ref().and_then(|(_, loaded)| loaded.as_ref()))
    }
}

pub(crate) fn smallest_symbol_chunk_for_line(chunks: &[Chunk], line: u32) -> Option<&Chunk> {
    chunks
        .iter()
        .filter(|chunk| chunk.line_start <= line && line <= chunk.line_end)
        .filter(|chunk| chunk.symbol_type.is_some() || chunk.symbol_name.is_some())
        .min_by_key(|chunk| {
            (
                chunk.line_end.saturating_sub(chunk.line_start),
                chunk.line_start,
                chunk.line_end,
            )
        })
}

pub(crate) fn symbol_for_line(
    chunks: Option<&[Chunk]>,
    line: u32,
) -> (Option<String>, Option<SymbolType>, Option<u32>) {
    chunks
        .and_then(|chunks| {
            smallest_symbol_chunk_for_line(chunks, line).map(|chunk| {
                (
                    chunk.symbol_name.clone(),
                    chunk.symbol_type,
                    chunk.part_index,
                )
            })
        })
        .unwrap_or((None, None, None))
}

pub(crate) fn bounded_byte_snippet(
    content: &str,
    start_byte: usize,
    end_byte: usize,
    window: usize,
) -> (String, u32, u32) {
    let start = clamp_char_boundary(content, start_byte.saturating_sub(window));
    let end = clamp_char_boundary(content, (end_byte + window).min(content.len()));
    let mut snippet = content[start..end].to_string();

    if start > 0 {
        snippet.insert_str(0, "...");
    }
    if end < content.len() {
        snippet.push_str("...");
    }

    let line_start = byte_to_line(content, start_byte);
    let line_end = byte_to_line(content, end_byte);
    (snippet, line_start, line_end.max(line_start))
}

pub(crate) fn line_context_snippet(
    content: &str,
    line: u32,
    context_lines: usize,
) -> (String, u32, u32) {
    let lines: Vec<&str> = content.lines().collect();
    if lines.is_empty() {
        return (String::new(), line, line);
    }

    let idx = line.saturating_sub(1) as usize;
    let start = idx.saturating_sub(context_lines).min(lines.len() - 1);
    let end = (idx + context_lines + 1).min(lines.len());
    (lines[start..end].join("\n"), (start + 1) as u32, end as u32)
}

fn clamp_char_boundary(content: &str, mut idx: usize) -> usize {
    while idx > 0 && !content.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

pub(crate) fn byte_to_line(content: &str, byte_idx: usize) -> u32 {
    // Clamp to a char boundary before slicing to avoid a panic when byte_idx
    // falls inside a multi-byte Unicode code point (e.g. CJK content, emoji).
    let safe_idx = clamp_char_boundary(content, byte_idx.min(content.len()));
    content[..safe_idx]
        .bytes()
        .filter(|byte| *byte == b'\n')
        .count() as u32
        + 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grep_unicode_boundary_no_panic() {
        // Regression: byte_to_line must not panic when match positions land
        // near multi-byte Unicode code points (CJK, emoji, etc.).
        let unicode_content = "# 機械学習\n\nfn train() { /* 🚀 */ }\n";
        let result = clamp_char_boundary(unicode_content, 3);
        // 3 is inside the 3-byte UTF-8 sequence for 機 (0xe6 0xa9 0x8b...).
        assert!(unicode_content.is_char_boundary(result));
        assert!(result <= 3);

        // byte_to_line must not panic on any byte index in Unicode content.
        for i in 0..=unicode_content.len() {
            let _ = byte_to_line(unicode_content, i);
        }
    }
}
