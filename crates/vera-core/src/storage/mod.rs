//! Persistent storage backends for Vera's index.
//!
//! This module provides three storage components:
//! - [`metadata::MetadataStore`] — SQLite-based chunk metadata storage
//! - [`vector::VectorStore`] — flat SIMD vector storage with SQLite rowid mapping
//! - [`bm25::Bm25Index`] — Tantivy-based BM25 full-text search index
//!
//! These are composed by the indexing pipeline and retrieval engine.

pub mod bm25;
pub mod eligibility;
pub mod metadata;
pub mod vector;

/// Maximum number of SQL parameters in a single query (`IN (...)`).
///
/// SQLite's default `SQLITE_MAX_VARIABLE_NUMBER` is 999; batching at 900
/// leaves headroom for other parameters in the same statement.
pub const SQL_PARAMETER_BATCH: usize = 900;

/// Build a comma-separated list of `?` placeholders for `count` parameters.
pub fn sql_placeholders(count: usize) -> String {
    std::iter::repeat_n("?", count)
        .collect::<Vec<_>>()
        .join(",")
}

/// Whether an error message reports damaged index files, as opposed to missing,
/// locked or unreadable ones. Matches on text because search combines the
/// errors of its two backends into one string.
pub(crate) fn is_damage(message: &str) -> bool {
    [
        "database disk image is malformed",
        "file is not a database",
        "Data corrupted:",
    ]
    .iter()
    .any(|text| message.contains(text))
}

/// The next step for an error caused by damaged index files. `None` for other
/// errors.
pub fn damaged_index_hint(message: &str) -> Option<&'static str> {
    is_damage(message).then_some(
        "The index is damaged. Run `vera index . --replace` from the repository root to rebuild it. Add `--full-text-only` for a keyword-only index.",
    )
}

/// Error for a damaged file directly inside the index directory. `--replace` is
/// needed because `vera index` refuses when enough of the index is readable.
pub(crate) fn damaged_index_error(file: &std::path::Path) -> anyhow::Error {
    let index_dir = file.parent().unwrap_or(file);
    anyhow::anyhow!(
        "the index at {} is damaged. Run `{} index . --replace` to rebuild it. Add `--full-text-only` for a keyword-only index.",
        index_dir.display(),
        crate::indexing::freshness::vera_command_for_repo(index_dir.parent().unwrap_or(index_dir))
    )
}

/// Read every page of a SQLite file and report whether it is intact. A file
/// that cannot be read right now, for example because it is locked, is not
/// reported as damaged.
pub(crate) fn sqlite_file_is_intact(path: &std::path::Path) -> bool {
    let verdict =
        rusqlite::Connection::open_with_flags(path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
            .and_then(|conn| {
                conn.query_row("PRAGMA quick_check(1)", [], |row| row.get::<_, String>(0))
            });
    match verdict {
        Ok(verdict) => verdict == "ok",
        Err(err) => !is_damage(&err.to_string()),
    }
}
