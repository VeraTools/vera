//! Filter-during-scan eligibility map (issue #197).
//!
//! Lazily built per store + generation: chunk row (1-based sqlite rowid) ->
//! (path-id u32, language compact u8). Distinct path table (10-20k) is tested
//! against glob filters via `GlobMatcher` (memoized failing states) per query;
//! exact paths resolve directly via hash map; language resolves to compact id.
//! The map is validated against the existing `MetadataDbStamp` and
//! `VectorStore` generation; any mismatch invalidates or rebuilds it.
//! Representation: two parallel arrays (`path_ids`, `languages`) sized to
//! `max_rowid`, sentinel values for missing rows. Inside the flat SIMD scan
//! only eligible rows enter top-K, hydrating only filtered top-K.

use std::collections::HashMap;
use std::path::Path;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

use rusqlite::{Connection, OpenFlags};

use crate::types::{Language, SearchFilters};

/// Typed eligibility doubt: any missing/stale/corrupted/inconsistent/IO
/// state must fall back to the legacy whole-index fetch.
#[derive(Debug, thiserror::Error)]
pub enum EligibilityError {
    #[error("eligibility map stale: {0}")]
    Stale(String),
    #[error("eligibility map corrupted: {0}")]
    Corrupted(String),
    #[error("eligibility map IO error: {0}")]
    Io(String),
    #[error("eligibility map inconsistent: {0}")]
    Inconsistent(String),
    #[error("eligibility resolution doubt: {0}")]
    Resolution(String),
}

#[cfg(test)]
static BUILD_COUNT: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
pub(crate) fn eligibility_build_count() -> usize {
    BUILD_COUNT.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) fn reset_eligibility_build_count() {
    BUILD_COUNT.store(0, Ordering::Relaxed);
}

const SENTINEL_PATH_ID: u32 = u32::MAX;
const SENTINEL_LANGUAGE: u8 = u8::MAX;

/// Compact language id derived directly from `#[repr(u8)] Language`.
#[inline]
pub(crate) const fn language_to_compact(lang: Language) -> u8 {
    lang as u8
}

pub(crate) fn parse_language_compact(s: &str) -> Option<u8> {
    // Language Display is lower-case; parsing is case-insensitive via eq_ignore_ascii_case in matches_file.
    // Try FromStr after lowercasing; it expects lower-case wire names.
    let lower = s.to_ascii_lowercase();
    match lower.parse::<Language>() {
        Ok(lang) => Some(language_to_compact(lang)),
        Err(_) => None,
    }
}

/// Whether the full filter set is map-evaluable (path globs, exact paths, language only).
/// Any other dimension (symbol_type, scope, include_generated) forces fallback.
pub fn is_map_evaluable(filters: &SearchFilters) -> bool {
    if filters.is_empty() {
        return false;
    }
    if filters.symbol_type.is_some()
        || filters.scope.is_some()
        || filters.include_generated.is_some()
    {
        return false;
    }
    // At least one of the supported dimensions must be present; otherwise an empty-but-not-empty
    // state would be weird (should have been caught by is_empty). But be explicit.
    !filters.path_glob.is_empty() || filters.exact_paths.is_some() || filters.language.is_some()
}

/// Eligibility map per store generation.
#[derive(Debug)]
pub struct EligibilityMap {
    /// Distinct paths table, order is path-id assignment order (sorted for determinism).
    pub distinct_paths: Vec<String>,
    /// Map from normalized path string -> path-id. Normalized = replace '\\' with '/'.
    pub path_to_id: HashMap<String, u32>,
    /// Per-row path-id, length = max_rowid, index = rowid-1. SENTINEL for missing.
    pub path_ids: Vec<u32>,
    /// Per-row language compact, length = max_rowid, index = rowid-1. SENTINEL for missing.
    pub languages: Vec<u8>,
    /// Maximum rowid used to size arrays.
    pub max_rowid: i64,
    /// Vector store generation captured atomically with this map.
    pub generation: u64,
    /// Vector store database identity captured atomically with this map.
    pub database_id: String,
}

impl EligibilityMap {
    /// Build from the two SQLite files. Returns error on any inconsistency -> caller falls back.
    pub fn build(
        metadata_path: &Path,
        vector_path: &Path,
    ) -> std::result::Result<Self, EligibilityError> {
        #[cfg(test)]
        BUILD_COUNT.fetch_add(1, Ordering::Relaxed);
        // Open metadata read-only.
        let conn = Connection::open_with_flags(metadata_path, OpenFlags::SQLITE_OPEN_READ_ONLY)
            .map_err(|e| {
                EligibilityError::Io(format!(
                    "eligibility: failed to open metadata {}: {e}",
                    metadata_path.display()
                ))
            })?;
        let _ = conn.busy_timeout(std::time::Duration::from_secs(5));

        // ATTACH vector db as vecdb via bound parameter (supports quotes and non-UTF-8 Unix paths).
        #[cfg(unix)]
        let vector_path_param = rusqlite::types::ToSqlOutput::Borrowed(
            rusqlite::types::ValueRef::Text(vector_path.as_os_str().as_encoded_bytes()),
        );
        #[cfg(not(unix))]
        let vector_path_param = vector_path.to_str().ok_or_else(|| {
            EligibilityError::Io("eligibility: vector path is not valid unicode".to_string())
        })?;
        conn.execute("ATTACH DATABASE ?1 AS vecdb", [vector_path_param])
            .map_err(|e| {
                EligibilityError::Io(format!("eligibility: failed to attach vector db: {e}"))
            })?;

        // Hold one read transaction across both attached databases. SQLite pins
        // each attached database on its first read, so we also re-verify the
        // vector generation after reading `chunks` to detect cross-database skew.
        let tx = conn.unchecked_transaction().map_err(|e| {
            EligibilityError::Io(format!(
                "eligibility: failed to begin read snapshot transaction: {e}"
            ))
        })?;

        // Read vector store generation and database_id from the pinned snapshot.
        let generation_str: String = tx
            .query_row(
                "SELECT value FROM vecdb.vector_store_meta WHERE key = 'generation'",
                [],
                |row| row.get(0),
            )
            .map_err(|e| {
                EligibilityError::Stale(format!(
                    "eligibility: failed to read vector store generation: {e}"
                ))
            })?;
        let generation: u64 = generation_str.parse().map_err(|e| {
            EligibilityError::Corrupted(format!(
                "eligibility: invalid vector store generation '{generation_str}': {e}"
            ))
        })?;
        let database_id: String = tx
            .query_row(
                "SELECT value FROM vecdb.vector_store_meta WHERE key = 'database_id'",
                [],
                |row| row.get(0),
            )
            .map_err(|e| {
                EligibilityError::Stale(format!(
                    "eligibility: failed to read vector store database_id: {e}"
                ))
            })?;

        // Max rowid: use vecdb.sqlite_sequence high-water mark to match flat snapshot sizing.
        let max_rowid: i64 = tx
            .query_row(
                "SELECT COALESCE(
                    (SELECT seq FROM vecdb.sqlite_sequence WHERE name = 'chunk_id_map'),
                    (SELECT MAX(rowid) FROM vecdb.chunk_id_map),
                    0
                )",
                [],
                |row| row.get(0),
            )
            .map_err(|e| {
                EligibilityError::Io(format!("eligibility: failed to read max rowid: {e}"))
            })?;

        // Distinct paths, pre-normalized to '/' once.
        let distinct_paths: Vec<String> = {
            let mut stmt = tx
                .prepare("SELECT DISTINCT file_path FROM chunks ORDER BY file_path")
                .map_err(|e| {
                    EligibilityError::Io(format!(
                        "eligibility: failed to prepare distinct paths: {e}"
                    ))
                })?;
            let rows = stmt
                .query_map([], |row| row.get::<_, String>(0))
                .map_err(|e| {
                    EligibilityError::Io(format!(
                        "eligibility: failed to query distinct paths: {e}"
                    ))
                })?;
            let mut paths = Vec::new();
            for r in rows {
                let raw = r.map_err(|e| {
                    EligibilityError::Corrupted(format!(
                        "eligibility: failed to read distinct path: {e}"
                    ))
                })?;
                paths.push(if raw.contains('\\') {
                    raw.replace('\\', "/")
                } else {
                    raw
                });
            }
            paths
        };

        let mut path_to_id: HashMap<String, u32> = HashMap::with_capacity(distinct_paths.len());
        for (idx, path) in distinct_paths.iter().enumerate() {
            path_to_id.insert(path.clone(), idx as u32);
        }

        let size = if max_rowid < 0 { 0 } else { max_rowid as usize };
        let mut path_ids = vec![SENTINEL_PATH_ID; size];
        let mut languages = vec![SENTINEL_LANGUAGE; size];

        if size > 0 {
            let mut stmt = tx
                .prepare(
                    "SELECT vecdb.chunk_id_map.rowid, chunks.file_path, chunks.language \
                     FROM vecdb.chunk_id_map JOIN chunks ON chunks.id = vecdb.chunk_id_map.chunk_id",
                )
                .map_err(|e| {
                    EligibilityError::Io(format!("eligibility: failed to prepare join: {e}"))
                })?;
            let mut rows = stmt.query([]).map_err(|e| {
                EligibilityError::Io(format!("eligibility: failed to query join: {e}"))
            })?;
            while let Some(row) = rows.next().map_err(|e| {
                EligibilityError::Io(format!("eligibility: failed to fetch join row: {e}"))
            })? {
                let rowid: i64 = row.get(0).map_err(|e| {
                    EligibilityError::Corrupted(format!("eligibility: failed to read rowid: {e}"))
                })?;
                let file_path: String = row.get(1).map_err(|e| {
                    EligibilityError::Corrupted(format!(
                        "eligibility: failed to read file_path: {e}"
                    ))
                })?;
                let lang_str: String = row.get(2).map_err(|e| {
                    EligibilityError::Corrupted(format!(
                        "eligibility: failed to read language: {e}"
                    ))
                })?;
                if rowid <= 0 || rowid > max_rowid {
                    return Err(EligibilityError::Stale(format!(
                        "eligibility: rowid {rowid} exceeds max_rowid {max_rowid}"
                    )));
                }
                let idx = (rowid - 1) as usize;
                let normalized: std::borrow::Cow<'_, str> = if file_path.contains('\\') {
                    std::borrow::Cow::Owned(file_path.replace('\\', "/"))
                } else {
                    std::borrow::Cow::Borrowed(file_path.as_str())
                };
                let pid = path_to_id.get(normalized.as_ref()).copied().ok_or_else(|| {
                    EligibilityError::Stale(format!(
                        "eligibility: joined file_path '{file_path}' missing from distinct_paths"
                    ))
                })?;
                let lang_compact = parse_language_compact(&lang_str).ok_or_else(|| {
                    EligibilityError::Corrupted(format!(
                        "invalid stored language '{lang_str}' for chunk row {rowid}"
                    ))
                })?;
                path_ids[idx] = pid;
                languages[idx] = lang_compact;
            }
        }

        drop(tx);
        // Re-check vector generation/database_id after reading `chunks` to catch
        // any concurrent write that committed between vecdb and main snapshot pins.
        let post_generation: Option<u64> = conn
            .query_row(
                "SELECT value FROM vecdb.vector_store_meta WHERE key = 'generation'",
                [],
                |row| row.get::<_, String>(0),
            )
            .ok()
            .and_then(|s| s.parse().ok());
        let post_db_id: Option<String> = conn
            .query_row(
                "SELECT value FROM vecdb.vector_store_meta WHERE key = 'database_id'",
                [],
                |row| row.get(0),
            )
            .ok();
        let _ = conn.execute_batch("DETACH DATABASE vecdb");
        if post_generation != Some(generation)
            || post_db_id.as_deref() != Some(database_id.as_str())
        {
            return Err(EligibilityError::Stale(
                "eligibility: vector store generation changed concurrently during build"
                    .to_string(),
            ));
        }

        Ok(Self {
            distinct_paths,
            path_to_id,
            path_ids,
            languages,
            max_rowid,
            generation,
            database_id,
        })
    }
}

#[derive(Debug, Clone)]
pub enum PathEligibility {
    All,
    Empty,
    Set(Vec<bool>),
}

pub struct QueryEligibility {
    pub path: PathEligibility,
    pub language: Option<u8>, // None => all, Some => specific compact; None + Path::All would be unfiltered but we never build for that.
    // For instrumentation: whether language was unknown -> empty
    pub language_empty: bool,
}

impl QueryEligibility {
    pub fn is_empty(&self) -> bool {
        matches!(self.path, PathEligibility::Empty) || self.language_empty
    }
}

/// Resolve a filter set against the map's distinct paths and language domain.
/// Returns Empty if nothing can match (honest empty without scan).
pub fn resolve_query_eligibility(
    map: &EligibilityMap,
    filters: &SearchFilters,
) -> std::result::Result<QueryEligibility, EligibilityError> {
    // Path dimension.
    let path = if filters.path_glob.is_empty() && filters.exact_paths.is_none() {
        PathEligibility::All
    } else {
        // Compute glob-allowed set if needed via bulk matcher (single allocation reuse).
        let glob_allowed: Option<Vec<bool>> = if !filters.path_glob.is_empty() {
            let allowed = crate::types::bulk_glob_allowed(&filters.path_glob, &map.distinct_paths);
            let any = allowed.iter().any(|&v| v);
            // If no glob matches and there is no exact filter, then empty.
            if !any && filters.exact_paths.is_none() {
                return Ok(QueryEligibility {
                    path: PathEligibility::Empty,
                    language: None,
                    language_empty: false,
                });
            }
            Some(allowed)
        } else {
            None
        };

        let exact_allowed: Option<Vec<bool>> = if let Some(ref exact) = filters.exact_paths {
            let mut allowed = vec![false; map.distinct_paths.len()];
            let mut any = false;
            for exact_path in exact.iter() {
                let key: std::borrow::Cow<'_, str> = if exact_path.contains('\\') {
                    std::borrow::Cow::Owned(exact_path.replace('\\', "/"))
                } else {
                    std::borrow::Cow::Borrowed(exact_path.as_str())
                };
                // Match `SearchFilters::matches_file`: slash normalization only.
                if let Some(&pid) = map.path_to_id.get(key.as_ref()) {
                    allowed[pid as usize] = true;
                    any = true;
                }
            }
            if !any {
                return Ok(QueryEligibility {
                    path: PathEligibility::Empty,
                    language: None,
                    language_empty: false,
                });
            }
            Some(allowed)
        } else {
            None
        };

        // Combine.
        match (glob_allowed, exact_allowed) {
            (None, None) => PathEligibility::All, // unreachable because we handled All case above
            (Some(g), None) => {
                if g.iter().all(|&v| !v) {
                    PathEligibility::Empty
                } else {
                    PathEligibility::Set(g)
                }
            }
            (None, Some(e)) => {
                if e.iter().all(|&v| !v) {
                    PathEligibility::Empty
                } else {
                    PathEligibility::Set(e)
                }
            }
            (Some(g), Some(e)) => {
                let mut inter = vec![false; map.distinct_paths.len()];
                let mut any = false;
                for i in 0..map.distinct_paths.len() {
                    if g[i] && e[i] {
                        inter[i] = true;
                        any = true;
                    }
                }
                if !any {
                    PathEligibility::Empty
                } else {
                    PathEligibility::Set(inter)
                }
            }
        }
    };

    // Language dimension.
    let (language, language_empty) = if let Some(ref lang_str) = filters.language {
        match parse_language_compact(lang_str) {
            Some(compact) => (Some(compact), false),
            None => {
                // Unknown language string => honest empty (no chunk can have that language)
                return Ok(QueryEligibility {
                    path,
                    language: None,
                    language_empty: true,
                });
            }
        }
    } else {
        (None, false)
    };

    // If path is empty, we can early return empty.
    if matches!(path, PathEligibility::Empty) || language_empty {
        return Ok(QueryEligibility {
            path: PathEligibility::Empty,
            language,
            language_empty: true,
        });
    }

    Ok(QueryEligibility {
        path,
        language,
        language_empty,
    })
}

/// Check whether a row (rowid) is eligible under the query eligibility.
/// `row_idx` is 0-based index = rowid-1. Caller validates bounds.
#[inline]
pub fn is_row_eligible(map: &EligibilityMap, query: &QueryEligibility, row_idx: usize) -> bool {
    if query.language_empty || matches!(query.path, PathEligibility::Empty) {
        return false;
    }
    // Path check.
    match &query.path {
        PathEligibility::All => {}
        PathEligibility::Empty => return false,
        PathEligibility::Set(allowed) => {
            let pid = map
                .path_ids
                .get(row_idx)
                .copied()
                .unwrap_or(SENTINEL_PATH_ID);
            if pid == SENTINEL_PATH_ID {
                return false;
            }
            if !allowed.get(pid as usize).copied().unwrap_or(false) {
                return false;
            }
        }
    }
    // Language check.
    if let Some(filter_lang) = query.language {
        let row_lang = map
            .languages
            .get(row_idx)
            .copied()
            .unwrap_or(SENTINEL_LANGUAGE);
        if row_lang == SENTINEL_LANGUAGE {
            return false;
        }
        if row_lang != filter_lang {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::SearchFilters;
    use std::collections::HashSet;
    use std::sync::Arc;

    fn sample_map() -> EligibilityMap {
        // Distinct paths: src/a.rs, src/b.rs, tests/c.rs, src/video/player.rs
        let distinct = vec![
            "src/a.rs".to_string(),
            "src/b.rs".to_string(),
            "src/video/player.rs".to_string(),
            "tests/c.rs".to_string(),
        ];
        let mut path_to_id = HashMap::new();
        for (i, p) in distinct.iter().enumerate() {
            path_to_id.insert(p.replace('\\', "/"), i as u32);
        }
        // 4 rows
        let path_ids = vec![0, 1, 2, 3];
        let languages = vec![
            language_to_compact(Language::Rust),
            language_to_compact(Language::Python),
            language_to_compact(Language::Rust),
            language_to_compact(Language::Rust),
        ];
        EligibilityMap {
            distinct_paths: distinct,
            path_to_id,
            path_ids,
            languages,
            max_rowid: 4,
            generation: 0,
            database_id: String::new(),
        }
    }

    #[test]
    fn is_map_evaluable_rejects_unsupported() {
        assert!(!is_map_evaluable(&SearchFilters::default()));
        let mut f = SearchFilters {
            language: Some("rust".to_string()),
            ..Default::default()
        };
        assert!(is_map_evaluable(&f));
        f.scope = Some(crate::types::SearchScope::Source);
        assert!(!is_map_evaluable(&f));
        let mut f2 = SearchFilters {
            path_glob: vec!["src/**".to_string()],
            ..Default::default()
        };
        assert!(is_map_evaluable(&f2));
        f2.symbol_type = Some("function".to_string());
        assert!(!is_map_evaluable(&f2));
        let mut f3 = SearchFilters {
            path_glob: vec!["src/**".to_string()],
            ..Default::default()
        };
        f3.include_generated = Some(false);
        assert!(!is_map_evaluable(&f3));
        // Only path/language/exact are allowed, even if language missing but path present it's evaluable
        let f4 = SearchFilters {
            exact_paths: Some(Arc::new(HashSet::from(["src/a.rs".to_string()]))),
            ..Default::default()
        };
        assert!(is_map_evaluable(&f4));
    }

    #[test]
    fn resolve_path_only_glob() {
        let map = sample_map();
        let filters = SearchFilters {
            path_glob: vec!["src/**".to_string()],
            ..Default::default()
        };
        let q = resolve_query_eligibility(&map, &filters).unwrap();
        assert!(!q.is_empty());
        match q.path {
            PathEligibility::Set(v) => {
                assert_eq!(v, vec![true, true, true, false]);
            }
            _ => panic!("expected Set"),
        }
        assert!(q.language.is_none());
    }

    #[test]
    fn resolve_exact_paths_direct() {
        let map = sample_map();
        let filters = SearchFilters {
            exact_paths: Some(Arc::new(HashSet::from(["src/a.rs".to_string()]))),
            ..Default::default()
        };
        let q = resolve_query_eligibility(&map, &filters).unwrap();
        match q.path {
            PathEligibility::Set(v) => {
                assert_eq!(v, vec![true, false, false, false]);
            }
            _ => panic!("expected Set"),
        }
    }

    #[test]
    fn resolve_language_only() {
        let map = sample_map();
        let filters = SearchFilters {
            language: Some("rust".to_string()),
            ..Default::default()
        };
        let q = resolve_query_eligibility(&map, &filters).unwrap();
        assert!(matches!(q.path, PathEligibility::All));
        assert_eq!(q.language, Some(language_to_compact(Language::Rust)));
    }

    #[test]
    fn resolve_combined_intersection() {
        let map = sample_map();
        let filters = SearchFilters {
            path_glob: vec!["src/**".to_string()],
            language: Some("python".to_string()),
            ..Default::default()
        };
        let q = resolve_query_eligibility(&map, &filters).unwrap();
        // Path set includes src/a.rs, src/b.rs, src/video/player.rs
        // Language python only matches src/b.rs (idx 1)
        // So row eligible check: row idx 1 should be eligible, others not
        // But path eligibility itself is still src set; language filter restricts further per row
        match &q.path {
            PathEligibility::Set(v) => assert_eq!(v, &vec![true, true, true, false]),
            _ => panic!("expected set"),
        }
        assert_eq!(q.language, Some(language_to_compact(Language::Python)));
        // Check per row eligibility
        assert!(!is_row_eligible(&map, &q, 0)); // src/a.rs rust vs python filter
        assert!(is_row_eligible(&map, &q, 1)); // src/b.rs python
        assert!(!is_row_eligible(&map, &q, 2)); // src/video/player.rs rust
        assert!(!is_row_eligible(&map, &q, 3)); // tests/c.rs not in src glob
    }

    #[test]
    fn resolve_non_matching_glob_empty() {
        let map = sample_map();
        let filters = SearchFilters {
            path_glob: vec!["nonexistent/**".to_string()],
            ..Default::default()
        };
        let q = resolve_query_eligibility(&map, &filters).unwrap();
        assert!(q.is_empty());
        assert!(matches!(q.path, PathEligibility::Empty));
    }

    #[test]
    fn resolve_unknown_language_empty() {
        let map = sample_map();
        let filters = SearchFilters {
            language: Some("nope_lang".to_string()),
            ..Default::default()
        };
        let q = resolve_query_eligibility(&map, &filters).unwrap();
        assert!(q.is_empty());
        assert!(q.language_empty);
    }

    #[test]
    fn path_and_exact_intersection() {
        let map = sample_map();
        let filters = SearchFilters {
            path_glob: vec!["src/**".to_string()],
            exact_paths: Some(Arc::new(HashSet::from([
                "src/a.rs".to_string(),
                "tests/c.rs".to_string(),
            ]))),
            ..Default::default()
        };
        let q = resolve_query_eligibility(&map, &filters).unwrap();
        // Glob set: a,b,video ; exact set: a,tests/c ; intersection: a
        match q.path {
            PathEligibility::Set(v) => assert_eq!(v, vec![true, false, false, false]),
            _ => panic!("expected Set"),
        }
    }
}
