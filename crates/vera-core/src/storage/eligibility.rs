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

use rusqlite::{Connection, OpenFlags};

use crate::corpus::ContentClass;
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

const SENTINEL_PATH_ID: u32 = u32::MAX;
const SENTINEL_LANGUAGE: u8 = u8::MAX;
const SENTINEL_CONTENT_CLASS: u8 = u8::MAX;

const ALL_CONTENT_CLASSES: [ContentClass; 10] = [
    ContentClass::Source,
    ContentClass::Test,
    ContentClass::Docs,
    ContentClass::Archive,
    ContentClass::Example,
    ContentClass::Bench,
    ContentClass::Config,
    ContentClass::Runtime,
    ContentClass::Generated,
    ContentClass::Unknown,
];

pub(crate) const ALL_CONTENT_CLASSES_MASK: u16 = (1u16 << ALL_CONTENT_CLASSES.len()) - 1;

#[inline]
pub(crate) const fn content_class_to_compact(class: ContentClass) -> u8 {
    match class {
        ContentClass::Source => 0,
        ContentClass::Test => 1,
        ContentClass::Docs => 2,
        ContentClass::Archive => 3,
        ContentClass::Example => 4,
        ContentClass::Bench => 5,
        ContentClass::Config => 6,
        ContentClass::Runtime => 7,
        ContentClass::Generated => 8,
        ContentClass::Unknown => 9,
    }
}

/// Compact language id derived directly from `#[repr(u8)] Language`.
#[inline]
pub(crate) const fn language_to_compact(lang: Language) -> u8 {
    lang as u8
}

fn parse_language(s: &str) -> Option<Language> {
    let lower = s.to_ascii_lowercase();
    lower.parse::<Language>().ok()
}

pub(crate) fn parse_language_compact(s: &str) -> Option<u8> {
    parse_language(s).map(language_to_compact)
}

/// Whether the full filter set is map-evaluable (path globs, exact paths,
/// language, scope, and `include_generated`). Only `symbol_type` forces
/// post-hydration fallback.
pub fn is_map_evaluable(filters: &SearchFilters) -> bool {
    if filters.is_empty() {
        return false;
    }
    if filters.symbol_type.is_some() {
        return false;
    }
    true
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
    /// Per-row `ContentClass` compact id, length = max_rowid, index = rowid-1. SENTINEL for missing.
    pub content_classes: Vec<u8>,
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
        let mut content_classes = vec![SENTINEL_CONTENT_CLASS; size];

        if size > 0 {
            let mut stmt = tx
                .prepare(
                    "SELECT vecdb.chunk_id_map.rowid, chunks.file_path, chunks.language, chunks.content \
                     FROM vecdb.chunk_id_map LEFT JOIN chunks ON chunks.id = vecdb.chunk_id_map.chunk_id",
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
                let raw_path: Option<String> = row.get(1).map_err(|e| {
                    EligibilityError::Io(format!("eligibility: failed to read file_path: {e}"))
                })?;
                let raw_lang: Option<String> = row.get(2).map_err(|e| {
                    EligibilityError::Io(format!("eligibility: failed to read language: {e}"))
                })?;
                if raw_path.is_none() || raw_lang.is_none() {
                    return Err(EligibilityError::Stale(
                        "eligibility: vector mapping missing from metadata chunks".to_string(),
                    ));
                }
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
                let lang = parse_language(&lang_str).ok_or_else(|| {
                    EligibilityError::Corrupted(format!(
                        "invalid stored language '{lang_str}' for chunk row {rowid}"
                    ))
                })?;
                let lang_compact = language_to_compact(lang);
                let path_class = crate::corpus::classify_path(&file_path, lang);
                let content_class = if matches!(
                    path_class,
                    ContentClass::Source | ContentClass::Unknown | ContentClass::Runtime
                ) {
                    let content = row.get_ref(3).and_then(|v| Ok(v.as_str()?)).map_err(|e| {
                        EligibilityError::Corrupted(format!(
                            "eligibility: failed to read content for chunk row {rowid}: {e}"
                        ))
                    })?;
                    if crate::corpus::is_generated_like(&file_path, content) {
                        ContentClass::Generated
                    } else {
                        path_class
                    }
                } else {
                    path_class
                };
                path_ids[idx] = pid;
                languages[idx] = lang_compact;
                content_classes[idx] = content_class_to_compact(content_class);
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
            content_classes,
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
    pub language: Option<u8>,
    /// Bitmask of allowed `ContentClass` compact IDs (`ALL_CONTENT_CLASSES_MASK` when unfiltered).
    pub content_class_mask: u16,
    // For instrumentation: whether language was unknown -> empty
    pub language_empty: bool,
}

impl QueryEligibility {
    pub fn is_empty(&self) -> bool {
        matches!(self.path, PathEligibility::Empty)
            || self.language_empty
            || self.content_class_mask == 0
    }
}

fn resolve_content_class_mask(filters: &SearchFilters) -> u16 {
    let mut mask = 0u16;
    for class in ALL_CONTENT_CLASSES {
        let scope_ok = filters.scope.is_none_or(|scope| {
            crate::corpus::matches_scope(class, scope, filters.include_generated.unwrap_or(true))
        });
        let generated_ok =
            !(filters.include_generated == Some(false) && matches!(class, ContentClass::Generated));
        if scope_ok && generated_ok {
            mask |= 1u16 << content_class_to_compact(class);
        }
    }
    mask
}

/// Resolve a filter set against the map's distinct paths, language domain, and content classes.
/// Returns Empty if nothing can match (honest empty without scan).
pub fn resolve_query_eligibility(
    map: &EligibilityMap,
    filters: &SearchFilters,
) -> std::result::Result<QueryEligibility, EligibilityError> {
    let content_class_mask = resolve_content_class_mask(filters);
    if content_class_mask == 0 {
        return Ok(QueryEligibility {
            path: PathEligibility::Empty,
            language: None,
            content_class_mask: 0,
            language_empty: false,
        });
    }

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
                    content_class_mask,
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
                    content_class_mask,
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
                    content_class_mask,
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
            content_class_mask,
            language_empty: true,
        });
    }

    Ok(QueryEligibility {
        path,
        language,
        content_class_mask,
        language_empty,
    })
}

/// Check whether a row (rowid) is eligible under the query eligibility.
/// `row_idx` is 0-based index = rowid-1. Caller validates bounds.
#[inline]
pub fn is_row_eligible(map: &EligibilityMap, query: &QueryEligibility, row_idx: usize) -> bool {
    if query.is_empty() {
        return false;
    }
    if query.content_class_mask != ALL_CONTENT_CLASSES_MASK {
        let class = map
            .content_classes
            .get(row_idx)
            .copied()
            .unwrap_or(SENTINEL_CONTENT_CLASS);
        if class >= 16 || (query.content_class_mask & (1u16 << class)) == 0 {
            return false;
        }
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
        let content_classes = vec![
            content_class_to_compact(ContentClass::Source),
            content_class_to_compact(ContentClass::Source),
            content_class_to_compact(ContentClass::Source),
            content_class_to_compact(ContentClass::Test),
        ];
        EligibilityMap {
            distinct_paths: distinct,
            path_to_id,
            path_ids,
            languages,
            content_classes,
            max_rowid: 4,
            generation: 0,
            database_id: String::new(),
        }
    }

    #[test]
    fn is_map_evaluable_supports_scope_and_generated_and_rejects_symbol_type() {
        assert!(!is_map_evaluable(&SearchFilters::default()));
        // Inactive combinations normalize as empty and bypass map build.
        assert!(!is_map_evaluable(&SearchFilters {
            include_generated: Some(true),
            ..Default::default()
        }));
        assert!(!is_map_evaluable(&SearchFilters {
            scope: Some(crate::types::SearchScope::All),
            include_generated: Some(true),
            ..Default::default()
        }));

        let mut f = SearchFilters {
            language: Some("rust".to_string()),
            ..Default::default()
        };
        assert!(is_map_evaluable(&f));
        f.scope = Some(crate::types::SearchScope::Source);
        assert!(is_map_evaluable(&f));

        let mut f2 = SearchFilters {
            path_glob: vec!["src/**".to_string()],
            ..Default::default()
        };
        assert!(is_map_evaluable(&f2));
        f2.symbol_type = Some("function".to_string());
        assert!(!is_map_evaluable(&f2));

        let f3 = SearchFilters {
            include_generated: Some(false),
            ..Default::default()
        };
        assert!(is_map_evaluable(&f3));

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
