//! SQLite-based metadata store for chunk attributes.
//!
//! Stores chunk metadata (file path, line ranges, language, symbol info)
//! in a SQLite database. Uses WAL mode for concurrent read performance.

use std::collections::HashMap;

use anyhow::{Context, Result};
use rusqlite::{Connection, OpenFlags, OptionalExtension, params};

use crate::parsing::type_relations::{RawTypeRelation, TypeRelationKind};
use crate::types::{Chunk, Language, SymbolType};

/// A call site where a symbol is called from.
#[derive(Debug, Clone, serde::Serialize)]
pub struct CallerRef {
    pub file_path: String,
    pub line: u32,
    pub caller: Option<String>,
}

/// A symbol called by another symbol.
#[derive(Debug, Clone, serde::Serialize)]
pub struct CalleeRef {
    pub file_path: String,
    pub line: u32,
    pub callee: String,
}

/// A symbol with no callers (potential dead code).
#[derive(Debug, Clone, serde::Serialize)]
pub struct DeadSymbol {
    pub symbol_name: String,
    pub file_path: String,
    pub line: u32,
    pub symbol_type: Option<String>,
}

/// An explicit type relation pointing at a target symbol.
#[derive(Debug, Clone, serde::Serialize)]
pub struct TypeRelationRef {
    pub file_path: String,
    pub line: u32,
    pub owner: String,
    pub target: String,
    pub kind: TypeRelationKind,
}

/// Persisted file-level indexing state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileIndexStatus {
    Indexed,
    ParseError,
}

impl FileIndexStatus {
    fn as_str(self) -> &'static str {
        match self {
            Self::Indexed => "indexed",
            Self::ParseError => "parse_error",
        }
    }

    fn from_db(value: &str) -> std::result::Result<Self, std::io::Error> {
        match value {
            "indexed" => Ok(Self::Indexed),
            "parse_error" => Ok(Self::ParseError),
            other => Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("unknown file index status: {other}"),
            )),
        }
    }
}

/// File-level indexing state captured during indexing/update.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FileIndexState {
    pub file_path: String,
    pub language: String,
    pub status: FileIndexStatus,
    pub tree_has_error: bool,
    pub tier0_fallback: bool,
    pub chunk_count: u64,
}

/// Per-file chunk aggregates fetched without the `content` column.
#[derive(Debug, Clone)]
pub struct FileChunkSummary {
    /// Number of chunks stored for the file.
    pub chunk_count: u64,
    /// Highest `line_end` across the file's chunks.
    pub max_line_end: u32,
    /// `MIN(language)` for the file. Real-world files are single-language;
    /// an aggregate cannot know which chunk came first.
    pub language: String,
}

/// Aggregate index health derived from persisted file states.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct IndexHealth {
    pub files_indexed: u64,
    pub files_with_tree_sitter_errors: u64,
    pub files_using_tier0_fallback: u64,
    pub files_with_parse_failures: u64,
    pub by_language: Vec<LanguageHealthStat>,
}

/// Per-language index health derived from persisted file states.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct LanguageHealthStat {
    pub language: String,
    pub files_indexed: u64,
    pub files_with_tree_sitter_errors: u64,
    pub files_using_tier0_fallback: u64,
    pub files_with_parse_failures: u64,
}

/// Case-insensitive lookup queries, held as constants so the query-plan tests
/// assert against the exact text the production methods run.
///
/// An expression index only applies when the index expression matches the
/// query text. A test that asserted on its own copy of the SQL would keep
/// passing after the original drifted, and the planner would silently fall
/// back to a full scan with nothing failing.
const SQL_CHUNKS_BY_SYMBOL_NAME: &str =
    "SELECT id, file_path, line_start, line_end, content, language,
                        symbol_type, symbol_name, part_index
                 FROM chunks
                 WHERE lower(symbol_name) = lower(?1)
                 ORDER BY file_path, line_start";

/// Matches in any case, exact case first, so a limit does not spend its slots
/// on `Response(...)` when the query was `response`.
const SQL_FIND_CALLERS: &str = "SELECT file_path, line, caller FROM [references]
                 WHERE lower(callee) = lower(?1)
                 ORDER BY callee <> ?1, file_path, line";

/// Same lookup restricted to calls made through one receiver, so callers of
/// `state.add_url_rule()` can be separated from callers of `app.add_url_rule()`
/// without resolving types.
const SQL_FIND_CALLERS_BY_QUALIFIER: &str = "SELECT file_path, line, caller FROM [references]
                 WHERE lower(callee) = lower(?1) AND lower(qualifier) = lower(?2)
                 ORDER BY callee <> ?1, file_path, line";

const SQL_FIND_CALLEES: &str = "SELECT file_path, line, callee FROM [references]
                 WHERE lower(caller) = lower(?1)
                 ORDER BY file_path, line";

const SQL_FIND_TYPE_RELATIONS: &str = "SELECT file_path, line, owner, target, kind
                 FROM type_relations
                 WHERE lower(target) = lower(?1)
                 ORDER BY file_path, line, owner";

/// Whether uses of a function show up as calls to its name. C++ operators
/// (`a == b`, `new T`) and destructors, and Ruby operators and setters
/// (`x.name = 1`), run without one, so a missing call says nothing about them.
fn is_called_by_name(name: &str, language: &str) -> bool {
    let is_word = |ch: char| ch.is_alphanumeric() || ch == '_';
    match language {
        "cpp" => {
            !name.starts_with('~')
                && !name
                    .strip_prefix("operator")
                    .is_some_and(|rest| rest.starts_with(|ch: char| !is_word(ch)))
        }
        "ruby" => !name.ends_with('=') && name.contains(is_word),
        _ => true,
    }
}

/// C++ constructors, by file and name. `new Clock(1)` and `Clock c(2)` are not
/// recorded as calls, so `Clock::Clock` cannot be shown to be unused. The
/// definition itself is enough evidence, because the class may sit in a header
/// that is not indexed or that parsed as C.
const SQL_CPP_CONSTRUCTORS: &str = "SELECT DISTINCT c.file_path, c.symbol_name FROM chunks c
                 WHERE c.language = 'cpp' AND c.symbol_type IN ('function', 'method')
                   AND (instr(c.content, c.symbol_name || '::' || c.symbol_name || '(') > 0
                        OR c.symbol_name IN (
                            SELECT t.symbol_name FROM chunks t
                            WHERE t.language = 'cpp' AND t.symbol_name IS NOT NULL
                              AND t.symbol_type IN ('class', 'struct', 'union')))";

const SQL_FIND_DEAD_SYMBOLS: &str = "SELECT MIN(c.symbol_name), c.file_path, MIN(c.line_start), MIN(c.symbol_type), MIN(c.language)
                 FROM chunks c
                 WHERE c.symbol_name IS NOT NULL
                   AND c.symbol_type IN ('function', 'method')
                   AND lower(c.symbol_name) NOT IN ('main', 'new', 'default', 'drop', 'clone', 'fmt', 'from', 'into', 'deref', 'init', 'setup', 'teardown')
                   AND NOT EXISTS (
                       SELECT 1 FROM [references] r
                       WHERE lower(r.callee) = lower(c.symbol_name)
                   )
                 GROUP BY lower(c.symbol_name), c.file_path
                 ORDER BY c.file_path, MIN(c.line_start)";

/// Tables every complete index must contain. `open_existing` refuses
/// half-written or truncated databases instead of serving empty results.
const REQUIRED_TABLES: &[&str] = &[
    "chunks",
    "file_hashes",
    "file_index_state",
    "index_metadata",
    "references",
    "type_relations",
];

use crate::storage::{SQL_PARAMETER_BATCH, sql_placeholders};

/// SQLite-backed metadata store for chunk attributes.
pub struct MetadataStore {
    conn: Connection,
    // Each search store records its own hydration work; parallel tests use other stores.
    #[cfg(test)]
    pub(crate) hydration_count: std::cell::Cell<usize>,
}

/// Hash and optional metadata fingerprint describing the same source read.
#[derive(Debug, Clone)]
pub(crate) struct FileFingerprint {
    pub content_hash: String,
    pub file_stamp: Option<String>,
}

pub(crate) type StampedFileHash = (String, String, Option<String>);

impl MetadataStore {
    /// Open (or create) a metadata store at the given path.
    pub fn open(db_path: &std::path::Path) -> Result<Self> {
        let conn = Connection::open(db_path)
            .with_context(|| format!("failed to open metadata db: {}", db_path.display()))?;
        let store = Self {
            conn,
            #[cfg(test)]
            hydration_count: std::cell::Cell::new(0),
        };
        store.init_schema()?;
        Ok(store)
    }

    /// Open an existing metadata store without creating or modifying it.
    ///
    /// Read-side commands must use this instead of [`Self::open`]: `open`
    /// creates the database file when missing and stamps schema DDL, so a
    /// read against a crashed or deleted index would fabricate an empty
    /// database and report success. Here a missing file, or a file missing
    /// any required table, becomes a re-index hint instead.
    pub fn open_existing(db_path: &std::path::Path) -> Result<Self> {
        Self::open_read_only(db_path).map_err(|err| {
            if super::is_damage(&format!("{err:#}")) {
                super::damaged_index_error(db_path)
            } else {
                err
            }
        })
    }

    fn open_read_only(db_path: &std::path::Path) -> Result<Self> {
        if !db_path.is_file() {
            anyhow::bail!(
                "no index metadata found at: {}\nRun `vera index <path>` first to create an index.",
                db_path.display()
            );
        }
        let conn = Connection::open_with_flags(db_path, OpenFlags::SQLITE_OPEN_READ_ONLY)
            .with_context(|| format!("failed to open metadata db: {}", db_path.display()))?;
        conn.execute_batch(
            "PRAGMA cache_size=-32000;
             PRAGMA temp_store=MEMORY;
             PRAGMA busy_timeout=5000;",
        )
        .context("failed to configure read-only metadata pragmas")?;
        let store = Self {
            conn,
            #[cfg(test)]
            hydration_count: std::cell::Cell::new(0),
        };
        store.validate_schema()?;
        Ok(store)
    }

    /// Execute a closure inside a single `DEFERRED` read snapshot transaction so
    /// multiple read queries observe one consistent point-in-time view.
    pub fn read_snapshot<T>(&self, f: impl FnOnce(&Self) -> Result<T>) -> Result<T> {
        let tx = self
            .conn
            .unchecked_transaction()
            .context("failed to begin metadata read snapshot")?;
        let result = f(self);
        drop(tx);
        result
    }

    /// Fail unless every table a complete index relies on is present.
    fn validate_schema(&self) -> Result<()> {
        let db_path = self.conn.path().unwrap_or_default();
        for table in REQUIRED_TABLES {
            let present: bool = self
                .conn
                .query_row(
                    "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1)",
                    params![table],
                    |row| row.get(0),
                )
                .context("failed to inspect metadata schema")?;
            anyhow::ensure!(
                present,
                "metadata db at {} is missing the `{table}` table\nRun `vera index <path>` to rebuild the index.",
                db_path
            );
        }
        Ok(())
    }

    /// Create an in-memory metadata store (useful for testing).
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory().context("failed to open in-memory metadata db")?;
        let store = Self {
            conn,
            #[cfg(test)]
            hydration_count: std::cell::Cell::new(0),
        };
        store.init_schema()?;
        Ok(store)
    }

    /// Initialize the database schema and pragmas.
    fn init_schema(&self) -> Result<()> {
        self.conn
            .execute_batch(
                "PRAGMA journal_mode=WAL;
                 PRAGMA synchronous=NORMAL;
                 PRAGMA foreign_keys=ON;
                 PRAGMA cache_size=-32000;
                 PRAGMA temp_store=MEMORY;
                 PRAGMA busy_timeout=5000;",
            )
            .context("failed to set SQLite pragmas")?;

        self.conn
            .execute_batch(
                "CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    file_path TEXT NOT NULL,
                    line_start INTEGER NOT NULL,
                    line_end INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    language TEXT NOT NULL,
                    symbol_type TEXT,
                    symbol_name TEXT,
                    part_index INTEGER
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_file_path
                    ON chunks(file_path);
                CREATE INDEX IF NOT EXISTS idx_chunks_language
                    ON chunks(language);
                CREATE INDEX IF NOT EXISTS idx_chunks_symbol_name
                    ON chunks(symbol_name);
                -- `get_chunks_by_symbol_name` matches on `lower(symbol_name)`.
                -- An index on the bare column cannot serve a predicate over an
                -- expression, so without this the lookup scans the table.
                CREATE INDEX IF NOT EXISTS idx_chunks_symbol_name_lower
                    ON chunks(lower(symbol_name));",
            )
            .context("failed to create chunks table")?;

        if !self.column_exists("chunks", "part_index")? {
            self.conn
                .execute_batch("ALTER TABLE chunks ADD COLUMN part_index INTEGER;")
                .context("failed to add part_index column to chunks table")?;
        }
        self.conn
            .execute_batch("DROP INDEX IF EXISTS idx_chunks_part_index;")
            .context("failed to drop unused part_index index")?;

        // File-level content hashing for incremental indexing.
        self.conn
            .execute_batch(
                "CREATE TABLE IF NOT EXISTS file_hashes (
                     file_path TEXT PRIMARY KEY,
                     content_hash TEXT NOT NULL
                 );",
            )
            .context("failed to create file_hashes table")?;

        self.ensure_file_stamp_column()?;

        self.conn
            .execute_batch(
                "CREATE TABLE IF NOT EXISTS file_index_state (
                    file_path TEXT PRIMARY KEY,
                    language TEXT NOT NULL,
                    status TEXT NOT NULL,
                    tree_has_error INTEGER NOT NULL,
                    tier0_fallback INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_file_index_state_language
                    ON file_index_state(language);
                CREATE INDEX IF NOT EXISTS idx_file_index_state_status
                    ON file_index_state(status);",
            )
            .context("failed to create file_index_state table")?;

        // Index metadata (model name, dimensions, etc.)
        self.conn
            .execute_batch(
                "CREATE TABLE IF NOT EXISTS index_metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );",
            )
            .context("failed to create index_metadata table")?;

        // Call-site references for call graph analysis.
        self.conn
            .execute_batch(
                "CREATE TABLE IF NOT EXISTS [references] (
                    file_path TEXT NOT NULL,
                    line INTEGER NOT NULL,
                    callee TEXT NOT NULL,
                    caller TEXT,
                    qualifier TEXT
                );
                DROP INDEX IF EXISTS idx_refs_callee;
                DROP INDEX IF EXISTS idx_refs_caller;
                CREATE INDEX IF NOT EXISTS idx_refs_file_path
                    ON [references](file_path);
                -- `find_callers`, `find_callees` and the `NOT EXISTS` subquery
                -- in `find_dead_symbols` all match on `lower(...)`, which an
                -- index on the bare column cannot serve.
                CREATE INDEX IF NOT EXISTS idx_refs_callee_lower
                    ON [references](lower(callee));
                CREATE INDEX IF NOT EXISTS idx_refs_caller_lower
                    ON [references](lower(caller));",
            )
            .context("failed to create references table")?;

        // Indexes written before call receivers were recorded lack the column.
        // Adding it keeps them readable: existing rows report no receiver and
        // fall back to name-only matching until the file is reindexed.
        if !self.column_exists("references", "qualifier")? {
            self.conn
                .execute_batch("ALTER TABLE [references] ADD COLUMN qualifier TEXT;")
                .context("failed to add qualifier column to references table")?;
        }

        self.conn
            .execute_batch(
                "CREATE TABLE IF NOT EXISTS type_relations (
                    file_path TEXT NOT NULL,
                    line INTEGER NOT NULL,
                    owner TEXT NOT NULL,
                    target TEXT NOT NULL,
                    kind TEXT NOT NULL
                );
                DROP INDEX IF EXISTS idx_type_relations_target;
                DROP INDEX IF EXISTS idx_type_relations_owner;
                CREATE INDEX IF NOT EXISTS idx_type_relations_file_path
                    ON type_relations(file_path);
                -- `find_type_relations` matches on `lower(target)`, which an
                -- index on the bare column cannot serve.
                CREATE INDEX IF NOT EXISTS idx_type_relations_target_lower
                    ON type_relations(lower(target));",
            )
            .context("failed to create type_relations table")?;

        Ok(())
    }

    /// Run a closure inside a single SQLite transaction, joining any
    /// already-active transaction on this connection.
    pub(crate) fn in_transaction<T>(&self, f: impl FnOnce(&Self) -> Result<T>) -> Result<T> {
        if self.conn.is_autocommit() {
            let tx = self
                .conn
                .unchecked_transaction()
                .context("failed to begin metadata transaction")?;
            let result = f(self)?;
            tx.commit()
                .context("failed to commit metadata transaction")?;
            Ok(result)
        } else {
            f(self)
        }
    }

    /// Open an existing metadata store read-only and verify index completeness.
    #[allow(
        dead_code,
        reason = "Used by public read paths across storage and retrieval"
    )]
    pub(crate) fn open_validated_readonly(idx_dir: &std::path::Path) -> Result<Self> {
        let store = Self::open_existing(&idx_dir.join("metadata.db"))?;
        crate::indexing::freshness::ensure_index_complete_with_store(idx_dir, &store)?;
        Ok(store)
    }

    /// Return any tracked paths still marked dirty (`content_hash = ''`) by an
    /// interrupted incremental update.
    pub(crate) fn dirty_file_paths(&self) -> Result<Vec<String>> {
        let mut stmt = self
            .conn
            .prepare_cached(
                "SELECT file_path FROM file_hashes WHERE content_hash = '' ORDER BY file_path",
            )
            .context("failed to prepare dirty file paths query")?;
        let rows = stmt
            .query_map([], |row| row.get(0))
            .context("failed to query dirty file paths")?;
        collect_rows(rows)
    }

    /// Insert a batch of chunks into the store.
    pub fn insert_chunks(&self, chunks: &[Chunk]) -> Result<()> {
        self.in_transaction(|store| {
            let mut stmt = store
                .conn
                .prepare_cached(
                    "INSERT OR REPLACE INTO chunks
                     (id, file_path, line_start, line_end, content, language, symbol_type, symbol_name, part_index)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                )
                .context("failed to prepare insert statement")?;

            for chunk in chunks {
                let sym_type = chunk.symbol_type.map(|st| st.to_string());
                stmt.execute(params![
                    chunk.id,
                    chunk.file_path,
                    chunk.line_start,
                    chunk.line_end,
                    chunk.content,
                    chunk.language.to_string(),
                    sym_type,
                    chunk.symbol_name,
                    chunk.part_index,
                ])
                .with_context(|| format!("failed to insert chunk: {}", chunk.id))?;
            }
            Ok(())
        })
    }

    /// Get a chunk by its ID.
    pub fn get_chunk(&self, id: &str) -> Result<Option<Chunk>> {
        let mut stmt = self
            .conn
            .prepare_cached(
                "SELECT id, file_path, line_start, line_end, content, language,
                        symbol_type, symbol_name, part_index
                 FROM chunks WHERE id = ?1",
            )
            .context("failed to prepare select statement")?;

        stmt.query_row(params![id], row_to_chunk)
            .optional()
            .context("failed to query chunk by id")
    }

    /// Get multiple chunks by id in a single query.
    ///
    /// Returns a lookup map keyed by chunk id rather than a `Vec`, because
    /// SQLite does not preserve any particular row order for `IN (...)`
    /// queries. Callers that need results in a specific order (e.g.
    /// vector-distance ranking) must re-project from the map themselves.
    pub fn get_chunks_by_ids(&self, ids: &[String]) -> Result<HashMap<String, Chunk>> {
        if ids.is_empty() {
            return Ok(HashMap::new());
        }

        let mut map = HashMap::with_capacity(ids.len());
        for batch in ids.chunks(SQL_PARAMETER_BATCH) {
            let placeholders = sql_placeholders(batch.len());
            let sql = format!(
                "SELECT id, file_path, line_start, line_end, content, language,
                        symbol_type, symbol_name, part_index
                 FROM chunks WHERE id IN ({placeholders})"
            );
            let mut stmt = self
                .conn
                .prepare(&sql)
                .context("failed to prepare batch chunk query")?;

            let rows = stmt
                .query_map(rusqlite::params_from_iter(batch.iter()), row_to_chunk)
                .context("failed to query chunks by id batch")?;

            for row in rows {
                let chunk = row.context("failed to read chunk row")?;
                map.insert(chunk.id.clone(), chunk);
            }
        }
        Ok(map)
    }

    /// Paths with stored chunks, without loading chunk IDs or content.
    pub(crate) fn files_with_chunks(&self) -> Result<Vec<String>> {
        self.conn
            .prepare("SELECT DISTINCT file_path FROM chunks")?
            .query_map([], |row| row.get(0))?
            .collect::<rusqlite::Result<_>>()
            .context("failed to query files with chunks")
    }

    /// Whether any chunk of `language` is indexed.
    pub(crate) fn has_chunks_in_languages(&self, languages: &[Language]) -> Result<bool> {
        self.conn
            .query_row(
                &format!(
                    "SELECT EXISTS(SELECT 1 FROM chunks WHERE language IN ({}))",
                    sql_placeholders(languages.len())
                ),
                rusqlite::params_from_iter(languages.iter().map(ToString::to_string)),
                |row| row.get(0),
            )
            .context("failed to check indexed languages")
    }

    /// Whether a file has any stored chunks, without loading their content.
    pub fn has_chunks_by_file(&self, file_path: &str) -> Result<bool> {
        let mut stmt = self
            .conn
            .prepare_cached("SELECT EXISTS(SELECT 1 FROM chunks WHERE file_path = ?1)")
            .context("failed to prepare file chunk existence query")?;
        stmt.query_row([file_path], |row| row.get(0))
            .context("failed to query file chunk existence")
    }

    /// Get all chunks for a given file path.
    pub fn get_chunks_by_file(&self, file_path: &str) -> Result<Vec<Chunk>> {
        let mut stmt = self
            .conn
            .prepare_cached(
                "SELECT id, file_path, line_start, line_end, content, language,
                        symbol_type, symbol_name, part_index
                 FROM chunks WHERE file_path = ?1
                 ORDER BY line_start",
            )
            .context("failed to prepare file chunks query")?;

        let rows = stmt
            .query_map(params![file_path], row_to_chunk)
            .context("failed to query chunks by file")?;

        collect_rows(rows)
    }

    /// Per-file chunk aggregates for every file in the index in one grouped scan,
    /// never fetching chunk content.
    pub fn all_file_chunk_summaries(&self) -> Result<HashMap<String, FileChunkSummary>> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT file_path, COUNT(*), MAX(line_end), MIN(language)
                 FROM chunks
                 GROUP BY file_path",
            )
            .context("failed to prepare all file chunk summaries query")?;
        let rows = stmt
            .query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    FileChunkSummary {
                        chunk_count: row.get::<_, i64>(1)? as u64,
                        max_line_end: row.get(2)?,
                        language: row.get(3)?,
                    },
                ))
            })
            .context("failed to query all file chunk summaries")?;
        let mut summaries = HashMap::new();
        for row in rows {
            let (file_path, summary) = row.context("failed to read file chunk summary row")?;
            summaries.insert(file_path, summary);
        }
        Ok(summaries)
    }

    /// Per-file chunk aggregates for many files in one grouped query per
    /// batch, never fetching chunk content.
    ///
    /// Files with no chunk rows are absent from the map.
    pub fn file_chunk_summaries(
        &self,
        file_paths: &[String],
    ) -> Result<HashMap<String, FileChunkSummary>> {
        let mut summaries = HashMap::with_capacity(file_paths.len());
        for batch in file_paths.chunks(SQL_PARAMETER_BATCH) {
            let placeholders = sql_placeholders(batch.len());
            let sql = format!(
                "SELECT file_path, COUNT(*), MAX(line_end), MIN(language)
                 FROM chunks WHERE file_path IN ({placeholders})
                 GROUP BY file_path"
            );
            let mut stmt = self
                .conn
                .prepare(&sql)
                .context("failed to prepare file chunk summaries query")?;
            let rows = stmt
                .query_map(rusqlite::params_from_iter(batch.iter()), |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        FileChunkSummary {
                            chunk_count: row.get::<_, i64>(1)? as u64,
                            max_line_end: row.get(2)?,
                            language: row.get(3)?,
                        },
                    ))
                })
                .context("failed to query file chunk summaries")?;
            for (file_path, summary) in collect_rows(rows)? {
                summaries.insert(file_path, summary);
            }
        }
        Ok(summaries)
    }

    /// Symbol-type totals across a set of files, aggregated in SQL.
    pub fn symbol_type_counts(&self, file_paths: &[String]) -> Result<Vec<(String, u64)>> {
        let mut totals: HashMap<String, u64> = HashMap::new();
        for batch in file_paths.chunks(SQL_PARAMETER_BATCH) {
            let placeholders = sql_placeholders(batch.len());
            let sql = format!(
                "SELECT symbol_type, COUNT(*) FROM chunks
                 WHERE file_path IN ({placeholders}) AND symbol_type IS NOT NULL
                 GROUP BY symbol_type"
            );
            let mut stmt = self
                .conn
                .prepare(&sql)
                .context("failed to prepare symbol type counts query")?;
            let rows = stmt
                .query_map(rusqlite::params_from_iter(batch.iter()), |row| {
                    Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)? as u64))
                })
                .context("failed to query symbol type counts")?;
            for (symbol_type, count) in collect_rows(rows)? {
                *totals.entry(symbol_type).or_default() += count;
            }
        }
        Ok(totals.into_iter().collect())
    }

    /// Get all chunks whose symbol name matches exactly (case-insensitive).
    pub fn get_chunks_by_symbol_name(&self, symbol_name: &str) -> Result<Vec<Chunk>> {
        let mut stmt = self
            .conn
            .prepare_cached(SQL_CHUNKS_BY_SYMBOL_NAME)
            .context("failed to prepare symbol chunks query")?;

        let rows = stmt
            .query_map(params![symbol_name], row_to_chunk)
            .context("failed to query chunks by symbol name")?;

        collect_rows(rows)
    }

    /// Get all chunks whose symbol name matches exactly (case-sensitive).
    pub fn get_chunks_by_symbol_name_case_sensitive(
        &self,
        symbol_name: &str,
    ) -> Result<Vec<Chunk>> {
        let mut stmt = self
            .conn
            .prepare_cached(
                "SELECT id, file_path, line_start, line_end, content, language,
                        symbol_type, symbol_name, part_index
                 FROM chunks
                 WHERE symbol_name = ?1
                 ORDER BY file_path, line_start",
            )
            .context("failed to prepare case-sensitive symbol chunks query")?;

        let rows = stmt
            .query_map(params![symbol_name], row_to_chunk)
            .context("failed to query chunks by symbol name (case-sensitive)")?;

        collect_rows(rows)
    }

    /// Count total chunks in the store.
    pub fn chunk_count(&self) -> Result<u64> {
        let count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM chunks", [], |row| row.get(0))
            .context("failed to count chunks")?;
        Ok(count as u64)
    }

    /// Whether any chunk matches the given filters (cheap existence check for true-negative suppression).
    ///
    /// Used to distinguish a filtered query that legitimately matches zero chunks index-wide
    /// (true negative, no diagnostic) from one that was truncated and then filtered to fewer than requested
    /// (possible loss, diagnostic required). Pre-filters by distinct `(file_path, language)` and pushes
    /// `language`/`symbol_type` predicates into SQL so chunk `content` is only read when `scope` or
    /// `include_generated` requires content classification.
    pub fn has_filter_matches(&self, filters: &crate::types::SearchFilters) -> Result<bool> {
        if filters.is_empty() {
            return Ok(false);
        }

        let needs_content = filters.scope.is_some() || filters.include_generated == Some(false);
        let has_file_filter = filters.language.is_some()
            || !filters.path_glob.is_empty()
            || filters.exact_paths.is_some();

        // Narrow candidate files first without touching chunk content.
        // Note: `Language::Unknown` matches any persisted unknown/future language
        // string via `parse_language`, so only push SQL `lower(language) = ...`
        // for known languages.
        let can_push_lang_sql = filters
            .language
            .as_deref()
            .is_some_and(|lang| parse_language(lang) != crate::types::Language::Unknown);
        let matching_files: Option<Vec<String>> = if has_file_filter {
            let rows: Vec<(String, String)> = if can_push_lang_sql
                && let Some(ref lang) = filters.language
            {
                let mut stmt = self
                    .conn
                    .prepare(
                        "SELECT DISTINCT file_path, language FROM chunks WHERE lower(language) = lower(?1)",
                    )
                    .context("failed to prepare filtered file check")?;
                let mapped = stmt
                    .query_map([lang.as_str()], |row| {
                        Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
                    })
                    .context("failed to query filtered files")?;
                collect_rows(mapped)?
            } else {
                let mut stmt = self
                    .conn
                    .prepare("SELECT DISTINCT file_path, language FROM chunks")
                    .context("failed to prepare distinct file check")?;
                let mapped = stmt
                    .query_map([], |row| {
                        Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
                    })
                    .context("failed to query distinct files")?;
                collect_rows(mapped)?
            };

            let mut matched = Vec::new();
            for (file_path, lang_str) in rows {
                if filters.matches_file(&file_path, parse_language(&lang_str)) {
                    if filters.symbol_type.is_none() && !needs_content {
                        return Ok(true);
                    }
                    matched.push(file_path);
                }
            }
            if matched.is_empty() {
                return Ok(false);
            }
            matched.sort();
            matched.dedup();
            Some(matched)
        } else {
            None
        };

        // Precompute SQL predicate for symbol_type (function/method are equivalent).
        // `block` is the fallback for unknown persisted symbol kinds in `parse_symbol_type`,
        // so skip the raw SQL shortcut when `block` is requested or when a mixed-language
        // file needs `parse_language` checking alongside `symbol_type`.
        let symbol_types: Option<Vec<String>> = match filters.symbol_type.as_deref() {
            None => None,
            Some(requested) => {
                let lower = requested.to_ascii_lowercase();
                match lower.as_str() {
                    "block" => None,
                    "function" | "method" => {
                        Some(vec!["function".to_string(), "method".to_string()])
                    }
                    "class" | "struct" | "enum" | "trait" | "interface" | "module" | "impl"
                    | "type_alias" | "typealias" | "constant" | "const" | "static" | "variable"
                    | "field" | "property" | "namespace" | "record" => Some(vec![lower]),
                    _ => return Ok(false),
                }
            }
        };

        // Fast path when neither scope nor include_generated is active and all
        // active predicates can be evaluated accurately in SQL.
        if !needs_content
            && (filters.symbol_type.is_none() || symbol_types.is_some())
            && (filters.language.is_none() || can_push_lang_sql)
        {
            let Some(ref sym_types) = symbol_types else {
                // Only reached if no file filter and no symbol_type and no content filter (is_empty handled above).
                return Ok(self.chunk_count()? > 0);
            };
            let sym_clause = if sym_types.len() == 2 {
                "lower(symbol_type) IN (?1, ?2)"
            } else {
                "lower(symbol_type) = ?1"
            };
            return match matching_files {
                None => {
                    let sql = format!("SELECT EXISTS(SELECT 1 FROM chunks WHERE {sym_clause})");
                    let exists: bool = if sym_types.len() == 2 {
                        self.conn
                            .query_row(&sql, params![sym_types[0], sym_types[1]], |row| row.get(0))
                    } else {
                        self.conn
                            .query_row(&sql, params![sym_types[0]], |row| row.get(0))
                    }
                    .context("failed to check symbol type filter match")?;
                    Ok(exists)
                }
                Some(ref files) => {
                    let lang_str = filters.language.as_deref().map(str::to_string);
                    let extra_params = sym_types.len() + usize::from(lang_str.is_some());
                    for batch in files.chunks(SQL_PARAMETER_BATCH.saturating_sub(extra_params)) {
                        let placeholders = sql_placeholders(batch.len());
                        let sql = if lang_str.is_some() {
                            format!(
                                "SELECT EXISTS(SELECT 1 FROM chunks WHERE lower(symbol_type) IN ({}) AND lower(language) = lower(?) AND file_path IN ({placeholders}))",
                                sql_placeholders(sym_types.len())
                            )
                        } else {
                            format!(
                                "SELECT EXISTS(SELECT 1 FROM chunks WHERE lower(symbol_type) IN ({}) AND file_path IN ({placeholders}))",
                                sql_placeholders(sym_types.len())
                            )
                        };
                        let mut stmt = self
                            .conn
                            .prepare(&sql)
                            .context("failed to prepare file+symbol filter match check")?;
                        let params_iter =
                            sym_types.iter().chain(lang_str.iter()).chain(batch.iter());
                        let exists: bool = stmt
                            .query_row(rusqlite::params_from_iter(params_iter), |row| row.get(0))
                            .context("failed to query file+symbol filter match check")?;
                        if exists {
                            return Ok(true);
                        }
                    }
                    Ok(false)
                }
            };
        }

        // Content-sensitive path (`scope` or `include_generated`): scan only candidate files.
        let check_row = |file_path: String,
                         lang_str: String,
                         sym_str: Option<String>,
                         content: String|
         -> bool {
            let language = parse_language(&lang_str);
            let symbol_type = sym_str.as_deref().map(parse_symbol_type);
            let probe = crate::types::SearchResult {
                file_path,
                line_start: 1,
                line_end: 1,
                content,
                language,
                score: 0.0,
                symbol_name: None,
                symbol_type,
                part_index: None,
            };
            filters.matches(&probe)
        };

        match matching_files {
            Some(ref files) => {
                for batch in files.chunks(SQL_PARAMETER_BATCH.saturating_sub(2)) {
                    let placeholders = sql_placeholders(batch.len());
                    let sql = if let Some(ref sym_types) = symbol_types {
                        format!(
                            "SELECT file_path, language, symbol_type, content FROM chunks \
                             WHERE lower(symbol_type) IN ({}) AND file_path IN ({placeholders})",
                            sql_placeholders(sym_types.len())
                        )
                    } else {
                        format!(
                            "SELECT file_path, language, symbol_type, content FROM chunks \
                             WHERE file_path IN ({placeholders})"
                        )
                    };
                    let mut stmt = self
                        .conn
                        .prepare(&sql)
                        .context("failed to prepare scoped filter match check")?;
                    let sym_slice: &[String] = symbol_types.as_deref().unwrap_or(&[]);
                    let rows = stmt
                        .query_map(
                            rusqlite::params_from_iter(sym_slice.iter().chain(batch.iter())),
                            |row| {
                                Ok((
                                    row.get::<_, String>(0)?,
                                    row.get::<_, String>(1)?,
                                    row.get::<_, Option<String>>(2)?,
                                    row.get::<_, String>(3)?,
                                ))
                            },
                        )
                        .context("failed to query scoped filter match check")?;
                    for row in rows {
                        let (file_path, lang_str, sym_str, content) =
                            row.context("failed to read filter match row")?;
                        if check_row(file_path, lang_str, sym_str, content) {
                            return Ok(true);
                        }
                    }
                }
                Ok(false)
            }
            None => {
                let (sql, sym_slice): (String, &[String]) = if let Some(ref sym_types) =
                    symbol_types
                {
                    (
                        format!(
                            "SELECT file_path, language, symbol_type, content FROM chunks \
                             WHERE lower(symbol_type) IN ({})",
                            sql_placeholders(sym_types.len())
                        ),
                        sym_types.as_slice(),
                    )
                } else {
                    (
                        "SELECT file_path, language, symbol_type, content FROM chunks".to_string(),
                        &[],
                    )
                };
                let mut stmt = self
                    .conn
                    .prepare(&sql)
                    .context("failed to prepare filter match check")?;
                let rows = stmt
                    .query_map(rusqlite::params_from_iter(sym_slice.iter()), |row| {
                        Ok((
                            row.get::<_, String>(0)?,
                            row.get::<_, String>(1)?,
                            row.get::<_, Option<String>>(2)?,
                            row.get::<_, String>(3)?,
                        ))
                    })
                    .context("failed to query filter match check")?;
                for row in rows {
                    let (file_path, lang_str, sym_str, content) =
                        row.context("failed to read filter match row")?;
                    if check_row(file_path, lang_str, sym_str, content) {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
        }
    }

    /// Batch incremental cleanup after dirty hashes are durable. Prepared
    /// paths retain their dirty hashes until every replacement store succeeds;
    /// deleted paths can forget theirs once vector and BM25 cleanup succeeds.
    pub(crate) fn cleanup_files(
        &self,
        touched_paths: &[&str],
        chunk_paths: &[&str],
        deleted_paths: &[String],
    ) -> Result<()> {
        self.in_transaction(|store| {
            for sql in [
                "DELETE FROM [references] WHERE file_path = ?1",
                "DELETE FROM type_relations WHERE file_path = ?1",
                "DELETE FROM file_index_state WHERE file_path = ?1",
            ] {
                let mut stmt = store.conn.prepare_cached(sql)?;
                for path in touched_paths {
                    stmt.execute([path])
                        .with_context(|| format!("failed to clean parse data for {path}"))?;
                }
            }
            let mut chunks = store
                .conn
                .prepare_cached("DELETE FROM chunks WHERE file_path = ?1")?;
            for path in chunk_paths {
                chunks.execute([path])?;
            }
            let mut hashes = store
                .conn
                .prepare_cached("DELETE FROM file_hashes WHERE file_path = ?1")?;
            for path in deleted_paths {
                hashes.execute([path])?;
            }
            Ok(())
        })
    }

    /// Delete all chunks associated with a file path.
    pub fn delete_chunks_by_file(&self, file_path: &str) -> Result<u64> {
        let deleted = self
            .conn
            .execute(
                "DELETE FROM chunks WHERE file_path = ?1",
                params![file_path],
            )
            .context("failed to delete chunks by file")?;
        Ok(deleted as u64)
    }

    /// Clear all data from the store atomically.
    pub fn clear(&self) -> Result<()> {
        let tx = self
            .conn
            .unchecked_transaction()
            .context("failed to begin metadata clear transaction")?;
        tx.execute_batch(
            "DELETE FROM chunks;
             DELETE FROM file_hashes;
             DELETE FROM file_index_state;
             DELETE FROM index_metadata;
             DELETE FROM [references];
             DELETE FROM type_relations;",
        )
        .context("failed to clear metadata store")?;
        tx.commit().context("failed to commit metadata clear")?;
        Ok(())
    }

    /// Insert or replace a batch of file states.
    pub fn insert_file_states(&self, states: &[FileIndexState]) -> Result<()> {
        self.in_transaction(|store| {
            let mut stmt = store
                .conn
                .prepare_cached(
                    "INSERT OR REPLACE INTO file_index_state
                     (file_path, language, status, tree_has_error, tier0_fallback, chunk_count)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                )
                .context("failed to prepare file state insert")?;

            for state in states {
                stmt.execute(params![
                    state.file_path,
                    state.language,
                    state.status.as_str(),
                    state.tree_has_error,
                    state.tier0_fallback,
                    state.chunk_count as i64,
                ])
                .with_context(|| format!("failed to insert file state: {}", state.file_path))?;
            }
            Ok(())
        })
    }

    /// Delete file state for a path.
    pub fn delete_file_state(&self, file_path: &str) -> Result<()> {
        self.conn
            .execute(
                "DELETE FROM file_index_state WHERE file_path = ?1",
                params![file_path],
            )
            .context("failed to delete file state")?;
        Ok(())
    }

    /// Store a key-value pair in index_metadata.
    pub fn set_index_meta(&self, key: &str, value: &str) -> Result<()> {
        self.conn
            .execute(
                "INSERT OR REPLACE INTO index_metadata (key, value) VALUES (?1, ?2)",
                params![key, value],
            )
            .context("failed to set index metadata")?;
        Ok(())
    }

    /// Retrieve a key's value from index_metadata.
    pub fn get_index_meta(&self, key: &str) -> Result<Option<String>> {
        let mut stmt = self
            .conn
            .prepare_cached("SELECT value FROM index_metadata WHERE key = ?1")
            .context("failed to prepare index metadata lookup")?;
        let result: Option<String> = stmt
            .query_row(params![key], |row| row.get(0))
            .optional()
            .context("failed to get index metadata")?;
        Ok(result)
    }

    /// Store a file content hash for incremental indexing.
    pub fn set_file_hash(&self, file_path: &str, hash: &str) -> Result<()> {
        self.set_file_hashes_batch_borrowed(&[(file_path, hash)])
    }

    /// Get the stored content hash for a file.
    pub fn get_file_hash(&self, file_path: &str) -> Result<Option<String>> {
        let mut stmt = self
            .conn
            .prepare_cached("SELECT content_hash FROM file_hashes WHERE file_path = ?1")
            .context("failed to prepare file hash lookup")?;
        let result: Option<String> = stmt
            .query_row(params![file_path], |row| row.get(0))
            .optional()
            .context("failed to get file hash")?;
        Ok(result)
    }

    /// Delete a file hash entry.
    pub fn delete_file_hash(&self, file_path: &str) -> Result<()> {
        self.conn
            .execute(
                "DELETE FROM file_hashes WHERE file_path = ?1",
                params![file_path],
            )
            .context("failed to delete file hash")?;
        Ok(())
    }

    /// Get all tracked files, including parse failures that produced no chunks.
    pub fn tracked_files(&self) -> Result<Vec<String>> {
        let mut stmt = self
            .conn
            .prepare("SELECT file_path FROM file_hashes ORDER BY file_path")
            .context("failed to prepare tracked files query")?;
        let rows = stmt
            .query_map([], |row| row.get(0))
            .context("failed to query tracked files")?;
        collect_rows(rows)
    }

    /// Get `.h` paths whose indexed language is C++ (recovered headers).
    pub(crate) fn indexed_cpp_headers(&self) -> Result<Vec<String>> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT file_path FROM file_index_state
                 WHERE language = 'cpp' AND lower(file_path) LIKE '%.h'",
            )
            .context("failed to prepare indexed C++ headers query")?;
        let rows = stmt
            .query_map([], |row| row.get(0))
            .context("failed to query indexed C++ headers")?;
        collect_rows(rows)
    }

    /// Get all persisted file states.
    pub fn file_states(&self) -> Result<Vec<FileIndexState>> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT file_path, language, status, tree_has_error, tier0_fallback, chunk_count
                 FROM file_index_state
                 ORDER BY file_path",
            )
            .context("failed to prepare file states query")?;
        let rows = stmt
            .query_map([], |row| {
                let status: String = row.get(2)?;
                Ok(FileIndexState {
                    file_path: row.get(0)?,
                    language: row.get(1)?,
                    status: FileIndexStatus::from_db(&status).map_err(|err| {
                        rusqlite::Error::FromSqlConversionFailure(
                            2,
                            rusqlite::types::Type::Text,
                            Box::new(err),
                        )
                    })?,
                    tree_has_error: row.get(3)?,
                    tier0_fallback: row.get(4)?,
                    chunk_count: row.get::<_, i64>(5)? as u64,
                })
            })
            .context("failed to query file states")?;

        collect_rows(rows)
    }

    // ── Reference (call graph) operations ──────────────────────────

    /// Store content hashes for many files in a single transaction.
    ///
    /// Equivalent to calling [`Self::set_file_hash`] once per file, but
    /// issues one commit for the whole batch instead of one per file.
    pub fn set_file_hashes_batch(&self, hashes: &[(String, String)]) -> Result<()> {
        if hashes.is_empty() {
            return Ok(());
        }

        let borrowed: Vec<(&str, &str)> = hashes
            .iter()
            .map(|(file_path, hash)| (file_path.as_str(), hash.as_str()))
            .collect();
        self.set_file_hashes_batch_borrowed(&borrowed)
    }

    pub(crate) fn set_file_hashes_batch_borrowed(&self, hashes: &[(&str, &str)]) -> Result<()> {
        let stamped: Vec<_> = hashes
            .iter()
            .map(|&(path, hash)| (path, hash, None))
            .collect();
        self.set_file_hashes_with_stamps(&stamped)
    }

    pub(crate) fn set_file_hashes_with_stamps(
        &self,
        hashes: &[(&str, &str, Option<&str>)],
    ) -> Result<()> {
        if hashes.is_empty() {
            return Ok(());
        }

        self.in_transaction(|store| {
            let mut stmt = store
                .conn
                .prepare_cached(
                    "INSERT OR REPLACE INTO file_hashes (file_path, content_hash, file_stamp)
                     VALUES (?1, ?2, ?3)",
                )
                .context("failed to prepare batch file hash insert")?;
            for (file_path, hash, stamp) in hashes {
                stmt.execute(params![file_path, hash, stamp])
                    .with_context(|| format!("failed to set file hash: {file_path}"))?;
            }
            Ok(())
        })
    }

    fn ensure_file_stamp_column(&self) -> Result<()> {
        if !self.column_exists("file_hashes", "file_stamp")? {
            self.conn
                .execute_batch("ALTER TABLE file_hashes ADD COLUMN file_stamp TEXT;")
                .context("failed to add file_stamp column to file_hashes table")?;
        }
        Ok(())
    }

    /// One read for all tracked files; old read-only indexes need no migration.
    pub(crate) fn file_fingerprints(&self) -> Result<HashMap<String, FileFingerprint>> {
        let stamp = if self.column_exists("file_hashes", "file_stamp")? {
            "file_stamp"
        } else {
            "NULL"
        };
        let mut stmt = self.conn.prepare(&format!(
            "SELECT file_path, content_hash, {stamp} FROM file_hashes"
        ))?;
        let rows = stmt.query_map([], |row| {
            Ok((
                row.get(0)?,
                FileFingerprint {
                    content_hash: row.get(1)?,
                    file_stamp: row.get(2)?,
                },
            ))
        })?;
        rows.collect::<rusqlite::Result<_>>()
            .context("failed to load file fingerprints")
    }

    pub(crate) fn backfill_file_stamps(&self, stamps: &[StampedFileHash]) -> Result<()> {
        if stamps.is_empty() {
            return Ok(());
        }
        self.in_transaction(|store| {
            let mut stmt = store.conn.prepare_cached(
                "UPDATE file_hashes SET file_stamp=?3 WHERE file_path=?1 AND content_hash=?2",
            )?;
            for (path, hash, stamp) in stamps {
                stmt.execute(params![path, hash, stamp])?;
            }
            Ok(())
        })
    }

    /// Freshness must never wait for an index writer or require writable metadata.
    /// A writable index from an older release gains the column here, so plain
    /// searches start certifying files without a rebuild or `vera update`.
    pub(crate) fn try_backfill_file_stamps(
        path: &std::path::Path,
        stamps: &[StampedFileHash],
    ) -> Result<()> {
        if stamps.is_empty() {
            return Ok(());
        }
        let conn = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_WRITE)?;
        conn.busy_timeout(std::time::Duration::ZERO)?;
        conn.execute_batch("PRAGMA synchronous=NORMAL;")?;
        let store = Self {
            conn,
            #[cfg(test)]
            hydration_count: std::cell::Cell::new(0),
        };
        store.ensure_file_stamp_column()?;
        store.backfill_file_stamps(stamps)
    }

    /// Store call-site references and type relations for many files in a
    /// single transaction.
    ///
    /// Issues one commit for the whole batch instead of up to two per file.
    pub fn insert_parse_artifacts_batch(
        &self,
        file_refs: &[(String, Vec<crate::parsing::references::RawReference>)],
        file_type_relations: &[(String, Vec<RawTypeRelation>)],
    ) -> Result<()> {
        if file_refs.is_empty() && file_type_relations.is_empty() {
            return Ok(());
        }

        let borrowed_refs: Vec<(&str, &[crate::parsing::references::RawReference])> = file_refs
            .iter()
            .map(|(file_path, refs)| (file_path.as_str(), refs.as_slice()))
            .collect();
        let borrowed_relations: Vec<(&str, &[RawTypeRelation])> = file_type_relations
            .iter()
            .map(|(file_path, relations)| (file_path.as_str(), relations.as_slice()))
            .collect();
        self.insert_parse_artifacts_batch_borrowed(&borrowed_refs, &borrowed_relations)
    }

    pub(crate) fn insert_parse_artifacts_batch_borrowed(
        &self,
        file_refs: &[(&str, &[crate::parsing::references::RawReference])],
        file_type_relations: &[(&str, &[RawTypeRelation])],
    ) -> Result<()> {
        if file_refs.is_empty() && file_type_relations.is_empty() {
            return Ok(());
        }

        self.in_transaction(|store| {
            let mut ref_stmt = store
                .conn
                .prepare_cached(
                    "INSERT INTO [references] (file_path, line, callee, caller, qualifier)
                     VALUES (?1, ?2, ?3, ?4, ?5)",
                )
                .context("failed to prepare batch reference insert")?;
            for &(file_path, refs) in file_refs {
                for r in refs {
                    ref_stmt
                        .execute(params![file_path, r.line, r.callee, r.caller, r.qualifier])
                        .with_context(|| format!("failed to insert reference for {file_path}"))?;
                }
            }

            let mut relation_stmt = store
                .conn
                .prepare_cached(
                    "INSERT INTO type_relations (file_path, line, owner, target, kind)
                     VALUES (?1, ?2, ?3, ?4, ?5)",
                )
                .context("failed to prepare batch type relation insert")?;
            for &(file_path, relations) in file_type_relations {
                for relation in relations {
                    relation_stmt
                        .execute(params![
                            file_path,
                            relation.line,
                            relation.owner,
                            relation.target,
                            relation.kind.as_str(),
                        ])
                        .with_context(|| {
                            format!("failed to insert type relation for {file_path}")
                        })?;
                }
            }
            Ok(())
        })
    }

    /// Delete all references for a given file.
    pub fn delete_references_by_file(&self, file_path: &str) -> Result<()> {
        self.conn
            .execute(
                "DELETE FROM [references] WHERE file_path = ?1",
                params![file_path],
            )
            .context("failed to delete references by file")?;
        Ok(())
    }

    /// Delete all explicit type relations for a given file.
    pub fn delete_type_relations_by_file(&self, file_path: &str) -> Result<()> {
        self.conn
            .execute(
                "DELETE FROM type_relations WHERE file_path = ?1",
                params![file_path],
            )
            .context("failed to delete type relations by file")?;
        Ok(())
    }

    /// Find all call sites that reference a given symbol name.
    fn column_exists(&self, table: &str, column: &str) -> Result<bool> {
        let mut stmt = self
            .conn
            .prepare(&format!("PRAGMA table_info([{table}])"))
            .with_context(|| format!("failed to inspect {table} columns"))?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            if row.get::<_, String>(1)? == column {
                return Ok(true);
            }
        }
        Ok(false)
    }

    pub fn find_callers(&self, symbol_name: &str) -> Result<Vec<CallerRef>> {
        self.find_callers_through(symbol_name, None)
    }

    /// Find callers, optionally limited to calls made through `qualifier`
    /// (the receiver in `receiver.symbol()`).
    pub fn find_callers_through(
        &self,
        symbol_name: &str,
        qualifier: Option<&str>,
    ) -> Result<Vec<CallerRef>> {
        let read = |row: &rusqlite::Row<'_>| {
            Ok(CallerRef {
                file_path: row.get(0)?,
                line: row.get(1)?,
                caller: row.get(2)?,
            })
        };
        match qualifier {
            Some(qualifier) => {
                let mut stmt = self
                    .conn
                    .prepare_cached(SQL_FIND_CALLERS_BY_QUALIFIER)
                    .context("failed to prepare receiver-filtered callers query")?;
                let rows = stmt
                    .query_map(params![symbol_name, qualifier], read)
                    .context("failed to query callers")?;
                collect_rows(rows)
            }
            None => {
                let mut stmt = self
                    .conn
                    .prepare_cached(SQL_FIND_CALLERS)
                    .context("failed to prepare callers query")?;
                let rows = stmt
                    .query_map(params![symbol_name], read)
                    .context("failed to query callers")?;
                collect_rows(rows)
            }
        }
    }

    /// Receivers that calls to `symbol_name` are made through, most frequent
    /// first. Two definitions sharing a name usually show up here as two
    /// receivers, which is what makes the ambiguity visible to a caller.
    pub fn caller_qualifiers(&self, symbol_name: &str) -> Result<Vec<(String, usize)>> {
        let mut stmt = self
            .conn
            .prepare_cached(
                "SELECT MIN(qualifier), COUNT(*) FROM [references]
                 WHERE lower(callee) = lower(?1) AND qualifier IS NOT NULL
                 GROUP BY lower(qualifier)
                 ORDER BY COUNT(*) DESC, MIN(qualifier)",
            )
            .context("failed to prepare receiver summary query")?;
        let rows = stmt
            .query_map(params![symbol_name], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)? as usize))
            })
            .context("failed to query receivers")?;
        collect_rows(rows)
    }

    /// Find explicit type relations that point at a given target symbol.
    pub fn find_type_relations(&self, symbol_name: &str) -> Result<Vec<TypeRelationRef>> {
        let mut stmt = self
            .conn
            .prepare_cached(SQL_FIND_TYPE_RELATIONS)
            .context("failed to prepare type relation query")?;
        let rows = stmt
            .query_map(params![symbol_name], |row| {
                Ok(TypeRelationRef {
                    file_path: row.get(0)?,
                    line: row.get(1)?,
                    owner: row.get(2)?,
                    target: row.get(3)?,
                    kind: TypeRelationKind::parse(&row.get::<_, String>(4)?).ok_or_else(|| {
                        rusqlite::Error::InvalidColumnType(
                            4,
                            "kind".to_string(),
                            rusqlite::types::Type::Text,
                        )
                    })?,
                })
            })
            .context("failed to query type relations")?;
        collect_rows(rows)
    }

    /// Find all symbols called by a given symbol name.
    pub fn find_callees(&self, symbol_name: &str) -> Result<Vec<CalleeRef>> {
        let mut stmt = self
            .conn
            .prepare_cached(SQL_FIND_CALLEES)
            .context("failed to prepare callees query")?;
        let rows = stmt
            .query_map(params![symbol_name], |row| {
                Ok(CalleeRef {
                    file_path: row.get(0)?,
                    line: row.get(1)?,
                    callee: row.get(2)?,
                })
            })
            .context("failed to query callees")?;
        collect_rows(rows)
    }

    /// Find defined symbols that have zero callers (potential dead code).
    ///
    /// Returns symbol names and their definition locations. Excludes common
    /// entry points (main, test functions, etc.).
    pub fn find_dead_symbols(&self) -> Result<Vec<DeadSymbol>> {
        let mut stmt = self
            .conn
            .prepare(SQL_FIND_DEAD_SYMBOLS)
            .context("failed to prepare dead symbols query")?;
        let rows = stmt
            .query_map([], |row| {
                let symbol = DeadSymbol {
                    symbol_name: row.get(0)?,
                    file_path: row.get(1)?,
                    line: row.get(2)?,
                    symbol_type: row.get(3)?,
                };
                Ok((symbol, row.get::<_, String>(4)?))
            })
            .context("failed to query dead symbols")?;
        let symbols = collect_rows(rows)?;
        let mut stmt = self
            .conn
            .prepare(SQL_CPP_CONSTRUCTORS)
            .context("failed to prepare constructors query")?;
        let rows = stmt
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
            .context("failed to query constructors")?;
        let constructors: std::collections::HashSet<(String, String)> =
            collect_rows(rows)?.into_iter().collect();
        Ok(symbols
            .into_iter()
            .filter(|(symbol, language)| is_called_by_name(&symbol.symbol_name, language))
            .map(|(symbol, _)| symbol)
            .filter(|symbol| {
                !constructors.contains(&(symbol.file_path.clone(), symbol.symbol_name.clone()))
            })
            .collect())
    }

    /// Get distinct file paths in the index.
    pub fn indexed_files(&self) -> Result<Vec<String>> {
        let mut stmt = self
            .conn
            .prepare("SELECT DISTINCT file_path FROM chunks ORDER BY file_path")
            .context("failed to prepare indexed files query")?;
        let rows = stmt
            .query_map([], |row| row.get(0))
            .context("failed to query indexed files")?;
        collect_rows(rows)
    }

    /// Every chunk id with the file it belongs to.
    pub fn chunk_ids_with_files(&self) -> Result<Vec<(String, String)>> {
        let mut stmt = self
            .conn
            .prepare("SELECT id, file_path FROM chunks")
            .context("failed to prepare chunk id query")?;
        let rows = stmt
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
            .context("failed to query chunk ids")?;
        collect_rows(rows)
    }

    /// Count distinct files in the index.
    pub fn file_count(&self) -> Result<u64> {
        let count: i64 = self
            .conn
            .query_row("SELECT COUNT(DISTINCT file_path) FROM chunks", [], |row| {
                row.get(0)
            })
            .context("failed to count files")?;
        Ok(count as u64)
    }

    fn query_count_pairs(
        &self,
        sql: &str,
        params: impl rusqlite::Params,
        label: &str,
    ) -> Result<Vec<(String, u64)>> {
        let mut stmt = self
            .conn
            .prepare(sql)
            .with_context(|| format!("failed to prepare {label} query"))?;
        let rows = stmt
            .query_map(params, |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)? as u64))
            })
            .with_context(|| format!("failed to query {label}"))?;
        collect_rows(rows)
    }

    /// Get language breakdown (language -> chunk count).
    pub fn language_stats(&self) -> Result<Vec<(String, u64)>> {
        self.query_count_pairs(
            "SELECT language, COUNT(*) FROM chunks
             GROUP BY language ORDER BY COUNT(*) DESC",
            [],
            "language stats",
        )
    }

    /// Get language breakdown by file count (language -> file count).
    pub fn language_file_counts(&self) -> Result<Vec<(String, u64)>> {
        self.query_count_pairs(
            "SELECT language, COUNT(DISTINCT file_path) FROM chunks
             GROUP BY language ORDER BY COUNT(DISTINCT file_path) DESC",
            [],
            "language file counts",
        )
    }

    /// Collect persisted index health metrics from file-level states in a single scan.
    pub fn index_health(&self) -> Result<IndexHealth> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT
                    language,
                    SUM(CASE WHEN status = 'indexed' THEN 1 ELSE 0 END),
                    SUM(CASE WHEN status = 'indexed' AND tree_has_error = 1 THEN 1 ELSE 0 END),
                    SUM(CASE WHEN status = 'indexed' AND tier0_fallback = 1 THEN 1 ELSE 0 END),
                    SUM(CASE WHEN status = 'parse_error' THEN 1 ELSE 0 END)
                 FROM file_index_state
                 GROUP BY language
                 ORDER BY (SUM(CASE WHEN status = 'indexed' THEN 1 ELSE 0 END) +
                           SUM(CASE WHEN status = 'parse_error' THEN 1 ELSE 0 END)) DESC,
                          language ASC",
            )
            .context("failed to prepare index health query")?;
        let rows = stmt
            .query_map([], |row| {
                Ok(LanguageHealthStat {
                    language: row.get(0)?,
                    files_indexed: row.get::<_, i64>(1)? as u64,
                    files_with_tree_sitter_errors: row.get::<_, i64>(2)? as u64,
                    files_using_tier0_fallback: row.get::<_, i64>(3)? as u64,
                    files_with_parse_failures: row.get::<_, i64>(4)? as u64,
                })
            })
            .context("failed to execute index health query")?;

        let by_language = collect_rows(rows)?;
        let mut health = IndexHealth {
            by_language,
            ..Default::default()
        };
        for lang in &health.by_language {
            health.files_indexed += lang.files_indexed;
            health.files_with_tree_sitter_errors += lang.files_with_tree_sitter_errors;
            health.files_using_tier0_fallback += lang.files_using_tier0_fallback;
            health.files_with_parse_failures += lang.files_with_parse_failures;
        }
        Ok(health)
    }

    /// Get top-level directories with file counts.
    pub fn top_directories(&self, limit: usize) -> Result<Vec<(String, u64)>> {
        self.query_count_pairs(
            "SELECT
                CASE
                    WHEN instr(file_path, '/') > 0
                    THEN substr(file_path, 1, instr(file_path, '/') - 1)
                    ELSE '.'
                END AS dir,
                COUNT(DISTINCT file_path)
             FROM chunks
             GROUP BY dir
             ORDER BY COUNT(DISTINCT file_path) DESC
             LIMIT ?1",
            params![limit as i64],
            "top directories",
        )
    }

    /// Get total lines of code across all chunks.
    pub fn total_lines(&self) -> Result<u64> {
        let count: i64 = self
            .conn
            .query_row(
                "SELECT COALESCE(SUM(line_end - line_start + 1), 0) FROM chunks",
                [],
                |row| row.get(0),
            )
            .context("failed to count total lines")?;
        Ok(count as u64)
    }

    /// Get symbol type breakdown (symbol_type -> count).
    pub fn symbol_type_stats(&self) -> Result<Vec<(String, u64)>> {
        self.query_count_pairs(
            "SELECT symbol_type, COUNT(*) FROM chunks
             WHERE symbol_type IS NOT NULL
             GROUP BY symbol_type ORDER BY COUNT(*) DESC",
            [],
            "symbol type stats",
        )
    }

    /// Get files with the most chunks (hotspots).
    pub fn hotspot_files(&self, limit: usize) -> Result<Vec<(String, u64)>> {
        self.query_count_pairs(
            "SELECT file_path, COUNT(*) FROM chunks
             GROUP BY file_path ORDER BY COUNT(*) DESC LIMIT ?1",
            params![limit as i64],
            "hotspot files",
        )
    }

    /// Find likely entry point files (main.*, index.*, app.*, etc.).
    pub fn entry_points(&self) -> Result<Vec<String>> {
        // Filter the distinct file set here rather than in SQL: nine
        // leading-wildcard LIKEs forced a scan of every chunk row, while this
        // is O(files) over paths SQLite already deduplicates.
        let files = self.indexed_files()?;
        Ok(files
            .into_iter()
            .filter(|file_path| is_entry_point_path(file_path))
            .collect())
    }
}

/// Convert a SQLite row into a Chunk.
fn row_to_chunk(row: &rusqlite::Row<'_>) -> rusqlite::Result<Chunk> {
    let id: String = row.get(0)?;
    let file_path: String = row.get(1)?;
    let line_start: u32 = row.get(2)?;
    let line_end: u32 = row.get(3)?;
    let content: String = row.get(4)?;
    let language_str: String = row.get(5)?;
    let symbol_type_str: Option<String> = row.get(6)?;
    let symbol_name: Option<String> = row.get(7)?;
    let part_index: Option<u32> = row.get::<_, Option<u32>>(8).unwrap_or(None);

    let language = parse_language(&language_str);
    let symbol_type = symbol_type_str.as_deref().map(parse_symbol_type);

    Ok(Chunk {
        id,
        file_path,
        line_start,
        line_end,
        content,
        language,
        symbol_type,
        symbol_name,
        part_index,
    })
}

/// Parse a language string back into the enum.
/// Delegates to `Language::from_str()` to stay in sync with the `Display` impl.
fn parse_language(s: &str) -> Language {
    match s.parse::<Language>() {
        Ok(language) => language,
        Err(_) => {
            warn_unknown_enum_value("language", s);
            Language::Unknown
        }
    }
}

/// Parse a symbol type string back into the enum.
fn parse_symbol_type(s: &str) -> SymbolType {
    match s {
        "function" => SymbolType::Function,
        "method" => SymbolType::Method,
        "class" => SymbolType::Class,
        "struct" => SymbolType::Struct,
        "enum" => SymbolType::Enum,
        "trait" => SymbolType::Trait,
        "interface" => SymbolType::Interface,
        "type_alias" => SymbolType::TypeAlias,
        "constant" => SymbolType::Constant,
        "variable" => SymbolType::Variable,
        "module" => SymbolType::Module,
        "block" => SymbolType::Block,
        other => {
            warn_unknown_enum_value("symbol type", other);
            SymbolType::Block
        }
    }
}

/// Warn once per process and enum kind about a persisted value that resolves
/// to no known variant. A newer binary can persist variants older readers
/// cannot represent, and coercion is then unavoidable, but it must be loud,
/// independently per kind: a broken `language` column must not mute a broken
/// `symbol_type` column. Repeat rows describe the same defect; warning on
/// each would flood the log over a large index.
fn warn_unknown_enum_value(kind: &'static str, value: &str) {
    static WARNED_KINDS: std::sync::OnceLock<std::sync::Mutex<HashMap<&'static str, String>>> =
        std::sync::OnceLock::new();
    let warned = WARNED_KINDS.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
    let Ok(mut warned) = warned.lock() else {
        return;
    };
    if warned.insert(kind, value.to_string()).is_none() {
        tracing::warn!(
            enum_kind = kind,
            value = value,
            "unknown persisted enum value; reporting the fallback variant"
        );
    }
}

/// Whether a path's final component names a conventional entry point file
/// (`main.rs`, `index.ts`, `app.py`, ...).
pub(crate) fn is_entry_point_path(file_path: &str) -> bool {
    let Some(file_name) = std::path::Path::new(file_path)
        .file_name()
        .and_then(|name| name.to_str())
    else {
        return false;
    };
    let Some((stem, _rest)) = file_name.split_once('.') else {
        return false;
    };
    matches!(stem, "main" | "index" | "app" | "lib" | "mod" | "server")
}

/// Collect fallible mapped rows into a Vec, attaching a read-failure context.
fn collect_rows<T>(
    rows: impl IntoIterator<Item = std::result::Result<T, rusqlite::Error>>,
) -> Result<Vec<T>> {
    rows.into_iter()
        .map(|row| row.context("failed to read row"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_chunks() -> Vec<Chunk> {
        vec![
            Chunk {
                id: "src/main.rs:0".to_string(),
                file_path: "src/main.rs".to_string(),
                line_start: 1,
                line_end: 5,
                content: "fn main() {\n    println!(\"hello\");\n}".to_string(),
                language: Language::Rust,
                symbol_type: Some(SymbolType::Function),
                symbol_name: Some("main".to_string()),
                part_index: None,
            },
            Chunk {
                id: "src/main.rs:1".to_string(),
                file_path: "src/main.rs".to_string(),
                line_start: 7,
                line_end: 12,
                content: "struct Config {\n    name: String,\n}".to_string(),
                language: Language::Rust,
                symbol_type: Some(SymbolType::Struct),
                symbol_name: Some("Config".to_string()),
                part_index: None,
            },
            Chunk {
                id: "src/lib.py:0".to_string(),
                file_path: "src/lib.py".to_string(),
                line_start: 1,
                line_end: 3,
                content: "def hello():\n    pass".to_string(),
                language: Language::Python,
                symbol_type: Some(SymbolType::Function),
                symbol_name: Some("hello".to_string()),
                part_index: None,
            },
        ]
    }

    #[test]
    fn insert_and_count() {
        let store = MetadataStore::open_in_memory().unwrap();
        let chunks = sample_chunks();
        store.insert_chunks(&chunks).unwrap();
        assert_eq!(store.chunk_count().unwrap(), 3);
    }

    /// The index expression has to match the query text exactly. If either
    /// side is edited without the other, SQLite silently falls back to a full
    /// scan and nothing fails — so assert on the plan, not just the results.
    #[test]
    fn case_insensitive_lookups_use_an_index_rather_than_scanning() {
        let store = MetadataStore::open_in_memory().unwrap();

        let plan_for = |sql: &str| -> String {
            let mut stmt = store
                .conn
                .prepare(&format!("EXPLAIN QUERY PLAN {sql}"))
                .unwrap();
            let rows: Vec<String> = stmt
                .query_map(params!["needle"], |row| row.get::<_, String>(3))
                .unwrap()
                .map(|r| r.unwrap())
                .collect();
            rows.join(" | ")
        };

        for (label, sql, expected_index) in [
            ("find_callers", SQL_FIND_CALLERS, "idx_refs_callee_lower"),
            ("find_callees", SQL_FIND_CALLEES, "idx_refs_caller_lower"),
            (
                "find_type_relations",
                SQL_FIND_TYPE_RELATIONS,
                "idx_type_relations_target_lower",
            ),
            (
                "get_chunks_by_symbol_name",
                SQL_CHUNKS_BY_SYMBOL_NAME,
                "idx_chunks_symbol_name_lower",
            ),
        ] {
            let plan = plan_for(sql);
            assert!(
                plan.contains(&format!("USING INDEX {expected_index}")),
                "{label} must use {expected_index}, but the plan was: {plan}"
            );
            assert!(
                plan.split(" | ").all(|detail| {
                    detail
                        .split_whitespace()
                        .next()
                        .is_none_or(|operation| operation != "SCAN")
                }),
                "{label} still scans: {plan}"
            );
        }
    }

    #[test]
    fn dead_symbol_lookup_seeks_the_reference_index() {
        // The correlated NOT EXISTS re-runs per candidate chunk, so a scan
        // here is O(chunks x references) rather than a constant overhead.
        let store = MetadataStore::open_in_memory().unwrap();
        let mut stmt = store
            .conn
            .prepare(&format!("EXPLAIN QUERY PLAN {SQL_FIND_DEAD_SYMBOLS}"))
            .unwrap();
        let plan: Vec<String> = stmt
            .query_map([], |row| row.get::<_, String>(3))
            .unwrap()
            .map(|r| r.unwrap())
            .collect();
        let plan = plan.join(" | ");
        assert!(
            plan.contains("SEARCH r"),
            "the reference subquery must seek, not scan: {plan}"
        );
    }

    #[test]
    fn set_file_hashes_batch_persists_every_row_and_replaces_on_repeat() {
        let store = MetadataStore::open_in_memory().unwrap();
        store
            .set_file_hashes_batch(&[
                ("src/main.rs".to_string(), "hash-a".to_string()),
                ("src/lib.py".to_string(), "hash-b".to_string()),
            ])
            .unwrap();
        assert_eq!(
            store.get_file_hash("src/main.rs").unwrap().as_deref(),
            Some("hash-a")
        );
        assert_eq!(
            store.get_file_hash("src/lib.py").unwrap().as_deref(),
            Some("hash-b")
        );

        store
            .set_file_hashes_batch(&[("src/main.rs".to_string(), "hash-c".to_string())])
            .unwrap();
        assert_eq!(
            store.get_file_hash("src/main.rs").unwrap().as_deref(),
            Some("hash-c")
        );
        // Guards against a partial write taking out rows the batch never
        // mentioned: re-checking only src/main.rs would miss that.
        assert_eq!(
            store.get_file_hash("src/lib.py").unwrap().as_deref(),
            Some("hash-b")
        );
    }

    #[test]
    fn batch_writes_accept_empty_input() {
        // The batch methods early-return before opening a transaction. An
        // update run with nothing to write must not error.
        let store = MetadataStore::open_in_memory().unwrap();
        store.set_file_hashes_batch(&[]).unwrap();
        store.insert_parse_artifacts_batch(&[], &[]).unwrap();
        assert!(store.get_chunks_by_ids(&[]).unwrap().is_empty());
    }

    #[test]
    fn old_file_hash_schema_reads_without_migration_and_migrates_on_write_open() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("metadata.db");
        let store = MetadataStore::open(&path).unwrap();
        store.set_file_hash("lib.rs", "hash").unwrap();
        store
            .conn
            .execute_batch("ALTER TABLE file_hashes DROP COLUMN file_stamp")
            .unwrap();
        drop(store);
        let reader = MetadataStore::open_existing(&path).unwrap();
        assert!(!reader.column_exists("file_hashes", "file_stamp").unwrap());
        let files = reader.file_fingerprints().unwrap();
        assert_eq!(files["lib.rs"].content_hash, "hash");
        assert!(files["lib.rs"].file_stamp.is_none());
        drop(reader);
        let store = MetadataStore::open(&path).unwrap();
        assert!(store.column_exists("file_hashes", "file_stamp").unwrap());
        assert_eq!(
            store.get_file_hash("lib.rs").unwrap().as_deref(),
            Some("hash")
        );
    }

    #[test]
    fn best_effort_backfill_adds_the_column_to_an_old_index() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("metadata.db");
        let store = MetadataStore::open(&path).unwrap();
        store.set_file_hash("lib.rs", "hash").unwrap();
        store
            .conn
            .execute_batch("ALTER TABLE file_hashes DROP COLUMN file_stamp")
            .unwrap();
        drop(store);
        MetadataStore::try_backfill_file_stamps(
            &path,
            &[("lib.rs".into(), "hash".into(), Some("stamp".into()))],
        )
        .unwrap();
        let reader = MetadataStore::open_existing(&path).unwrap();
        assert_eq!(
            reader.file_fingerprints().unwrap()["lib.rs"]
                .file_stamp
                .as_deref(),
            Some("stamp")
        );
    }

    #[test]
    fn hash_writes_clear_stamps_and_backfills_are_conditional() {
        let store = MetadataStore::open_in_memory().unwrap();
        store
            .set_file_hashes_with_stamps(&[("lib.rs", "hash", Some("stamp"))])
            .unwrap();
        store
            .backfill_file_stamps(&[(
                "lib.rs".into(),
                "wrong hash".into(),
                Some("wrong stamp".into()),
            )])
            .unwrap();
        assert_eq!(
            store.file_fingerprints().unwrap()["lib.rs"]
                .file_stamp
                .as_deref(),
            Some("stamp")
        );
        store.set_file_hash("lib.rs", "").unwrap();
        assert!(
            store.file_fingerprints().unwrap()["lib.rs"]
                .file_stamp
                .is_none()
        );
        store
            .backfill_file_stamps(&[("lib.rs".into(), "hash".into(), Some("stale stamp".into()))])
            .unwrap();
        assert!(
            store.file_fingerprints().unwrap()["lib.rs"]
                .file_stamp
                .is_none()
        );
    }

    #[test]
    fn insert_parse_artifacts_batch_persists_both_kinds_across_files() {
        let store = MetadataStore::open_in_memory().unwrap();
        let refs = vec![
            (
                "src/main.rs".to_string(),
                vec![crate::parsing::references::RawReference {
                    callee: "helper".to_string(),
                    caller: Some("main".to_string()),
                    qualifier: None,
                    line: 3,
                }],
            ),
            (
                "src/lib.py".to_string(),
                vec![crate::parsing::references::RawReference {
                    callee: "helper".to_string(),
                    caller: None,
                    qualifier: None,
                    line: 9,
                }],
            ),
        ];
        let relations = vec![(
            "src/main.rs".to_string(),
            vec![RawTypeRelation {
                owner: "Config".to_string(),
                target: "Display".to_string(),
                line: 12,
                kind: TypeRelationKind::Conforms,
            }],
        )];
        store
            .insert_parse_artifacts_batch(&refs, &relations)
            .unwrap();

        // Both files' references land, not just the first. A count of 2 alone
        // would also pass if both rows were stored under one file path, so
        // assert the paths themselves.
        let mut caller_paths: Vec<String> = store
            .find_callers("helper")
            .unwrap()
            .into_iter()
            .map(|caller_ref| caller_ref.file_path)
            .collect();
        caller_paths.sort();
        assert_eq!(caller_paths, vec!["src/lib.py", "src/main.rs"]);
        assert_eq!(store.find_type_relations("Display").unwrap().len(), 1);
    }

    #[test]
    fn get_chunks_by_ids_returns_only_requested_rows() {
        let store = MetadataStore::open_in_memory().unwrap();
        store.insert_chunks(&sample_chunks()).unwrap();

        let found = store
            .get_chunks_by_ids(&["src/main.rs:0".to_string(), "src/lib.py:0".to_string()])
            .unwrap();
        assert_eq!(found.len(), 2);
        assert_eq!(found["src/main.rs:0"].symbol_name.as_deref(), Some("main"));
        assert!(!found.contains_key("src/main.rs:1"));

        // A missing id is skipped rather than erroring, which is what the
        // caller's "chunk metadata not found" branch relies on.
        let partial = store
            .get_chunks_by_ids(&["src/main.rs:0".to_string(), "does/not/exist:9".to_string()])
            .unwrap();
        assert_eq!(partial.len(), 1);
    }

    #[test]
    fn get_chunk_by_id() {
        let store = MetadataStore::open_in_memory().unwrap();
        store.insert_chunks(&sample_chunks()).unwrap();

        let chunk = store.get_chunk("src/main.rs:0").unwrap().unwrap();
        assert_eq!(chunk.file_path, "src/main.rs");
        assert_eq!(chunk.symbol_name, Some("main".to_string()));
        assert_eq!(chunk.language, Language::Rust);
        assert_eq!(chunk.symbol_type, Some(SymbolType::Function));
        assert_eq!(chunk.line_start, 1);
        assert_eq!(chunk.line_end, 5);
    }

    #[test]
    fn get_nonexistent_chunk() {
        let store = MetadataStore::open_in_memory().unwrap();
        assert!(store.get_chunk("nonexistent").unwrap().is_none());
    }

    #[test]
    fn get_chunks_by_file() {
        let store = MetadataStore::open_in_memory().unwrap();
        store.insert_chunks(&sample_chunks()).unwrap();

        let chunks = store.get_chunks_by_file("src/main.rs").unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].id, "src/main.rs:0");
        assert_eq!(chunks[1].id, "src/main.rs:1");
        assert!(store.has_chunks_by_file("src/main.rs").unwrap());
        assert!(!store.has_chunks_by_file("missing.rs").unwrap());
    }

    #[test]
    fn batched_cleanup_rolls_back_and_retains_prepared_dirty_hashes() {
        let store = MetadataStore::open_in_memory().unwrap();
        store.insert_chunks(&sample_chunks()).unwrap();
        store.set_file_hash("src/main.rs", "").unwrap();
        store.set_file_hash("src/lib.py", "").unwrap();
        store
            .conn
            .execute_batch(
                "CREATE TRIGGER fail_cleanup BEFORE DELETE ON chunks
             WHEN OLD.file_path = 'src/lib.py' BEGIN SELECT RAISE(ABORT, 'injected'); END;",
            )
            .unwrap();
        let paths = ["src/main.rs", "src/lib.py"];
        let deleted = vec!["src/lib.py".to_string()];
        assert!(store.cleanup_files(&paths, &paths, &deleted).is_err());
        assert_eq!(store.chunk_count().unwrap(), 3);
        assert_eq!(store.get_file_hash("src/lib.py").unwrap(), Some("".into()));
        store
            .conn
            .execute_batch("DROP TRIGGER fail_cleanup")
            .unwrap();
        store.cleanup_files(&paths, &paths, &deleted).unwrap();
        assert_eq!(store.chunk_count().unwrap(), 0);
        assert_eq!(store.get_file_hash("src/main.rs").unwrap(), Some("".into()));
        assert_eq!(store.get_file_hash("src/lib.py").unwrap(), None);
    }

    #[test]
    fn get_chunks_by_symbol_name() {
        let store = MetadataStore::open_in_memory().unwrap();
        store.insert_chunks(&sample_chunks()).unwrap();

        let chunks = store.get_chunks_by_symbol_name("config").unwrap();
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].id, "src/main.rs:1");
    }

    #[test]
    fn get_chunks_by_symbol_name_case_sensitive() {
        let store = MetadataStore::open_in_memory().unwrap();
        store.insert_chunks(&sample_chunks()).unwrap();

        let chunks = store
            .get_chunks_by_symbol_name_case_sensitive("Config")
            .unwrap();
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].id, "src/main.rs:1");

        let lower = store
            .get_chunks_by_symbol_name_case_sensitive("config")
            .unwrap();
        assert!(lower.is_empty());
    }

    #[test]
    fn delete_chunks_by_file() {
        let store = MetadataStore::open_in_memory().unwrap();
        store.insert_chunks(&sample_chunks()).unwrap();
        assert_eq!(store.chunk_count().unwrap(), 3);

        let deleted = store.delete_chunks_by_file("src/main.rs").unwrap();
        assert_eq!(deleted, 2);
        assert_eq!(store.chunk_count().unwrap(), 1);
    }

    #[test]
    fn clear_store() {
        let store = MetadataStore::open_in_memory().unwrap();
        store.insert_chunks(&sample_chunks()).unwrap();
        store.set_file_hash("src/main.rs", "abc123").unwrap();

        store.clear().unwrap();
        assert_eq!(store.chunk_count().unwrap(), 0);
        assert!(store.get_file_hash("src/main.rs").unwrap().is_none());
    }

    #[test]
    fn file_hash_operations() {
        let store = MetadataStore::open_in_memory().unwrap();

        assert!(store.get_file_hash("src/main.rs").unwrap().is_none());

        store.set_file_hash("src/main.rs", "hash1").unwrap();
        assert_eq!(
            store.get_file_hash("src/main.rs").unwrap().unwrap(),
            "hash1"
        );

        // Update hash
        store.set_file_hash("src/main.rs", "hash2").unwrap();
        assert_eq!(
            store.get_file_hash("src/main.rs").unwrap().unwrap(),
            "hash2"
        );

        store.delete_file_hash("src/main.rs").unwrap();
        assert!(store.get_file_hash("src/main.rs").unwrap().is_none());
    }

    #[test]
    fn indexed_files() {
        let store = MetadataStore::open_in_memory().unwrap();
        store.insert_chunks(&sample_chunks()).unwrap();

        let files = store.indexed_files().unwrap();
        assert_eq!(files, vec!["src/lib.py", "src/main.rs"]);
    }

    #[test]
    fn language_stats() {
        let store = MetadataStore::open_in_memory().unwrap();
        store.insert_chunks(&sample_chunks()).unwrap();

        let stats = store.language_stats().unwrap();
        assert_eq!(stats.len(), 2);
        // Rust has 2, Python has 1
        assert_eq!(stats[0], ("rust".to_string(), 2));
        assert_eq!(stats[1], ("python".to_string(), 1));
    }

    #[test]
    fn type_relation_operations() {
        let store = MetadataStore::open_in_memory().unwrap();

        let relation = RawTypeRelation {
            owner: "Repo".to_string(),
            target: "Loader".to_string(),
            line: 2,
            kind: TypeRelationKind::Conforms,
        };
        store
            .insert_parse_artifacts_batch_borrowed(
                &[],
                &[("src/types.ts", std::slice::from_ref(&relation))],
            )
            .unwrap();

        let relations = store.find_type_relations("loader").unwrap();
        assert_eq!(relations.len(), 1);
        assert_eq!(relations[0].owner, "Repo");
        assert_eq!(relations[0].target, "Loader");
        assert_eq!(relations[0].kind, TypeRelationKind::Conforms);

        store.delete_type_relations_by_file("src/types.ts").unwrap();
        assert!(store.find_type_relations("Loader").unwrap().is_empty());
    }

    #[test]
    fn insert_replaces_existing() {
        let store = MetadataStore::open_in_memory().unwrap();
        let mut chunks = sample_chunks();
        store.insert_chunks(&chunks).unwrap();

        // Modify and re-insert
        chunks[0].content = "fn main() { /* updated */ }".to_string();
        store.insert_chunks(&chunks[..1]).unwrap();

        let chunk = store.get_chunk("src/main.rs:0").unwrap().unwrap();
        assert!(chunk.content.contains("updated"));
        assert_eq!(store.chunk_count().unwrap(), 3);
    }

    #[test]
    fn parse_language_roundtrip() {
        // Exhaustive list of ALL Language variants to catch future additions.
        let all_langs = vec![
            Language::Rust,
            Language::TypeScript,
            Language::JavaScript,
            Language::Python,
            Language::Go,
            Language::Java,
            Language::C,
            Language::Cpp,
            Language::Ruby,
            Language::Swift,
            Language::Kotlin,
            Language::Scala,
            Language::Zig,
            Language::Lua,
            Language::Bash,
            Language::CSharp,
            Language::Php,
            Language::Haskell,
            Language::Elixir,
            Language::Dart,
            Language::Sql,
            Language::Hcl,
            Language::Protobuf,
            // Tier 1B
            Language::Html,
            Language::Css,
            Language::Scss,
            Language::Vue,
            Language::GraphQl,
            Language::CMake,
            Language::Dockerfile,
            Language::Xml,
            // Tier 2A
            Language::ObjectiveC,
            Language::Perl,
            Language::Julia,
            Language::Nix,
            Language::OCaml,
            Language::Groovy,
            Language::Clojure,
            Language::CommonLisp,
            Language::Erlang,
            Language::FSharp,
            Language::Fortran,
            Language::PowerShell,
            Language::R,
            // Tier 2A batch 2
            Language::Matlab,
            Language::DLang,
            Language::Fish,
            Language::Zsh,
            Language::Luau,
            Language::Scheme,
            Language::Racket,
            Language::Elm,
            Language::Glsl,
            Language::Hlsl,
            // Tier 2B
            Language::Svelte,
            Language::Astro,
            Language::Makefile,
            Language::Ini,
            Language::Nginx,
            Language::Prisma,
            Language::Rst,
            // Tier 0
            Language::Toml,
            Language::Yaml,
            Language::Json,
            Language::Markdown,
            Language::Unknown,
        ];
        for lang in &all_langs {
            let s = lang.to_string();
            assert_eq!(parse_language(&s), *lang, "Failed roundtrip for {s}");

            // The JSON wire name must be the exact string `--lang` accepts,
            // not a substring of it: `vera search --json` reports this value
            // and agents feed it straight back as a filter.
            let json = serde_json::to_string(lang).unwrap();
            assert_eq!(
                json,
                format!("\"{s}\""),
                "serde name for {lang:?} diverges from Display"
            );
            assert_eq!(
                serde_json::from_str::<Language>(&json).unwrap(),
                *lang,
                "Failed serde roundtrip for {s}"
            );
        }
    }

    #[test]
    fn symbol_type_serde_name_matches_display() {
        // SymbolType keeps its derived `rename_all = "snake_case"`; this pins
        // the agreement so a future variant cannot diverge unnoticed.
        let all_types = vec![
            SymbolType::Function,
            SymbolType::Method,
            SymbolType::Class,
            SymbolType::Struct,
            SymbolType::Enum,
            SymbolType::Trait,
            SymbolType::Interface,
            SymbolType::TypeAlias,
            SymbolType::Constant,
            SymbolType::Variable,
            SymbolType::Module,
            SymbolType::Block,
        ];
        for symbol_type in &all_types {
            let s = symbol_type.to_string();
            assert_eq!(
                serde_json::to_string(symbol_type).unwrap(),
                format!("\"{s}\""),
                "serde name for {symbol_type:?} diverges from Display"
            );
            assert_eq!(
                parse_symbol_type(&s),
                *symbol_type,
                "Failed roundtrip for {s}"
            );
        }
    }

    #[test]
    fn parse_language_unknown_input() {
        assert_eq!(parse_language("nonexistent"), Language::Unknown);
        assert_eq!(parse_language(""), Language::Unknown);
    }

    #[test]
    fn open_existing_errors_on_missing_db_without_creating_it() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("metadata.db");

        let error = match MetadataStore::open_existing(&db_path) {
            Ok(_) => panic!("open_existing must fail on a missing database"),
            Err(error) => error,
        };
        assert!(
            error.to_string().contains("no index metadata found"),
            "error was: {error:#}"
        );
        assert!(
            !db_path.exists(),
            "a failed read-side open must not create the database"
        );

        // The write-side open keeps create-or-open semantics, and once the
        // database exists the read-side open succeeds against it.
        assert!(MetadataStore::open(&db_path).is_ok());
        assert!(MetadataStore::open_existing(&db_path).is_ok());
    }

    #[test]
    fn open_existing_rejects_partial_schemas_instead_of_serving_empty_results() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("metadata.db");
        drop(MetadataStore::open(&db_path).unwrap());

        // Simulate an index truncated mid-write by dropping a required table.
        Connection::open(&db_path)
            .unwrap()
            .execute_batch("DROP TABLE chunks;")
            .unwrap();

        let error = match MetadataStore::open_existing(&db_path) {
            Ok(_) => panic!("open_existing must reject a partial schema"),
            Err(error) => error,
        };
        assert!(
            error.to_string().contains("`chunks`"),
            "error must name the missing table, was: {error:#}"
        );
    }

    #[test]
    fn file_summaries_and_symbol_counts_aggregate_in_sql_without_content() {
        let store = MetadataStore::open_in_memory().unwrap();
        store.insert_chunks(&sample_chunks()).unwrap();

        let files = vec!["src/main.rs".to_string(), "src/lib.py".to_string()];
        let summaries = store.file_chunk_summaries(&files).unwrap();

        let main_rs = &summaries["src/main.rs"];
        assert_eq!(main_rs.chunk_count, 2);
        assert_eq!(main_rs.max_line_end, 12);
        assert_eq!(main_rs.language, "rust");
        assert_eq!(summaries["src/lib.py"].chunk_count, 1);
        assert_eq!(summaries.len(), 2);

        let mut symbol_types = store.symbol_type_counts(&files).unwrap();
        symbol_types.sort();
        assert_eq!(
            symbol_types,
            vec![("function".to_string(), 2), ("struct".to_string(), 1),]
        );

        // Empty input runs zero batches and absent files have no rows.
        assert!(store.file_chunk_summaries(&[]).unwrap().is_empty());
        let missing = vec!["gone.rs".to_string()];
        assert!(store.file_chunk_summaries(&missing).unwrap().is_empty());
    }

    #[test]
    fn file_summaries_cover_batches_beyond_the_parameter_limit() {
        let store = MetadataStore::open_in_memory().unwrap();
        let total = SQL_PARAMETER_BATCH + 50;
        let chunks: Vec<Chunk> = (0..total)
            .map(|index| Chunk {
                id: format!("f{index}:0"),
                file_path: format!("f{index}.rs"),
                line_start: 1,
                line_end: 3,
                content: String::new(),
                language: Language::Rust,
                symbol_type: None,
                symbol_name: None,
                part_index: None,
            })
            .collect();
        store.insert_chunks(&chunks).unwrap();

        let files: Vec<String> = (0..total).map(|index| format!("f{index}.rs")).collect();
        let summaries = store.file_chunk_summaries(&files).unwrap();
        assert_eq!(summaries.len(), total);
        assert!(summaries.values().all(|summary| summary.chunk_count == 1));
        // No chunk set a symbol type, so the totals are empty rather than wrong.
        assert!(store.symbol_type_counts(&files).unwrap().is_empty());
    }

    #[test]
    fn hydration_batches_in_clauses_preserve_order_above_999_params() {
        let store = MetadataStore::open_in_memory().unwrap();
        let total = 2500;
        let chunks: Vec<Chunk> = (0..total)
            .map(|index| Chunk {
                id: format!("id{index:04}"),
                file_path: format!("f{index:04}.rs"),
                line_start: 1,
                line_end: 3,
                content: String::new(),
                language: Language::Rust,
                symbol_type: None,
                symbol_name: None,
                part_index: None,
            })
            .collect();
        store.insert_chunks(&chunks).unwrap();
        let ids: Vec<String> = (0..total).map(|index| format!("id{index:04}")).collect();
        let map = store.get_chunks_by_ids(&ids).unwrap();
        assert_eq!(map.len(), total);
        // Every id is present and maps to itself.
        for id in &ids {
            assert!(map.contains_key(id), "missing {id}");
            assert_eq!(&map[id].id, id);
        }
        // Re-projecting in caller order must restore the requested order.
        let reprojected: Vec<String> = ids.iter().map(|id| map[id].id.clone()).collect();
        assert_eq!(reprojected, ids);
        assert_eq!(reprojected[900], "id0900");
        // 901 ids just over the 900 batch boundary.
        let ids901: Vec<String> = (0..901).map(|index| format!("id{index:04}")).collect();
        let map901 = store.get_chunks_by_ids(&ids901).unwrap();
        assert_eq!(map901.len(), 901);
        assert_eq!(map901["id0900"].id, "id0900");
    }

    #[test]
    fn has_filter_matches_distinguishes_true_negatives() {
        use crate::types::SearchFilters;
        let store = MetadataStore::open_in_memory().unwrap();
        store
            .insert_chunks(&[
                Chunk {
                    id: "a:0".to_string(),
                    file_path: "src/video/scaler00.ts".to_string(),
                    line_start: 1,
                    line_end: 3,
                    content: String::new(),
                    language: Language::TypeScript,
                    symbol_type: Some(SymbolType::Function),
                    symbol_name: Some("scale".to_string()),
                    part_index: None,
                },
                Chunk {
                    id: "b:0".to_string(),
                    file_path: "src/audio/filter0000.ts".to_string(),
                    line_start: 1,
                    line_end: 3,
                    content: String::new(),
                    language: Language::TypeScript,
                    symbol_type: Some(SymbolType::Function),
                    symbol_name: Some("filter".to_string()),
                    part_index: None,
                },
            ])
            .unwrap();
        let filters = SearchFilters {
            path_glob: vec!["src/video/*".to_string()],
            ..Default::default()
        };
        assert!(store.has_filter_matches(&filters).unwrap());
        let miss = SearchFilters {
            path_glob: vec!["src/does-not-exist/*".to_string()],
            ..Default::default()
        };
        assert!(!store.has_filter_matches(&miss).unwrap());
        let empty = SearchFilters::default();
        assert!(!store.has_filter_matches(&empty).unwrap());
    }

    #[test]
    fn entry_points_come_from_distinct_files_without_a_full_chunk_scan() {
        let store = MetadataStore::open_in_memory().unwrap();
        let chunk = |id: &str, path: &str| Chunk {
            id: id.to_string(),
            file_path: path.to_string(),
            line_start: 1,
            line_end: 2,
            content: String::new(),
            language: Language::Rust,
            symbol_type: None,
            symbol_name: None,
            part_index: None,
        };
        let chunks = vec![
            chunk("a", "src/main.rs"),
            // A second chunk of the same file must not duplicate the entry point.
            chunk("b", "src/main.rs"),
            chunk("c", "server.ts"),
            chunk("d", "src/domain.rs"),
        ];
        store.insert_chunks(&chunks).unwrap();

        // Root-level server.ts counts too: the predicate is shared with the
        // filtered-overview path instead of the old SQL's slash-only arm, and
        // results inherit indexed_files()' path ordering.
        assert_eq!(
            store.entry_points().unwrap(),
            vec!["server.ts".to_string(), "src/main.rs".to_string()]
        );
    }

    #[test]
    fn unknown_persisted_enum_values_fall_back_per_kind_while_valid_values_survive() {
        // Unknown strings coerce to the documented fallbacks...
        assert_eq!(
            parse_symbol_type("invented_by_a_newer_binary"),
            SymbolType::Block
        );
        assert_eq!(
            parse_language("invented_by_a_newer_binary"),
            Language::Unknown
        );
        // ...and each kind warns independently without corrupting the others:
        // valid values, including Block itself, pass through untouched.
        assert_eq!(parse_symbol_type("block"), SymbolType::Block);
        assert_eq!(parse_symbol_type("type_alias"), SymbolType::TypeAlias);
        assert_eq!(parse_language("rust"), Language::Rust);
    }

    #[test]
    fn dead_code_dedup_key_is_symbol_and_file_across_parts() {
        let store = MetadataStore::open_in_memory().unwrap();
        // Two split parts of same symbol in same file should count as one dead symbol (grouped)
        store
            .insert_chunks(&[
                Chunk {
                    id: "src/huge.rs:0:1".to_string(),
                    file_path: "src/huge.rs".to_string(),
                    line_start: 1,
                    line_end: 50,
                    content: "fn huge() { part1 }".to_string(),
                    language: Language::Rust,
                    symbol_type: Some(SymbolType::Function),
                    symbol_name: Some("huge".to_string()),
                    part_index: Some(1),
                },
                Chunk {
                    id: "src/huge.rs:0:2".to_string(),
                    file_path: "src/huge.rs".to_string(),
                    line_start: 51,
                    line_end: 100,
                    content: "fn huge() { part2 }".to_string(),
                    language: Language::Rust,
                    symbol_type: Some(SymbolType::Function),
                    symbol_name: Some("huge".to_string()),
                    part_index: Some(2),
                },
                // Same symbol name but different file should be separate
                Chunk {
                    id: "src/other.rs:0".to_string(),
                    file_path: "src/other.rs".to_string(),
                    line_start: 1,
                    line_end: 10,
                    content: "fn huge() {}".to_string(),
                    language: Language::Rust,
                    symbol_type: Some(SymbolType::Function),
                    symbol_name: Some("huge".to_string()),
                    part_index: None,
                },
            ])
            .unwrap();
        let dead = store.find_dead_symbols().unwrap();
        // Two files with same symbol name -> two dead entries (grouped by file)
        // But the two parts in src/huge.rs are deduped to one
        let huge_entries: Vec<_> = dead.iter().filter(|d| d.symbol_name == "huge").collect();
        assert_eq!(huge_entries.len(), 2);
        assert!(huge_entries.iter().any(|d| d.file_path == "src/huge.rs"));
        assert!(huge_entries.iter().any(|d| d.file_path == "src/other.rs"));
    }

    #[test]
    fn legacy_index_without_part_column_upgrades_or_requires_reindex() {
        // Legacy version "1" must not be considered current; a missing version is not either
        let legacy_store = {
            let s = MetadataStore::open_in_memory().unwrap();
            s.set_index_meta(crate::indexing::freshness::INDEX_FORMAT_VERSION_KEY, "1")
                .unwrap();
            s
        };
        assert!(!crate::indexing::freshness::index_format_is_current(
            &legacy_store
        ));
        let current_store = {
            let s = MetadataStore::open_in_memory().unwrap();
            s.set_index_meta(
                crate::indexing::freshness::INDEX_FORMAT_VERSION_KEY,
                crate::indexing::freshness::INDEX_FORMAT_VERSION,
            )
            .unwrap();
            s
        };
        assert!(crate::indexing::freshness::index_format_is_current(
            &current_store
        ));
        // Missing version (pre-format-version DB) is also stale
        let missing = MetadataStore::open_in_memory().unwrap();
        assert!(!crate::indexing::freshness::index_format_is_current(
            &missing
        ));
        // New store has part_index column after migration
        let tmp = tempfile::tempdir().unwrap();
        let db_path = tmp.path().join("metadata.db");
        let store = MetadataStore::open(&db_path).unwrap();
        // Insertion with part_index survives round-trip
        store
            .insert_chunks(&[Chunk {
                id: "src/new.rs:0:1".to_string(),
                file_path: "src/new.rs".to_string(),
                line_start: 1,
                line_end: 10,
                content: "fn huge() {}".to_string(),
                language: Language::Rust,
                symbol_type: Some(SymbolType::Function),
                symbol_name: Some("huge".to_string()),
                part_index: Some(1),
            }])
            .unwrap();
        let fetched = store
            .get_chunk("src/new.rs:0:1")
            .unwrap()
            .expect("chunk should be present");
        assert_eq!(fetched.symbol_name.as_deref(), Some("huge"));
        assert_eq!(fetched.part_index, Some(1));
        assert_eq!(fetched.display_name().as_deref(), Some("huge (part 1)"));
    }
}
