//! Tantivy-based BM25 full-text index over chunk content.
//!
//! Provides keyword search with BM25 scoring. Indexes chunk content,
//! symbol names, and file paths for comprehensive text search.

use std::path::Path;

use anyhow::{Context, Result};
use tantivy::collector::TopDocs;
use tantivy::directory::error::LockError;
use tantivy::query::QueryParser;
use tantivy::schema::{
    IndexRecordOption, STORED, STRING, Schema, TextFieldIndexing, TextOptions, Value,
};
use tantivy::tokenizer::{LowerCaser, RemoveLongFilter, SimpleTokenizer, TextAnalyzer};
use tantivy::{Index, IndexWriter, ReloadPolicy, TantivyDocument, TantivyError, doc};

use crate::chunk_text;

/// Tantivy-backed BM25 full-text search index.
pub struct Bm25Index {
    index: Index,
    schema: Bm25Schema,
    reader: tantivy::IndexReader,
}

/// Pre-resolved schema field handles for efficient access.
#[derive(Clone)]
struct Bm25Schema {
    schema: Schema,
    chunk_id: tantivy::schema::Field,
    file_path: tantivy::schema::Field,
    filename: tantivy::schema::Field,
    path_tokens: tantivy::schema::Field,
    content: tantivy::schema::Field,
    symbol_name: tantivy::schema::Field,
}

/// A single BM25 search result.
#[derive(Debug, Clone)]
pub struct Bm25SearchResult {
    /// The chunk ID.
    pub chunk_id: String,
    /// BM25 relevance score (higher is better).
    pub score: f32,
}

/// Writer heap size for bulk/large BM25 writes (50MB).
const WRITER_HEAP_SIZE: usize = 50_000_000;
/// Smaller writer heap for small incremental or delete-only commits (15MB).
const SMALL_WRITER_HEAP_SIZE: usize = 15_000_000;
/// Threshold below which incremental commits use the small single-threaded writer.
const SMALL_BATCH_THRESHOLD: usize = 256;

/// Custom tokenizer name: SimpleTokenizer + LowerCaser + English stemmer.
///
/// English stemming lets "dependency" match "dependencies", "configure" match
/// "configuration", etc. This is standard search-engine behaviour and fixes
/// a large class of recall failures for natural-language queries.
const STEMMED_TOKENIZER: &str = "code_en_stem";

fn register_stemmed_tokenizer(index: &Index) {
    let analyzer = TextAnalyzer::builder(SimpleTokenizer::default())
        .filter(RemoveLongFilter::limit(128))
        .filter(LowerCaser)
        .filter(tantivy::tokenizer::Stemmer::new(
            tantivy::tokenizer::Language::English,
        ))
        .build();
    index.tokenizers().register(STEMMED_TOKENIZER, analyzer);
}

impl Bm25Index {
    /// Whether `index_dir` contains a Tantivy index whose segment readers open cleanly.
    pub(crate) fn is_valid_dir(index_dir: &Path) -> bool {
        Self::open_existing(index_dir).is_ok()
    }

    /// Open an existing BM25 index without creating directories or fabricating an empty index.
    ///
    /// Resolves field handles dynamically from the opened index's persisted schema so
    /// schema evolution cannot silently address wrong field ids.
    pub fn open_existing(index_dir: &Path) -> Result<Self> {
        if !index_dir.join("meta.json").is_file() {
            anyhow::bail!(
                "no BM25 index found at: {}\nRun `vera index <path>` first to create an index.",
                index_dir.display()
            );
        }
        let index = Index::open_in_dir(index_dir)
            .with_context(|| format!("failed to open BM25 index: {}", index_dir.display()))?;
        let schema = resolve_schema(index.schema())?;
        register_stemmed_tokenizer(&index);
        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()
            .context("failed to create BM25 reader")?;
        Ok(Self {
            index,
            schema,
            reader,
        })
    }

    /// Open (or create) a BM25 index at the given directory path.
    pub fn open(index_dir: &Path) -> Result<Self> {
        let index = if index_dir.exists() && index_dir.join("meta.json").is_file() {
            Index::open_in_dir(index_dir)
                .with_context(|| format!("failed to open BM25 index: {}", index_dir.display()))?
        } else {
            let schema = build_schema();
            std::fs::create_dir_all(index_dir)
                .with_context(|| format!("failed to create BM25 dir: {}", index_dir.display()))?;
            Index::create_in_dir(index_dir, schema.schema)
                .with_context(|| format!("failed to create BM25 index: {}", index_dir.display()))?
        };

        let schema = resolve_schema(index.schema())?;
        register_stemmed_tokenizer(&index);
        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()
            .context("failed to create BM25 reader")?;
        Ok(Self {
            index,
            schema,
            reader,
        })
    }

    /// Create an in-memory BM25 index (useful for testing).
    pub fn open_in_memory() -> Result<Self> {
        let schema = build_schema();
        let index = Index::create_in_ram(schema.schema.clone());
        register_stemmed_tokenizer(&index);
        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()
            .context("failed to create BM25 reader")?;
        Ok(Self {
            index,
            schema,
            reader,
        })
    }

    /// Create a Tantivy writer, retrying briefly while its lock is busy.
    ///
    /// Tantivy takes the writer lock with a non-blocking `flock`. A child
    /// process spawned by another thread (a `git` call, for example) holds an
    /// inherited copy of the lock file until it execs, so the previous
    /// writer's lock can outlive that writer for a moment. Vera's index lock
    /// already keeps other processes out, so a short retry hides nothing.
    fn writer(&self) -> tantivy::Result<IndexWriter> {
        self.writer_with_budget(None, WRITER_HEAP_SIZE)
    }

    fn writer_with_budget(
        &self,
        num_threads: Option<usize>,
        heap_size: usize,
    ) -> tantivy::Result<IndexWriter> {
        let mut attempts = 0;
        loop {
            let result = match num_threads {
                Some(threads) => self.index.writer_with_num_threads(threads, heap_size),
                None => self.index.writer(heap_size),
            };
            match result {
                Err(TantivyError::LockFailure(LockError::LockBusy, _)) if attempts < 50 => {
                    attempts += 1;
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                result => return result,
            }
        }
    }

    fn writer_for_batch(&self, doc_count: usize) -> tantivy::Result<IndexWriter> {
        if doc_count < SMALL_BATCH_THRESHOLD {
            self.writer_with_budget(Some(1), SMALL_WRITER_HEAP_SIZE)
        } else {
            self.writer()
        }
    }

    /// Insert a batch of documents into the index.
    ///
    /// Each document is a tuple of (chunk_id, file_path, content, symbol_name, language).
    ///
    /// The per-call cost is the writer lifecycle: allocating a
    /// `WRITER_HEAP_SIZE` writer, committing a segment and joining the merge
    /// threads costs on the order of tens of milliseconds regardless of batch
    /// size. Incremental updates batch many files into one call; full builds
    /// must use [`Bm25Index::begin_bulk_build`] instead of calling this once
    /// per window.
    pub fn insert_batch(&self, docs: &[Bm25Document<'_>]) -> Result<()> {
        self.replace_batch(&[], docs)
    }

    fn replace_batch(&self, file_paths: &[&str], docs: &[Bm25Document<'_>]) -> Result<()> {
        let mut writer: IndexWriter = self
            .writer_for_batch(docs.len())
            .context("failed to create BM25 index writer")?;

        for file_path in file_paths {
            writer.delete_term(tantivy::Term::from_field_text(
                self.schema.file_path,
                file_path,
            ));
        }
        for doc_data in docs {
            add_document(&writer, &self.schema, doc_data)?;
        }

        writer.commit().context("failed to commit BM25 index")?;
        // Wait for merging to complete.
        writer
            .wait_merging_threads()
            .map_err(|e| anyhow::anyhow!("BM25 merge failed: {e}"))?;

        Ok(())
    }

    /// Open a long-lived writer for a full-index build.
    ///
    /// A windowed build would otherwise pay the writer lifecycle (creation,
    /// commit, merge-thread join) once per window. The bulk writer amortizes
    /// all three: documents flow in continuously, Tantivy merges segments in
    /// the background while the pipeline parses and embeds the next window,
    /// and [`Bm25BulkWriter::finish`] commits exactly once. Memory stays
    /// bounded by the writer heap because Tantivy flushes segments as the
    /// heap fills, same as with per-window writers.
    pub fn begin_bulk_build(&self) -> Result<Bm25BulkWriter> {
        let writer = self.writer().context("failed to create BM25 bulk writer")?;
        Ok(Bm25BulkWriter {
            writer,
            schema: self.schema.clone(),
        })
    }

    /// Insert all chunks as BM25 documents in one batch.
    pub fn insert_chunks(&self, chunks: &[crate::types::Chunk]) -> Result<()> {
        self.replace_chunks(&[], chunks)
    }

    /// Delete old file documents before adding their replacements, committing
    /// once. Delete opstamps precede adds, so replacements survive the deletion.
    pub fn replace_chunks(
        &self,
        file_paths: &[&str],
        chunks: &[crate::types::Chunk],
    ) -> Result<()> {
        if file_paths.is_empty() && chunks.is_empty() {
            return Ok(());
        }
        let mut writer: IndexWriter = self
            .writer_for_batch(chunks.len())
            .context("failed to create BM25 index writer")?;

        for file_path in file_paths {
            writer.delete_term(tantivy::Term::from_field_text(
                self.schema.file_path,
                file_path,
            ));
        }
        for chunk in chunks {
            add_chunk(&writer, &self.schema, chunk)?;
        }

        writer.commit().context("failed to commit BM25 index")?;
        writer
            .wait_merging_threads()
            .map_err(|e| anyhow::anyhow!("BM25 merge failed: {e}"))?;

        Ok(())
    }

    /// Search the index with a text query.
    ///
    /// Searches across content and symbol_name fields.
    pub fn search(&self, query_text: &str, limit: usize) -> Result<Vec<Bm25SearchResult>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        // Sanitize query for tantivy: strip characters that the query parser
        // interprets as operators (e.g. `:` as field separator, `(`, `)`, etc.).
        let sanitized = sanitize_query(query_text);
        if sanitized.is_empty() {
            return Ok(Vec::new());
        }

        self.reader
            .reload()
            .context("failed to reload BM25 reader")?;
        let searcher = self.reader.searcher();
        let mut query_parser = QueryParser::for_index(
            &self.index,
            vec![
                self.schema.filename,
                self.schema.path_tokens,
                self.schema.symbol_name,
                self.schema.content,
            ],
        );
        let path_weighted = looks_path_weighted(query_text);
        query_parser.set_field_boost(self.schema.content, 1.0);
        query_parser.set_field_boost(
            self.schema.symbol_name,
            if path_weighted { 2.0 } else { 3.0 },
        );
        query_parser.set_field_boost(
            self.schema.path_tokens,
            if path_weighted { 5.0 } else { 1.5 },
        );
        query_parser.set_field_boost(self.schema.filename, if path_weighted { 8.0 } else { 2.0 });

        let (query, errors) = query_parser.parse_query_lenient(&sanitized);
        if !errors.is_empty() {
            tracing::debug!(
                ?errors,
                "BM25 query parsed leniently; some terms were dropped"
            );
        }

        let top_docs = searcher
            .search(&query, &TopDocs::with_limit(limit).order_by_score())
            .context("BM25 search failed")?;

        let mut results = Vec::with_capacity(top_docs.len());
        for (score, doc_addr) in top_docs {
            let doc: TantivyDocument = searcher
                .doc(doc_addr)
                .context("failed to retrieve BM25 doc")?;
            let chunk_id = doc
                .get_first(self.schema.chunk_id)
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();

            results.push(Bm25SearchResult { chunk_id, score });
        }

        Ok(results)
    }

    /// Count total documents in the index.
    pub fn doc_count(&self) -> Result<u64> {
        self.reader
            .reload()
            .context("failed to reload BM25 reader for count")?;
        let searcher = self.reader.searcher();
        Ok(searcher.num_docs())
    }

    /// Delete all documents matching a chunk ID.
    pub fn delete_by_chunk_id(&self, chunk_id: &str) -> Result<()> {
        let mut writer: IndexWriter = self
            .writer_with_budget(Some(1), SMALL_WRITER_HEAP_SIZE)
            .context("failed to create BM25 writer for delete")?;

        let term = tantivy::Term::from_field_text(self.schema.chunk_id, chunk_id);
        writer.delete_term(term);
        writer.commit().context("failed to commit BM25 delete")?;
        writer
            .wait_merging_threads()
            .map_err(|e| anyhow::anyhow!("BM25 merge after delete failed: {e}"))?;

        Ok(())
    }

    /// Delete all documents for every given file path, using one writer.
    ///
    /// The per-call cost here is the writer lifecycle, not the deletion:
    /// allocating a writer, committing a segment and joining the merge threads
    /// costs on the order of tens of milliseconds regardless of how many terms
    /// are deleted. Callers removing many files must therefore batch, or they
    /// pay that fixed cost per file.
    pub fn delete_by_files(&self, file_paths: &[&str]) -> Result<()> {
        if file_paths.is_empty() {
            return Ok(());
        }

        self.replace_batch(file_paths, &[])
    }

    /// Clear the entire index (drop and recreate).
    pub fn clear(&self) -> Result<()> {
        let mut writer: IndexWriter = self
            .writer_with_budget(Some(1), SMALL_WRITER_HEAP_SIZE)
            .context("failed to create BM25 writer for clear")?;
        writer
            .delete_all_documents()
            .context("failed to clear BM25 index")?;
        writer.commit().context("failed to commit BM25 clear")?;
        writer
            .wait_merging_threads()
            .map_err(|e| anyhow::anyhow!("BM25 merge after clear failed: {e}"))?;
        Ok(())
    }
}

/// Data for a single BM25 document insertion.
pub struct Bm25Document<'a> {
    pub chunk_id: &'a str,
    pub file_path: &'a str,
    pub content: &'a str,
    pub symbol_name: Option<&'a str>,
    pub language: &'a str,
}

/// Long-lived Tantivy writer for full-index builds; see
/// [`Bm25Index::begin_bulk_build`].
pub struct Bm25BulkWriter {
    writer: IndexWriter,
    schema: Bm25Schema,
}

impl Bm25BulkWriter {
    /// Buffer one window of chunks. Nothing is committed here; segments flush
    /// to disk automatically as the writer heap fills.
    pub fn insert_chunks(&self, chunks: &[crate::types::Chunk]) -> Result<()> {
        for chunk in chunks {
            add_chunk(&self.writer, &self.schema, chunk)?;
        }
        Ok(())
    }

    /// Commit the index once and wait for the final merge to finish.
    pub fn finish(self) -> Result<()> {
        let mut writer = self.writer;
        writer.commit().context("failed to commit BM25 index")?;
        writer
            .wait_merging_threads()
            .map_err(|e| anyhow::anyhow!("BM25 merge failed: {e}"))?;
        Ok(())
    }
}

fn symbol_name_with_parts(symbol_name: &str) -> String {
    if symbol_name.is_empty() {
        return String::new();
    }
    let parts = chunk_text::split_identifier(symbol_name);
    if parts.len() <= 1 {
        return symbol_name.to_string();
    }
    let mut out = String::with_capacity(symbol_name.len() * 2 + parts.len());
    out.push_str(symbol_name);
    for part in parts {
        out.push(' ');
        out.push_str(&part);
    }
    out
}

fn add_chunk(writer: &IndexWriter, schema: &Bm25Schema, chunk: &crate::types::Chunk) -> Result<()> {
    let sym_name = chunk
        .symbol_name
        .as_deref()
        .map(symbol_name_with_parts)
        .unwrap_or_default();
    let searchable_text = chunk_text::build_bm25_text(chunk);
    writer
        .add_document(doc!(
            schema.chunk_id => chunk.id.as_str(),
            schema.file_path => chunk.file_path.as_str(),
            schema.filename => chunk_text::file_name(&chunk.file_path),
            schema.path_tokens => chunk_text::normalize_path_tokens(&chunk.file_path),
            schema.content => searchable_text,
            schema.symbol_name => sym_name,
        ))
        .context("failed to add document to BM25 index")?;
    Ok(())
}

fn add_document(
    writer: &IndexWriter,
    schema: &Bm25Schema,
    doc_data: &Bm25Document<'_>,
) -> Result<()> {
    let chunk = crate::types::Chunk {
        id: doc_data.chunk_id.to_string(),
        file_path: doc_data.file_path.to_string(),
        line_start: 0,
        line_end: 0,
        content: doc_data.content.to_string(),
        language: doc_data
            .language
            .parse()
            .unwrap_or(crate::types::Language::Unknown),
        symbol_type: None,
        symbol_name: doc_data.symbol_name.map(ToString::to_string),
        part_index: None,
    };
    add_chunk(writer, schema, &chunk)
}

fn resolve_schema(schema: Schema) -> Result<Bm25Schema> {
    let get = |name: &str| {
        schema.get_field(name).map_err(|_| {
            anyhow::anyhow!(
                "BM25 index schema is missing required field `{name}`\nRun `vera index <path>` to rebuild the index."
            )
        })
    };
    Ok(Bm25Schema {
        chunk_id: get("chunk_id")?,
        file_path: get("file_path")?,
        filename: get("filename")?,
        path_tokens: get("path_tokens")?,
        content: get("content")?,
        symbol_name: get("symbol_name")?,
        schema,
    })
}

/// Build the Tantivy schema for BM25 indexing.
fn build_schema() -> Bm25Schema {
    let mut builder = Schema::builder();

    // Stemmed text: indexed with English stemmer and positions so multi-token
    // identifiers and dotted filenames (`format_output`, `turbo.json`) resolve
    // via Tantivy's QueryParser phrase matching.
    let stemmed_indexing = TextFieldIndexing::default()
        .set_tokenizer(STEMMED_TOKENIZER)
        .set_index_option(IndexRecordOption::WithFreqsAndPositions);
    let stemmed = TextOptions::default().set_indexing_options(stemmed_indexing);

    // Only `chunk_id` is stored; full chunk payloads live in metadata.db.
    // `file_path` uses STRING (exact match, no tokenization) for file-scoped deletion.
    let chunk_id = builder.add_text_field("chunk_id", STRING | STORED);
    let file_path = builder.add_text_field("file_path", STRING);
    let filename = builder.add_text_field("filename", stemmed.clone());
    let path_tokens = builder.add_text_field("path_tokens", stemmed.clone());
    let content = builder.add_text_field("content", stemmed.clone());
    let symbol_name = builder.add_text_field("symbol_name", stemmed);
    let schema = builder.build();

    Bm25Schema {
        schema,
        chunk_id,
        file_path,
        filename,
        path_tokens,
        content,
        symbol_name,
    }
}

fn sanitize_query(query_text: &str) -> String {
    let sanitized = query_text
        .chars()
        .map(|c| match c {
            ':' | '(' | ')' | '[' | ']' | '{' | '}' | '^' | '~' | '!' | '\'' | '"' | '`' | '\\'
            | '*' | '?' => ' ',
            _ => c,
        })
        .collect::<String>();

    sanitized
        .split_whitespace()
        .map(|token| {
            // Tantivy treats a leading `-`/`+` as must-not/must. Strip them
            // only at token edges so hyphenated identifiers like `e-mail`
            // survive as single terms.
            let token = token.trim_start_matches(['-', '+']);
            match token {
                "AND" => "and",
                "OR" => "or",
                "NOT" => "not",
                "IN" => "in",
                _ => token,
            }
        })
        .filter(|token| !token.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn looks_path_weighted(query_text: &str) -> bool {
    let lower = query_text.trim().to_ascii_lowercase();
    lower.contains('/')
        || lower.contains('\\')
        || lower.contains(".toml")
        || lower.contains(".json")
        || lower.contains(".yaml")
        || lower.contains(".yml")
        || lower.contains(".ini")
        || lower.contains(".conf")
        || lower.contains("dockerfile")
        || lower.contains("makefile")
        || lower.contains("cmakelists.txt")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writer_waits_for_a_briefly_held_lock() {
        // Stands in for a lock file inherited by a child process that has
        // not exec'd yet: the lock is held outside any Vera writer.
        let dir = tempfile::tempdir().unwrap();
        let index = Bm25Index::open(dir.path()).unwrap();
        let held = tantivy::Directory::acquire_lock(
            index.index.directory(),
            &tantivy::directory::INDEX_WRITER_LOCK,
        )
        .unwrap();
        let release = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(100));
            drop(held);
        });
        index.insert_batch(&sample_docs()).unwrap();
        release.join().unwrap();
    }

    fn sample_docs() -> Vec<Bm25Document<'static>> {
        vec![
            Bm25Document {
                chunk_id: "src/main.rs:0",
                file_path: "src/main.rs",
                content: "fn main() {\n    println!(\"Hello, world!\");\n}",
                symbol_name: Some("main"),
                language: "rust",
            },
            Bm25Document {
                chunk_id: "src/main.rs:1",
                file_path: "src/main.rs",
                content: "struct Config {\n    name: String,\n    port: u16,\n}",
                symbol_name: Some("Config"),
                language: "rust",
            },
            Bm25Document {
                chunk_id: "src/lib.py:0",
                file_path: "src/lib.py",
                content: "def hello_world():\n    print('Hello from Python')",
                symbol_name: Some("hello_world"),
                language: "python",
            },
            Bm25Document {
                chunk_id: "src/server.ts:0",
                file_path: "src/server.ts",
                content: "function handleRequest(req: Request): Response {\n    return new Response('ok');\n}",
                symbol_name: Some("handleRequest"),
                language: "typescript",
            },
            Bm25Document {
                chunk_id: "Cargo.toml:0",
                file_path: "Cargo.toml",
                content: "[workspace]\nmembers = [\"crates/vera-core\"]\nresolver = \"2\"",
                symbol_name: Some("Cargo.toml"),
                language: "toml",
            },
            Bm25Document {
                chunk_id: "fuzz/Cargo.toml:0",
                file_path: "fuzz/Cargo.toml",
                content: "[package]\nname = \"vera-fuzz\"\nversion = \"0.1.0\"",
                symbol_name: Some("Cargo.toml"),
                language: "toml",
            },
            Bm25Document {
                chunk_id: "turbo.json:0",
                file_path: "turbo.json",
                content: "{ \"pipeline\": { \"build\": { \"dependsOn\": [\"^build\"] } } }",
                symbol_name: Some("turbo.json"),
                language: "json",
            },
            Bm25Document {
                chunk_id: "crates/turbo/src/pipeline.ts:0",
                file_path: "crates/turbo/src/pipeline.ts",
                content: "export type Pipeline = { dependsOn?: string[]; outputs?: string[] }",
                symbol_name: Some("Pipeline"),
                language: "typescript",
            },
        ]
    }

    #[test]
    fn insert_and_count() {
        let index = Bm25Index::open_in_memory().unwrap();
        index.insert_batch(&sample_docs()).unwrap();
        assert_eq!(index.doc_count().unwrap(), 8);
    }

    #[test]
    fn bulk_writer_matches_insert_batch_results() {
        let docs = sample_docs();

        let batched = Bm25Index::open_in_memory().unwrap();
        batched.insert_batch(&docs).unwrap();

        let bulk = Bm25Index::open_in_memory().unwrap();
        let writer = bulk.begin_bulk_build().unwrap();
        // Split into two "windows" to prove the final commit covers all adds.
        writer
            .insert_chunks(
                &docs[..4]
                    .iter()
                    .map(|d| crate::types::Chunk {
                        id: d.chunk_id.to_string(),
                        file_path: d.file_path.to_string(),
                        line_start: 0,
                        line_end: 0,
                        content: d.content.to_string(),
                        language: d.language.parse().unwrap(),
                        symbol_type: None,
                        symbol_name: d.symbol_name.map(ToString::to_string),
                        part_index: None,
                    })
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        writer
            .insert_chunks(
                &docs[4..]
                    .iter()
                    .map(|d| crate::types::Chunk {
                        id: d.chunk_id.to_string(),
                        file_path: d.file_path.to_string(),
                        line_start: 0,
                        line_end: 0,
                        content: d.content.to_string(),
                        language: d.language.parse().unwrap(),
                        symbol_type: None,
                        symbol_name: d.symbol_name.map(ToString::to_string),
                        part_index: None,
                    })
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        writer.finish().unwrap();

        assert_eq!(bulk.doc_count().unwrap(), batched.doc_count().unwrap());
        for query in ["println hello world", "Config port", "Pipeline outputs"] {
            let mut expected: Vec<_> = batched
                .search(query, 10)
                .unwrap()
                .into_iter()
                .map(|r| r.chunk_id)
                .collect();
            let mut actual: Vec<_> = bulk
                .search(query, 10)
                .unwrap()
                .into_iter()
                .map(|r| r.chunk_id)
                .collect();
            expected.sort();
            actual.sort();
            assert_eq!(actual, expected, "bulk writer diverged on query {query}");
        }
    }

    #[test]
    fn keyword_search_finds_content() {
        let index = Bm25Index::open_in_memory().unwrap();
        index.insert_batch(&sample_docs()).unwrap();

        let results = index.search("println hello world", 10).unwrap();
        assert!(
            !results.is_empty(),
            "should find documents matching keywords"
        );

        // The main function chunk contains "println" and "Hello, world!"
        let main_found = results.iter().any(|r| r.chunk_id == "src/main.rs:0");
        assert!(main_found, "should find the main function chunk");
    }

    #[test]
    fn symbol_name_search() {
        let index = Bm25Index::open_in_memory().unwrap();
        index.insert_batch(&sample_docs()).unwrap();

        let results = index.search("Config", 10).unwrap();
        assert!(!results.is_empty());
        assert_eq!(
            results[0].chunk_id, "src/main.rs:1",
            "Config struct should be top result for 'Config' query"
        );
    }

    #[test]
    fn search_returns_ranked_scores() {
        let index = Bm25Index::open_in_memory().unwrap();
        index.insert_batch(&sample_docs()).unwrap();

        let results = index.search("hello", 10).unwrap();
        assert!(results.len() >= 2, "should find multiple hello matches");

        // Scores should be in descending order.
        for i in 1..results.len() {
            assert!(
                results[i - 1].score >= results[i].score,
                "scores should be descending"
            );
        }
    }

    #[test]
    fn search_respects_limit() {
        let index = Bm25Index::open_in_memory().unwrap();
        index.insert_batch(&sample_docs()).unwrap();

        let results = index.search("hello", 1).unwrap();
        assert!(results.len() <= 1);
    }

    #[test]
    fn search_no_results() {
        let index = Bm25Index::open_in_memory().unwrap();
        index.insert_batch(&sample_docs()).unwrap();

        let results = index.search("xyznonexistent", 10).unwrap();
        assert!(results.is_empty());
    }

    #[test]
    fn delete_by_files_removes_every_path_and_keeps_the_rest() {
        let index = Bm25Index::open_in_memory().unwrap();
        let mut docs = sample_docs();
        docs.push(Bm25Document {
            chunk_id: "src/keep.rs:0",
            file_path: "src/keep.rs",
            content: "fn hello_survivor() {}",
            symbol_name: Some("hello_survivor"),
            language: "rust",
        });
        index.insert_batch(&docs).unwrap();
        let before = index.doc_count().unwrap();

        // src/main.rs has two documents; deleting it and one other path must
        // take all of theirs and none of anyone else's.
        index
            .delete_by_files(&["src/main.rs", "src/lib.py"])
            .unwrap();

        assert_eq!(index.doc_count().unwrap(), before - 3);

        // "hello" occurs in both deleted paths and in src/keep.rs, so every
        // path assertion below can fail while the result set stays non-empty.
        let hits = index.search("hello", 50).unwrap();
        assert!(
            hits.iter()
                .any(|hit| hit.chunk_id.starts_with("src/keep.rs:")),
            "the unrelated hello document must survive"
        );
        for path in ["src/main.rs:", "src/lib.py:"] {
            assert!(
                hits.iter().all(|hit| !hit.chunk_id.starts_with(path)),
                "{path} should have no documents left, got {:?}",
                hits.iter().map(|h| &h.chunk_id).collect::<Vec<_>>()
            );
        }
        // An unrelated path is untouched.
        let remaining = index.search("server", 50).unwrap();
        assert!(
            remaining
                .iter()
                .any(|hit| hit.chunk_id.starts_with("src/server.ts:")),
            "unrelated documents must survive"
        );
    }

    #[test]
    fn delete_by_files_with_no_paths_is_a_no_op() {
        // The update path calls this unconditionally, so an update with
        // nothing deleted or modified must not touch the index — and must not
        // pay for a writer to do nothing.
        let index = Bm25Index::open_in_memory().unwrap();
        index.insert_batch(&sample_docs()).unwrap();
        let before = index.doc_count().unwrap();

        index.delete_by_files(&[]).unwrap();

        assert_eq!(index.doc_count().unwrap(), before);
    }

    #[test]
    fn replacement_deletes_old_documents_before_adding_new_ones() {
        let index = Bm25Index::open_in_memory().unwrap();
        index.insert_batch(&sample_docs()).unwrap();
        let replacement = Bm25Document {
            chunk_id: "src/main.rs:0",
            file_path: "src/main.rs",
            content: "replacementmarker",
            symbol_name: None,
            language: "rust",
        };
        index
            .replace_batch(&["src/main.rs"], &[replacement])
            .unwrap();
        assert_eq!(index.doc_count().unwrap(), 7);
        assert_eq!(
            index.search("replacementmarker", 10).unwrap()[0].chunk_id,
            "src/main.rs:0"
        );
        assert_eq!(
            index
                .search("hello", 50)
                .unwrap()
                .iter()
                .filter(|hit| hit.chunk_id.starts_with("src/main.rs:"))
                .count(),
            0
        );
    }

    #[test]
    fn delete_by_chunk_id() {
        let index = Bm25Index::open_in_memory().unwrap();
        index.insert_batch(&sample_docs()).unwrap();
        assert_eq!(index.doc_count().unwrap(), 8);

        index.delete_by_chunk_id("src/main.rs:0").unwrap();
        assert_eq!(index.doc_count().unwrap(), 7);
    }

    #[test]
    fn clear_index() {
        let index = Bm25Index::open_in_memory().unwrap();
        index.insert_batch(&sample_docs()).unwrap();

        index.clear().unwrap();
        assert_eq!(index.doc_count().unwrap(), 0);
    }

    #[test]
    fn handlerequest_found_by_request() {
        let index = Bm25Index::open_in_memory().unwrap();
        index.insert_batch(&sample_docs()).unwrap();

        let results = index.search("handleRequest", 10).unwrap();
        assert!(!results.is_empty());
        let found = results.iter().any(|r| r.chunk_id == "src/server.ts:0");
        assert!(found, "handleRequest should be found");
    }

    #[test]
    fn filename_queries_rank_config_files() {
        let index = Bm25Index::open_in_memory().unwrap();
        index.insert_batch(&sample_docs()).unwrap();

        let results = index
            .search("Cargo.toml workspace configuration", 10)
            .unwrap();
        assert!(!results.is_empty());
        assert_eq!(results[0].chunk_id, "Cargo.toml:0");
    }

    #[test]
    fn path_boost_prefers_root_config_over_nested_match() {
        let index = Bm25Index::open_in_memory().unwrap();
        index.insert_batch(&sample_docs()).unwrap();

        let results = index
            .search("Cargo.toml workspace configuration", 10)
            .unwrap();
        assert_eq!(results[0].chunk_id, "Cargo.toml:0");
    }

    #[test]
    fn path_boost_prefers_turbo_json_over_pipeline_symbol() {
        let index = Bm25Index::open_in_memory().unwrap();
        index.insert_batch(&sample_docs()).unwrap();

        let results = index
            .search("turbo.json pipeline configuration", 10)
            .unwrap();
        assert_eq!(results[0].chunk_id, "turbo.json:0");
    }

    #[test]
    fn stemming_matches_morphological_variants() {
        let index = Bm25Index::open_in_memory().unwrap();
        index
            .insert_batch(&[Bm25Document {
                chunk_id: "deps.py:0",
                file_path: "fastapi/dependencies/utils.py",
                content: "def solve_dependencies(dependant, sub_dependant):\n    return resolved",
                symbol_name: Some("solve_dependencies"),
                language: "python",
            }])
            .unwrap();

        // "dependency" should match "dependencies" via English stemming.
        let results = index.search("dependency injection", 10).unwrap();
        assert!(
            !results.is_empty(),
            "stemming should match 'dependency' to 'dependencies'"
        );
    }

    #[test]
    fn sanitize_query_strips_possessive_apostrophes() {
        assert_eq!(
            sanitize_query("how pandoc's app module orchestrates"),
            "how pandoc s app module orchestrates"
        );
    }

    #[test]
    fn sanitize_query_neutralizes_tantivy_operators() {
        assert_eq!(
            sanitize_query("NOT NULL -required +must wildcard? * AND OR IN"),
            "not NULL required must wildcard and or in"
        );
    }

    #[test]
    fn sanitize_query_preserves_hyphenated_identifiers() {
        assert_eq!(
            sanitize_query("e-mail client read-line"),
            "e-mail client read-line"
        );
    }

    #[test]
    fn operator_queries_match_plain_terms() {
        let index = Bm25Index::open_in_memory().unwrap();
        index
            .insert_batch(&[
                Bm25Document {
                    chunk_id: "null:0",
                    file_path: "null.sql",
                    content: "NOT NULL constraint",
                    symbol_name: None,
                    language: "sql",
                },
                Bm25Document {
                    chunk_id: "null:1",
                    file_path: "other.sql",
                    content: "NULL value validation",
                    symbol_name: None,
                    language: "sql",
                },
            ])
            .unwrap();

        let ids = |query| {
            index
                .search(query, 10)
                .unwrap()
                .into_iter()
                .map(|result| result.chunk_id)
                .collect::<Vec<_>>()
        };

        assert_eq!(ids("NOT NULL"), ids("not null"));
        assert_eq!(ids("-null"), ids("null"));
        assert_eq!(ids("+null"), ids("null"));
        assert_eq!(ids("* null?"), ids("null"));
        assert_eq!(ids("foo\\bar"), ids("foo bar"));
        assert_eq!(ids("a*b?c"), ids("a b c"));
        assert!(index.search("null", 0).unwrap().is_empty());
        assert!(index.search("   ::()\\*?  ", 10).unwrap().is_empty());
    }

    #[test]
    fn open_existing_refuses_missing_index_without_creating_dir() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("bm25");
        assert!(Bm25Index::open_existing(&missing).is_err());
        assert!(!missing.exists(), "open_existing must not create bm25 dir");
    }

    #[test]
    fn symbol_name_indexes_camel_case_parts_and_long_identifiers() {
        let index = Bm25Index::open_in_memory().unwrap();
        let long_sym = "superlongidentifiernamethatexceedsfortycharacterseasily";
        index
            .insert_chunks(&[crate::types::Chunk {
                id: "src/svc.rs:0".to_string(),
                file_path: "src/svc.rs".to_string(),
                line_start: 1,
                line_end: 3,
                content: format!("pub fn {long_sym}() {{}}"),
                language: crate::types::Language::Rust,
                symbol_type: Some(crate::types::SymbolType::Function),
                symbol_name: Some("handlePaymentWebhook".to_string()),
                part_index: None,
            }])
            .unwrap();
        assert_eq!(
            index.search("webhook", 5).unwrap()[0].chunk_id,
            "src/svc.rs:0"
        );
        assert_eq!(
            index.search(long_sym, 5).unwrap()[0].chunk_id,
            "src/svc.rs:0"
        );
    }
}
