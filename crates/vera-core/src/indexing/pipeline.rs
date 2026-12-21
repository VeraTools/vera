//! Indexing pipeline orchestrator.
//!
//! Coordinates file discovery, parsing, chunking, embedding, and storage
//! into a single `index_repository` entry point. Produces an [`IndexSummary`]
//! describing the work performed.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use tracing::{info, warn};

use super::checkpoint::EmbeddingCheckpoint;
use super::ingest::{
    ParsedFileOutcome, bounded_embedding_parallelism, embed_chunks_with_checkpoint,
    parse_paths_parallel,
};
use super::telemetry::{PhaseSecs, rounded_secs};
use crate::CancellationToken;
use crate::config::VeraConfig;
use crate::discovery::{self, DiscoveryResult};
use crate::embedding::{EmbeddingProvider, EmbeddingRequestStats};
use crate::parsing::references::RawReference;
use crate::parsing::type_relations::RawTypeRelation;
use crate::storage::bm25::Bm25Index;
use crate::storage::metadata::{FileIndexState, FileIndexStatus, MetadataStore};
use crate::storage::vector::VectorStore;
use crate::types::Chunk;

// ── Index summary ────────────────────────────────────────────────────

/// Summary of an indexing run, suitable for display to the user.
#[derive(Debug, Clone, serde::Serialize)]
pub struct IndexSummary {
    /// Number of source files parsed.
    pub files_parsed: usize,
    /// Number of chunks created from parsed files.
    pub chunks_created: usize,
    /// Number of embedding vectors generated.
    pub embeddings_generated: usize,
    /// Number of vectors reused from a previous failed run.
    pub embeddings_reused: usize,
    /// HTTP embedding attempts sent during this run.
    pub embedding_requests: u64,
    /// Immediate retries and requeued resends during this run.
    pub embedding_retries: u64,
    /// HTTP embedding attempts that timed out during this run.
    pub embedding_timeouts: u64,
    /// Batches that exhausted immediate retries during this run.
    pub embedding_failed_batches: u64,
    /// Cumulative busy stage times; overlapping stages are measured independently.
    pub phase_secs: PhaseSecs,
    /// Number of binary files skipped.
    pub binary_skipped: usize,
    /// Number of files skipped due to size threshold.
    pub large_skipped: usize,
    /// Relative paths and sizes (bytes) of files skipped due to size threshold.
    pub large_skipped_paths: Vec<(String, u64)>,
    /// Number of files skipped due to permission or read errors.
    pub error_skipped: usize,
    /// Number of successfully indexed files whose parse trees contained errors.
    pub files_with_tree_sitter_errors: usize,
    /// Number of successfully indexed files that fell back to Tier 0 chunking.
    pub files_using_tier0_fallback: usize,
    /// Files that had parse errors (path + error message).
    pub parse_errors: Vec<FileError>,
    /// Wall-clock elapsed time in seconds.
    pub elapsed_secs: f64,
}

/// A file-level error encountered during indexing.
#[derive(Debug, Clone, serde::Serialize)]
pub struct FileError {
    pub file_path: String,
    pub error: String,
}

// ── Progress reporting ───────────────────────────────────────────────

/// Progress events emitted during indexing.
#[derive(Debug, Clone)]
pub enum IndexProgress {
    /// File discovery complete.
    DiscoveryDone { file_count: usize },
    /// Parsing and chunking complete.
    ParsingDone { chunk_count: usize },
    /// An embedding batch finished. `done` is cumulative chunks embedded so far.
    EmbeddingProgress { done: usize, total: usize },
    /// All embeddings generated.
    EmbeddingDone { count: usize },
    /// Index artifacts written to disk.
    StorageDone,
}

// ── Index directory layout ───────────────────────────────────────────

/// Default index directory name (placed inside the indexed repo).
pub(crate) const INDEX_DIR_NAME: &str = ".vera";

const INDEX_BUILD_SUFFIX: &str = "build";
pub(crate) const INDEX_OLD_SUFFIX: &str = "old";
pub(crate) const INDEX_RESUME_SUFFIX: &str = "resume";
const INDEX_LOCK_SUFFIX: &str = "lock";
pub(crate) const INDEX_STAGING_SUFFIXES: [&str; 3] =
    [INDEX_BUILD_SUFFIX, INDEX_OLD_SUFFIX, INDEX_RESUME_SUFFIX];

/// Subdirectory for BM25 (Tantivy) index files.
const BM25_SUBDIR: &str = "bm25";

/// Filename for SQLite metadata + vector databases.
const METADATA_DB: &str = "metadata.db";
const VECTOR_DB: &str = "vectors.db";

/// Metadata key recording an explicitly non-embedded index.
pub const INDEX_MODE_KEY: &str = "index_mode";
/// Index mode containing only BM25 and metadata stores.
pub const FULL_TEXT_ONLY_MODE: &str = "full_text_only";

/// Maximum number of parsed chunks held by the full-index pipeline at once.
///
/// The actual bound is approximate when a parse group or a single file
/// produces more chunks than the target. With the default embedding byte
/// limit, this bounds live chunk text to roughly `target * max_chunk_bytes`.
const WINDOW_CHUNK_TARGET: usize = 2048;

/// Keep each rayon parse group bounded while a window is being assembled.
pub(crate) const MAX_PARSE_FILE_GROUP: usize = 64;

/// Resolve the index directory for a given repository root.
pub fn index_dir(repo_root: &Path) -> std::path::PathBuf {
    repo_root.join(INDEX_DIR_NAME)
}

/// Whether an existing index was built without embeddings. Missing indexes return false.
pub fn is_full_text_only(index_dir: &Path) -> Result<bool> {
    let metadata_path = index_dir.join(METADATA_DB);
    if !metadata_path.is_file() {
        return Ok(false);
    }
    store_is_full_text_only(&MetadataStore::open_existing(&metadata_path)?)
}

/// Whether an open metadata store records a keyword-only index.
pub(crate) fn store_is_full_text_only(store: &MetadataStore) -> Result<bool> {
    Ok(store.get_index_meta(INDEX_MODE_KEY)?.as_deref() == Some(FULL_TEXT_ONLY_MODE))
}

/// True when `path` lives inside the live index directory, the index lock file,
/// or one of the staging/checkpoint siblings (`.vera.build`, `.vera.old`,
/// `.vera.resume`, `.vera.lock`). Watchers and file discovery must treat these
/// as internal artifacts: reacting to staging or lock writes re-triggers
/// watchers, and indexing them duplicates index content as source.
pub fn path_in_index_artifacts(idx_dir: &Path, path: &Path) -> bool {
    path.starts_with(idx_dir)
        || path == sibling_index_dir(idx_dir, INDEX_LOCK_SUFFIX)
        || INDEX_STAGING_SUFFIXES
            .iter()
            .any(|suffix| path.starts_with(sibling_index_dir(idx_dir, suffix)))
}

// ── Pipeline entry point ─────────────────────────────────────────────

/// Index a repository: discover files, parse, chunk, embed, and store.
///
/// This is the main orchestrator for `vera index <path>`. It:
/// 1. Validates the input path
/// 2. Discovers source files (respecting .gitignore and exclusions)
/// 3. Parses and chunks each file
/// 4. Generates embeddings via the provider
/// 5. Stores metadata, vectors, and BM25 index on disk
///
/// # Arguments
/// - `repo_path` — Path to the repository to index
/// - `provider` — Embedding provider (API-backed or mock)
/// - `config` — Pipeline configuration
///
/// # Errors
/// Returns an error if the path is invalid, not a directory, or storage fails.
pub async fn index_repository<P: EmbeddingProvider>(
    repo_path: &Path,
    provider: &P,
    config: &VeraConfig,
    model_name: &str,
) -> Result<IndexSummary> {
    index_repository_with_cancellation(
        repo_path,
        provider,
        config,
        model_name,
        &CancellationToken::new(),
    )
    .await
}

/// Index a repository while cooperatively observing cancellation.
pub async fn index_repository_with_cancellation<P: EmbeddingProvider>(
    repo_path: &Path,
    provider: &P,
    config: &VeraConfig,
    model_name: &str,
    cancellation: &CancellationToken,
) -> Result<IndexSummary> {
    index_repository_with_progress_and_cancellation(
        repo_path,
        Some(provider),
        config,
        model_name,
        |_| {},
        cancellation,
    )
    .await
}

/// Index a repository and report progress to the supplied callback.
pub async fn index_repository_with_progress<P, F>(
    repo_path: &Path,
    provider: &P,
    config: &VeraConfig,
    model_name: &str,
    on_progress: F,
) -> Result<IndexSummary>
where
    P: EmbeddingProvider,
    F: Fn(IndexProgress) + Send + Sync,
{
    index_repository_with_progress_and_cancellation(
        repo_path,
        Some(provider),
        config,
        model_name,
        on_progress,
        &CancellationToken::new(),
    )
    .await
}

/// Index a repository with progress reporting and cooperative cancellation.
pub async fn index_repository_with_progress_and_cancellation<P, F>(
    repo_path: &Path,
    provider: Option<&P>,
    config: &VeraConfig,
    model_name: &str,
    on_progress: F,
    cancellation: &CancellationToken,
) -> Result<IndexSummary>
where
    P: EmbeddingProvider,
    F: Fn(IndexProgress) + Send + Sync,
{
    index_repository_with_progress_and_cancellation_with_replace(
        repo_path,
        provider,
        config,
        model_name,
        on_progress,
        cancellation,
        true,
    )
    .await
}

/// Index a repository, refusing to overwrite a usable index unless `replace_existing` is set.
pub async fn index_repository_with_progress_and_cancellation_with_replace<P, F>(
    repo_path: &Path,
    provider: Option<&P>,
    config: &VeraConfig,
    model_name: &str,
    on_progress: F,
    cancellation: &CancellationToken,
    replace_existing: bool,
) -> Result<IndexSummary>
where
    P: EmbeddingProvider,
    F: Fn(IndexProgress) + Send + Sync,
{
    index_repository_with_progress_and_cancellation_with_window_target_and_replace(
        repo_path,
        provider,
        config,
        model_name,
        on_progress,
        cancellation,
        WINDOW_CHUNK_TARGET,
        replace_existing,
    )
    .await
}

/// Run the full-index pipeline with an explicit chunk-window target.
/// Production uses `WINDOW_CHUNK_TARGET`; tests lower it to exercise staging windows.
#[cfg(test)]
pub(crate) async fn index_repository_with_progress_and_cancellation_with_window_target<P, F>(
    repo_path: &Path,
    provider: Option<&P>,
    config: &VeraConfig,
    model_name: &str,
    on_progress: F,
    cancellation: &CancellationToken,
    window_chunk_target: usize,
) -> Result<IndexSummary>
where
    P: EmbeddingProvider,
    F: Fn(IndexProgress) + Send + Sync,
{
    index_repository_with_progress_and_cancellation_with_window_target_and_replace(
        repo_path,
        provider,
        config,
        model_name,
        on_progress,
        cancellation,
        window_chunk_target,
        true,
    )
    .await
}

#[allow(
    clippy::too_many_arguments,
    reason = "Internal orchestrator threads window sizing and overwrite control from public wrappers"
)]
async fn index_repository_with_progress_and_cancellation_with_window_target_and_replace<P, F>(
    repo_path: &Path,
    provider: Option<&P>,
    config: &VeraConfig,
    model_name: &str,
    on_progress: F,
    cancellation: &CancellationToken,
    window_chunk_target: usize,
    replace_existing: bool,
) -> Result<IndexSummary>
where
    P: EmbeddingProvider,
    F: Fn(IndexProgress) + Send + Sync,
{
    let start = Instant::now();
    let initial_stats = provider
        .and_then(EmbeddingProvider::stats)
        .map_or(EmbeddingRequestStats::default(), |stats| stats.snapshot());
    let mut phase_secs = PhaseSecs::default();
    cancellation.check()?;
    let window_chunk_target = window_chunk_target.max(1);

    // ── 1. Validate path ─────────────────────────────────────────
    if !repo_path.exists() {
        bail!("path does not exist: {}", repo_path.display());
    }
    if !repo_path.is_dir() {
        bail!("path is not a directory: {}", repo_path.display());
    }

    let repo_root = repo_path
        .canonicalize()
        .with_context(|| format!("failed to resolve path: {}", repo_path.display()))?;

    info!(path = %repo_root.display(), "starting indexing");

    let idx_dir = index_dir(&repo_root);
    super::ensure_not_vera_home(&idx_dir)?;

    // Acquire lock, recover interrupted directories, and verify replaceability
    // off the async reactor thread so cancellation and timers stay responsive.
    let (_index_lock, discovery, discovery_elapsed) = {
        let idx_dir = idx_dir.clone();
        let repo_root = repo_root.clone();
        let indexing_config = config.indexing.clone();
        let cancellation = cancellation.clone();
        tokio::task::spawn_blocking(move || -> Result<_> {
            let index_lock =
                crate::indexing::lock::IndexLock::acquire_blocking_for_index_dir_cancellable(
                    &idx_dir,
                    &cancellation,
                )
                .context("failed to acquire index lock")?;
            recover_index_directories(&idx_dir).context("failed to recover index directories")?;
            super::ensure_replaceable_under_lock(&repo_root, replace_existing)?;
            let discovery_start = Instant::now();
            let discovery = discovery::discover_files_with_cancellation(
                &repo_root,
                &indexing_config,
                &cancellation,
            )
            .context("file discovery failed")?;
            Ok((index_lock, discovery, discovery_start.elapsed()))
        })
        .await
        .map_err(|error| anyhow::anyhow!("index setup task panicked: {error}"))??
    };
    phase_secs.discovery = rounded_secs(discovery_elapsed);
    let checkpoint = provider
        .and_then(|provider| EmbeddingCheckpoint::for_provider(&idx_dir, provider, model_name));

    if discovery.files.is_empty() {
        if discovery.error_skipped > 0 {
            bail!(
                "file discovery encountered {} read/traversal errors and found no indexable files; keeping any existing index intact",
                discovery.error_skipped
            );
        }
        drop(checkpoint);
        EmbeddingCheckpoint::remove(&idx_dir);
        // An index of files that no longer exist would keep serving them.
        if idx_dir.exists() {
            std::fs::remove_dir_all(&idx_dir).with_context(|| {
                format!("failed to remove outdated index: {}", idx_dir.display())
            })?;
        }
        return Ok(IndexSummary {
            files_parsed: 0,
            chunks_created: 0,
            embeddings_generated: 0,
            embeddings_reused: 0,
            embedding_requests: 0,
            embedding_retries: 0,
            embedding_timeouts: 0,
            embedding_failed_batches: 0,
            phase_secs,
            binary_skipped: discovery.binary_skipped,
            large_skipped: discovery.large_skipped,
            large_skipped_paths: discovery.large_skipped_paths.clone(),
            error_skipped: discovery.error_skipped,
            files_with_tree_sitter_errors: 0,
            files_using_tier0_fallback: 0,
            parse_errors: Vec::new(),
            elapsed_secs: start.elapsed().as_secs_f64(),
        });
    }

    info!(
        files = discovery.files.len(),
        binary_skipped = discovery.binary_skipped,
        large_skipped = discovery.large_skipped,
        error_skipped = discovery.error_skipped,
        "file discovery complete"
    );
    on_progress(IndexProgress::DiscoveryDone {
        file_count: discovery.files.len(),
    });

    // Build into a sibling directory. The guard removes it on every error or
    // cancellation, leaving the previous live index untouched until swap.
    let mut staging = StagingIndex::new(&idx_dir).context("failed to create staging index")?;

    // Store windows on a dedicated blocking thread. Every error/cancel exit
    // below awaits `stores.abort().await` and any in-flight `parse_ahead` task
    // before `staging` or `_index_lock` drops.
    let mut stores = StoreHandle::spawn(
        staging.build_dir.clone(),
        provider.map(|provider| (model_name.to_string(), provider.document_prefix_identity())),
        cancellation.clone(),
    );

    // ── 3. Parse, embed, and store bounded windows ───────────────
    let (batch_size, max_concurrent_requests) = bounded_embedding_parallelism(config, "index");

    let parse_group_size = window_chunk_target.min(MAX_PARSE_FILE_GROUP);
    let discovery = Arc::new(discovery);
    let repo_root = Arc::new(repo_root);
    let mut parsed_chunk_count = 0;
    let mut embedded_count = 0;
    let mut parse_errors = Vec::new();
    let mut file_hashes = Vec::new();
    let mut files_with_tree_sitter_errors = 0usize;
    let mut files_using_tier0_fallback = 0usize;
    let mut parse_busy = Duration::ZERO;
    let mut embed_busy = Duration::ZERO;

    let spawn_parse = |start_file_index: usize| {
        let discovery = Arc::clone(&discovery);
        let repo_root = Arc::clone(&repo_root);
        let config = config.clone();
        let cancellation = cancellation.clone();
        tokio::task::spawn_blocking(move || {
            let parse_start = Instant::now();
            let window = parse_window(
                &discovery,
                start_file_index,
                window_chunk_target,
                parse_group_size,
                &repo_root,
                &config,
                &cancellation,
            )?;
            Ok::<_, anyhow::Error>((window, parse_start.elapsed()))
        })
    };

    let total_files = discovery.files.len();
    let mut parse_ahead = (0 < total_files).then(|| spawn_parse(0));

    let loop_result: Result<()> = async {
        while let Some(handle) = parse_ahead.take() {
            cancellation.check()?;
            let (window, parse_duration) = handle
                .await
                .map_err(|error| anyhow::anyhow!("parse task panicked: {error}"))??;
            parse_busy += parse_duration;
            let next_file_index = window.next_file_index;
            parse_ahead = (next_file_index < total_files).then(|| spawn_parse(next_file_index));

            parsed_chunk_count += window.chunks.len();
            if next_file_index == total_files {
                info!(
                    chunks = parsed_chunk_count,
                    parse_errors = window.parse_errors.len() + parse_errors.len(),
                    "parsing complete"
                );
                on_progress(IndexProgress::ParsingDone {
                    chunk_count: parsed_chunk_count,
                });
            }

            parse_errors.extend(window.parse_errors);
            file_hashes.extend(window.file_hashes);
            files_with_tree_sitter_errors += count_tree_sitter_error_files(&window.file_states);
            files_using_tier0_fallback += count_tier0_fallback_files(&window.file_states);

            cancellation.check()?;
            let mut embeddings = if let Some(provider) =
                provider.filter(|_| !window.chunks.is_empty())
            {
                let embedded_before_window = embedded_count;
                let parsed_through_window = parsed_chunk_count;
                let window_batch_size = batch_size.min(window_chunk_target);
                let progress_cb = |done: usize, _total: usize| {
                    on_progress(IndexProgress::EmbeddingProgress {
                        done: embedded_before_window + done,
                        total: parsed_through_window,
                    });
                };
                let embed_start = Instant::now();
                let embeddings = embed_chunks_with_checkpoint(
                    provider,
                    &window.chunks,
                    window_batch_size,
                    max_concurrent_requests,
                    config.indexing.max_chunk_bytes,
                    cancellation,
                    checkpoint.as_ref(),
                    || {
                        if replace_existing && super::usable_index_exists_under_lock(&repo_root) {
                            "index --replace"
                        } else {
                            "index"
                        }
                    },
                    progress_cb,
                )
                .await;
                embed_busy += embed_start.elapsed();
                embeddings?
            } else {
                Vec::new()
            };
            let window_dim =
                super::truncate_embeddings(&mut embeddings, config.embedding.max_stored_dim);
            embedded_count += embeddings.len();
            stores
                .send_window(WindowStore {
                    chunks: window.chunks,
                    embeddings,
                    window_dim,
                    file_states: window.file_states,
                    refs: window.refs,
                    type_relations: window.type_relations,
                })
                .await?;

            cancellation.check()?;
        }
        Ok(())
    }
    .await;

    if let Err(error) = loop_result {
        if let Some(handle) = parse_ahead.take() {
            let _ = handle.await;
        }
        stores.abort().await;
        return Err(error);
    }

    if parsed_chunk_count == 0 {
        phase_secs.parse = rounded_secs(parse_busy);
        phase_secs.store = rounded_secs(stores.abort().await);
        drop(checkpoint);
        EmbeddingCheckpoint::remove(&idx_dir);
        if parse_errors.is_empty() && discovery.error_skipped == 0 && idx_dir.exists() {
            std::fs::remove_dir_all(&idx_dir).with_context(|| {
                format!("failed to remove outdated index: {}", idx_dir.display())
            })?;
        }
        return Ok(IndexSummary {
            files_parsed: discovery.files.len() - parse_errors.len(),
            chunks_created: 0,
            embeddings_generated: 0,
            embeddings_reused: 0,
            embedding_requests: 0,
            embedding_retries: 0,
            embedding_timeouts: 0,
            embedding_failed_batches: 0,
            phase_secs,
            binary_skipped: discovery.binary_skipped,
            large_skipped: discovery.large_skipped,
            large_skipped_paths: discovery.large_skipped_paths.clone(),
            error_skipped: discovery.error_skipped,
            files_with_tree_sitter_errors,
            files_using_tier0_fallback,
            parse_errors,
            elapsed_secs: start.elapsed().as_secs_f64(),
        });
    }

    on_progress(IndexProgress::EmbeddingDone {
        count: embedded_count,
    });

    // Publication is synchronous, so cancellation must win before any artifact is replaced.
    if let Err(error) = cancellation.check() {
        stores.abort().await;
        return Err(error);
    }
    // The worker commits the BM25 index, applies the empty-vector
    // dimensionality fallback, and certifies the build before replying.
    let store_busy = stores
        .finish(provider.is_some(), file_hashes, config.indexing.clone())
        .await?;
    cancellation.check()?;

    let publication_start = Instant::now();
    {
        let idx_dir = idx_dir.clone();
        let build_dir = staging.build_dir.clone();
        let old_dir = staging.old_dir.clone();
        tokio::task::spawn_blocking(move || swap_staging_index(&idx_dir, &build_dir, &old_dir))
            .await
            .map_err(|error| anyhow::anyhow!("index publication task panicked: {error}"))?
            .context("failed to publish staged index")?;
    }
    staging.committed = true;
    // A published full build supersedes saved progress from any backend.
    let embeddings_reused = checkpoint
        .as_ref()
        .map_or(0, EmbeddingCheckpoint::reused_count);
    drop(checkpoint);
    EmbeddingCheckpoint::remove(&idx_dir);
    phase_secs.parse = rounded_secs(parse_busy);
    phase_secs.embed = rounded_secs(embed_busy);
    phase_secs.store = rounded_secs(store_busy + publication_start.elapsed());
    let stats = provider
        .and_then(EmbeddingProvider::stats)
        .map_or(EmbeddingRequestStats::default(), |stats| stats.snapshot())
        .since(initial_stats);

    let files_parsed = discovery.files.len() - parse_errors.len();
    let summary = IndexSummary {
        files_parsed,
        chunks_created: parsed_chunk_count,
        embeddings_generated: embedded_count,
        embeddings_reused,
        embedding_requests: stats.requests,
        embedding_retries: stats.retries,
        embedding_timeouts: stats.timeouts,
        embedding_failed_batches: stats.failed_batches,
        phase_secs,
        binary_skipped: discovery.binary_skipped,
        large_skipped: discovery.large_skipped,
        large_skipped_paths: discovery.large_skipped_paths.clone(),
        error_skipped: discovery.error_skipped,
        files_with_tree_sitter_errors,
        files_using_tier0_fallback,
        parse_errors,
        elapsed_secs: start.elapsed().as_secs_f64(),
    };

    info!(index_dir = %idx_dir.display(), "index artifacts written");
    on_progress(IndexProgress::StorageDone);

    Ok(summary)
}

// ── Internal helpers ─────────────────────────────────────────────────

/// One parsed window of the full-index pipeline.
struct ParsedWindow {
    chunks: Vec<Chunk>,
    parse_errors: Vec<FileError>,
    file_hashes: Vec<crate::storage::metadata::StampedFileHash>,
    refs: Vec<(String, Vec<RawReference>)>,
    type_relations: Vec<(String, Vec<RawTypeRelation>)>,
    file_states: Vec<FileIndexState>,
    next_file_index: usize,
}

/// Parse file groups into a window holding at least `window_chunk_target`
/// chunks (bounded above by the target plus one group). Pure with respect to
/// the index: it only reads source files, so it can run ahead of storage on a
/// blocking thread.
fn parse_window(
    discovery: &DiscoveryResult,
    start_file_index: usize,
    window_chunk_target: usize,
    parse_group_size: usize,
    repo_root: &Path,
    config: &VeraConfig,
    cancellation: &CancellationToken,
) -> Result<ParsedWindow> {
    let mut window = ParsedWindow {
        chunks: Vec::new(),
        parse_errors: Vec::new(),
        file_hashes: Vec::new(),
        refs: Vec::new(),
        type_relations: Vec::new(),
        file_states: Vec::new(),
        next_file_index: start_file_index,
    };

    while window.next_file_index < discovery.files.len()
        && (window.next_file_index == start_file_index || window.chunks.len() < window_chunk_target)
    {
        let group_end = (window.next_file_index + parse_group_size).min(discovery.files.len());
        let (
            chunks,
            group_parse_errors,
            group_file_hashes,
            group_refs,
            group_type_relations,
            group_file_states,
        ) = parse_discovered_files_parallel(
            discovery,
            &discovery.files[window.next_file_index..group_end],
            repo_root,
            config,
            cancellation,
        )?;
        window.next_file_index = group_end;
        window.chunks.extend(chunks);
        window.parse_errors.extend(group_parse_errors);
        window.file_hashes.extend(group_file_hashes);
        window.refs.extend(group_refs);
        window.type_relations.extend(group_type_relations);
        window.file_states.extend(group_file_states);
    }

    Ok(window)
}

/// One parsed and embedded window handed to the store worker.
struct WindowStore {
    chunks: Vec<Chunk>,
    embeddings: Vec<(String, Vec<f32>)>,
    window_dim: usize,
    file_states: Vec<FileIndexState>,
    refs: Vec<(String, Vec<RawReference>)>,
    type_relations: Vec<(String, Vec<RawTypeRelation>)>,
}

/// Commands for the staging store worker.
enum StoreCommand {
    Window(WindowStore),
    Finish {
        /// Set when the build parsed chunks but no embedding ever produced a
        /// stored dimension, triggering the empty-vector fallback store.
        create_fallback_vector_store: bool,
        file_hashes: Vec<crate::storage::metadata::StampedFileHash>,
        indexing_config: crate::config::IndexingConfig,
    },
}

/// Sending end of the staging store worker plus its join handle.
///
/// Dropping the handle without `finish` or `abort` closes the channel; the
/// worker drains the bounded queue, observes the hangup, and exits without
/// committing or certifying anything. In-flight work is bounded by the
/// channel capacity, so a dropped worker terminates on its own while the
/// staging guard removes the build directory.
struct StoreHandle {
    tx: tokio::sync::mpsc::Sender<StoreCommand>,
    worker: Option<tokio::task::JoinHandle<Result<Duration>>>,
}

impl StoreHandle {
    fn spawn(
        build_dir: PathBuf,
        embedding_identity: Option<(String, String)>,
        cancellation: CancellationToken,
    ) -> Self {
        // Capacity bounds in-flight windows to one being stored plus one
        // queued, applying backpressure to the embed stage if stores lag.
        let (tx, rx) = tokio::sync::mpsc::channel(1);
        let worker = tokio::task::spawn_blocking(move || {
            store_worker(&build_dir, embedding_identity, cancellation, rx)
        });
        Self {
            tx,
            worker: Some(worker),
        }
    }

    async fn send_window(&mut self, job: WindowStore) -> Result<()> {
        if self.tx.send(StoreCommand::Window(job)).await.is_err() {
            // The worker stopped; surface its real error rather than the
            // channel's.
            self.join().await?;
            anyhow::bail!("store worker stopped without reporting an error");
        }
        Ok(())
    }

    async fn finish(
        mut self,
        create_fallback_vector_store: bool,
        file_hashes: Vec<crate::storage::metadata::StampedFileHash>,
        indexing_config: crate::config::IndexingConfig,
    ) -> Result<Duration> {
        if self
            .tx
            .send(StoreCommand::Finish {
                create_fallback_vector_store,
                file_hashes,
                indexing_config,
            })
            .await
            .is_err()
        {
            self.join().await?;
            anyhow::bail!("store worker stopped before finalization");
        }
        self.join().await
    }

    /// Close the channel and wait for the worker to drain and exit. Used on
    /// error paths; the worker's own result is superseded by the error the
    /// caller is already returning.
    async fn abort(mut self) -> Duration {
        drop(self.tx);
        if let Some(worker) = self.worker.take() {
            return worker.await.ok().and_then(Result::ok).unwrap_or_default();
        }
        Duration::ZERO
    }

    async fn join(&mut self) -> Result<Duration> {
        if let Some(worker) = self.worker.take() {
            return worker
                .await
                .map_err(|error| anyhow::anyhow!("store worker panicked: {error}"))?;
        }
        Ok(Duration::ZERO)
    }
}

/// Apply parsed and embedded windows to the staging stores in order.
///
/// Owns every staging store so window storage overlaps parsing and embedding
/// on other threads. Replies through the join handle only at `Finish` — after
/// the single BM25 commit and index certification — or at the first failure.
/// A channel hangup without `Finish` means the build was abandoned; nothing
/// is committed and the staging guard removes the directory.
fn open_staging_metadata<'a>(
    slot: &'a mut Option<MetadataStore>,
    build_dir: &Path,
    embedding_identity: &Option<(String, String)>,
) -> Result<&'a MetadataStore> {
    if slot.is_none() {
        let store = MetadataStore::open(&build_dir.join(METADATA_DB))
            .context("failed to open staging metadata store")?;
        store.in_transaction(|store| {
            if let Some((model_name, document_prefix)) = embedding_identity {
                store
                    .set_index_meta("model_name", model_name)
                    .context("failed to store model_name")?;
                store
                    .set_index_meta("document_prefix", document_prefix)
                    .context("failed to store document_prefix")?;
            } else {
                store
                    .set_index_meta(INDEX_MODE_KEY, FULL_TEXT_ONLY_MODE)
                    .context("failed to store index mode")?;
            }
            Ok(())
        })?;
        *slot = Some(store);
    }
    Ok(slot.as_ref().expect("metadata store initialized"))
}

fn store_worker(
    build_dir: &Path,
    embedding_identity: Option<(String, String)>,
    cancellation: CancellationToken,
    mut rx: tokio::sync::mpsc::Receiver<StoreCommand>,
) -> Result<Duration> {
    if cancellation.is_cancelled() {
        return Ok(Duration::ZERO);
    }
    // Open staging stores lazily on the first window/finish command so early
    // cancellations and zero-chunk runs avoid SQLite WAL fsyncs and Tantivy
    // writer allocations/teardown altogether.
    let mut metadata_store: Option<MetadataStore> = None;
    let mut bm25_writer: Option<crate::storage::bm25::Bm25BulkWriter> = None;
    let mut vector_writer: Option<crate::storage::vector::VectorBulkWriter> = None;
    let mut stored_dim = None;
    let mut busy = Duration::ZERO;

    while let Some(command) = rx.blocking_recv() {
        let command_start = Instant::now();
        match command {
            StoreCommand::Window(job) => {
                cancellation.check()?;
                let metadata_store =
                    open_staging_metadata(&mut metadata_store, build_dir, &embedding_identity)?;
                if job.chunks.is_empty() {
                    // Parse-error-only windows still need their file state and
                    // parse artifacts persisted if a later window has chunks.
                    metadata_store.in_transaction(|store| {
                        store
                            .insert_file_states(&job.file_states)
                            .context("failed to store file index states")?;
                        store
                            .insert_parse_artifacts_batch(&job.refs, &job.type_relations)
                            .context("failed to store references and type relations")?;
                        Ok(())
                    })?;
                    busy += command_start.elapsed();
                    continue;
                }
                metadata_store.in_transaction(|store| {
                    store
                        .insert_chunks(&job.chunks)
                        .context("failed to insert chunk metadata")?;
                    store
                        .insert_file_states(&job.file_states)
                        .context("failed to store file index states")?;
                    store
                        .insert_parse_artifacts_batch(&job.refs, &job.type_relations)
                        .context("failed to store references and type relations")?;
                    Ok(())
                })?;

                if !job.embeddings.is_empty() {
                    if let Some(existing_dim) = stored_dim {
                        anyhow::ensure!(
                            existing_dim == job.window_dim,
                            "embedding dimension changed between windows: expected {}, got {}",
                            existing_dim,
                            job.window_dim
                        );
                    } else {
                        let writer = VectorStore::begin_bulk_build(
                            &build_dir.join(VECTOR_DB),
                            job.window_dim,
                        )
                        .context("failed to open staging vector bulk writer")?;
                        metadata_store
                            .set_index_meta("embedding_dim", &job.window_dim.to_string())
                            .context("failed to store embedding_dim")?;
                        vector_writer = Some(writer);
                        stored_dim = Some(job.window_dim);
                    }
                }
                if let Some(vector_writer) = vector_writer.as_mut() {
                    let batch: Vec<(&str, &[f32])> = job
                        .embeddings
                        .iter()
                        .map(|(id, vector)| (id.as_str(), vector.as_slice()))
                        .collect();
                    // The staging store is freshly created, so every chunk id
                    // is new and the re-insert defenses of insert_batch
                    // cannot match.
                    vector_writer
                        .insert_batch_fresh(&batch)
                        .context("failed to insert vectors")?;
                }
                let writer = match bm25_writer.as_mut() {
                    Some(writer) => writer,
                    None => {
                        let bm25_index = Bm25Index::open(&build_dir.join(BM25_SUBDIR))
                            .context("failed to open staging BM25 index")?;
                        let writer = bm25_index
                            .begin_bulk_build()
                            .context("failed to open bulk BM25 writer")?;
                        bm25_writer.insert(writer)
                    }
                };
                writer
                    .insert_chunks(&job.chunks)
                    .context("failed to insert BM25 documents")?;
            }
            StoreCommand::Finish {
                create_fallback_vector_store,
                file_hashes,
                indexing_config,
            } => {
                cancellation.check()?;
                let metadata_store =
                    open_staging_metadata(&mut metadata_store, build_dir, &embedding_identity)?;
                // A provider returning no vectors is not expected, but
                // preserve the empty-vector dimensionality fallback for a
                // non-empty parsed corpus.
                if create_fallback_vector_store && stored_dim.is_none() {
                    let fallback_dim = 4096;
                    let _store = VectorStore::open(&build_dir.join(VECTOR_DB), fallback_dim)
                        .context("failed to open staging vector store")?;
                    metadata_store
                        .set_index_meta("embedding_dim", &fallback_dim.to_string())
                        .context("failed to store embedding_dim")?;
                }
                if let Some(writer) = vector_writer.take() {
                    writer
                        .finish()
                        .context("failed to finalize staging vector sidecar")?;
                }
                // Commit the BM25 index once for the whole build.
                // Certification stays last: it attests that every staged
                // insert, BM25 included, landed.
                if let Some(writer) = bm25_writer.take() {
                    writer.finish().context("failed to commit BM25 index")?;
                } else {
                    let _bm25_index = Bm25Index::open(&build_dir.join(BM25_SUBDIR))
                        .context("failed to open staging BM25 index")?;
                }
                publish_index_certification(metadata_store, &file_hashes, &indexing_config)
                    .context("failed to publish index freshness metadata")?;
                return Ok(busy + command_start.elapsed());
            }
        }
        busy += command_start.elapsed();
    }
    Ok(busy)
}

/// Parse all discovered files in parallel using rayon and collect chunks.
///
/// Each file is read and parsed on a rayon thread pool worker. Results
/// are collected and flattened. Files that fail parsing are recorded as
/// errors but do not abort the pipeline. Also computes content hashes
/// for incremental indexing support.
#[allow(
    clippy::type_complexity,
    reason = "One parse window returns aligned chunks, errors, hashes, references, relations, and file states."
)]
pub(crate) fn parse_discovered_files_parallel(
    discovery: &DiscoveryResult,
    files: &[discovery::DiscoveredFile],
    repo_root: &Path,
    config: &VeraConfig,
    cancellation: &CancellationToken,
) -> Result<(
    Vec<Chunk>,
    Vec<FileError>,
    Vec<crate::storage::metadata::StampedFileHash>,
    Vec<(String, Vec<RawReference>)>,
    Vec<(String, Vec<RawTypeRelation>)>,
    Vec<FileIndexState>,
)> {
    let rel_paths: Vec<&str> = files.iter().map(|f| f.relative_path.as_str()).collect();
    let outcomes = parse_paths_parallel(
        &discovery.root_dir,
        &rel_paths,
        repo_root,
        config,
        cancellation,
    )?;

    let mut all_chunks = Vec::new();
    let mut parse_errors = Vec::new();
    let mut file_hashes = Vec::new();
    let mut all_refs = Vec::new();
    let mut all_type_relations = Vec::new();
    let mut file_states = Vec::new();
    for outcome in outcomes {
        match outcome {
            ParsedFileOutcome::Parsed { file, parse_error } => {
                let file = *file;
                all_chunks.extend(file.chunks);
                if let Some(error) = parse_error {
                    parse_errors.push(error);
                }
                file_hashes.push((file.path.clone(), file.hash, file.stamp));
                if !file.references.is_empty() {
                    all_refs.push((file.path.clone(), file.references));
                }
                if !file.type_relations.is_empty() {
                    all_type_relations.push((file.path.clone(), file.type_relations));
                }
                file_states.push(file.state);
            }
            ParsedFileOutcome::ReadError { file_path, error } => {
                parse_errors.push(FileError { file_path, error });
            }
        }
    }

    Ok((
        all_chunks,
        parse_errors,
        file_hashes,
        all_refs,
        all_type_relations,
        file_states,
    ))
}

struct StagingIndex {
    build_dir: PathBuf,
    old_dir: PathBuf,
    committed: bool,
}

impl StagingIndex {
    fn new(idx_dir: &Path) -> Result<Self> {
        let build_dir = sibling_index_dir(idx_dir, INDEX_BUILD_SUFFIX);
        let old_dir = sibling_index_dir(idx_dir, INDEX_OLD_SUFFIX);
        if build_dir.exists() {
            std::fs::remove_dir_all(&build_dir).with_context(|| {
                format!(
                    "failed to remove stale staging dir: {}",
                    build_dir.display()
                )
            })?;
        }
        std::fs::create_dir_all(&build_dir)
            .with_context(|| format!("failed to create staging dir: {}", build_dir.display()))?;
        Ok(Self {
            build_dir,
            old_dir,
            committed: false,
        })
    }
}

impl Drop for StagingIndex {
    fn drop(&mut self) {
        if !self.committed {
            let _ = std::fs::remove_dir_all(&self.build_dir);
        }
    }
}

pub(crate) fn sibling_index_dir(idx_dir: &Path, suffix: &str) -> PathBuf {
    let name = idx_dir
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or(INDEX_DIR_NAME);
    idx_dir
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(format!("{name}.{suffix}"))
}

pub(crate) fn recover_index_directories(idx_dir: &Path) -> Result<()> {
    let build_dir = sibling_index_dir(idx_dir, INDEX_BUILD_SUFFIX);
    let old_dir = sibling_index_dir(idx_dir, INDEX_OLD_SUFFIX);
    if !idx_dir.exists() && old_dir.exists() {
        std::fs::rename(&old_dir, idx_dir).with_context(|| {
            format!(
                "failed to restore previous index from {}",
                old_dir.display()
            )
        })?;
    }
    if build_dir.exists() {
        std::fs::remove_dir_all(&build_dir).with_context(|| {
            format!(
                "failed to remove stale staging dir: {}",
                build_dir.display()
            )
        })?;
    }
    if old_dir.exists() {
        std::fs::remove_dir_all(&old_dir)
            .with_context(|| format!("failed to remove stale old index: {}", old_dir.display()))?;
    }
    Ok(())
}

pub(crate) fn swap_staging_index(idx_dir: &Path, build_dir: &Path, old_dir: &Path) -> Result<()> {
    if old_dir.exists() {
        std::fs::remove_dir_all(old_dir)
            .with_context(|| format!("failed to remove old index: {}", old_dir.display()))?;
    }
    if idx_dir.exists() {
        std::fs::rename(idx_dir, old_dir).with_context(|| {
            format!(
                "failed to move live index to temporary path: {}",
                old_dir.display()
            )
        })?;
    }
    if let Err(error) = std::fs::rename(build_dir, idx_dir) {
        if old_dir.exists() && !idx_dir.exists() {
            let _ = std::fs::rename(old_dir, idx_dir);
        }
        return Err(error)
            .with_context(|| format!("failed to publish staging index as {}", idx_dir.display()));
    }
    if old_dir.exists()
        && let Err(error) = std::fs::remove_dir_all(old_dir)
    {
        // The new index is already live at `idx_dir`. A concurrent reader
        // holding an open handle in `old_dir` (especially on Windows) must not
        // fail the already-published build; startup recovery cleans it up.
        warn!(
            path = %old_dir.display(),
            %error,
            "published new index, but could not immediately remove previous index directory"
        );
    }
    Ok(())
}

fn publish_index_certification(
    metadata_store: &MetadataStore,
    file_hashes: &[crate::storage::metadata::StampedFileHash],
    indexing_config: &crate::config::IndexingConfig,
) -> Result<()> {
    // Hashes and the freshness stamp certify the index current, so they are
    // written only after every staged metadata, vector, and BM25 insert has
    // completed. A failure before this publication leaves the staging build
    // uncertified and the previous live index untouched. The swap happens
    // only after these writes succeed.
    let borrowed: Vec<_> = file_hashes
        .iter()
        .map(|(path, hash, stamp)| (path.as_str(), hash.as_str(), stamp.as_deref()))
        .collect();
    metadata_store.in_transaction(|store| {
        store
            .set_file_hashes_with_stamps(&borrowed)
            .context("failed to store file hashes")?;
        super::freshness::record_index_snapshot(store, indexing_config)
            .context("failed to store index freshness metadata")?;
        Ok(())
    })
}

pub(crate) fn count_tree_sitter_error_files(file_states: &[FileIndexState]) -> usize {
    file_states
        .iter()
        .filter(|state| state.status == FileIndexStatus::Indexed && state.tree_has_error)
        .count()
}

pub(crate) fn count_tier0_fallback_files(file_states: &[FileIndexState]) -> usize {
    file_states
        .iter()
        .filter(|state| state.status == FileIndexStatus::Indexed && state.tier0_fallback)
        .count()
}

#[cfg(test)]
#[path = "pipeline_tests.rs"]
mod tests;

#[cfg(test)]
mod resume_tests {
    use super::*;
    use crate::embedding::EmbeddingError;
    use crate::embedding::test_helpers::{CheckpointProvider, MockProvider};
    use crate::retrieval::search_service::SearchContext;
    use crate::types::SearchFilters;
    use tempfile::tempdir;

    fn config() -> VeraConfig {
        let mut config = VeraConfig::default();
        config.embedding.batch_size = 1;
        config.embedding.max_concurrent_requests = 1;
        config.embedding.max_stored_dim = 2;
        config
    }

    fn write_corpus(root: &Path) {
        for index in 0..4 {
            std::fs::write(
                root.join(format!("file_{index}.rs")),
                format!("pub fn item_{index}() {{}}\n"),
            )
            .unwrap();
        }
    }

    /// Read actual stored vectors, not search distances, to compare builds exactly.
    fn vectors(idx_dir: &Path) -> Vec<(String, Vec<f32>)> {
        let store = VectorStore::open_existing_readonly(&idx_dir.join(VECTOR_DB), 2).unwrap();
        store.read_all_vectors().unwrap()
    }

    async fn windowed(
        root: &Path,
        provider: &CheckpointProvider,
        target: usize,
    ) -> Result<IndexSummary> {
        index_repository_with_progress_and_cancellation_with_window_target(
            root,
            Some(provider),
            &config(),
            "checkpoint-model",
            |_| {},
            &CancellationToken::new(),
            target,
        )
        .await
    }

    #[tokio::test]
    async fn failed_build_resumes_saved_embeddings_and_preserves_live_index() {
        let reference = tempdir().unwrap();
        write_corpus(reference.path());
        let baseline_provider = CheckpointProvider::new(None);
        let baseline = windowed(reference.path(), &baseline_provider, 4)
            .await
            .unwrap();
        assert_eq!(baseline.chunks_created, 4);
        let expected_vectors = vectors(&index_dir(reference.path()));

        for existing_index in [false, true] {
            let root = tempdir().unwrap();
            write_corpus(root.path());
            let idx_dir = index_dir(root.path());
            if existing_index {
                windowed(root.path(), &CheckpointProvider::new(None), 4)
                    .await
                    .unwrap();
            }
            let failing = CheckpointProvider::new(Some(3));
            let error = windowed(root.path(), &failing, 1).await.unwrap_err();
            assert!(
                error.to_string().contains("2 embeddings saved"),
                "{error:#}"
            );
            let expected_command = if existing_index {
                "`vera index --replace`"
            } else {
                "`vera index`"
            };
            assert!(error.to_string().contains(expected_command), "{error:#}");
            assert!(error.downcast_ref::<EmbeddingError>().is_some());
            assert!(root.path().join(".vera.resume/embeddings.db").is_file());
            assert!(!root.path().join(".vera.build").exists());
            if existing_index {
                assert_eq!(vectors(&idx_dir), expected_vectors);
                assert_eq!(
                    crate::stats::collect_stats(root.path())
                        .unwrap()
                        .chunk_count,
                    4
                );
                let (hits, _) = SearchContext::bm25_only()
                    .search(
                        &idx_dir,
                        "item_0",
                        None,
                        &config(),
                        &SearchFilters::default(),
                        5,
                    )
                    .await
                    .unwrap();
                assert!(!hits.is_empty());
            } else {
                assert!(!idx_dir.exists());
            }

            let healthy = CheckpointProvider::new(None);
            let resumed = windowed(root.path(), &healthy, 3).await.unwrap();
            assert_eq!(resumed.embeddings_reused, 2);
            assert_eq!(resumed.embeddings_generated, baseline.embeddings_generated);
            assert_eq!(healthy.request_count(), 2);
            let mut missing = baseline_provider.inputs();
            for text in failing.inputs().iter().take(2) {
                missing.retain(|input| input != text);
            }
            missing.sort();
            let mut sent = healthy.inputs();
            sent.sort();
            assert_eq!(sent, missing);
            assert_eq!(vectors(&idx_dir), expected_vectors);
            assert!(!root.path().join(".vera.resume").exists());
        }
    }

    #[tokio::test]
    async fn changed_source_invalidates_only_its_saved_embeddings() {
        let root = tempdir().unwrap();
        write_corpus(root.path());
        let failing = CheckpointProvider::new(Some(4));
        assert!(windowed(root.path(), &failing, 4).await.is_err());
        let sent = failing.inputs();
        let changed = (0..4)
            .find(|index| sent[0].contains(&format!("fn item_{index}()")))
            .unwrap();
        std::fs::write(
            root.path().join(format!("file_{changed}.rs")),
            format!("pub fn revised_{changed}() {{}}\n"),
        )
        .unwrap();
        let healthy = CheckpointProvider::new(None);
        let summary = windowed(root.path(), &healthy, 4).await.unwrap();
        assert_eq!(summary.embeddings_reused, 2);
        assert_eq!(healthy.inputs().len(), 2);
        assert!(healthy.inputs().contains(&sent[3]));
        assert!(
            healthy
                .inputs()
                .iter()
                .any(|text| text.contains(&format!("fn revised_{changed}()")))
        );
        assert!(!healthy.inputs().iter().any(|text| sent[..3].contains(text)));
    }

    #[tokio::test]
    async fn local_provider_never_creates_an_embedding_checkpoint() {
        let root = tempdir().unwrap();
        write_corpus(root.path());
        let provider = MockProvider::new(4);
        index_repository(root.path(), &provider, &config(), "local-model")
            .await
            .unwrap();
        std::fs::write(root.path().join("file_0.rs"), "pub fn changed_local() {}\n").unwrap();
        crate::indexing::update_repository(root.path(), &provider, &config(), "local-model")
            .await
            .unwrap();
        assert!(!root.path().join(".vera.resume").exists());
    }

    #[tokio::test]
    async fn local_full_build_removes_stale_api_checkpoint() {
        let root = tempdir().unwrap();
        write_corpus(root.path());
        let resume_dir = root.path().join(".vera.resume");
        std::fs::create_dir(&resume_dir).unwrap();
        std::fs::write(resume_dir.join("embeddings.db"), "").unwrap();
        index_repository(root.path(), &MockProvider::new(4), &config(), "local-model")
            .await
            .unwrap();
        assert!(!resume_dir.exists());
    }

    async fn assert_empty_build_removes_stale_checkpoint(empty_source: bool) {
        let root = tempdir().unwrap();
        if empty_source {
            // Discovery skips zero-byte files; whitespace reaches parsing.
            std::fs::write(root.path().join("empty.rs"), " \n").unwrap();
        }
        let resume_dir = root.path().join(".vera.resume");
        std::fs::create_dir(&resume_dir).unwrap();
        std::fs::write(resume_dir.join("embeddings.db"), "").unwrap();
        let summary =
            index_repository(root.path(), &MockProvider::new(4), &config(), "local-model")
                .await
                .unwrap();
        assert_eq!(summary.files_parsed, usize::from(empty_source));
        assert_eq!(summary.chunks_created, 0);
        assert_eq!(summary.embeddings_generated, 0);
        assert!(!resume_dir.exists());
    }

    #[tokio::test]
    async fn full_build_without_files_removes_stale_api_checkpoint() {
        assert_empty_build_removes_stale_checkpoint(false).await;
    }

    #[tokio::test]
    async fn full_build_without_chunks_removes_stale_api_checkpoint() {
        assert_empty_build_removes_stale_checkpoint(true).await;
    }

    #[tokio::test]
    async fn unavailable_checkpoint_does_not_fail_indexing() {
        let root = tempdir().unwrap();
        write_corpus(root.path());
        // A corrupt SQLite database makes checkpoint open fail deterministically.
        let resume_dir = root.path().join(".vera.resume");
        std::fs::create_dir(&resume_dir).unwrap();
        std::fs::write(resume_dir.join("embeddings.db"), "not a database").unwrap();
        let summary = windowed(root.path(), &CheckpointProvider::new(None), 4)
            .await
            .unwrap();
        assert_eq!(summary.embeddings_generated, 4);
        assert_eq!(summary.embeddings_reused, 0);
    }

    #[tokio::test]
    async fn real_api_indexing_resumes_after_an_http_failure() {
        use crate::embedding::{EmbeddingProviderConfig, OpenAiProvider};
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicBool, Ordering};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let root = tempdir().unwrap();
        write_corpus(root.path());
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let requests = Arc::new(Mutex::new(Vec::<String>::new()));
        let fail = Arc::new(AtomicBool::new(true));
        let seen = Arc::clone(&requests);
        let server_fail = Arc::clone(&fail);
        let server = tokio::spawn(async move {
            loop {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut request = Vec::new();
                let mut buffer = [0; 4096];
                let body_start = loop {
                    let count = stream.read(&mut buffer).await.unwrap();
                    assert!(count > 0);
                    request.extend_from_slice(&buffer[..count]);
                    if let Some(start) = request.windows(4).position(|bytes| bytes == b"\r\n\r\n") {
                        break start + 4;
                    }
                };
                let headers = String::from_utf8_lossy(&request[..body_start]).to_ascii_lowercase();
                let length: usize = headers
                    .lines()
                    .find_map(|line| line.strip_prefix("content-length:"))
                    .unwrap()
                    .trim()
                    .parse()
                    .unwrap();
                while request.len() < body_start + length {
                    let count = stream.read(&mut buffer).await.unwrap();
                    assert!(count > 0);
                    request.extend_from_slice(&buffer[..count]);
                }
                let body: serde_json::Value =
                    serde_json::from_slice(&request[body_start..body_start + length]).unwrap();
                let input = body["input"].as_array().unwrap()[0]
                    .as_str()
                    .unwrap()
                    .to_string();
                let call = {
                    let mut seen = seen.lock().unwrap();
                    seen.push(input);
                    seen.len()
                };
                let (status, response) = if call == 3 && server_fail.load(Ordering::Relaxed) {
                    (
                        "400 Bad Request",
                        serde_json::json!({"error": "test HTTP failure"}),
                    )
                } else {
                    (
                        "200 OK",
                        serde_json::json!({"data": [{"index": 0, "embedding": [0.25, -0.5, 0.75, 1.0]}]}),
                    )
                };
                let response = response.to_string();
                stream.write_all(format!("HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response}", response.len()).as_bytes()).await.unwrap();
            }
        });
        let provider = OpenAiProvider::new(
            EmbeddingProviderConfig::new(
                format!("http://{address}/v1"),
                "http-checkpoint-model".into(),
                "test-key".into(),
            )
            .with_max_retries(0),
        )
        .unwrap();
        let error = index_repository(root.path(), &provider, &config(), "http-checkpoint-model")
            .await
            .unwrap_err();
        assert!(error.to_string().contains("2 embeddings saved"));
        assert!(!index_dir(root.path()).exists());
        assert!(root.path().join(".vera.resume/embeddings.db").exists());
        let saved_texts = requests.lock().unwrap()[..2].to_vec();
        fail.store(false, Ordering::Relaxed);
        let summary = index_repository(root.path(), &provider, &config(), "http-checkpoint-model")
            .await
            .unwrap();
        assert_eq!(summary.embeddings_reused, 2);
        assert_eq!(requests.lock().unwrap().len(), 5);
        assert!(
            !requests.lock().unwrap()[3..]
                .iter()
                .any(|text| saved_texts.contains(text))
        );
        assert!(
            vectors(&index_dir(root.path()))
                .iter()
                .all(|(_, values)| *values == [0.25_f32, -0.5_f32])
        );
        assert!(!root.path().join(".vera.resume").exists());
        server.abort();
    }
}
