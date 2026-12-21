//! Incremental index update logic.
//!
//! Detects changed files via content hashing, then re-indexes only
//! modified/new files and removes deleted files from the index.
//!
//! Parsing and embedding finish before stored rows are replaced. A read or
//! provider failure therefore leaves the previous index data available.
//!
//! The algorithm:
//! 1. Discover current files on disk
//! 2. Load stored content hashes from the metadata DB
//! 3. Classify each file as: unchanged, modified, new, or deleted
//! 4. For modified/new files: re-parse, re-chunk, re-embed, update stores
//! 5. For deleted files: remove chunks, vectors, BM25 entries, and hashes
//! 6. Return an UpdateSummary describing what changed

use std::collections::HashSet;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use tracing::{info, warn};

use crate::CancellationToken;
use crate::config::VeraConfig;
use crate::discovery;
use crate::embedding::{EmbeddingProvider, EmbeddingRequestStats};
use crate::parsing;
use crate::storage::bm25::Bm25Index;
use crate::storage::metadata::MetadataStore;
use crate::storage::vector::VectorStore;

use super::checkpoint::EmbeddingCheckpoint;
pub use super::ingest::content_hash;
use super::ingest::{
    ParsedFileOutcome, PreparedFile, bounded_embedding_parallelism, embed_chunks_with_checkpoint,
    parse_paths_parallel,
};
use super::pipeline;
use super::pipeline::FileError;
use super::telemetry::{PhaseSecs, rounded_secs};

/// Summary of an incremental update run.
#[derive(Debug, Clone, serde::Serialize)]
pub struct UpdateSummary {
    /// Files that were modified and processed.
    pub files_modified: usize,
    /// New files that were processed.
    pub files_added: usize,
    /// Files that were deleted from the index.
    pub files_deleted: usize,
    /// Files that were unchanged (skipped).
    pub files_unchanged: usize,
    /// Number of processed files whose parse trees contained tree-sitter errors.
    pub files_with_tree_sitter_errors: usize,
    /// Number of processed files that fell back to Tier 0 chunking.
    pub files_using_tier0_fallback: usize,
    /// Files that failed to parse during the update.
    pub parse_errors: Vec<FileError>,
    /// Added or modified files deferred by the per-run file limit.
    pub files_deferred: usize,
    /// Files that could not be read during discovery, classification, or parsing.
    #[serde(skip)]
    pub files_unreadable: usize,
    /// Total chunks after the update.
    pub total_chunks: u64,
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
    /// Cumulative busy stage times, rounded to milliseconds.
    pub phase_secs: PhaseSecs,
    /// Wall-clock elapsed time in seconds.
    pub elapsed_secs: f64,
}

/// Optional controls for a single incremental update run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UpdateOptions {
    /// Maximum added or modified files to process. Deletions are always applied.
    pub max_files: Option<usize>,
    /// Re-read and hash every file instead of trusting recorded metadata.
    pub verify: bool,
}

/// Progress events emitted during an incremental update.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpdateProgress {
    /// File discovery complete.
    DiscoveryDone { file_count: usize },
    /// Existing and discovered files have been classified.
    ClassificationDone {
        modified: usize,
        added: usize,
        deleted: usize,
        unchanged: usize,
        deferred: usize,
    },
    /// Changed files have been parsed into chunks.
    ParsingDone {
        file_count: usize,
        chunk_count: usize,
    },
    /// An embedding batch finished.
    EmbeddingProgress { done: usize, total: usize },
    /// All update embeddings have been generated.
    EmbeddingDone { count: usize },
    /// Updated index artifacts have been written to disk.
    StorageDone,
}

struct UpdatePreparedFile {
    file: PreparedFile,
    modified: bool,
}

fn processed_file_counts(files: impl IntoIterator<Item = bool>) -> (usize, usize) {
    files
        .into_iter()
        .fold((0, 0), |(modified, added), is_modified| {
            if is_modified {
                (modified + 1, added)
            } else {
                (modified, added + 1)
            }
        })
}

/// Incrementally update the index for a repository.
///
/// Only re-indexes files whose content has changed since the last index/update.
/// Handles:
/// - Modified files: re-parse, re-chunk, re-embed, update all stores
/// - New files: parse, chunk, embed, add to all stores
/// - Deleted files: remove from all stores
/// - Unchanged files: skip entirely
pub async fn update_repository<P: EmbeddingProvider>(
    repo_path: &Path,
    provider: &P,
    config: &VeraConfig,
    model_name: &str,
) -> Result<UpdateSummary> {
    update_repository_with_options_and_progress(
        repo_path,
        provider,
        config,
        model_name,
        &UpdateOptions::default(),
        |_| {},
    )
    .await
}

/// Incrementally update an index with progress reporting via a callback.
pub async fn update_repository_with_progress<P, F>(
    repo_path: &Path,
    provider: &P,
    config: &VeraConfig,
    model_name: &str,
    on_progress: F,
) -> Result<UpdateSummary>
where
    P: EmbeddingProvider,
    F: Fn(UpdateProgress) + Send + Sync,
{
    update_repository_with_options_and_progress(
        repo_path,
        provider,
        config,
        model_name,
        &UpdateOptions::default(),
        on_progress,
    )
    .await
}

/// Incrementally update an index with per-run options and progress reporting.
pub async fn update_repository_with_options_and_progress<P, F>(
    repo_path: &Path,
    provider: &P,
    config: &VeraConfig,
    model_name: &str,
    options: &UpdateOptions,
    on_progress: F,
) -> Result<UpdateSummary>
where
    P: EmbeddingProvider,
    F: Fn(UpdateProgress) + Send + Sync,
{
    update_repository_with_options_and_progress_and_cancellation(
        repo_path,
        Some(provider),
        config,
        model_name,
        options,
        on_progress,
        &CancellationToken::new(),
    )
    .await
}

/// Incrementally update an index with progress reporting and cooperative cancellation.
///
/// Cancellation is observed through discovery, parsing, and embedding. Once publication
/// starts, all index stores are updated before the operation returns so callers never
/// receive a cancellation result while writes are still in progress.
///
/// `provider` is ignored for keyword-only indexes and required for embedded ones.
pub async fn update_repository_with_options_and_progress_and_cancellation<P, F>(
    repo_path: &Path,
    provider: Option<&P>,
    config: &VeraConfig,
    model_name: &str,
    options: &UpdateOptions,
    on_progress: F,
    cancellation: &CancellationToken,
) -> Result<UpdateSummary>
where
    P: EmbeddingProvider,
    F: Fn(UpdateProgress) + Send + Sync,
{
    update_repository_at_index(
        (repo_path, None),
        provider,
        config,
        model_name,
        options,
        on_progress,
        cancellation,
    )
    .await
}

/// Use the same update pipeline on an unpublished worktree seed. Staged callers
/// supply the held destination lock instead of locking/excluding the staging path.
pub(super) async fn update_repository_at_index<P, F>(
    (repo_path, staged): (&Path, Option<(&Path, &super::lock::IndexLock)>),
    provider: Option<&P>,
    config: &VeraConfig,
    model_name: &str,
    options: &UpdateOptions,
    on_progress: F,
    cancellation: &CancellationToken,
) -> Result<UpdateSummary>
where
    P: EmbeddingProvider,
    F: Fn(UpdateProgress) + Send + Sync,
{
    let start = Instant::now();
    let mut phase_secs = PhaseSecs::default();
    cancellation.check()?;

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

    let canonical_idx_dir = pipeline::index_dir(&repo_root);
    let idx_dir = staged.map_or_else(|| canonical_idx_dir.clone(), |(path, _)| path.to_path_buf());
    let is_staged = staged.is_some();
    if !is_staged {
        super::ensure_not_vera_home(&idx_dir)?;
        let old_dir = pipeline::sibling_index_dir(&idx_dir, "old");
        if !idx_dir.exists() && !old_dir.exists() {
            bail!(super::missing_index_message(&repo_root));
        }
    }

    info!(path = %repo_root.display(), "starting incremental update");

    // ── 2. Lock, recover, open metadata, and discover files off the reactor ─
    let (_index_lock, metadata_store, stored, disc, discovery_elapsed) = {
        let idx_dir = idx_dir.clone();
        let repo_root = repo_root.clone();
        let indexing_config = config.indexing.clone();
        let verify = options.verify;
        let cancellation = cancellation.clone();
        tokio::task::spawn_blocking(move || -> Result<_> {
            let index_lock = if !is_staged {
                let lock =
                    crate::indexing::lock::IndexLock::acquire_blocking_for_index_dir_cancellable(
                        &idx_dir,
                        &cancellation,
                    )
                    .context("failed to acquire index lock")?;
                pipeline::recover_index_directories(&idx_dir)
                    .context("failed to recover index directories")?;
                if !idx_dir.exists() {
                    bail!(super::missing_index_message(&repo_root));
                }
                Some(lock)
            } else {
                None
            };
            let discovery_start = Instant::now();
            let metadata_path = idx_dir.join("metadata.db");
            let metadata_store =
                MetadataStore::open(&metadata_path).context("failed to open metadata store")?;
            let stored = metadata_store.file_fingerprints()?;
            let disc = discovery::discover_files_with_fingerprints(
                &repo_root,
                &indexing_config,
                &cancellation,
                (!verify).then_some(&stored),
            )
            .context("file discovery failed")?;
            Ok((
                index_lock,
                metadata_store,
                stored,
                disc,
                discovery_start.elapsed(),
            ))
        })
        .await
        .map_err(|error| anyhow::anyhow!("update setup task panicked: {error}"))??
    };
    phase_secs.discovery = rounded_secs(discovery_elapsed);
    on_progress(UpdateProgress::DiscoveryDone {
        file_count: disc.files.len(),
    });

    // ── 3. Load stored hashes and classify files ─────────────────
    let classification_start = Instant::now();
    let full_text_only = pipeline::store_is_full_text_only(&metadata_store)?;
    let provider = if full_text_only {
        None
    } else {
        Some(
            provider
                .context("index has embeddings; an embedding provider is required to update it")?,
        )
    };
    let initial_stats = provider
        .and_then(EmbeddingProvider::stats)
        .map_or(EmbeddingRequestStats::default(), |stats| stats.snapshot());
    crate::indexing::freshness::ensure_index_chunking_compatible(&metadata_store, &repo_root)?;

    // Index format version must match: legacy suffixed rows (v1) are never silently reused.
    if !crate::indexing::freshness::index_format_is_current(&metadata_store) {
        bail!(
            "Index format version mismatch (expected {}, found {:?}). Run `vera index {}` to rebuild the index.",
            crate::indexing::freshness::INDEX_FORMAT_VERSION,
            metadata_store
                .get_index_meta(crate::indexing::freshness::INDEX_FORMAT_VERSION_KEY)
                .unwrap_or(None),
            repo_root.display()
        );
    }

    let mut stored_dim = config.embedding.max_stored_dim;

    // Check for provider mismatch.
    if let Some(provider) = provider
        && let (Some(s_model), Some(s_dim)) = (
            metadata_store.get_index_meta("model_name").unwrap_or(None),
            metadata_store
                .get_index_meta("embedding_dim")
                .unwrap_or(None),
        )
    {
        if !crate::config::model_names_match_with_aliases(
            &s_model,
            model_name,
            &config.embedding.model_aliases,
        ) {
            bail!(
                "Index was created with model '{}' ({} dimensions), but you are using model '{}'. Please re-index with matching provider.",
                s_model,
                s_dim,
                model_name
            );
        }
        // A changed document prefix means the stored vectors live in a
        // different vector space. Indexes written before this guard have no
        // stored prefix, and their documents were never prefixed.
        let stored_prefix = metadata_store
            .get_index_meta("document_prefix")
            .unwrap_or(None)
            .unwrap_or_default();
        let active_prefix = provider.document_prefix_identity();
        if stored_prefix != active_prefix {
            bail!(
                "Index was created with document prefix '{}', but the active provider uses '{}'. Please re-index to rebuild the vector space.",
                stored_prefix,
                active_prefix
            );
        }
        if let Ok(dim) = s_dim.parse::<usize>() {
            if let Some(provider_dim) = provider.expected_dim()
                && provider_dim < dim
            {
                bail!(
                    "Dimension mismatch: index has {} dimensions but active provider only returns {}. Please re-index with matching provider.",
                    dim,
                    provider_dim
                );
            }
            stored_dim = dim;
        }
    } else if let Some(s_dim) = metadata_store
        .get_index_meta("embedding_dim")
        .unwrap_or(None)
        && let Ok(dim) = s_dim.parse::<usize>()
    {
        stored_dim = dim;
    }

    // Store checkpoints at the canonical `<repo>/.vera.resume` so worktree
    // seeds retain saved API embeddings even when the ephemeral staging dir drops.
    let checkpoint = provider.and_then(|provider| {
        EmbeddingCheckpoint::for_provider(&canonical_idx_dir, provider, model_name)
    });

    let repairing = metadata_store
        .get_index_meta(super::freshness::INDEX_COMPLETE_KEY)
        .context("failed to read index completeness")?
        .as_deref()
        == Some("0");

    let (metadata_store, disc, stored, vectorless_files, mut classified) = {
        let idx_dir = idx_dir.clone();
        let repo_root = repo_root.clone();
        let max_file_size_bytes = config.indexing.max_file_size_bytes;
        let verify = options.verify;
        let cancellation = cancellation.clone();
        tokio::task::spawn_blocking(move || -> Result<_> {
            let vectorless_files = if full_text_only {
                HashSet::new()
            } else {
                repair_vector_coverage(
                    &metadata_store,
                    &idx_dir.join("metadata.db"),
                    &idx_dir.join("vectors.db"),
                    stored_dim,
                )?
            };
            let classified = super::freshness::classify_files(
                &disc,
                &stored,
                &repo_root,
                max_file_size_bytes,
                verify,
                &cancellation,
            )?;
            Ok((metadata_store, disc, stored, vectorless_files, classified))
        })
        .await
        .map_err(|error| anyhow::anyhow!("classification task panicked: {error}"))??
    };

    // Unreadable discovered files are deliberately not removed or overwritten.
    let mut modified = classified.modified;
    classified.unchanged.retain(|path| {
        if vectorless_files.contains(path) {
            modified.push(path.clone());
            false
        } else {
            true
        }
    });
    classified
        .backfills
        .retain(|(path, _, _)| !vectorless_files.contains(path));
    let mut added = classified.added;
    let deleted = classified.deleted;
    let unchanged = classified.unchanged.len();
    modified.sort();
    added.sort();

    let pending_files = modified.len() + added.len();
    let files_deferred = if let Some(max_files) = options.max_files {
        if repairing {
            // Repair must process every dirty or vectorless file so the index
            // can return to a consistent state, while still respecting
            // `max_files` for unrelated newly added or modified files.
            let (mut must_repair, mut other_modified): (Vec<String>, Vec<String>) =
                modified.into_iter().partition(|path| {
                    vectorless_files.contains(path)
                        || stored
                            .get(path)
                            .is_some_and(|fp| fp.content_hash.is_empty())
                });
            let remaining_budget = max_files.saturating_sub(must_repair.len());
            let other_mod_take = other_modified.len().min(remaining_budget);
            let added_take = added
                .len()
                .min(remaining_budget.saturating_sub(other_mod_take));
            other_modified.truncate(other_mod_take);
            added.truncate(added_take);
            must_repair.extend(other_modified);
            must_repair.sort();
            modified = must_repair;
            pending_files - modified.len() - added.len()
        } else {
            let files_to_process = max_files.min(pending_files);
            let modified_to_process = modified.len().min(files_to_process);
            let added_to_process = added
                .len()
                .min(files_to_process.saturating_sub(modified_to_process));
            modified.truncate(modified_to_process);
            added.truncate(added_to_process);
            pending_files - modified_to_process - added_to_process
        }
    } else {
        0
    };
    drop(stored);

    info!(
        modified = modified.len(),
        added = added.len(),
        deleted = deleted.len(),
        unchanged,
        deferred = files_deferred,
        max_files = options.max_files,
        "file classification complete"
    );
    on_progress(UpdateProgress::ClassificationDone {
        modified: modified.len(),
        added: added.len(),
        deleted: deleted.len(),
        unchanged,
        deferred: files_deferred,
    });
    phase_secs.classification = Some(rounded_secs(classification_start.elapsed()));

    // ── 4. Prepare modifications and additions ───────────────────
    let parse_start = Instant::now();
    let files_to_index: Vec<(String, bool)> = modified
        .iter()
        .cloned()
        .map(|path| (path, true))
        .chain(added.iter().cloned().map(|path| (path, false)))
        .collect();
    let files_to_index_len = files_to_index.len();
    let mut prepared_files: Vec<UpdatePreparedFile> = Vec::new();
    let mut parse_errors = Vec::new();
    let mut files_unreadable = disc.error_skipped + classified.unreadable.len();

    if !files_to_index.is_empty() {
        // Parse and chunk new/modified files off the Tokio reactor. Results
        // stay staged in memory and are written only after embedding succeeds.
        let (parsed_prepared, parsed_errors, read_errors) = {
            let root_dir = disc.root_dir.clone();
            let repo_root = repo_root.clone();
            let config = config.clone();
            let cancellation = cancellation.clone();
            tokio::task::spawn_blocking(move || -> Result<_> {
                let rel_paths: Vec<&str> = files_to_index.iter().map(|(p, _)| p.as_str()).collect();
                let outcomes = parse_paths_parallel(
                    &root_dir,
                    &rel_paths,
                    &repo_root,
                    &config,
                    &cancellation,
                )?;
                let mut prepared = Vec::with_capacity(outcomes.len());
                let mut errors = Vec::new();
                let mut unreadable = 0usize;
                for (outcome, (_, is_modified)) in outcomes.into_iter().zip(files_to_index) {
                    match outcome {
                        ParsedFileOutcome::Parsed { file, parse_error } => {
                            if let Some(err) = parse_error {
                                errors.push(err);
                            }
                            prepared.push(UpdatePreparedFile {
                                file: *file,
                                modified: is_modified,
                            });
                        }
                        ParsedFileOutcome::ReadError { file_path, error } => {
                            warn!(
                                file = %file_path,
                                %error,
                                "failed to read file for update; preserving indexed data"
                            );
                            unreadable += 1;
                        }
                    }
                }
                Ok((prepared, errors, unreadable))
            })
            .await
            .map_err(|error| anyhow::anyhow!("update parse task panicked: {error}"))??
        };
        files_unreadable += read_errors;
        prepared_files = parsed_prepared;
        parse_errors = parsed_errors;
    }

    let all_chunks: Vec<_> = prepared_files
        .iter_mut()
        .flat_map(|item| item.file.chunks.drain(..))
        .collect();
    let files_with_tree_sitter_errors = prepared_files
        .iter()
        .filter(|item| {
            item.file.state.status == crate::storage::metadata::FileIndexStatus::Indexed
                && item.file.state.tree_has_error
        })
        .count();
    let files_using_tier0_fallback = prepared_files
        .iter()
        .filter(|item| {
            item.file.state.status == crate::storage::metadata::FileIndexStatus::Indexed
                && item.file.state.tier0_fallback
        })
        .count();
    phase_secs.parse = rounded_secs(parse_start.elapsed());

    if files_to_index_len > 0 {
        on_progress(UpdateProgress::ParsingDone {
            file_count: files_to_index_len,
            chunk_count: all_chunks.len(),
        });
    } else {
        on_progress(UpdateProgress::ParsingDone {
            file_count: 0,
            chunk_count: 0,
        });
        on_progress(UpdateProgress::EmbeddingDone { count: 0 });
    }

    let did_embed = provider.is_some() && !all_chunks.is_empty();
    let mut embeddings = if let Some(provider) = provider.filter(|_| !all_chunks.is_empty()) {
        let (batch_size, max_concurrent_requests) = bounded_embedding_parallelism(config, "update");
        let progress_cb = |done: usize, total: usize| {
            on_progress(UpdateProgress::EmbeddingProgress { done, total });
        };
        let embed_start = Instant::now();
        let embeddings = embed_chunks_with_checkpoint(
            provider,
            &all_chunks,
            batch_size,
            max_concurrent_requests,
            config.indexing.max_chunk_bytes,
            cancellation,
            checkpoint.as_ref(),
            || if is_staged { "index" } else { "update" },
            progress_cb,
        )
        .await;
        phase_secs.embed = rounded_secs(embed_start.elapsed());
        let embeddings = embeddings?;
        on_progress(UpdateProgress::EmbeddingDone {
            count: embeddings.len(),
        });
        embeddings
    } else {
        if files_to_index_len > 0 {
            on_progress(UpdateProgress::EmbeddingDone { count: 0 });
        }
        Vec::new()
    };
    cancellation.check()?;

    let store_start = Instant::now();
    let final_stored_dim = if embeddings.is_empty() {
        stored_dim
    } else {
        super::truncate_embeddings(&mut embeddings, stored_dim)
    };
    let (processed_modified, processed_added) =
        processed_file_counts(prepared_files.iter().map(|item| item.modified));
    let deleted_count = deleted.len();

    let total_chunks = {
        let idx_dir = idx_dir.clone();
        let indexing_config = config.indexing.clone();
        let backfills = classified.backfills;
        let cancellation = cancellation.clone();
        tokio::task::spawn_blocking(move || -> Result<u64> {
            if !deleted.is_empty() || !prepared_files.is_empty() {
                let vector_path = idx_dir.join("vectors.db");
                let vector_store = if full_text_only {
                    None
                } else {
                    Some(
                        VectorStore::open(&vector_path, final_stored_dim)
                            .context("failed to open vector store for update")?,
                    )
                };
                let bm25_dir = idx_dir.join("bm25");
                let bm25_index = Bm25Index::open_existing(&bm25_dir)
                    .context("failed to open BM25 index for update")?;

                let mut bm25_deletions: Vec<&str> = deleted.iter().map(String::as_str).collect();
                let cleanup_chunk_data: Vec<bool> = prepared_files
                    .iter()
                    .map(|item| {
                        if item.modified {
                            return Ok(true);
                        }
                        metadata_store
                            .has_chunks_by_file(&item.file.path)
                            .with_context(|| {
                                format!("failed to inspect existing chunks for {}", item.file.path)
                            })
                    })
                    .collect::<Result<_>>()?;
                bm25_deletions.extend(
                    prepared_files
                        .iter()
                        .zip(&cleanup_chunk_data)
                        .filter(|(_, cleanup)| **cleanup)
                        .map(|(item, _)| item.file.path.as_str()),
                );

                // All parsing, embedding, and read-only cleanup discovery is complete.
                // Writes below publish the prepared update and must run to completion.
                cancellation.check()?;
                let dirty_hashes: Vec<(&str, &str)> = prepared_files
                    .iter()
                    .map(|item| item.file.path.as_str())
                    .chain(deleted.iter().map(String::as_str))
                    .map(|path| (path, ""))
                    .collect();
                metadata_store.in_transaction(|store| {
                    store
                        .set_index_meta(super::freshness::INDEX_COMPLETE_KEY, "0")
                        .context("failed to mark index update incomplete")?;
                    store
                        .set_file_hashes_batch_borrowed(&dirty_hashes)
                        .context("failed to mark changed files for repair")?;
                    Ok(())
                })?;

                bm25_index
                    .replace_chunks(&bm25_deletions, &all_chunks)
                    .context("failed to replace updated BM25 documents")?;

                if let Some(vector_store) = &vector_store {
                    let batch: Vec<(&str, &[f32])> = embeddings
                        .iter()
                        .map(|(id, vector)| (id.as_str(), vector.as_slice()))
                        .collect();
                    vector_store
                        .replace_files_batch(&bm25_deletions, &batch)
                        .context("failed to replace updated vectors")?;
                }
                // Release raw embeddings before hydrating/writing metadata.
                drop(embeddings);

                let touched_paths: Vec<&str> = dirty_hashes.iter().map(|(path, _)| *path).collect();
                let file_refs: Vec<(&str, &[parsing::references::RawReference])> = prepared_files
                    .iter()
                    .filter(|item| !item.file.references.is_empty())
                    .map(|item| (item.file.path.as_str(), item.file.references.as_slice()))
                    .collect();
                let file_type_relations: Vec<(&str, &[parsing::type_relations::RawTypeRelation])> =
                    prepared_files
                        .iter()
                        .filter(|item| !item.file.type_relations.is_empty())
                        .map(|item| {
                            (item.file.path.as_str(), item.file.type_relations.as_slice())
                        })
                        .collect();
                let file_states: Vec<_> =
                    prepared_files.iter().map(|item| item.file.state.clone()).collect();
                let file_hashes: Vec<(&str, &str, Option<&str>)> = prepared_files
                    .iter()
                    .map(|item| {
                        (
                            item.file.path.as_str(),
                            item.file.hash.as_str(),
                            item.file.stamp.as_deref(),
                        )
                    })
                    .collect();

                // Commit all metadata updates, stamp backfills, and (if clean)
                // completeness certification in ONE atomic SQLite transaction so
                // readers never observe a mid-commit cleanup_files -> insert_chunks gap.
                let remaining_dirty: Vec<String> = metadata_store.in_transaction(|store| {
                    store
                        .cleanup_files(&touched_paths, &bm25_deletions, &deleted)
                        .context("failed to clean changed file metadata")?;
                    store
                        .insert_parse_artifacts_batch_borrowed(&file_refs, &file_type_relations)
                        .context("failed to store references and type relations")?;
                    if !all_chunks.is_empty() {
                        store
                            .insert_chunks(&all_chunks)
                            .context("failed to insert updated chunk metadata")?;
                    }
                    if !file_states.is_empty() {
                        store
                            .insert_file_states(&file_states)
                            .context("failed to update file index states")?;
                    }
                    store
                        .set_file_hashes_with_stamps(&file_hashes)
                        .context("failed to update file hashes")?;
                    store
                        .backfill_file_stamps(&backfills)
                        .context("failed to refresh unchanged file stamps")?;
                    let dirty = store.dirty_file_paths()?;
                    if dirty.is_empty() {
                        super::freshness::record_index_snapshot(store, &indexing_config)
                            .context("failed to update index freshness metadata")?;
                    }
                    Ok(dirty)
                })?;
                drop(all_chunks);
                drop(prepared_files);
                if !remaining_dirty.is_empty() {
                    bail!(
                        "index repair could not complete because {} dirty files remain unreadable ({}); fix readability and rerun `vera update` or `vera index --replace`",
                        remaining_dirty.len(),
                        remaining_dirty
                            .iter()
                            .take(5)
                            .cloned()
                            .collect::<Vec<_>>()
                            .join(", ")
                    );
                }
            } else {
                drop(embeddings);
                drop(all_chunks);
                drop(prepared_files);
                let remaining_dirty: Vec<String> = metadata_store.in_transaction(|store| {
                    store
                        .backfill_file_stamps(&backfills)
                        .context("failed to refresh unchanged file stamps")?;
                    let dirty = store.dirty_file_paths()?;
                    if dirty.is_empty() {
                        super::freshness::record_index_snapshot(store, &indexing_config)
                            .context("failed to update index freshness metadata")?;
                    }
                    Ok(dirty)
                })?;
                if !remaining_dirty.is_empty() {
                    bail!(
                        "index repair could not complete because {} dirty files remain unreadable ({}); fix readability and rerun `vera update` or `vera index --replace`",
                        remaining_dirty.len(),
                        remaining_dirty
                            .iter()
                            .take(5)
                            .cloned()
                            .collect::<Vec<_>>()
                            .join(", ")
                    );
                }
            }

            metadata_store
                .chunk_count()
                .context("failed to count chunks")
        })
        .await
        .map_err(|error| anyhow::anyhow!("update storage task panicked: {error}"))??
    };

    let embeddings_reused = checkpoint
        .as_ref()
        .map_or(0, EmbeddingCheckpoint::reused_count);
    drop(checkpoint);
    if files_deferred == 0
        && did_embed
        && provider.is_some_and(EmbeddingProvider::checkpoints_embeddings)
    {
        EmbeddingCheckpoint::remove(&canonical_idx_dir);
    }
    on_progress(UpdateProgress::StorageDone);
    phase_secs.store = rounded_secs(store_start.elapsed());
    let stats = provider
        .and_then(EmbeddingProvider::stats)
        .map_or(EmbeddingRequestStats::default(), |stats| stats.snapshot())
        .since(initial_stats);

    let summary = UpdateSummary {
        files_modified: processed_modified,
        files_added: processed_added,
        files_deleted: deleted_count,
        files_unchanged: unchanged,
        files_with_tree_sitter_errors,
        files_using_tier0_fallback,
        parse_errors,
        files_deferred,
        files_unreadable,
        total_chunks,
        embeddings_reused,
        embedding_requests: stats.requests,
        embedding_retries: stats.retries,
        embedding_timeouts: stats.timeouts,
        embedding_failed_batches: stats.failed_batches,
        phase_secs,
        elapsed_secs: start.elapsed().as_secs_f64(),
    };

    info!(
        modified = summary.files_modified,
        added = summary.files_added,
        deleted = summary.files_deleted,
        unchanged = summary.files_unchanged,
        deferred = summary.files_deferred,
        total_chunks = summary.total_chunks,
        elapsed = %format!("{:.2}s", summary.elapsed_secs),
        "incremental update complete"
    );

    Ok(summary)
}

/// Files with a chunk that has no stored vector, as left by a deleted or
/// damaged vector database; update re-embeds them. Vectors whose chunk is gone
/// are deleted. Equal counts do not imply that the ID sets match.
fn repair_vector_coverage(
    metadata_store: &MetadataStore,
    metadata_path: &Path,
    vector_path: &Path,
    stored_dim: usize,
) -> Result<HashSet<String>> {
    let (missing, orphan_rowids) = match VectorStore::coverage_gaps(vector_path, metadata_path)? {
        Some(gaps) => gaps,
        None => (metadata_store.files_with_chunks()?, Vec::new()),
    };
    let vectorless_files: HashSet<String> = missing.into_iter().collect();
    if !orphan_rowids.is_empty() {
        warn!(
            vectors = orphan_rowids.len(),
            "deleting vectors whose chunk is no longer indexed"
        );
        VectorStore::open(vector_path, stored_dim)
            .and_then(|store| store.delete_rowids(&orphan_rowids))
            .context("failed to delete orphaned vectors")?;
    }
    if !vectorless_files.is_empty() {
        warn!(
            files = vectorless_files.len(),
            "indexed files have no stored vectors; re-embedding them"
        );
    }
    Ok(vectorless_files)
}

#[cfg(test)]
#[path = "update_tests.rs"]
mod tests;

#[cfg(test)]
mod checkpoint_tests {
    use super::*;
    use crate::embedding::EmbeddingError;
    use crate::embedding::test_helpers::CheckpointProvider;
    use crate::indexing::index_repository;
    use tempfile::tempdir;

    fn config() -> VeraConfig {
        let mut config = VeraConfig::default();
        config.embedding.batch_size = 1;
        config.embedding.max_concurrent_requests = 1;
        config
    }

    #[tokio::test]
    async fn failed_update_preserves_live_rows_and_resumes_saved_embeddings() {
        let root = tempdir().unwrap();
        std::fs::write(root.path().join("old.rs"), "pub fn old() {}\n").unwrap();
        index_repository(
            root.path(),
            &CheckpointProvider::new(None),
            &config(),
            "model",
        )
        .await
        .unwrap();
        let idx_dir = pipeline::index_dir(root.path());
        let metadata = MetadataStore::open(&idx_dir.join("metadata.db")).unwrap();
        let old_chunks = metadata.get_chunks_by_file("old.rs").unwrap();
        let old_hash = metadata.get_file_hash("old.rs").unwrap();
        for name in ["one", "two", "three"] {
            std::fs::write(
                root.path().join(format!("{name}.rs")),
                format!("pub fn {name}() {{}}\n"),
            )
            .unwrap();
        }
        let failing = CheckpointProvider::new(Some(3));
        let error = update_repository(root.path(), &failing, &config(), "model")
            .await
            .unwrap_err();
        assert!(error.to_string().contains("2 embeddings saved"));
        assert!(error.to_string().contains("`vera update`"));
        assert!(error.downcast_ref::<EmbeddingError>().is_some());
        assert_eq!(metadata.chunk_count().unwrap(), old_chunks.len() as u64);
        assert_eq!(
            metadata.get_chunks_by_file("old.rs").unwrap()[0].content,
            old_chunks[0].content
        );
        assert_eq!(metadata.get_file_hash("old.rs").unwrap(), old_hash);
        assert_eq!(
            metadata
                .get_index_meta(super::super::freshness::INDEX_COMPLETE_KEY)
                .unwrap()
                .as_deref(),
            Some("1")
        );
        assert!(root.path().join(".vera.resume/embeddings.db").exists());

        // Rejected updates must not reset another model's saved checkpoint.
        assert!(
            update_repository(
                root.path(),
                &CheckpointProvider::new(None),
                &config(),
                "wrong-model"
            )
            .await
            .is_err()
        );
        let mut wrong_prefix = CheckpointProvider::new(None);
        wrong_prefix.prefix = "different: ";
        assert!(
            update_repository(root.path(), &wrong_prefix, &config(), "model")
                .await
                .is_err()
        );
        let checkpoint = EmbeddingCheckpoint::open(&idx_dir, "model\npassage:").unwrap();
        assert_eq!(checkpoint.saved_count(), 2);
        drop(checkpoint);

        let healthy = CheckpointProvider::new(None);
        let summary = update_repository(root.path(), &healthy, &config(), "model")
            .await
            .unwrap();
        assert_eq!(summary.embeddings_reused, 2);
        assert_eq!(healthy.inputs(), vec![failing.inputs()[2].clone()]);
        assert_eq!(summary.total_chunks, 4);
        assert!(!root.path().join(".vera.resume").exists());
    }

    #[tokio::test]
    async fn repair_reindexes_a_file_restored_after_an_interrupted_update() {
        let root = tempdir().unwrap();
        std::fs::write(root.path().join("live.rs"), "pub fn before() {}\n").unwrap();
        std::fs::write(root.path().join("other.rs"), "pub fn other() {}\n").unwrap();
        index_repository(
            root.path(),
            &CheckpointProvider::new(None),
            &config(),
            "model",
        )
        .await
        .unwrap();
        let idx_dir = pipeline::index_dir(root.path());
        let connection = rusqlite::Connection::open(idx_dir.join("metadata.db")).unwrap();
        connection.execute_batch("CREATE TRIGGER fail_update BEFORE INSERT ON chunks BEGIN SELECT RAISE(FAIL, 'interrupted live write'); END;").unwrap();
        std::fs::write(root.path().join("live.rs"), "pub fn after() {}\n").unwrap();
        std::fs::write(root.path().join("other.rs"), "pub fn changed() {}\n").unwrap();
        update_repository(
            root.path(),
            &CheckpointProvider::new(None),
            &config(),
            "model",
        )
        .await
        .unwrap_err();
        connection
            .execute_batch("DROP TRIGGER fail_update")
            .unwrap();

        std::fs::write(root.path().join("live.rs"), "pub fn before() {}\n").unwrap();
        let summary = update_repository_with_options_and_progress(
            root.path(),
            &CheckpointProvider::new(None),
            &config(),
            "model",
            &UpdateOptions {
                max_files: Some(1),
                ..Default::default()
            },
            |_| {},
        )
        .await
        .unwrap();

        assert_eq!(summary.files_deferred, 0);
        let metadata = MetadataStore::open(&idx_dir.join("metadata.db")).unwrap();
        assert!(!metadata.get_chunks_by_file("live.rs").unwrap().is_empty());
        assert!(!metadata.get_chunks_by_file("other.rs").unwrap().is_empty());
        super::super::freshness::ensure_index_complete(&idx_dir).unwrap();
    }

    #[tokio::test]
    async fn failed_live_write_marks_index_incomplete_and_update_repairs_it() {
        let root = tempdir().unwrap();
        std::fs::write(root.path().join("live.rs"), "pub fn before() {}\n").unwrap();
        index_repository(
            root.path(),
            &CheckpointProvider::new(None),
            &config(),
            "model",
        )
        .await
        .unwrap();
        let idx_dir = pipeline::index_dir(root.path());
        let connection = rusqlite::Connection::open(idx_dir.join("metadata.db")).unwrap();
        connection.execute_batch("CREATE TRIGGER fail_update BEFORE INSERT ON chunks BEGIN SELECT RAISE(FAIL, 'interrupted live write'); END;").unwrap();
        std::fs::write(root.path().join("live.rs"), "pub fn after() {}\n").unwrap();
        let error = update_repository(
            root.path(),
            &CheckpointProvider::new(None),
            &config(),
            "model",
        )
        .await
        .unwrap_err();
        assert!(format!("{error:#}").contains("interrupted live write"));
        let metadata = MetadataStore::open(&idx_dir.join("metadata.db")).unwrap();
        assert_eq!(
            metadata
                .get_index_meta(super::super::freshness::INDEX_COMPLETE_KEY)
                .unwrap()
                .as_deref(),
            Some("0")
        );
        assert!(super::super::freshness::ensure_index_complete(&idx_dir).is_err());
        connection
            .execute_batch("DROP TRIGGER fail_update")
            .unwrap();
        let healthy = CheckpointProvider::new(None);
        let summary = update_repository(root.path(), &healthy, &config(), "model")
            .await
            .unwrap();
        assert_eq!(summary.embeddings_reused, 1);
        assert_eq!(healthy.request_count(), 0);
        assert_eq!(
            metadata
                .get_index_meta(super::super::freshness::INDEX_COMPLETE_KEY)
                .unwrap()
                .as_deref(),
            Some("1")
        );
        super::super::freshness::ensure_index_complete(&idx_dir).unwrap();
        assert!(!root.path().join(".vera.resume").exists());
    }
}

#[cfg(test)]
mod regression_tests {
    use super::super::ingest::hash_for_indexing_source;
    use super::content_hash;
    use crate::config::VeraConfig;
    use crate::embedding::test_helpers::MockProvider;
    use crate::indexing::{
        UpdateOptions, detect_staleness, index_dir, index_repository, update_repository,
        update_repository_with_options_and_progress,
    };
    use crate::storage::bm25::Bm25Index;
    use crate::storage::metadata::MetadataStore;
    use crate::types::Language;
    use tempfile::tempdir;

    #[test]
    fn rst_update_hash_matches_the_preprocessed_source_the_pipeline_indexes() {
        // The pipeline hashes the preprocessed RST it chunks (even in its
        // parse-error branch), so the update-side hash must agree or the file
        // is re-parsed on every run.
        let temp = tempdir().unwrap();
        let source_path = temp.path().join("guide.rst");
        let source = "Guide\n=====\n\nSee :doc:`Other </other>`.\n";
        std::fs::write(&source_path, source).unwrap();

        let preprocessed = crate::parsing::sphinx::preprocess_rst_with_limit(
            source,
            &source_path,
            temp.path(),
            1024,
        )
        .unwrap();
        let update_hash =
            hash_for_indexing_source(source, "guide.rst", Language::Rst, temp.path(), 1024);

        assert_ne!(content_hash(source), update_hash);
        assert_eq!(content_hash(&preprocessed), update_hash);
    }

    #[tokio::test]
    async fn retired_character_cap_blocks_search_and_update_without_replacing_chunks() {
        let dir = tempdir().unwrap();
        std::fs::write(dir.path().join("main.rs"), "fn old_name() {}\n").unwrap();
        let provider = MockProvider::new(8);
        let config = VeraConfig::default();
        index_repository(dir.path(), &provider, &config, "mock-model")
            .await
            .unwrap();
        let idx = index_dir(&dir.path().canonicalize().unwrap());
        let store = MetadataStore::open(&idx.join("metadata.db")).unwrap();
        let bm25 = Bm25Index::open(&idx.join("bm25")).unwrap();
        let saved = store
            .get_index_meta(crate::indexing::freshness::INDEXING_CONFIG_KEY)
            .unwrap()
            .unwrap();
        let context = crate::retrieval::search_service::SearchContext::bm25_only();
        let filters = crate::types::SearchFilters::default();
        assert!(
            !context
                .search(&idx, "old_name", None, &config, &filters, 5)
                .await
                .unwrap()
                .0
                .is_empty()
        );
        std::fs::write(dir.path().join("main.rs"), "fn new_name() {}\n").unwrap();
        for key in ["chunk_max_chars", "max_chunk_chars", "max_chunk_characters"] {
            let mut metadata: serde_json::Value = serde_json::from_str(&saved).unwrap();
            metadata[key] = serde_json::json!(750);
            store
                .set_index_meta(
                    crate::indexing::freshness::INDEXING_CONFIG_KEY,
                    &metadata.to_string(),
                )
                .unwrap();
            let error = context
                .search(&idx, "old_name", None, &config, &filters, 5)
                .await
                .unwrap_err();
            assert!(error.to_string().contains("vera index"));
            let error = crate::retrieval::search_bm25(&idx, "old_name", 5).unwrap_err();
            assert!(error.to_string().contains("vera index"));
            for result in [
                crate::retrieval::search_bm25_with_stores(&bm25, &store, "old_name", 5),
                crate::retrieval::search_bm25_with_stores_and_filters(
                    &bm25,
                    &store,
                    "old_name",
                    &crate::types::SearchFilters {
                        language: Some("rust".to_string()),
                        ..Default::default()
                    },
                    5,
                ),
            ] {
                assert!(result.unwrap_err().to_string().contains("vera index"));
            }
            for result in [
                crate::retrieval::search_regex(&idx, "old_name", 5, false, 0, &filters),
                crate::retrieval::search_structural(
                    &idx,
                    crate::retrieval::StructuralSearchKind::Definitions,
                    Some("old_name"),
                    5,
                    &filters,
                ),
                crate::retrieval::search_callers(&idx, "old_name", 5, &filters),
                crate::retrieval::type_relations::search_explicit_implementations(
                    &idx, "old_name", 5, &filters,
                ),
            ] {
                assert!(result.unwrap_err().to_string().contains("vera index"));
            }
            let error = crate::retrieval::search_hybrid(
                &idx, &provider, "old_name", "old_name", &filters, 5, 60.0, 8, 50,
            )
            .await
            .unwrap_err();
            assert!(error.to_string().contains("vera index"));
            let error = update_repository(dir.path(), &provider, &config, "mock-model")
                .await
                .unwrap_err();
            assert!(error.to_string().contains("vera index"));
            let chunks = store.get_chunks_by_file("main.rs").unwrap();
            assert!(
                chunks
                    .iter()
                    .any(|chunk| chunk.content.contains("old_name"))
            );
            assert!(
                chunks
                    .iter()
                    .all(|chunk| !chunk.content.contains("new_name"))
            );
        }
        store
            .set_index_meta(crate::indexing::freshness::INDEXING_CONFIG_KEY, &saved)
            .unwrap();
        let summary = update_repository(dir.path(), &provider, &config, "mock-model")
            .await
            .unwrap();
        assert_eq!(summary.files_modified, 1);
    }

    #[tokio::test]
    async fn update_restores_lost_vectors_for_unchanged_files() {
        use crate::storage::vector::VectorStore;

        let dir = tempdir().unwrap();
        std::fs::write(dir.path().join("a.rs"), "fn a() {}\n").unwrap();
        std::fs::write(dir.path().join("b.rs"), "fn b() {}\n").unwrap();
        let provider = MockProvider::new(8);
        let config = VeraConfig::default();
        index_repository(dir.path(), &provider, &config, "mock-model")
            .await
            .unwrap();
        let idx = index_dir(&dir.path().canonicalize().unwrap());
        let vector_path = idx.join("vectors.db");
        let chunk_count = MetadataStore::open(&idx.join("metadata.db"))
            .unwrap()
            .chunk_count()
            .unwrap();

        // Losing one file's vectors re-embeds only that file.
        VectorStore::open(&vector_path, 8)
            .unwrap()
            .delete_by_file_prefix("a.rs:")
            .unwrap();
        let summary = update_repository(dir.path(), &provider, &config, "mock-model")
            .await
            .unwrap();
        assert_eq!((summary.files_modified, summary.files_unchanged), (1, 1));
        assert_eq!(
            VectorStore::stored_chunk_count(&vector_path).unwrap(),
            chunk_count
        );

        // A deleted vector database is rebuilt for every file.
        std::fs::remove_file(&vector_path).unwrap();
        let summary = update_repository(dir.path(), &provider, &config, "mock-model")
            .await
            .unwrap();
        assert_eq!((summary.files_modified, summary.files_unchanged), (2, 0));
        assert_eq!(
            VectorStore::stored_chunk_count(&vector_path).unwrap(),
            chunk_count
        );

        let summary = update_repository(dir.path(), &provider, &config, "mock-model")
            .await
            .unwrap();
        assert_eq!((summary.files_modified, summary.files_unchanged), (0, 2));

        // Vectors without a matching metadata chunk are deleted and the
        // indexed chunks keep theirs.
        let store = VectorStore::open(&vector_path, 8).unwrap();
        store.insert("gone.rs:1:1", &[0.5; 8]).unwrap();
        assert_eq!(
            VectorStore::stored_chunk_count(&vector_path).unwrap(),
            chunk_count + 1
        );
        update_repository(dir.path(), &provider, &config, "mock-model")
            .await
            .unwrap();
        let mut stored: Vec<_> = VectorStore::stored_vectors(&vector_path)
            .unwrap()
            .into_iter()
            .map(|(_, id)| id.unwrap())
            .collect();
        let mut indexed: Vec<_> = MetadataStore::open(&idx.join("metadata.db"))
            .unwrap()
            .chunk_ids_with_files()
            .unwrap()
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        stored.sort();
        indexed.sort();
        assert_eq!(stored, indexed);
        let hits = VectorStore::open(&vector_path, 8)
            .unwrap()
            .search(&[0.5; 8], 10)
            .unwrap();
        assert_eq!(hits.len() as u64, chunk_count);
    }

    #[tokio::test]
    async fn update_removes_old_chunks_when_modified_file_has_no_chunks() {
        let dir = tempdir().unwrap();
        std::fs::write(dir.path().join("main.rs"), "fn old_name() {}\n").unwrap();
        let provider = MockProvider::new(8);
        let config = VeraConfig::default();

        index_repository(dir.path(), &provider, &config, "mock-model")
            .await
            .unwrap();
        let idx = index_dir(&dir.path().canonicalize().unwrap());
        let bm25 = Bm25Index::open(&idx.join("bm25")).unwrap();
        assert!(!bm25.search("old_name", 10).unwrap().is_empty());

        std::fs::write(dir.path().join("main.rs"), "\n \n").unwrap();
        update_repository(dir.path(), &provider, &config, "mock-model")
            .await
            .unwrap();

        assert!(bm25.search("old_name", 10).unwrap().is_empty());
    }

    #[tokio::test]
    async fn update_keeps_deferred_modified_files_stale() {
        let dir = tempdir().unwrap();
        std::fs::write(dir.path().join("a.rs"), "fn a() {}\n").unwrap();
        std::fs::write(dir.path().join("b.rs"), "fn b() {}\n").unwrap();
        let provider = MockProvider::new(8);
        let config = VeraConfig::default();

        index_repository(dir.path(), &provider, &config, "mock-model")
            .await
            .unwrap();
        std::fs::write(dir.path().join("a.rs"), "fn updated_a() {}\n").unwrap();
        std::fs::write(dir.path().join("b.rs"), "fn updated_b() {}\n").unwrap();

        let summary = update_repository_with_options_and_progress(
            dir.path(),
            &provider,
            &config,
            "mock-model",
            &UpdateOptions {
                max_files: Some(1),
                ..Default::default()
            },
            |_| {},
        )
        .await
        .unwrap();
        assert_eq!(summary.files_deferred, 1);

        let freshness = detect_staleness(dir.path(), &config.indexing).unwrap();
        assert_eq!(freshness.files_modified, 1);
        let metadata = MetadataStore::open(&index_dir(dir.path()).join("metadata.db")).unwrap();
        let deferred = &metadata.file_fingerprints().unwrap()["b.rs"];
        assert_eq!(deferred.content_hash, content_hash("fn b() {}\n"));
        assert!(
            deferred.file_stamp.is_none(),
            "deferred source must not get a fresh stamp"
        );
    }

    #[tokio::test]
    async fn update_with_shifted_split_boundaries_leaves_no_orphan_rows() {
        let dir = tempdir().unwrap();
        // Create a large function with 500 lines (splits into 3 parts with max 200)
        let large: String = {
            let mut s = String::from("fn huge() {\n");
            for i in 0..498 {
                s.push_str(&format!("    let x{i} = {i};\n"));
            }
            s.push_str("}\n");
            s
        };
        std::fs::write(dir.path().join("huge.rs"), &large).unwrap();
        let provider = MockProvider::new(8);
        let config = VeraConfig::default();
        index_repository(dir.path(), &provider, &config, "mock-model")
            .await
            .unwrap();
        let idx = index_dir(&dir.path().canonicalize().unwrap());
        let meta_path = idx.join("metadata.db");
        let store = crate::storage::metadata::MetadataStore::open(&meta_path).unwrap();
        let before: Vec<_> = store.get_chunks_by_file("huge.rs").unwrap();
        assert!(
            before.len() > 2,
            "should split into >2 parts, got {}",
            before.len()
        );
        for c in &before {
            assert_eq!(c.symbol_name.as_deref(), Some("huge"));
            assert!(c.part_index.is_some());
        }

        // Modify to 250 lines (splits into 2 parts)
        let smaller: String = {
            let mut s = String::from("fn huge() {\n");
            for i in 0..248 {
                s.push_str(&format!("    let x{i} = {i};\n"));
            }
            s.push_str("}\n");
            s
        };
        std::fs::write(dir.path().join("huge.rs"), &smaller).unwrap();
        update_repository(dir.path(), &provider, &config, "mock-model")
            .await
            .unwrap();
        let store = crate::storage::metadata::MetadataStore::open(&meta_path).unwrap();
        let after: Vec<_> = store.get_chunks_by_file("huge.rs").unwrap();
        assert!(!after.is_empty() && after.len() < before.len());
        // No orphan: all remaining chunks have part_index sequential 1..k and same bare name
        for (idx, c) in after.iter().enumerate() {
            assert_eq!(c.symbol_name.as_deref(), Some("huge"));
            assert_eq!(c.part_index, Some((idx as u32) + 1));
        }
        // Strengthened orphan check: assert the exact remaining chunk-ID set.
        // Before the fix this test used `!id.ends_with(":3")` which never matches
        // line-count split IDs (`huge.rs:0`/`:1`/`:2`), so an orphan row `:2`
        // after a 3→2 shrink would pass silently. Now we assert the full set.
        assert_eq!(
            after.len(),
            2,
            "250-line huge should now be exactly 2 parts, was {} before",
            before.len()
        );
        let ids: std::collections::HashSet<&str> = after.iter().map(|c| c.id.as_str()).collect();
        let expected: std::collections::HashSet<&str> =
            ["huge.rs:0", "huge.rs:1"].into_iter().collect();
        assert_eq!(
            ids, expected,
            "orphan check: remaining chunk IDs must be exactly {expected:?}, got {ids:?}"
        );
        // This exact-set assertion demonstrably fails if an orphan row is injected:
        // e.g. `store.insert_chunks(&[orphan_chunk with id huge.rs:2])` before the
        // `after` read would make `after.len()==3` and `ids` contain `:2`, failing both.
    }
}
