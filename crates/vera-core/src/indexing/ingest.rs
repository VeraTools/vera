//! Shared file ingestion (read, hash, parse, chunk, extract) and checkpointed
//! embedding helpers used by both full indexing (`pipeline.rs`) and incremental
//! updates (`update.rs`).

use std::borrow::Cow;
use std::path::Path;

use anyhow::{Context, Result};
use cap_std::fs::Dir;
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use tracing::{debug, info, warn};

use crate::CancellationToken;
use crate::config::VeraConfig;
use crate::embedding::{
    EmbeddingError, EmbeddingProvider, embed_chunks_concurrent_with_progress_and_cancellation,
};
use crate::parsing;
use crate::parsing::references::RawReference;
use crate::parsing::type_relations::RawTypeRelation;
use crate::storage::metadata::{FileIndexState, FileIndexStatus};
use crate::types::{Chunk, Language};

use super::checkpoint::EmbeddingCheckpoint;
use super::file_stamp;
use super::pipeline::FileError;

/// Parsed, chunked, and analyzed data for a single file.
pub(crate) struct PreparedFile {
    pub path: String,
    pub hash: String,
    pub stamp: Option<String>,
    pub chunks: Vec<Chunk>,
    pub references: Vec<RawReference>,
    pub type_relations: Vec<RawTypeRelation>,
    pub state: FileIndexState,
}

/// Outcome of reading and parsing a single source file.
pub(crate) enum ParsedFileOutcome {
    Parsed {
        file: Box<PreparedFile>,
        parse_error: Option<FileError>,
    },
    ReadError {
        file_path: String,
        error: String,
    },
}

/// Fold parsed file outcomes into `(prepared, parse_errors, unreadable_count)`,
/// preserving input order and logging any read failures.
pub(crate) fn collect_parsed_outcomes<T, F>(
    outcomes: impl IntoIterator<Item = (ParsedFileOutcome, T)>,
    mut map_prepared: F,
) -> (Vec<PreparedFileWithMeta<T>>, Vec<FileError>, usize)
where
    F: FnMut(PreparedFile, T) -> PreparedFileWithMeta<T>,
{
    let mut prepared = Vec::new();
    let mut errors = Vec::new();
    let mut unreadable = 0usize;
    for (outcome, meta) in outcomes {
        match outcome {
            ParsedFileOutcome::Parsed { file, parse_error } => {
                if let Some(err) = parse_error {
                    errors.push(err);
                }
                prepared.push(map_prepared(*file, meta));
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
    (prepared, errors, unreadable)
}

pub(crate) struct PreparedFileWithMeta<T> {
    pub file: PreparedFile,
    pub meta: T,
}

/// Compute a SHA-256 content hash for a file's contents.
pub fn content_hash(content: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(content.as_bytes());
    let hash = hasher.finalize();
    hash.iter().fold(String::with_capacity(64), |mut s, b| {
        use std::fmt::Write;
        let _ = write!(s, "{b:02x}");
        s
    })
}

pub(crate) fn detect_language_for_path(file_path: impl AsRef<Path>) -> Language {
    let file_path = file_path.as_ref();
    file_path
        .file_name()
        .and_then(|n| n.to_str())
        .and_then(Language::from_filename)
        .unwrap_or_else(|| {
            let ext = file_path.extension().and_then(|e| e.to_str()).unwrap_or("");
            Language::from_extension(ext)
        })
}

pub(crate) fn hash_for_indexing_source(
    content: &str,
    rel_path: &str,
    language: Language,
    repo_root: &Path,
    max_file_size_bytes: u64,
) -> String {
    content_hash(&source_for_indexing_hash(
        content,
        rel_path,
        language,
        repo_root,
        max_file_size_bytes,
    ))
}

pub(crate) fn source_for_indexing_hash<'a>(
    content: &'a str,
    rel_path: &str,
    language: Language,
    repo_root: &Path,
    max_file_size_bytes: u64,
) -> Cow<'a, str> {
    if language != Language::Rst {
        return Cow::Borrowed(content);
    }

    let absolute_path = repo_root.join(rel_path);
    match parsing::sphinx::preprocess_rst_with_limit(
        content,
        &absolute_path,
        repo_root,
        max_file_size_bytes,
    ) {
        Ok(preprocessed) => Cow::Owned(preprocessed),
        Err(err) => {
            warn!(
                file = %rel_path,
                error = %err,
                "failed to preprocess rst; falling back to raw source"
            );
            Cow::Borrowed(content)
        }
    }
}

/// Read, hash, parse, chunk, and extract references/type relations for a slice
/// of repository-relative paths in parallel, preserving input order.
pub(crate) fn parse_paths_parallel(
    root_dir: &Dir,
    rel_paths: &[&str],
    repo_root: &Path,
    config: &VeraConfig,
    cancellation: &CancellationToken,
) -> Result<Vec<ParsedFileOutcome>> {
    let outcomes: Vec<ParsedFileOutcome> = rel_paths
        .par_iter()
        .map(|&rel_path| -> Result<ParsedFileOutcome> {
            cancellation.check()?;

            let (source, stamp) = match file_stamp::read_source_with_stamp_at(
                root_dir,
                Path::new(rel_path),
                config.indexing.max_file_size_bytes,
            ) {
                Ok(read) => read,
                Err(error) => {
                    warn!(file = %rel_path, %error, "failed to read file for indexing");
                    return Ok(ParsedFileOutcome::ReadError {
                        file_path: rel_path.to_string(),
                        error: error.to_string(),
                    });
                }
            };

            let language = detect_language_for_path(rel_path);
            let stamp = stamp.filter(|_| language != Language::Rst);

            // For RST, references come from raw source while chunks and content
            // hash come from the Sphinx-preprocessed source. Computing the hash
            // before parsing ensures parse-failing RST files record the hash of
            // the attempted source instead of re-parsing forever.
            let normalized_source = source_for_indexing_hash(
                &source,
                rel_path,
                language,
                repo_root,
                config.indexing.max_file_size_bytes,
            );
            let hash = content_hash(&normalized_source);

            let refs_override = (language == Language::Rst).then(|| {
                parsing::parse_and_extract_references_for_path(&source, rel_path, language)
            });

            let (chunks, references, state, parse_error) =
                match parsing::parse_file_with_diagnostics(
                    &normalized_source,
                    rel_path,
                    language,
                    &config.indexing,
                ) {
                    Ok((chunks, parsed_refs, diagnostics)) => {
                        let effective_language = chunks.first().map_or(language, |c| c.language);
                        let chunk_count = chunks.len() as u64;
                        let refs = refs_override.unwrap_or(parsed_refs);
                        let state = FileIndexState {
                            file_path: rel_path.to_string(),
                            language: effective_language.to_string(),
                            status: FileIndexStatus::Indexed,
                            tree_has_error: diagnostics.tree_has_error,
                            tier0_fallback: diagnostics.used_tier0_fallback,
                            chunk_count,
                        };
                        (chunks, refs, state, None)
                    }
                    Err(err) => {
                        let refs = refs_override.unwrap_or_default();
                        if refs.is_empty() {
                            warn!(file = %rel_path, error = %err, "parse error");
                        } else {
                            warn!(
                                file = %rel_path,
                                error = %err,
                                refs = refs.len(),
                                "failed to chunk rst; keeping extracted references"
                            );
                        }
                        let state = FileIndexState {
                            file_path: rel_path.to_string(),
                            language: language.to_string(),
                            status: FileIndexStatus::ParseError,
                            tree_has_error: false,
                            tier0_fallback: false,
                            chunk_count: 0,
                        };
                        (
                            Vec::new(),
                            refs,
                            state,
                            Some(FileError {
                                file_path: rel_path.to_string(),
                                error: err.to_string(),
                            }),
                        )
                    }
                };

            let type_relations = parsing::type_relations::extract_type_relations(&chunks);
            debug!(
                file = %rel_path,
                chunks = chunks.len(),
                refs = references.len(),
                type_relations = type_relations.len(),
                "parsed file"
            );

            Ok(ParsedFileOutcome::Parsed {
                file: Box::new(PreparedFile {
                    path: rel_path.to_string(),
                    hash,
                    stamp,
                    chunks,
                    references,
                    type_relations,
                    state,
                }),
                parse_error,
            })
        })
        .collect::<Result<_>>()?;
    cancellation.check()?;
    Ok(outcomes)
}

/// Resolve bounded `(batch_size, max_concurrent_requests)` and log once if
/// clamped to `max_in_flight_inputs`.
pub(crate) fn bounded_embedding_parallelism(
    config: &VeraConfig,
    context_label: &str,
) -> (usize, usize) {
    let (batch_size, max_concurrent_requests) = config.embedding.bounded_parallelism();
    if batch_size != config.embedding.batch_size
        || max_concurrent_requests != config.embedding.max_concurrent_requests
    {
        info!(
            configured_batch_size = config.embedding.batch_size,
            configured_concurrency = config.embedding.max_concurrent_requests,
            max_in_flight_inputs = config.embedding.max_in_flight_inputs,
            batch_size,
            max_concurrent_requests,
            stage = context_label,
            "clamped embedding parallelism to the in-flight input bound"
        );
    }
    (batch_size, max_concurrent_requests)
}

/// Embed a slice of chunks with checkpointing, cancellation priority, and
/// actionable resume guidance on provider errors.
#[allow(
    clippy::too_many_arguments,
    reason = "Shared embed helper receives provider, chunks, parallelism bounds, config, cancellation, checkpoint, resume hint, and progress callback"
)]
pub(crate) async fn embed_chunks_with_checkpoint<P, F>(
    provider: &P,
    chunks: &[Chunk],
    batch_size: usize,
    max_concurrent_requests: usize,
    max_chunk_bytes: usize,
    cancellation: &CancellationToken,
    checkpoint: Option<&EmbeddingCheckpoint>,
    resume_command: impl FnOnce() -> &'static str,
    on_progress: F,
) -> Result<Vec<(String, Vec<f32>)>>
where
    P: EmbeddingProvider,
    F: Fn(usize, usize) + Send + Sync,
{
    on_progress(0, chunks.len());
    let embedding_result = embed_chunks_concurrent_with_progress_and_cancellation(
        provider,
        chunks,
        batch_size,
        max_concurrent_requests,
        max_chunk_bytes,
        cancellation.as_async_token(),
        checkpoint,
        on_progress,
    )
    .await;
    match embedding_result {
        Ok(embeddings) => {
            cancellation.check()?;
            Ok(embeddings)
        }
        Err(error) => {
            // A completed provider error outranks a simultaneous cancellation,
            // mirroring the biased select in the CLI's cancel_task_on_signal.
            if matches!(error, EmbeddingError::Cancelled) {
                cancellation.check()?;
            }
            let cmd = resume_command();
            Err(error).context(EmbeddingCheckpoint::failure_context(checkpoint, cmd))
        }
    }
}
