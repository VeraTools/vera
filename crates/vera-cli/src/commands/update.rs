//! `vera update <path>` — Incrementally update the index.

use std::io::IsTerminal;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, bail};
use vera_core::config::InferenceBackend;
use vera_core::indexing::{UpdateOptions, UpdateProgress};

use crate::helpers::{
    EmbeddingReporter, cancel_task_on_signal, finalize_progress_ui, handle_embedding_done,
    render_embed_display, stop_embed_spinner_on_parsing_done, wait_for_interrupt,
};
use crate::state;

pub struct CommandOptions {
    pub backend: InferenceBackend,
    pub exclude: Vec<String>,
    pub no_ignore: bool,
    pub no_default_excludes: bool,
    pub no_progress: bool,
    pub max_files: Option<usize>,
    pub verify: bool,
}

/// Run the `vera update <path>` command.
pub fn run(path: &str, json_output: bool, options: CommandOptions) -> anyhow::Result<()> {
    let CommandOptions {
        backend,
        exclude,
        no_ignore,
        no_default_excludes,
        no_progress,
        max_files,
        verify,
    } = options;
    let repo_path = Path::new(path);

    if !repo_path.exists() {
        bail!(
            "path does not exist: {path}\n\
             Hint: check the path and try again."
        );
    }
    if !repo_path.is_dir() {
        bail!(
            "path is not a directory: {path}\n\
             Hint: vera update expects a directory path, not a file."
        );
    }
    // Read commands resolve an ancestor `.vera/` index so they work from
    // subdirectories; update must operate on the same root or it would
    // rebuild `<subdir>/.vera` as a nested partial index that shadows the
    // real one for that subtree. Canonicalize first so the walk sees real
    // parents instead of the raw CLI path's lexical parents ("." would
    // never walk past the empty path).
    let start = repo_path.canonicalize()?;

    let mut config = state::load_runtime_config()?;
    config.adjust_for_backend(backend);
    config.indexing.extra_excludes.extend(exclude);
    config.indexing.no_ignore |= no_ignore;
    config.indexing.no_default_excludes |= no_default_excludes;
    if max_files.is_some()
        && vera_core::indexing::find_index_root(&start).is_none()
        && vera_core::indexing::worktree::linked_worktree(&start)
            .is_some_and(|worktree| vera_core::indexing::index_exists(&worktree.main))
    {
        bail!(
            "--max-files cannot limit the first index of a linked worktree, which is seeded in full from its main checkout.\n\
             Hint: re-run the same command without --max-files to create it, then use --max-files for later updates."
        );
    }
    let repo_path = crate::helpers::resolve_index_root_with(&start, Some((&config, backend)))?;
    let index_dir = vera_core::indexing::index_dir(&repo_path);
    let full_text_only = vera_core::indexing::is_full_text_only(&index_dir)?;

    // Fast path (`P-13`): when `--verify` is not requested and no files are
    // added, modified, or deleted on disk (and index is complete with matching
    // format, discovery/indexing config, model, document prefix, and clean
    // vector coverage), skip loading multi-hundred-MB local embedding models.
    let expected_model_name = if full_text_only {
        None
    } else {
        match backend {
            InferenceBackend::Api => std::env::var("EMBEDDING_MODEL_ID").ok(),
            InferenceBackend::OnnxJina(_) => {
                Some(vera_core::local_models::configured_local_model_name())
            }
            InferenceBackend::PotionCode | InferenceBackend::BlinkCode => backend
                .static_embedding_model()
                .map(vera_core::local_models::static_model_name),
        }
    };
    let expected_document_prefix = if full_text_only {
        None
    } else {
        match backend {
            InferenceBackend::Api => Some(
                std::env::var("EMBEDDING_DOCUMENT_PREFIX")
                    .ok()
                    .unwrap_or_default(),
            ),
            InferenceBackend::OnnxJina(_) => {
                vera_core::local_models::LocalEmbeddingModelConfig::from_env()
                    .ok()
                    .map(|cfg| cfg.document_prefix.unwrap_or_default())
            }
            InferenceBackend::PotionCode | InferenceBackend::BlinkCode => Some(String::new()),
        }
    };
    let active_indexing_json = serde_json::to_string(&config.indexing).ok();
    let can_try_fast_path = !verify && (full_text_only || backend != InferenceBackend::Api);
    let fast_path_lock = if can_try_fast_path {
        vera_core::indexing::lock::IndexLock::try_acquire_for_index_dir(&index_dir)
            .ok()
            .flatten()
    } else {
        None
    };
    if can_try_fast_path
        && fast_path_lock.is_some()
        && let Ok(freshness) = vera_core::indexing::detect_staleness(&repo_path, &config.indexing)
        && !freshness.is_stale()
        && let Ok(metadata) = vera_core::storage::metadata::MetadataStore::open_existing(
            &index_dir.join("metadata.db"),
        )
        && metadata
            .get_index_meta(vera_core::indexing::freshness::INDEX_COMPLETE_KEY)
            .ok()
            .flatten()
            .as_deref()
            != Some("0")
        && metadata
            .get_index_meta(vera_core::indexing::freshness::INDEX_FORMAT_VERSION_KEY)
            .ok()
            .flatten()
            .as_deref()
            == Some(vera_core::indexing::freshness::INDEX_FORMAT_VERSION)
        && vera_core::indexing::freshness::ensure_index_chunking_compatible(&metadata, &repo_path)
            .is_ok()
        && active_indexing_json.as_deref().is_some_and(|active| {
            metadata
                .get_index_meta(vera_core::indexing::freshness::INDEXING_CONFIG_KEY)
                .ok()
                .flatten()
                .as_deref()
                == Some(active)
        })
        && (full_text_only
            || expected_model_name.as_deref().is_some_and(|model| {
                metadata
                    .get_index_meta("model_name")
                    .ok()
                    .flatten()
                    .is_some_and(|stored| {
                        vera_core::config::model_names_match_with_aliases(
                            &stored,
                            model,
                            &config.embedding.model_aliases,
                        )
                    })
            }))
        && (full_text_only
            || expected_document_prefix.as_deref().is_some_and(|active| {
                metadata
                    .get_index_meta("document_prefix")
                    .ok()
                    .flatten()
                    .unwrap_or_default()
                    == active
            }))
        && (full_text_only
            || matches!(
                vera_core::storage::vector::VectorStore::coverage_gaps(
                    &index_dir.join("vectors.db"),
                    &index_dir.join("metadata.db"),
                ),
                Ok(Some((missing, orphans))) if missing.is_empty() && orphans.is_empty()
            ))
    {
        let total_chunks = metadata.chunk_count().unwrap_or(0);
        let files_unchanged = metadata.file_count().unwrap_or(0) as usize;
        let summary = vera_core::indexing::UpdateSummary {
            embeddings_reused: 0,
            embedding_requests: 0,
            embedding_retries: 0,
            embedding_timeouts: 0,
            embedding_failed_batches: 0,
            phase_secs: Default::default(),
            files_modified: 0,
            files_added: 0,
            files_deleted: 0,
            files_unchanged,
            files_with_tree_sitter_errors: 0,
            files_using_tier0_fallback: 0,
            parse_errors: Vec::new(),
            files_deferred: 0,
            files_unreadable: 0,
            total_chunks,
            elapsed_secs: 0.0,
        };
        if json_output {
            let json = serde_json::to_string_pretty(&summary)
                .map_err(|e| anyhow::anyhow!("failed to serialize summary: {e}"))?;
            println!("{json}");
        } else {
            print_update_summary(&summary);
        }
        return Ok(());
    }
    drop(fast_path_lock);

    let rt = tokio::runtime::Runtime::new()
        .map_err(|e| anyhow::anyhow!("failed to create async runtime: {e}"))?;

    let (provider, model_name) = if full_text_only {
        (None, String::new())
    } else {
        let (provider, model_name) = rt.block_on(vera_core::embedding::create_dynamic_provider(
            &config, backend,
        ))?;
        (Some(Arc::new(provider)), model_name)
    };

    let show_progress = !json_output && !no_progress && std::io::stderr().is_terminal();
    let reporter = EmbeddingReporter::new(provider.clone(), !no_progress);
    let options = UpdateOptions { max_files, verify };
    let cancellation = vera_core::CancellationToken::new();
    let operation_cancellation = cancellation.clone();
    let summary = if show_progress {
        let multi = cliclack::multi_progress("Updating...");
        let parse_spinner = Arc::new(multi.add(cliclack::spinner()));
        parse_spinner.start("Discovering files...");

        // Honest denominator for update as well: reuse the same
        // open-ended vs fixed-total contract. The incremental pipeline
        // normally parses all changed files before embedding, so the
        // first embedding is already determinate, but the tracker handles
        // the general case (and documents the contract) without ever
        // showing a growing denominator as a fixed total.
        let tracker = Arc::new(std::sync::Mutex::new(
            vera_core::indexing::progress::UpdateProgressTracker::new(),
        ));
        let embed_spinner: Arc<std::sync::Mutex<Option<Arc<cliclack::ProgressBar>>>> =
            Arc::new(std::sync::Mutex::new(None));
        let embed_bar: Arc<std::sync::Mutex<Option<Arc<cliclack::ProgressBar>>>> =
            Arc::new(std::sync::Mutex::new(None));

        let parse_spinner_ref = Arc::clone(&parse_spinner);
        let tracker_ref = Arc::clone(&tracker);
        let embed_spinner_ref = Arc::clone(&embed_spinner);
        let embed_bar_ref = Arc::clone(&embed_bar);
        let multi_ref = multi.clone();
        let progress_reporter = reporter.clone();

        let on_progress = move |event: UpdateProgress| {
            let display = {
                let mut guard = tracker_ref.lock().unwrap();
                let display = guard.handle(&event);
                progress_reporter.observe(display.clone(), guard.fixed_total());
                display
            };
            match event {
                UpdateProgress::DiscoveryDone { file_count } => {
                    parse_spinner_ref.stop(format!("Discovered {file_count} files"));
                    parse_spinner_ref.start("Classifying changes...");
                }
                UpdateProgress::ClassificationDone {
                    modified,
                    added,
                    deleted,
                    unchanged,
                    deferred,
                } => {
                    parse_spinner_ref.stop(format!(
                        "Changes: {added} added, {modified} modified, {deleted} deleted; \
                         {unchanged} unchanged, {deferred} deferred"
                    ));
                    parse_spinner_ref.start("Parsing changed files...");
                }
                UpdateProgress::ParsingDone {
                    file_count,
                    chunk_count,
                } => {
                    parse_spinner_ref.stop(format!(
                        "Parsed {file_count} changed files into {chunk_count} chunks"
                    ));
                    stop_embed_spinner_on_parsing_done(
                        &embed_spinner_ref,
                        format!(
                            "Parsed {file_count} changed files into {chunk_count} chunks — finalizing embeddings..."
                        ),
                    );
                }
                UpdateProgress::EmbeddingProgress { .. } => {
                    render_embed_display(
                        display,
                        progress_reporter.message(false).unwrap_or_default(),
                        &embed_spinner_ref,
                        &embed_bar_ref,
                        &multi_ref,
                    );
                }
                UpdateProgress::EmbeddingDone { .. } => {
                    let is_done = matches!(
                        display,
                        Some(vera_core::indexing::progress::EmbedDisplay::Done { .. })
                    );
                    if !full_text_only {
                        handle_embedding_done(
                            display,
                            &embed_spinner_ref,
                            &embed_bar_ref,
                            &multi_ref,
                        );
                    }
                    if is_done {
                        parse_spinner_ref.start("Writing index updates...");
                    }
                }
                UpdateProgress::StorageDone => {
                    parse_spinner_ref.stop("Wrote index updates");
                }
            }
        };

        let task_repo_path = repo_path.to_path_buf();
        let signal = wait_for_interrupt(rt.handle())?;
        let task = rt.handle().spawn(async move {
            vera_core::indexing::update_repository_with_options_and_progress_and_cancellation(
                &task_repo_path,
                provider.as_deref(),
                &config,
                &model_name,
                &options,
                on_progress,
                &operation_cancellation,
            )
            .await
        });
        let result = rt.block_on(reporter.wait(
            cancel_task_on_signal(task, signal, cancellation, "update"),
            true,
            |message| crate::helpers::refresh_embed_message(message, &embed_spinner, &embed_bar),
        ));
        finalize_progress_ui(&result, &parse_spinner, &embed_spinner, &embed_bar, &multi);
        reporter.print_failure(&result);
        result.context("update failed")?
    } else {
        let task_repo_path = repo_path.to_path_buf();
        let signal = wait_for_interrupt(rt.handle())?;
        let progress_reporter = reporter.clone();
        let tracker =
            std::sync::Mutex::new(vera_core::indexing::progress::UpdateProgressTracker::new());
        let task = rt.handle().spawn(async move {
            vera_core::indexing::update_repository_with_options_and_progress_and_cancellation(
                &task_repo_path,
                provider.as_deref(),
                &config,
                &model_name,
                &options,
                move |event| {
                    let mut tracker = tracker.lock().unwrap();
                    let display = tracker.handle(&event);
                    progress_reporter.observe(display, tracker.fixed_total());
                },
                &operation_cancellation,
            )
            .await
        });
        let result = rt.block_on(reporter.wait(
            cancel_task_on_signal(task, signal, cancellation, "update"),
            false,
            |_| {},
        ));
        reporter.print_failure(&result);
        result.context("update failed")?
    };

    // Output results.
    if json_output {
        let json = serde_json::to_string_pretty(&summary)
            .map_err(|e| anyhow::anyhow!("failed to serialize summary: {e}"))?;
        println!("{json}");
    } else {
        print_update_summary(&summary);
    }

    Ok(())
}

/// Print a human-readable summary of the update run.
fn print_update_summary(summary: &vera_core::indexing::UpdateSummary) {
    println!("Update complete!");
    println!();
    println!("  Files modified:  {}", summary.files_modified);
    println!("  Files added:     {}", summary.files_added);
    println!("  Files deleted:   {}", summary.files_deleted);
    println!("  Files unchanged: {}", summary.files_unchanged);
    if summary.files_with_tree_sitter_errors > 0 || summary.files_using_tier0_fallback > 0 {
        println!(
            "  Tree-sitter errors: {}",
            summary.files_with_tree_sitter_errors
        );
        println!(
            "  Tier 0 fallback:    {}",
            summary.files_using_tier0_fallback
        );
    }
    println!("  Files deferred:  {}", summary.files_deferred);
    println!("  Total chunks:    {}", summary.total_chunks);
    println!("  Elapsed time:    {:.2}s", summary.elapsed_secs);
    crate::helpers::print_embedding_request_summary(
        summary.embedding_requests,
        summary.embedding_retries,
        summary.embedding_timeouts,
    );

    if !summary.parse_errors.is_empty() {
        println!();
        println!("  Parse errors ({}):", summary.parse_errors.len());
        for err in &summary.parse_errors {
            println!("    {}: {}", err.file_path, err.error);
        }
    }

    let total_pending = summary.files_modified
        + summary.files_added
        + summary.files_deleted
        + summary.files_deferred;
    if total_pending == 0 && summary.parse_errors.is_empty() {
        println!();
        println!("  Index is up to date — no changes detected.");
    }
}
