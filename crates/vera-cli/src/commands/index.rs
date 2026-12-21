//! `vera index <path>` — Index a codebase for search.

use std::io::IsTerminal;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, bail};
use vera_core::config::InferenceBackend;
use vera_core::embedding::DynamicProvider;
use vera_core::indexing::IndexProgress;

use crate::helpers::{
    EmbeddingReporter, cancel_task_on_signal, finalize_progress_ui, handle_embedding_done,
    print_human_summary, print_index_estimate, render_embed_display,
    stop_embed_spinner_on_parsing_done, wait_for_interrupt,
};
use crate::state;

pub struct CommandOptions {
    pub backend: InferenceBackend,
    pub replace: bool,
    pub exclude: Vec<String>,
    pub no_ignore: bool,
    pub no_default_excludes: bool,
    pub no_progress: bool,
    pub verbose: bool,
    pub low_vram: bool,
    pub full_text_only: bool,
    pub dry_run: bool,
}

impl CommandOptions {
    pub fn new(backend: InferenceBackend) -> Self {
        Self {
            backend,
            replace: false,
            exclude: Vec::new(),
            no_ignore: false,
            no_default_excludes: false,
            no_progress: false,
            verbose: false,
            low_vram: false,
            full_text_only: false,
            dry_run: false,
        }
    }
}

/// Run the `vera index <path>` command.
pub fn run(path: &str, json_output: bool, options: CommandOptions) -> anyhow::Result<()> {
    let verbose = options.verbose;
    let full_text_only = options.full_text_only;
    let Some(summary) = execute(path, json_output, options)? else {
        return Ok(());
    };

    if json_output {
        let json = serde_json::to_string_pretty(&summary)
            .map_err(|e| anyhow::anyhow!("failed to serialize summary: {e}"))?;
        println!("{json}");
    } else {
        print_human_summary(&summary, verbose, full_text_only);
    }

    Ok(())
}

/// Index a repository and return its summary, or print a dry-run report.
pub fn execute(
    path: &str,
    json_output: bool,
    options: CommandOptions,
) -> anyhow::Result<Option<vera_core::indexing::IndexSummary>> {
    let CommandOptions {
        backend,
        replace,
        exclude,
        no_ignore,
        no_default_excludes,
        no_progress,
        low_vram,
        full_text_only,
        dry_run,
        ..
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
             Hint: vera index expects a directory path, not a file."
        );
    }

    let repo_root = repo_path
        .canonicalize()
        .with_context(|| format!("failed to resolve path: {path}"))?;
    if !dry_run {
        ensure_index_does_not_overlap_vera_home(&repo_root)?;
        vera_core::indexing::ensure_replaceable(&repo_root, replace)?;
    }

    let rt = tokio::runtime::Runtime::new()
        .map_err(|e| anyhow::anyhow!("failed to create async runtime: {e}"))?;

    let mut config = state::load_runtime_config()?;
    if low_vram {
        config.embedding.low_vram = true;
    }
    config.adjust_for_backend(backend);
    config.indexing.extra_excludes.extend(exclude);
    config.indexing.no_ignore |= no_ignore;
    config.indexing.no_default_excludes |= no_default_excludes;

    let (provider, model_name) = if full_text_only {
        (None::<Arc<DynamicProvider>>, String::new())
    } else {
        let (provider, model_name) = rt
            .block_on(vera_core::embedding::create_dynamic_provider(&config, backend))
            .context("failed to create embedding provider; --full-text-only builds a keyword (BM25) index without embeddings")?;
        (Some(Arc::new(provider)), model_name)
    };
    if dry_run {
        let estimate = rt.block_on(vera_core::indexing::estimate_index(
            repo_path,
            provider.as_deref(),
            &config,
        ))?;
        if json_output {
            let mut json = serde_json::to_value(&estimate)?;
            json["path"] = path.into();
            println!("{}", serde_json::to_string_pretty(&json)?);
        } else {
            print_index_estimate(path, &estimate, full_text_only);
        }
        return Ok(None);
    }
    let reporter = EmbeddingReporter::new(provider.clone(), !no_progress);

    // Show the progress display only for interactive, non-JSON runs. Mirrors
    // the same decision in `vera update` so both commands behave identically
    // when piped, redirected, or run with --no-progress.
    let show_progress = !json_output && !no_progress && std::io::stderr().is_terminal();
    if !show_progress {
        let cancellation = vera_core::CancellationToken::new();
        let task_cancellation = cancellation.clone();
        let task_repo_path = repo_path.to_path_buf();
        let signal = wait_for_interrupt(rt.handle())?;
        let progress_reporter = reporter.clone();
        let tracker =
            std::sync::Mutex::new(vera_core::indexing::progress::HonestProgressTracker::new());
        let task = rt.handle().spawn(async move {
            vera_core::indexing::index_repository_with_progress_and_cancellation_with_replace(
                &task_repo_path,
                provider.as_deref(),
                &config,
                &model_name,
                move |event| {
                    let mut tracker = tracker.lock().unwrap();
                    let display = tracker.handle(&event);
                    progress_reporter.observe(display, tracker.fixed_total());
                },
                &task_cancellation,
                replace,
            )
            .await
        });
        let result = rt.block_on(reporter.wait(
            cancel_task_on_signal(task, signal, cancellation, "indexing"),
            false,
            |_| {},
        ));
        reporter.print_failure(&result);
        return result.context("indexing failed").map(Some);
    }

    let multi = cliclack::multi_progress("Indexing...");
    let parse_spinner = Arc::new(multi.add(cliclack::spinner()));
    parse_spinner.start("Discovering files...");

    // Honest denominator: while parsing is still open, the embedding indicator
    // is open-ended (count without total / spinner) because cliclack 0.5.6 has
    // no unset-length API. Once `ParsingDone` arrives we switch to a fixed
    // total. The pure state machine lives in `vera_core::indexing::progress`.
    let tracker = Arc::new(std::sync::Mutex::new(
        vera_core::indexing::progress::HonestProgressTracker::new(),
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

    let on_progress = move |event: IndexProgress| {
        // Update the pure tracker and decide what to render.
        let display = {
            let mut guard = tracker_ref.lock().unwrap();
            let display = guard.handle(&event);
            progress_reporter.observe(display.clone(), guard.fixed_total());
            display
        };
        match event {
            IndexProgress::DiscoveryDone { file_count } => {
                parse_spinner_ref.stop(format!("Discovered {file_count} files"));
                parse_spinner_ref.start("Parsing files...");
            }
            IndexProgress::ParsingDone { chunk_count } => {
                parse_spinner_ref.stop(format!("Parsed into {chunk_count} chunks"));
                stop_embed_spinner_on_parsing_done(
                    &embed_spinner_ref,
                    format!("Parsed into {chunk_count} chunks — finalizing embeddings..."),
                );
            }
            IndexProgress::EmbeddingProgress { .. } => {
                render_embed_display(
                    display,
                    progress_reporter.message(false).unwrap_or_default(),
                    &embed_spinner_ref,
                    &embed_bar_ref,
                    &multi_ref,
                );
            }
            IndexProgress::EmbeddingDone { .. } => {
                if !full_text_only {
                    handle_embedding_done(display, &embed_spinner_ref, &embed_bar_ref, &multi_ref);
                }
            }
            IndexProgress::StorageDone => {}
        }
    };

    let cancellation = vera_core::CancellationToken::new();
    let task_cancellation = cancellation.clone();
    let task_repo_path = repo_path.to_path_buf();
    let signal = wait_for_interrupt(rt.handle())?;
    let task = rt.handle().spawn(async move {
        vera_core::indexing::index_repository_with_progress_and_cancellation_with_replace(
            &task_repo_path,
            provider.as_deref(),
            &config,
            &model_name,
            on_progress,
            &task_cancellation,
            replace,
        )
        .await
    });
    let result = rt.block_on(reporter.wait(
        cancel_task_on_signal(task, signal, cancellation, "indexing"),
        true,
        |message| crate::helpers::refresh_embed_message(message, &embed_spinner, &embed_bar),
    ));
    finalize_progress_ui(&result, &parse_spinner, &embed_spinner, &embed_bar, &multi);
    reporter.print_failure(&result);

    result.context("indexing failed").map(Some)
}

/// Refuse to create or replace an index whose `.vera/` directory (or sibling
/// transaction directory such as `.vera.build` / `.vera.old` / `.vera.resume`)
/// would equal or contain `VERA_HOME` (for example `vera index ~` when legacy
/// `~/.vera` holds `config.json`, `credentials.json`, and downloaded models).
fn ensure_index_does_not_overlap_vera_home(repo_root: &Path) -> anyhow::Result<()> {
    let Ok(vera_home) = state::vera_dir() else {
        return Ok(());
    };
    ensure_index_does_not_overlap_home_dir(repo_root, &vera_home)
}

fn ensure_index_does_not_overlap_home_dir(
    repo_root: &Path,
    vera_home: &Path,
) -> anyhow::Result<()> {
    let idx_dir = vera_core::indexing::index_dir(repo_root);
    let base_name = idx_dir
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or(".vera");
    let home_canon = vera_home
        .canonicalize()
        .unwrap_or_else(|_| vera_home.to_path_buf());
    for candidate in std::iter::once(idx_dir.clone()).chain(
        ["build", "old", "resume", "lock"]
            .into_iter()
            .map(|suffix| idx_dir.with_file_name(format!("{base_name}.{suffix}"))),
    ) {
        let candidate_canon = candidate.canonicalize().unwrap_or(candidate);
        if candidate_canon == home_canon || home_canon.starts_with(&candidate_canon) {
            bail!(
                "Refusing to index {} because its index path ({}) overlaps VERA_HOME ({}).",
                repo_root.display(),
                candidate_canon.display(),
                home_canon.display()
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vera_home_overlap_guard_blocks_index_and_transaction_paths_but_allows_nested_repos() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("repo");
        std::fs::create_dir_all(&repo).unwrap();

        // Direct overlap with `.vera` and transaction sibling `.vera.build` are rejected.
        assert!(ensure_index_does_not_overlap_home_dir(&repo, &repo.join(".vera")).is_err());
        assert!(ensure_index_does_not_overlap_home_dir(&repo, &repo.join(".vera.build")).is_err());
        assert!(ensure_index_does_not_overlap_home_dir(&repo, &repo.join(".vera/nested")).is_err());

        // Indexing a repo nested under VERA_HOME (e.g. VERA_HOME=$HOME, repo=~/proj) is allowed.
        assert!(ensure_index_does_not_overlap_home_dir(&repo, dir.path()).is_ok());

        // Sibling non-overlapping VERA_HOME is allowed.
        let sibling_home = dir.path().join("vera-home");
        std::fs::create_dir_all(&sibling_home).unwrap();
        assert!(ensure_index_does_not_overlap_home_dir(&repo, &sibling_home).is_ok());
    }
}
