//! Result formatting, index summaries, and progress rendering.

use std::sync::{Arc, Mutex};

use vera_core::indexing::progress::EmbedDisplay;
use vera_core::presentation::{CompactResult, truncate_to_budget};

use super::runtime::is_cancel_error;

// ── Shared progress rendering (deduplicated for index + update) ─────────

pub fn print_embedding_request_summary(requests: u64, retries: u64, timeouts: u64) {
    if requests > 0 {
        println!(
            "  Embedding API:       {requests} requests, {retries} retries, {timeouts} timeouts"
        );
    }
}

/// Render an embed progress display into the shared spinner/bar widgets.
///
/// This is the deduplicated core of `vera index` and `vera update` progress
/// rendering: indeterminate → spinner, determinate → bar. Both commands call
/// this so the tracker + embed_spinner/embed_bar + ParsingDone transition
/// cannot drift. The `display` comes from `HonestProgressTracker` or
/// `UpdateProgressTracker`; the widget handling is identical.
pub fn render_embed_display(
    display: Option<EmbedDisplay>,
    message: String,
    embed_spinner: &Arc<Mutex<Option<Arc<cliclack::ProgressBar>>>>,
    embed_bar: &Arc<Mutex<Option<Arc<cliclack::ProgressBar>>>>,
    multi: &cliclack::MultiProgress,
) {
    match display {
        Some(EmbedDisplay::Indeterminate { .. }) => {
            let mut guard = embed_spinner.lock().unwrap();
            if guard.is_none() {
                let w = Arc::new(multi.add(cliclack::spinner()));
                w.start(message);
                *guard = Some(w);
            } else if let Some(w) = guard.as_ref() {
                w.set_message(message);
            }
        }
        Some(EmbedDisplay::Determinate { done, total }) => {
            // If an indeterminate spinner is still around (race where
            // ParsingDone and first determinate embedding interleave), stop
            // it before showing the bar.
            if let Some(spinner_widget) = embed_spinner.lock().unwrap().take() {
                spinner_widget.stop(format!(
                    "Parsed into {total} chunks — finalizing embeddings..."
                ));
            }
            let mut guard = embed_bar.lock().unwrap();
            if guard.is_none() {
                let w = Arc::new(multi.add(cliclack::progress_bar(total as u64)));
                w.start(message);
                w.set_position(done as u64);
                *guard = Some(w);
            } else if let Some(w) = guard.as_ref() {
                w.set_position(done as u64);
                w.set_message(message);
            }
        }
        Some(EmbedDisplay::Done { .. }) | None => {}
    }
}

/// Refresh active embedding widgets while the provider awaits a response.
pub fn refresh_embed_message(
    message: String,
    embed_spinner: &Arc<Mutex<Option<Arc<cliclack::ProgressBar>>>>,
    embed_bar: &Arc<Mutex<Option<Arc<cliclack::ProgressBar>>>>,
) {
    for widget in [embed_spinner, embed_bar] {
        if let Some(widget) = widget.lock().unwrap().as_ref() {
            widget.set_message(message.clone());
        }
    }
}

/// Stop the embed spinner on `ParsingDone` transition, if present.
///
/// Shared helper for the ParsingDone branch: both index and update stop the
/// spinner with a "finalizing embeddings..." message so the determinate bar
/// can take over without a lingering line.
pub fn stop_embed_spinner_on_parsing_done(
    embed_spinner: &Arc<Mutex<Option<Arc<cliclack::ProgressBar>>>>,
    message: String,
) {
    if let Some(spinner_widget) = embed_spinner.lock().unwrap().take() {
        spinner_widget.stop(message);
    }
}

/// Handle an `EmbeddingDone` display: stop whichever embed widget is active
/// and show the final "Generated N embeddings" message. For tiny repos where
/// no widget was ever created, a short-lived bar is shown. Shared by index
/// and update.
///
/// The fallback bar is only created when `count > 0`: for an up-to-date or
/// zero-chunk update `EmbeddingDone { count: 0 }` is emitted without any prior
/// `EmbeddingProgress`, and creating a transient "Generated 0 embeddings" bar
/// would flash a misleading widget before the next spinner.
pub fn handle_embedding_done(
    display: Option<EmbedDisplay>,
    embed_spinner: &Arc<Mutex<Option<Arc<cliclack::ProgressBar>>>>,
    embed_bar: &Arc<Mutex<Option<Arc<cliclack::ProgressBar>>>>,
    multi: &cliclack::MultiProgress,
) {
    if let Some(EmbedDisplay::Done { count }) = display {
        if let Some(bar) = embed_bar.lock().unwrap().take() {
            bar.stop(format!("Generated {} embeddings", count));
        } else if let Some(spinner_widget) = embed_spinner.lock().unwrap().take() {
            spinner_widget.stop(format!("Generated {} embeddings", count));
        } else if count > 0 {
            let w = multi.add(cliclack::progress_bar(count as u64));
            w.start(format!("Generated {} embeddings", count));
            w.stop(format!("Generated {} embeddings", count));
        }
    }
}

/// Finalize the progress UI after the task completes.
///
/// Shared cancel/error/success handling: cancellation is detected via the
/// typed `is_cancel_error` helper (not substring), then widgets are
/// cancelled, errored, or stopped accordingly. Both `vera index` and
/// `vera update` call this so the outcome cannot diverge.
pub fn finalize_progress_ui<T>(
    result: &anyhow::Result<T>,
    parse_spinner: &Arc<cliclack::ProgressBar>,
    embed_spinner: &Arc<Mutex<Option<Arc<cliclack::ProgressBar>>>>,
    embed_bar: &Arc<Mutex<Option<Arc<cliclack::ProgressBar>>>>,
    multi: &cliclack::MultiProgress,
) {
    let is_cancel = result.as_ref().is_err_and(is_cancel_error);
    if is_cancel {
        if let Some(bar) = embed_bar.lock().unwrap().take() {
            bar.cancel("Cancelled");
        }
        if let Some(spinner_widget) = embed_spinner.lock().unwrap().take() {
            spinner_widget.cancel("Cancelled");
        }
        parse_spinner.cancel("Cancelled");
        multi.cancel();
    } else if let Err(err) = result {
        let msg = err.to_string();
        if let Some(bar) = embed_bar.lock().unwrap().take() {
            bar.error(format!("Failed: {msg}"));
        }
        if let Some(spinner_widget) = embed_spinner.lock().unwrap().take() {
            spinner_widget.error(format!("Failed: {msg}"));
        }
        parse_spinner.error(format!("Failed: {msg}"));
        multi.error(&msg);
    } else {
        multi.stop();
    }
}

/// Output search results with a total character budget.
///
/// Priority: `--json` compact JSON > `--raw` verbose > default markdown codeblocks.
/// When `budget` is non-zero, output is truncated so it stays within the budget:
/// markdown and raw mode spend it progressively across results (lower-ranked
/// results are dropped first), JSON mode truncates the serialized document.
/// When `compact` is true, function/class bodies are stripped to show only signatures.
pub fn output_results(
    results: &[vera_core::types::SearchResult],
    json_output: bool,
    raw: bool,
    compact: bool,
    budget: usize,
) {
    output_search_results(results, json_output, raw, compact, budget, None);
}

/// Search-only opt-in diagnostics; the results use the unchanged serializer.
pub fn output_search_results(
    results: &[vera_core::types::SearchResult],
    json_output: bool,
    raw: bool,
    compact: bool,
    budget: usize,
    rerank_status: Option<(&vera_core::retrieval::RerankOutcome, Option<&str>)>,
) {
    render_search_results(
        results,
        json_output,
        raw,
        compact,
        budget,
        rerank_status,
        None,
    );
}

#[allow(
    clippy::too_many_arguments,
    reason = "Provenance accompanies the existing search output options"
)]
pub fn output_cross_index_search_results(
    results: &[vera_core::types::SearchResult],
    repo_indexes: &[usize],
    roots: &[std::path::PathBuf],
    json_output: bool,
    raw: bool,
    compact: bool,
    budget: usize,
    rerank_status: Option<(&vera_core::retrieval::RerankOutcome, Option<&str>)>,
) {
    if json_output {
        let repos: Vec<_> = repo_indexes.iter().map(|i| roots[*i].as_path()).collect();
        render_search_results(
            results,
            true,
            raw,
            compact,
            budget,
            rerank_status,
            Some(&repos),
        );
    } else {
        let displayed = cross_index_display_results(results, repo_indexes, roots);
        output_search_results(&displayed, false, raw, compact, budget, rerank_status);
    }
}

fn cross_index_display_results(
    results: &[vera_core::types::SearchResult],
    repo_indexes: &[usize],
    roots: &[std::path::PathBuf],
) -> Vec<vera_core::types::SearchResult> {
    results
        .iter()
        .zip(repo_indexes)
        .map(|(result, repo)| {
            let mut result = result.clone();
            if *repo != 0 {
                result.file_path = roots[*repo]
                    .join(&result.file_path)
                    .to_string_lossy()
                    .into_owned();
            }
            result
        })
        .collect()
}

fn render_search_results(
    results: &[vera_core::types::SearchResult],
    json_output: bool,
    raw: bool,
    compact: bool,
    budget: usize,
    rerank_status: Option<(&vera_core::retrieval::RerankOutcome, Option<&str>)>,
    repos: Option<&[&std::path::Path]>,
) {
    use vera_core::parsing::signatures::extract_signature_for_path;

    // When compact mode is on, pre-compute signature-only content for each result.
    let compacted: Vec<String> = if compact {
        results
            .iter()
            .map(|r| extract_signature_for_path(&r.content, r.language, &r.file_path))
            .collect()
    } else {
        Vec::new()
    };
    let contents: Vec<&str> = results
        .iter()
        .enumerate()
        .map(|(i, r)| {
            if compact {
                compacted[i].as_str()
            } else {
                r.content.as_str()
            }
        })
        .collect();

    if json_output {
        let json = match repos {
            Some(repos) => json_within_budget_and_repos(results, &contents, budget, Some(repos)),
            None => json_within_budget(results, &contents, budget),
        };
        if let Some((outcome, kind)) = rerank_status {
            println!("{}", json_with_rerank_status(&json, outcome, kind));
        } else {
            println!("{json}");
        }
    } else if raw {
        if results.is_empty() {
            println!("No results found.");
        } else {
            print!("{}", format_raw_results(results, &contents, budget));
        }
    } else {
        // Default: markdown codeblocks (most token-efficient for LLM agents).
        let mut remaining = budget;
        for (i, r) in results.iter().enumerate() {
            if budget > 0 && remaining == 0 {
                break;
            }
            if i > 0 {
                println!();
            }
            println!("```{}", result_info_line(r));
            let content = budget_slice(contents[i], budget, &mut remaining);
            print!("{}", content);
            if !content.ends_with('\n') {
                println!();
            }
            println!("```");
        }
    }
}

fn json_with_rerank_status(
    results_json: &str,
    outcome: &vera_core::retrieval::RerankOutcome,
    kind: Option<&str>,
) -> String {
    use vera_core::retrieval::RerankOutcome;
    let reason = match outcome {
        RerankOutcome::Fallback(reason) => Some(reason.as_str()),
        _ => None,
    };
    format!(
        "{{\"results\":{results_json},\"reranked\":{},\"reranker\":{},\"rerank_fallback_reason\":{}}}",
        matches!(outcome, RerankOutcome::Reranked),
        serde_json::json!(kind),
        serde_json::json!(reason),
    )
}

fn result_info_line(r: &vera_core::types::SearchResult) -> String {
    let mut info = format!("{}:{}-{}", r.file_path, r.line_start, r.line_end);
    if let (Some(stype), Some(name)) = (&r.symbol_type, r.display_name()) {
        info.push_str(&format!(" {stype}:{name}"));
    }
    info
}

/// Spend `remaining` on this chunk of content when a budget is set, returning
/// the part that fits.
fn budget_slice<'a>(
    content: &'a str,
    budget: usize,
    remaining: &mut usize,
) -> std::borrow::Cow<'a, str> {
    if budget == 0 {
        return std::borrow::Cow::Borrowed(content);
    }
    let c = truncate_to_budget(content, *remaining);
    if c.is_empty() && !content.is_empty() {
        // When not even the first character fits (e.g. a leading multi-byte
        // UTF-8 character exceeds `*remaining`), exhaust the remaining budget
        // so the caller stops instead of emitting empty code blocks.
        *remaining = 0;
    } else {
        *remaining = remaining.saturating_sub(c.len());
    }
    c
}

/// Serialize results so the document stays valid JSON within `budget`.
///
/// Cutting the serialized text at a byte offset splits string literals and
/// leaves arrays unclosed, which breaks every programmatic consumer. Whole
/// results are dropped instead, and a lone oversized result has its content
/// shortened before serialization.
fn json_within_budget(
    results: &[vera_core::types::SearchResult],
    contents: &[&str],
    budget: usize,
) -> String {
    json_within_budget_and_repos(results, contents, budget, None)
}

fn json_within_budget_and_repos(
    results: &[vera_core::types::SearchResult],
    contents: &[&str],
    budget: usize,
    repos: Option<&[&std::path::Path]>,
) -> String {
    #[derive(serde::Serialize)]
    struct WithRepo<'a> {
        #[serde(flatten)]
        result: CompactResult<'a>,
        #[serde(skip_serializing_if = "Option::is_none")]
        repo: Option<&'a std::path::Path>,
    }
    let encode = |out: &mut Vec<u8>, i: usize, content: &str| {
        let mut result = CompactResult::from_search_result(&results[i]);
        result.content = std::borrow::Cow::Borrowed(content);
        serde_json::to_writer(
            out,
            &WithRepo {
                result,
                repo: repos.map(|r| r[i]),
            },
        )
    };
    // Stop at the first result that would overflow, reserving the closing bracket.
    let mut json = vec![b'['];
    for (i, content) in contents.iter().enumerate() {
        let start = json.len();
        if i > 0 {
            json.push(b',');
        }
        if let Err(e) = encode(&mut json, i, content) {
            return serde_json::json!({"error": format!("failed to serialize: {e}")}).to_string();
        }
        if budget > 0 && json.len() >= budget {
            json.truncate(start);
            if i == 0 {
                // Search only raw prefixes: adding a marker or backing up to a
                // newline mid-search would make the encoded size non-monotonic.
                const MARKER: &str = "\n[...truncated]";
                let first = content.chars().next().map_or(0, char::len_utf8);
                encode(&mut json, i, &content[..first]).expect("same metadata already serialized");
                // JSON escapes the marker's newline as two bytes.
                let mark = json.len() + MARKER.len() + 1 < budget;
                let limit = if mark {
                    budget - MARKER.len() - 1
                } else {
                    budget
                };
                let (mut low, mut high) = (0, content.len().min(budget));
                while low <= high {
                    let mid = low + (high - low) / 2;
                    json.truncate(start);
                    let prefix = &content[..content.floor_char_boundary(mid)];
                    encode(&mut json, i, prefix).expect("same metadata already serialized");
                    if json.len() < limit {
                        low = mid + 1;
                    } else if mid == 0 {
                        return "[]".into();
                    } else {
                        high = mid - 1;
                    }
                }
                json.truncate(start);
                let mut prefix = content[..content.floor_char_boundary(high)].to_string();
                if mark {
                    prefix.push_str(MARKER);
                }
                encode(&mut json, i, &prefix).expect("same metadata already serialized");
            }
            break;
        }
    }
    json.push(b']');
    String::from_utf8(json).expect("serde_json writes UTF-8")
}

/// Numbered verbose listing, one block per result. With a budget, each result's
/// content spends from a shared allowance like markdown mode does; once it runs
/// out, lower-ranked results are dropped (headers never consume budget).
fn format_raw_results(
    results: &[vera_core::types::SearchResult],
    contents: &[&str],
    budget: usize,
) -> String {
    let mut out = String::new();
    let mut remaining = budget;
    for (i, result) in results.iter().enumerate() {
        if budget > 0 && remaining == 0 {
            break;
        }
        out.push_str(&format!(
            "{}. {} (lines {}-{}, {})\n",
            i + 1,
            result.file_path,
            result.line_start,
            result.line_end,
            result.language,
        ));
        if let Some(name) = result.display_name() {
            match &result.symbol_type {
                Some(stype) => out.push_str(&format!("   {stype} {name}\n")),
                None => out.push_str(&format!("   {name}\n")),
            }
        }
        out.push_str(&format!("   score: {:.6}\n", result.score));
        let content = budget_slice(contents[i], budget, &mut remaining);
        for line in content.lines().take(3) {
            out.push_str("   │ ");
            out.push_str(line);
            out.push('\n');
        }
        out.push('\n');
    }
    out
}

/// Format a byte count as a compact human-readable string (e.g. "1.2 MB").
fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1_024.0;
    const MB: f64 = 1_024.0 * KB;
    const GB: f64 = 1_024.0 * MB;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.1} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.1} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

fn format_duration(seconds: f64) -> String {
    if seconds < 1.0 {
        "<1s".to_string()
    } else if seconds < 60.0 {
        format!("{seconds:.0}s")
    } else if seconds < 3600.0 {
        format!("{:.0}m", seconds / 60.0)
    } else {
        format!("{:.1}h", seconds / 3600.0)
    }
}

pub fn print_index_estimate(
    path: &str,
    estimate: &vera_core::indexing::IndexEstimate,
    full_text_only: bool,
) {
    let skipped: Vec<String> = [
        (estimate.binary_skipped, "binary"),
        (estimate.large_skipped, "oversized"),
        (estimate.error_skipped, "unreadable"),
    ]
    .into_iter()
    .filter(|(count, _)| *count > 0)
    .map(|(count, kind)| format!("{count} {kind}"))
    .collect();
    let skipped = if skipped.is_empty() {
        String::new()
    } else {
        format!("; {} files skipped", skipped.join(", "))
    };
    println!("Dry run for {path}: no index was written.");
    println!(
        "  Files:            {} ({}{skipped})",
        estimate.total_files,
        format_bytes(estimate.total_bytes)
    );
    println!(
        "  Estimated chunks: about {} (from {} sampled files)",
        estimate.estimated_chunks, estimate.sampled_files
    );
    let mut parts = vec![
        format!("discovery {}", format_duration(estimate.discovery_secs)),
        format!("parsing {}", format_duration(estimate.estimated_parse_secs)),
    ];
    if full_text_only {
        parts.push("keyword-only, no embedding".to_string());
    } else if let Some(embedding) = estimate.estimated_embedding_secs {
        parts.push(format!(
            "embedding {} from {} timed chunks",
            format_duration(embedding),
            estimate.embedded_sample_chunks
        ));
    }
    let total = estimate.discovery_secs
        + estimate.estimated_parse_secs
        + estimate.estimated_embedding_secs.unwrap_or(0.0);
    println!(
        "  Estimated time:   about {} ({}; index writes not included)",
        format_duration(total),
        parts.join(", ")
    );
}

/// Print a human-readable summary of the indexing run.
///
/// When `verbose` is true, individual file paths are listed for skipped-file
/// categories. Otherwise only counts are shown with a hint to rerun with `-v`.
pub fn print_human_summary(
    summary: &vera_core::indexing::IndexSummary,
    verbose: bool,
    full_text_only: bool,
) {
    println!("Indexing complete!");
    println!();
    println!("  Files parsed:        {}", summary.files_parsed);
    println!("  Chunks created:      {}", summary.chunks_created);
    if full_text_only {
        println!("  Index mode:          full-text only (BM25, no embeddings)");
    } else {
        println!("  Embeddings generated: {}", summary.embeddings_generated);
    }
    println!("  Elapsed time:        {:.2}s", summary.elapsed_secs);
    print_embedding_request_summary(
        summary.embedding_requests,
        summary.embedding_retries,
        summary.embedding_timeouts,
    );

    if summary.files_with_tree_sitter_errors > 0 || summary.files_using_tier0_fallback > 0 {
        println!();
        println!("  Index health:");
        if summary.files_with_tree_sitter_errors > 0 {
            println!(
                "    Tree-sitter errors: {}",
                summary.files_with_tree_sitter_errors
            );
        }
        if summary.files_using_tier0_fallback > 0 {
            println!(
                "    Tier 0 fallback:    {}",
                summary.files_using_tier0_fallback
            );
        }
    }

    // Report skipped files if any.
    let skipped_total = summary.binary_skipped + summary.large_skipped + summary.error_skipped;
    if skipped_total > 0 {
        println!();
        println!("  Skipped files:");
        if summary.binary_skipped > 0 {
            println!("    Binary:     {}", summary.binary_skipped);
        }
        if summary.large_skipped > 0 {
            println!("    Too large:  {}", summary.large_skipped);
            if verbose {
                for (path, size) in &summary.large_skipped_paths {
                    println!("      - {path} ({size})", size = format_bytes(*size));
                }
            }
        }
        if summary.error_skipped > 0 {
            println!("    Read errors: {}", summary.error_skipped);
        }
        if !verbose && !summary.large_skipped_paths.is_empty() {
            println!();
            println!("  Rerun with --verbose (-v) to see skipped file paths.");
        }
    }

    // Report parse errors if any.
    if !summary.parse_errors.is_empty() {
        println!();
        println!("  Parse errors ({}):", summary.parse_errors.len());
        for err in &summary.parse_errors {
            println!("    {}: {}", err.file_path, err.error);
        }
    }

    // Special message for empty repos.
    if summary.files_parsed == 0 && summary.chunks_created == 0 {
        println!();
        println!("  No source files found to index.");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vera_core::types::Language;

    #[test]
    fn single_repo_json_is_byte_identical_to_compact_results() {
        let results = two_results();
        let contents: Vec<_> = results.iter().map(|r| r.content.as_str()).collect();
        let original: Vec<_> = results
            .iter()
            .map(CompactResult::from_search_result)
            .collect();
        assert_eq!(
            json_within_budget(&results, &contents, 0),
            serde_json::to_string(&original).unwrap()
        );
    }

    #[test]
    fn cross_index_json_keeps_relative_paths_and_budgets_provenance() {
        let mut results = two_results();
        results[1].file_path = results[0].file_path.clone();
        let contents: Vec<_> = results.iter().map(|r| r.content.as_str()).collect();
        let repos = [
            std::path::Path::new("/primary"),
            std::path::Path::new("/extra"),
        ];
        let full = json_within_budget_and_repos(&results, &contents, 0, Some(&repos));
        let parsed: serde_json::Value = serde_json::from_str(&full).unwrap();
        assert_eq!(parsed.as_array().unwrap().len(), 2);
        for (i, repo) in repos.iter().enumerate() {
            assert_eq!(parsed[i]["repo"], repo.to_str().unwrap());
            assert_eq!(parsed[i]["file_path"], "src/a.rs");
        }
        let short = json_within_budget_and_repos(&results, &contents, 300, Some(&repos));
        assert!(short.len() <= 300);
        let parsed: serde_json::Value = serde_json::from_str(&short).unwrap();
        assert_eq!(parsed[0]["repo"], "/primary");
    }

    #[test]
    fn cross_index_markdown_and_raw_use_absolute_extra_paths_only() {
        let results = two_results();
        let displayed =
            cross_index_display_results(&results, &[0, 1], &["/primary".into(), "/extra".into()]);
        assert_eq!(result_info_line(&displayed[0]), "src/a.rs:1-3");
        let extra_path = std::path::Path::new("/extra").join("src/b.rs");
        assert_eq!(
            result_info_line(&displayed[1]),
            format!("{}:10-12", extra_path.display())
        );
        let contents: Vec<_> = displayed.iter().map(|r| r.content.as_str()).collect();
        let raw = format_raw_results(&displayed, &contents, 0);
        assert!(raw.contains("1. src/a.rs"));
        assert!(raw.contains(&format!("2. {}", extra_path.display())));
    }

    #[test]
    fn rerank_envelope_preserves_the_exact_results_json() {
        use vera_core::retrieval::RerankOutcome;
        let results = two_results();
        let contents: Vec<&str> = results.iter().map(|r| r.content.as_str()).collect();
        for budget in [0, 120, 300] {
            let array = json_within_budget(&results, &contents, budget);
            let envelope = json_with_rerank_status(
                &array,
                &RerankOutcome::Fallback("failure \"quoted\"\n".into()),
                Some("api"),
            );
            assert!(envelope.starts_with(&format!("{{\"results\":{array},")));
            let parsed: serde_json::Value = serde_json::from_str(&envelope).unwrap();
            assert_eq!(
                parsed["results"],
                serde_json::from_str::<serde_json::Value>(&array).unwrap()
            );
            assert_eq!(parsed["rerank_fallback_reason"], "failure \"quoted\"\n");
        }
    }

    /// Two results whose combined content far exceeds a small budget.
    fn two_results() -> Vec<vera_core::types::SearchResult> {
        let content = "fn a() {\n    body\n}\n".repeat(20);
        vec![
            vera_core::types::SearchResult {
                file_path: "src/a.rs".to_string(),
                line_start: 1,
                line_end: 3,
                content: content.clone(),
                language: Language::Rust,
                score: 0.9,
                symbol_name: Some("a".to_string()),
                symbol_type: None,
                part_index: None,
            },
            vera_core::types::SearchResult {
                file_path: "src/b.rs".to_string(),
                line_start: 10,
                line_end: 12,
                content,
                language: Language::Rust,
                score: 0.5,
                symbol_name: None,
                symbol_type: None,
                part_index: None,
            },
        ]
    }

    #[test]
    fn json_output_stays_parseable_within_the_character_budget() {
        let results = two_results();
        let contents: Vec<&str> = results.iter().map(|r| r.content.as_str()).collect();
        let full = json_within_budget(&results, &contents, 0);
        assert!(full.len() > 300, "fixture must exceed the budget below");

        let budgeted = json_within_budget(&results, &contents, 300);
        let parsed: serde_json::Value =
            serde_json::from_str(&budgeted).expect("budgeted JSON must parse");
        assert!(parsed.as_array().is_some_and(|a| !a.is_empty()));
        assert!(
            budgeted.len() < full.len(),
            "budget must drop or shorten results"
        );

        let first = json_within_budget(&results[..1], &contents[..1], 0);
        assert_eq!(json_within_budget(&results, &contents, first.len()), first);
        assert_eq!(
            json_within_budget(&results, &contents, full.len() - 1),
            first
        );
        assert_eq!(json_within_budget(&results, &contents, full.len()), full);
    }

    #[test]
    fn json_output_shortens_a_single_oversized_result() {
        let results = two_results();
        let contents: Vec<&str> = results.iter().map(|r| r.content.as_str()).collect();
        let budgeted = json_within_budget(&results[..1], &contents[..1], 120);
        assert!(budgeted.len() <= 120, "{} bytes", budgeted.len());
        let parsed: serde_json::Value =
            serde_json::from_str(&budgeted).expect("budgeted JSON must parse");
        assert_eq!(parsed.as_array().map(Vec::len), Some(1));
    }

    #[test]
    fn json_budget_counts_escaped_content() {
        let mut results = two_results();
        results.truncate(1);
        results[0].content = "\"quoted\"\n".repeat(120);
        let contents = [results[0].content.as_str()];
        let budgeted = json_within_budget(&results, &contents, 120);
        assert!(budgeted.len() <= 120, "{} bytes", budgeted.len());
        let parsed: serde_json::Value =
            serde_json::from_str(&budgeted).expect("budgeted JSON must parse");
        assert_eq!(parsed.as_array().map(Vec::len), Some(1));
    }

    #[test]
    fn tight_json_budget_keeps_escaped_code_before_a_marker() {
        let results = two_results();
        let overhead = json_within_budget(&results[..1], &[""], 0).len();
        let content = "\"".repeat(100);
        for bytes in 2..40 {
            let out = json_within_budget(&results[..1], &[&content], overhead + bytes);
            assert!(out.len() <= overhead + bytes);
            let parsed: serde_json::Value = serde_json::from_str(&out).unwrap();
            assert!(parsed[0]["content"].as_str().unwrap().starts_with('"'));
        }
    }

    #[test]
    fn json_budget_smaller_than_metadata_returns_empty_array() {
        let results = two_results();
        let contents: Vec<&str> = results.iter().map(|r| r.content.as_str()).collect();
        assert_eq!(json_within_budget(&results, &contents, 10), "[]");
    }

    #[test]
    fn raw_output_spends_the_budget_across_results_and_drops_lower_ranked_ones() {
        // Single-line contents: truncation cannot stop early at a line
        // boundary, so each result spends its whole remaining allowance.
        let results = two_results();
        let results: Vec<vera_core::types::SearchResult> = results
            .into_iter()
            .map(|mut r| {
                r.content = "x".repeat(400);
                r
            })
            .collect();
        let contents: Vec<&str> = results.iter().map(|r| r.content.as_str()).collect();

        // No budget: both blocks print in full.
        let unlimited = format_raw_results(&results, &contents, 0);
        assert_eq!(unlimited.matches("(lines ").count(), 2);
        assert!(unlimited.contains("src/b.rs"));

        // A budget the first result exhausts exactly: its header stays
        // visible, but the second result is dropped entirely.
        let first_only = format_raw_results(&results, &contents, 200);
        assert!(first_only.contains("src/a.rs"));
        assert!(!first_only.contains("src/b.rs"), "{first_only}");
    }

    #[test]
    fn raw_output_format_is_stable_without_a_budget() {
        let mut result = two_results().remove(0);
        result.content = "line one\nline two\nline three\nline four\n".to_string();
        let out = format_raw_results(std::slice::from_ref(&result), &[result.content.as_str()], 0);
        assert_eq!(
            out,
            "1. src/a.rs (lines 1-3, rust)\n   \
             a\n   score: 0.900000\n   \
             │ line one\n   │ line two\n   │ line three\n\n"
        );
    }
}
