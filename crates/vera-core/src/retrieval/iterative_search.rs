//! Iterative (multi-hop) search: runs an initial semantic search, extracts
//! symbol names from the top results, and performs follow-up searches to
//! find related code. Merges and deduplicates all results.

use std::collections::HashSet;
use std::path::Path;

use anyhow::Result;
use tracing::warn;

use crate::config::VeraConfig;
use crate::types::{SearchFilters, SearchResult};

use super::hybrid::fuse_rrf_multi_weighted;
use super::search_service::{SearchContext, SearchTimings};

/// Run an iterative (multi-hop) search.
///
/// 1. Execute the initial query via `context.search`.
/// 2. For each hop (`0..hops`), extract newly discovered symbol names from the
///    current frontier and run follow-up searches concurrently.
/// 3. Fuse initial (weight `2.0`) and hop results (weight `1.0`) via weighted RRF.
#[allow(
    clippy::too_many_arguments,
    reason = "Preserve the public search inputs with independent result and hop limits."
)]
pub async fn execute_iterative_search_with_context(
    context: &SearchContext,
    index_dir: &Path,
    query: &str,
    intent: Option<&str>,
    config: &VeraConfig,
    filters: &SearchFilters,
    result_limit: usize,
    hops: usize,
) -> Result<(Vec<SearchResult>, SearchTimings)> {
    let fetch_per_hop = result_limit.max(1);

    let (initial_results, mut timings) = context
        .search(index_dir, query, intent, config, filters, fetch_per_hop)
        .await?;

    if hops == 0 || initial_results.is_empty() {
        return Ok((initial_results, timings));
    }

    let hop_limit = (fetch_per_hop / 2).max(1);
    let mut queried_symbols: HashSet<String> = HashSet::new();
    let mut result_lists: Vec<Vec<SearchResult>> = vec![initial_results.clone()];
    let mut weights: Vec<f64> = vec![2.0];
    let mut frontier: Vec<SearchResult> = initial_results;

    for _hop in 0..hops {
        let follow_up_symbols: Vec<String> = select_follow_up_symbols(&frontier)
            .into_iter()
            .filter(|sym| queried_symbols.insert(sym.to_ascii_lowercase()))
            .collect();
        if follow_up_symbols.is_empty() {
            break;
        }

        let outcomes =
            futures::future::join_all(follow_up_symbols.iter().map(|symbol| {
                context.search(index_dir, symbol, intent, config, filters, hop_limit)
            }))
            .await;

        let mut next_frontier = Vec::new();
        for (symbol, outcome) in follow_up_symbols.iter().zip(outcomes) {
            match outcome {
                Ok((hop_results, hop_timings)) => {
                    timings.merge(&hop_timings);
                    if !hop_results.is_empty() {
                        next_frontier.extend(hop_results.iter().cloned());
                        result_lists.push(hop_results);
                        weights.push(1.0);
                    }
                }
                Err(error) => {
                    warn!(symbol = %symbol, error = %error, "iterative follow-up search failed; skipping hop");
                }
            }
        }

        if next_frontier.is_empty() {
            break;
        }
        frontier = next_frontier;
    }

    let slices: Vec<&[SearchResult]> = result_lists.iter().map(Vec::as_slice).collect();
    let fused = fuse_rrf_multi_weighted(&slices, &weights, config.retrieval.rrf_k, result_limit);
    Ok((fused, timings))
}

fn select_follow_up_symbols(initial_results: &[SearchResult]) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut symbols = Vec::new();

    for result in initial_results {
        let Some(name) = result.symbol_name.as_deref() else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        // Skip generic names that would produce noisy results.
        if matches!(
            lower.as_str(),
            "main" | "new" | "default" | "test" | "init" | "run" | "setup"
        ) {
            continue;
        }
        if seen.insert(name.to_string()) {
            symbols.push(name.to_string());
            if symbols.len() == 5 {
                break;
            }
        }
    }

    symbols
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Language;

    fn result_with_symbol(symbol_name: &str) -> SearchResult {
        SearchResult {
            file_path: format!("{symbol_name}.rs"),
            line_start: 1,
            line_end: 1,
            content: String::new(),
            language: Language::Rust,
            score: 1.0,
            symbol_name: Some(symbol_name.to_string()),
            symbol_type: None,
            part_index: None,
        }
    }

    #[test]
    fn follow_up_symbol_selection_is_deterministic_and_ranked() {
        let results = [
            result_with_symbol("first"),
            result_with_symbol("second"),
            result_with_symbol("first"),
            result_with_symbol("main"),
            result_with_symbol("third"),
            result_with_symbol("fourth"),
            result_with_symbol("fifth"),
            result_with_symbol("sixth"),
        ];

        let first = select_follow_up_symbols(&results);
        let second = select_follow_up_symbols(&results);

        assert_eq!(first, second);
        assert_eq!(first, vec!["first", "second", "third", "fourth", "fifth"]);
    }
}
