//! Pool coherence and file saturation for multi-file results.

use crate::retrieval::query_classifier::QueryType;
use crate::types::SearchResult;
use std::collections::HashMap;

use super::query::QueryFeatures;

// Ranking signal weights and thresholds for deterministic result shaping.
/// Per-file score-sum coherence, boosting only the file's best chunk.
pub(super) const COHERENCE_WEIGHT: f64 = 0.4;

/// Coherence weight for natural-language queries.
pub(super) const COHERENCE_WEIGHT_NL: f64 = 0.4;

/// Maximum chunks from the same file before saturation decay kicks in.
pub(super) const FILE_SATURATION_THRESHOLD: usize = 1;

/// Multiplicative penalty per extra chunk from the same file beyond the threshold.
/// 0.35 means each successive same-file chunk keeps 35% of its score, pushing
/// it below results from other files in most cases.
pub(super) const FILE_SATURATION_DECAY: f64 = 0.35;

/// File coherence: files whose chunks collectively score well are
/// likely the file the user needs. Sum each file's (clamped) combined scores
/// and boost only the file's best chunk, proportional to the file's share of
/// the strongest file. Boosting every chunk (count-based) lets one file flood
/// the window; boosting only the best surfaces the cluster without the flood.
pub(super) fn apply_coherence_boost(
    features: &QueryFeatures,
    scores: &mut [f64],
    results: &[SearchResult],
    max_score: f64,
) {
    // Identifier queries benefit from a stronger coherence weight; for
    // natural-language questions it costs intent ordering.
    let weight = if features.query_type == QueryType::NaturalLanguage {
        COHERENCE_WEIGHT_NL
    } else {
        COHERENCE_WEIGHT
    };
    let updates: Vec<(usize, f64)> = {
        let mut file_sum: HashMap<&str, f64> = HashMap::new();
        for (score, result) in scores.iter().zip(results) {
            *file_sum.entry(result.file_path.as_str()).or_default() += score.max(0.0);
        }
        let max_file_sum = file_sum.values().copied().fold(0.0_f64, f64::max).max(1e-6);

        let mut best_chunk: HashMap<&str, usize> = HashMap::new();
        for (i, (score, result)) in scores.iter().zip(results).enumerate() {
            best_chunk
                .entry(result.file_path.as_str())
                .and_modify(|j| {
                    if *score > scores[*j] {
                        *j = i;
                    }
                })
                .or_insert(i);
        }

        best_chunk
            .into_iter()
            .map(|(path, i)| {
                let boost = weight
                    * max_score
                    * (file_sum.get(path).copied().unwrap_or(0.0) / max_file_sum);
                (i, boost)
            })
            .collect()
    };

    for (i, boost) in updates {
        scores[i] += boost;
    }
}

pub(super) fn diversify_by_file(results: Vec<SearchResult>) -> Vec<SearchResult> {
    if results.len() <= 1 {
        return results;
    }

    // Shift negative scores (produced by noise penalties) by `min_score` so
    // multiplicative decay strictly lowers excess same-file chunks instead of
    // moving negative values closer to zero.
    let min_score = results
        .iter()
        .map(|r| r.score)
        .filter(|score| score.is_finite())
        .fold(0.0_f64, f64::min);

    let mut file_counts: HashMap<String, usize> = HashMap::new();
    let mut scored: Vec<(f64, usize, SearchResult)> = results
        .into_iter()
        .enumerate()
        .map(|(idx, result)| {
            let count = file_counts.entry(result.file_path.clone()).or_insert(0);
            *count += 1;
            let effective_score = if *count > FILE_SATURATION_THRESHOLD {
                let excess = (*count - FILE_SATURATION_THRESHOLD) as f64;
                if result.score < 0.0 {
                    min_score + (result.score - min_score) * FILE_SATURATION_DECAY.powf(excess)
                } else {
                    result.score * FILE_SATURATION_DECAY.powf(excess)
                }
            } else {
                result.score
            };
            (effective_score, idx, result)
        })
        .collect();

    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));

    scored.into_iter().map(|(_, _, result)| result).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Language;

    fn make(path: &str, score: f64, line: u32) -> SearchResult {
        SearchResult {
            file_path: path.to_string(),
            line_start: line,
            line_end: line + 5,
            content: String::new(),
            language: Language::Rust,
            score,
            symbol_name: None,
            symbol_type: None,
            part_index: None,
        }
    }

    #[test]
    fn diversify_by_file_penalizes_negative_duplicate_scores_monotonically() {
        // Two chunks from file A with negative scores (-0.2, -0.3) and one from
        // file B with -0.4: decaying A's duplicate must push it *below* A's first
        // chunk and toward min_score (-0.4), never closer to 0.0.
        let results = vec![
            make("a.rs", -0.2, 1),
            make("a.rs", -0.3, 10),
            make("b.rs", -0.4, 1),
        ];
        let diversified = diversify_by_file(results);
        assert_eq!(diversified[0].file_path, "a.rs");
        assert_eq!(diversified[0].line_start, 1);
        assert_eq!(diversified[1].file_path, "a.rs");
        assert_eq!(diversified[1].line_start, 10);
    }
}
