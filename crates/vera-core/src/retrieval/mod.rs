//! Hybrid retrieval pipeline: BM25 + vector search, RRF fusion, reranking.
//!
//! This module is responsible for:
//! - BM25 keyword search via Tantivy
//! - Vector similarity search over flat memory-mapped SIMD vectors
//! - Reciprocal Rank Fusion (RRF) for merging results
//! - Cross-encoder reranking via external API
//! - Post-retrieval filtering by language, path glob, and symbol type
//! - Graceful degradation when services are unavailable

pub mod bm25;
pub mod cross_index;
pub(crate) mod exact_matches;
pub mod hybrid;
pub mod query_classifier;
pub mod ranking;
pub mod references;
pub mod reranker;
pub mod search_service;
pub mod type_relations;
pub mod vector;

pub use bm25::{search_bm25, search_bm25_with_stores, search_bm25_with_stores_and_filters};
pub use hybrid::{
    HybridSearchError, HybridTimings, fuse_rrf, fuse_rrf_multi_weighted, search_hybrid,
    search_hybrid_reranked,
};
pub use reranker::{
    ApiReranker, RerankOutcome, RerankScore, Reranker, RerankerConfig, RerankerError,
    rerank_results,
};

pub mod dynamic_reranker;
pub use dynamic_reranker::{DynamicReranker, create_dynamic_reranker, reranker_kind};

pub mod completion_client;
pub(crate) mod file_scan;
pub mod iterative_search;
pub mod local_reranker;
pub(crate) mod query_utils;
pub mod rag_fusion;
pub mod regex_search;
pub mod structural;

pub use local_reranker::LocalReranker;
pub use references::{CallerSearch, qualified_symbol_hint, search_callers, search_callers_through};
pub use regex_search::search_regex;
pub use structural::{StructuralSearchKind, search_structural};

pub use vector::{VectorSearchError, search_vector_with_stores};

use crate::config::{DEFAULT_MAX_FILE_SIZE_BYTES, IndexingConfig};
use crate::storage::metadata::MetadataStore;
use crate::types::{SearchFilters, SearchResult};

/// Open existing search metadata and validate completeness, format, and chunking contract.
pub(crate) fn open_search_metadata(index_dir: &std::path::Path) -> anyhow::Result<MetadataStore> {
    use anyhow::Context;
    let store = MetadataStore::open_existing(&index_dir.join("metadata.db"))
        .context("failed to open metadata store for search")?;
    crate::indexing::freshness::ensure_index_complete_with_store(index_dir, &store)?;
    if !crate::indexing::freshness::index_format_is_current(&store) {
        anyhow::bail!(
            "Index format version mismatch. Run `vera index {}` to rebuild the index.",
            index_dir.parent().unwrap_or(index_dir).display()
        );
    }
    crate::indexing::freshness::ensure_index_chunking_compatible(
        &store,
        index_dir.parent().unwrap_or(index_dir),
    )?;
    Ok(store)
}

/// Hand-built retrieval fixtures use the same format marker as published indexes.
#[cfg(test)]
pub(crate) fn test_metadata_store(path: &std::path::Path) -> anyhow::Result<MetadataStore> {
    let store = MetadataStore::open(path)?;
    store.set_index_meta(
        crate::indexing::freshness::INDEX_FORMAT_VERSION_KEY,
        crate::indexing::freshness::INDEX_FORMAT_VERSION,
    )?;
    Ok(store)
}

#[cfg(test)]
mod metadata_open_tests {
    use super::*;

    #[test]
    fn search_never_creates_missing_metadata() {
        let dir = tempfile::tempdir().unwrap();
        assert!(open_search_metadata(dir.path()).is_err());
        assert!(!dir.path().join("metadata.db").exists());
    }

    #[test]
    fn search_requires_the_current_format_without_rewriting_metadata() {
        use crate::indexing::freshness::{INDEX_FORMAT_VERSION, INDEX_FORMAT_VERSION_KEY};
        let dir = tempfile::tempdir().unwrap();
        let store = MetadataStore::open(&dir.path().join("metadata.db")).unwrap();
        assert!(
            open_search_metadata(dir.path())
                .err()
                .unwrap()
                .to_string()
                .contains("format version mismatch")
        );
        assert_eq!(
            store.get_index_meta(INDEX_FORMAT_VERSION_KEY).unwrap(),
            None
        );
        store
            .set_index_meta(INDEX_FORMAT_VERSION_KEY, "old")
            .unwrap();
        assert!(open_search_metadata(dir.path()).is_err());
        assert_eq!(
            store
                .get_index_meta(INDEX_FORMAT_VERSION_KEY)
                .unwrap()
                .as_deref(),
            Some("old")
        );
        store
            .set_index_meta(INDEX_FORMAT_VERSION_KEY, INDEX_FORMAT_VERSION)
            .unwrap();
        assert!(open_search_metadata(dir.path()).is_ok());
    }
}

/// The file-size cap query-time source reads must honor.
///
/// Indexing records its `IndexingConfig` alongside the index, and retrieval
/// reads files by stored path long after that run, so the recorded cap bounds
/// query-time reads too (#208). Falls back to the default when the metadata is
/// absent or undecodable, mirroring how indexing falls back on unreadable
/// config.
pub(crate) fn configured_max_file_size_bytes(store: &MetadataStore) -> u64 {
    match store.get_index_meta(crate::indexing::freshness::INDEXING_CONFIG_KEY) {
        Ok(Some(encoded)) => match serde_json::from_str::<IndexingConfig>(&encoded) {
            Ok(config) => config.max_file_size_bytes,
            Err(error) => {
                tracing::warn!(
                    %error,
                    "failed to decode saved indexing config; using default read cap"
                );
                DEFAULT_MAX_FILE_SIZE_BYTES
            }
        },
        Ok(None) => DEFAULT_MAX_FILE_SIZE_BYTES,
        Err(error) => {
            tracing::warn!(
                %error,
                "failed to read saved indexing config; using default read cap"
            );
            DEFAULT_MAX_FILE_SIZE_BYTES
        }
    }
}

#[cfg(test)]
mod filter_scan_tests;
#[cfg(test)]
#[path = "search_quality_tests.rs"]
mod search_quality_tests;

/// Apply search filters to a list of results, preserving order and limit.
///
/// Filters are applied post-retrieval: results that don't match all active
/// filters are removed. The `limit` parameter caps the final result count.
pub fn apply_filters(
    results: Vec<SearchResult>,
    filters: &SearchFilters,
    limit: usize,
) -> Vec<SearchResult> {
    if filters.is_empty() {
        let mut results = results;
        results.truncate(limit);
        return results;
    }

    results
        .into_iter()
        .filter(|r| filters.matches(r))
        .take(limit)
        .collect()
}

/// Collapse whitespace and drop empty or repeated subqueries.
///
/// Fusion counts every subquery, so the same query arriving twice would
/// otherwise weigh double against the ones it was meant to complement.
pub fn normalize_queries(queries: &[String]) -> Vec<String> {
    let mut normalized = Vec::with_capacity(queries.len());
    let mut seen = std::collections::HashSet::new();

    for query in queries {
        let collapsed = query.split_whitespace().collect::<Vec<_>>().join(" ");
        if collapsed.is_empty() {
            continue;
        }
        if seen.insert(collapsed.to_ascii_lowercase()) {
            normalized.push(collapsed);
        }
    }

    normalized
}

/// Candidate width each subquery keeps before multi-query fusion.
///
/// A subquery has to over-fetch relative to the caller's limit, or fusion has
/// nothing to merge: the first subquery alone fills the final window and every
/// later one is truncated away.
pub fn multi_query_candidate_limit(result_limit: usize) -> usize {
    result_limit
        .saturating_mul(2)
        .max(result_limit.saturating_add(10))
        .max(20)
}

/// Merge per-subquery result sets: equally weighted RRF, then exact-match
/// augmentation, then the cut to `result_limit`.
///
/// `fuse_limit` should be `multi_query_candidate_limit(result_limit)` so
/// augmentation has candidates to displace; both callers pass that since the
/// issue #121 fix. It stays a parameter for tests.
pub fn fuse_and_augment_multi_query(
    index_dir: &std::path::Path,
    queries: &[String],
    result_sets: &[Vec<SearchResult>],
    filters: &SearchFilters,
    rrf_k: f64,
    fuse_limit: usize,
    result_limit: usize,
) -> anyhow::Result<Vec<SearchResult>> {
    let slices: Vec<&[SearchResult]> = result_sets.iter().map(Vec::as_slice).collect();
    let weights = vec![1.0; result_sets.len()];
    let fused = fuse_rrf_multi_weighted(&slices, &weights, rrf_k, fuse_limit);
    exact_matches::augment_multi_query_exact_matches(
        index_dir,
        queries,
        fused,
        filters,
        result_limit,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "Retain explicit search context, config, and multi-query limits for cross-index fusion."
)]
pub(crate) async fn fuse_and_augment_multi_query_with_context(
    context: &search_service::SearchContext,
    index_dir: &std::path::Path,
    queries: &[String],
    result_sets: &[Vec<SearchResult>],
    filters: &SearchFilters,
    config: &crate::config::VeraConfig,
    fuse_limit: usize,
    result_limit: usize,
) -> anyhow::Result<Vec<SearchResult>> {
    let slices: Vec<&[SearchResult]> = result_sets.iter().map(Vec::as_slice).collect();
    let weights = vec![1.0; result_sets.len()];
    let fused = fuse_rrf_multi_weighted(&slices, &weights, config.retrieval.rrf_k, fuse_limit);
    exact_matches::augment_multi_query_exact_matches_with_context(
        context,
        index_dir,
        queries,
        fused,
        filters,
        config,
        result_limit,
    )
    .await
}
