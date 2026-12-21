//! Tests for incremental update logic.

use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use tempfile::TempDir;

use crate::CancellationToken;
use crate::config::VeraConfig;
use crate::embedding::test_helpers::MockProvider;
use crate::embedding::{EmbeddingError, EmbeddingProvider};
use crate::indexing::{
    UpdateOptions, UpdateProgress, index_dir, index_repository, update_repository,
    update_repository_with_options_and_progress,
    update_repository_with_options_and_progress_and_cancellation, update_repository_with_progress,
};
use crate::parsing::type_relations::{RawTypeRelation, TypeRelationKind};
use crate::storage::bm25::Bm25Index;
use crate::storage::metadata::{FileIndexState, FileIndexStatus, MetadataStore};
use crate::storage::vector::VectorStore;
use crate::types::Language;

use super::{PreparedFile, content_hash, processed_file_counts};

fn default_config() -> VeraConfig {
    VeraConfig::default()
}

struct CountingProvider(AtomicUsize);

impl EmbeddingProvider for CountingProvider {
    fn expected_dim(&self) -> Option<usize> {
        None
    }

    async fn embed_batch(&self, _texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Err(EmbeddingError::ApiError {
            status: 400,
            message: "full-text updates must not embed".to_string(),
        })
    }
}

#[tokio::test]
async fn full_text_only_updates_ignore_providers_and_preserve_mode() {
    use crate::indexing::{FULL_TEXT_ONLY_MODE, INDEX_MODE_KEY, is_full_text_only};
    use crate::retrieval::search_service::SearchContext;
    use crate::types::SearchFilters;

    let dir = TempDir::new().unwrap();
    fs::write(dir.path().join("lib.rs"), "pub fn original() {}\n").unwrap();
    fs::write(dir.path().join("deleted.rs"), "pub fn removed() {}\n").unwrap();
    let config = default_config();
    crate::indexing::pipeline::index_repository_with_progress_and_cancellation(
        dir.path(),
        None::<&CountingProvider>,
        &config,
        "",
        |_| {},
        &CancellationToken::new(),
    )
    .await
    .unwrap();
    let provider = CountingProvider(AtomicUsize::new(0));
    let idx = index_dir(dir.path());
    fs::remove_file(dir.path().join("deleted.rs")).unwrap();
    for (provider, name) in [(None, "first_keyword"), (Some(&provider), "second_keyword")] {
        fs::write(dir.path().join("lib.rs"), format!("pub fn {name}() {{}}\n")).unwrap();
        fs::write(
            dir.path().join(format!("{name}.rs")),
            format!("pub fn added_{name}() {{}}\n"),
        )
        .unwrap();
        let summary = update_repository_with_options_and_progress_and_cancellation(
            dir.path(),
            provider,
            &config,
            "wrong-model",
            &UpdateOptions::default(),
            |_| {},
            &CancellationToken::new(),
        )
        .await
        .unwrap();
        assert_eq!(summary.files_modified, 1);
        assert_eq!(summary.files_added, 1);
        assert_eq!(summary.embedding_requests, 0);
        let context = SearchContext::bm25_only();
        let (results, timings) = context
            .search(&idx, name, None, &config, &SearchFilters::default(), 10)
            .await
            .unwrap();
        assert!(results.iter().any(|result| result.file_path == "lib.rs"));
        assert!(
            results
                .iter()
                .any(|result| result.file_path == format!("{name}.rs"))
        );
        assert!(timings.semantic_fallback.is_none());
        assert!(is_full_text_only(&idx).unwrap());
        assert!(!idx.join("vectors.db").exists());
        let store = MetadataStore::open_existing(&idx.join("metadata.db")).unwrap();
        assert_eq!(
            store.get_index_meta(INDEX_MODE_KEY).unwrap().as_deref(),
            Some(FULL_TEXT_ONLY_MODE)
        );
        assert_eq!(store.get_index_meta("model_name").unwrap(), None);
        assert!(store.get_chunks_by_file("deleted.rs").unwrap().is_empty());
    }
    assert_eq!(provider.0.load(Ordering::Relaxed), 0);
    let summary = update_repository_with_options_and_progress_and_cancellation(
        dir.path(),
        None::<&CountingProvider>,
        &config,
        "",
        &UpdateOptions::default(),
        |_| {},
        &CancellationToken::new(),
    )
    .await
    .unwrap();
    assert_eq!(
        summary.files_modified, 0,
        "vector coverage must not force repairs"
    );
    assert_eq!(summary.files_added, 0);
}

#[tokio::test]
async fn embedded_index_update_requires_provider() {
    let (dir, _, config, _) = indexed_repo(&[("lib.rs", "pub fn embedded() {}\n")]).await;
    let error = update_repository_with_options_and_progress_and_cancellation(
        dir.path(),
        None::<&MockProvider>,
        &config,
        "mock-model",
        &UpdateOptions::default(),
        |_| {},
        &CancellationToken::new(),
    )
    .await
    .unwrap_err();
    assert!(
        error.to_string().contains("embedding provider is required"),
        "{error}"
    );
}

/// Create a temp repo with `files`, run the initial index, and return the
/// repo dir, provider, config, and initial index summary.
async fn indexed_repo(
    files: &[(&str, &str)],
) -> (
    TempDir,
    MockProvider,
    VeraConfig,
    crate::indexing::IndexSummary,
) {
    let dir = TempDir::new().unwrap();
    for (name, content) in files {
        let path = dir.path().join(name);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, content).unwrap();
    }
    let provider = MockProvider::new(8);
    let config = default_config();
    let summary = index_repository(dir.path(), &provider, &config, "mock-model")
        .await
        .unwrap();
    (dir, provider, config, summary)
}

struct BatchBoundProvider {
    max_batch_size: usize,
    active_inputs: AtomicUsize,
    peak_inputs: AtomicUsize,
}

struct FailingProvider;

struct BlockingProvider {
    started: Arc<tokio::sync::Notify>,
}

impl EmbeddingProvider for FailingProvider {
    async fn embed_batch(&self, _texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        Err(EmbeddingError::ApiError {
            status: 503,
            message: "provider unavailable".to_string(),
        })
    }

    fn expected_dim(&self) -> Option<usize> {
        Some(8)
    }
}

impl EmbeddingProvider for BlockingProvider {
    async fn embed_batch(&self, _texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        self.started.notify_one();
        std::future::pending().await
    }

    fn expected_dim(&self) -> Option<usize> {
        Some(8)
    }
}

impl BatchBoundProvider {
    fn new(max_batch_size: usize) -> Self {
        Self {
            max_batch_size,
            active_inputs: AtomicUsize::new(0),
            peak_inputs: AtomicUsize::new(0),
        }
    }
}

impl EmbeddingProvider for BatchBoundProvider {
    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        if texts.len() > self.max_batch_size {
            return Err(EmbeddingError::ApiError {
                status: 400,
                message: format!(
                    "batch contained {} inputs, limit is {}",
                    texts.len(),
                    self.max_batch_size
                ),
            });
        }

        let active = self.active_inputs.fetch_add(texts.len(), Ordering::SeqCst) + texts.len();
        self.peak_inputs.fetch_max(active, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(25)).await;
        self.active_inputs.fetch_sub(texts.len(), Ordering::SeqCst);

        Ok(vec![vec![0.0; 8]; texts.len()])
    }

    fn expected_dim(&self) -> Option<usize> {
        Some(8)
    }

    fn max_batch_size(&self) -> Option<usize> {
        Some(self.max_batch_size)
    }
}

// ── Content hash tests ──────────────────────────────────────────────

#[test]
fn content_hash_deterministic() {
    let h1 = content_hash("fn main() {}");
    let h2 = content_hash("fn main() {}");
    assert_eq!(h1, h2);
}

#[test]
fn content_hash_different_content() {
    let h1 = content_hash("fn main() {}");
    let h2 = content_hash("fn main() { println!(\"hi\"); }");
    assert_ne!(h1, h2);
}

#[test]
fn content_hash_is_hex_sha256() {
    let h = content_hash("hello");
    // SHA-256 hex is 64 characters.
    assert_eq!(h.len(), 64);
    assert!(h.chars().all(|c| c.is_ascii_hexdigit()));
}

#[test]
fn processed_file_counts_cover_modified_and_added_files() {
    assert_eq!(processed_file_counts([true, false]), (1, 1));
}

#[test]
fn parallel_results_keep_parse_error_files_in_input_order() {
    let prepared = |path: &str, status| PreparedFile {
        path: path.to_string(),
        hash: format!("hash-{path}"),
        stamp: None,
        chunks: Vec::new(),
        references: Vec::new(),
        type_relations: Vec::new(),
        state: FileIndexState {
            file_path: path.to_string(),
            language: "rust".to_string(),
            status,
            tree_has_error: false,
            tier0_fallback: false,
            chunk_count: 0,
        },
    };
    let error = crate::indexing::pipeline::FileError {
        file_path: "broken.rs".to_string(),
        error: "parse failed".to_string(),
    };
    let outcomes = vec![
        crate::indexing::ingest::ParsedFileOutcome::Parsed {
            file: Box::new(prepared("ok.rs", FileIndexStatus::Indexed)),
            parse_error: None,
        },
        crate::indexing::ingest::ParsedFileOutcome::Parsed {
            file: Box::new(prepared("broken.rs", FileIndexStatus::ParseError)),
            parse_error: Some(error),
        },
    ];
    let (collected, parse_errors, unreadable) = crate::indexing::ingest::collect_parsed_outcomes(
        outcomes.into_iter().map(|outcome| (outcome, ())),
        |file, meta| crate::indexing::ingest::PreparedFileWithMeta { file, meta },
    );
    let prepared_files: Vec<_> = collected.into_iter().map(|item| item.file).collect();
    assert_eq!(unreadable, 0);

    assert_eq!(
        prepared_files
            .iter()
            .map(|file| file.path.as_str())
            .collect::<Vec<_>>(),
        ["ok.rs", "broken.rs"]
    );
    assert_eq!(prepared_files[1].state.status, FileIndexStatus::ParseError);
    assert_eq!(parse_errors.len(), 1);
    assert_eq!(parse_errors[0].file_path, "broken.rs");
}

// ── Update: no changes ──────────────────────────────────────────────

#[tokio::test]
async fn update_no_changes() {
    let (dir, provider, config, idx_summary) =
        indexed_repo(&[("main.rs", "fn main() {\n    println!(\"hello\");\n}\n")]).await;
    assert!(idx_summary.chunks_created > 0);

    // Update with no changes.
    let update_summary = update_repository(dir.path(), &provider, &config, "mock-model")
        .await
        .unwrap();

    assert_eq!(update_summary.files_modified, 0);
    assert_eq!(update_summary.files_added, 0);
    assert_eq!(update_summary.files_deleted, 0);
    assert_eq!(update_summary.files_deferred, 0);
    assert!(update_summary.files_unchanged > 0);
    assert_eq!(
        update_summary.total_chunks,
        idx_summary.chunks_created as u64
    );
}

#[tokio::test]
async fn update_reports_progress_and_respects_max_in_flight_input_bound() {
    let dir = TempDir::new().unwrap();
    fs::write(dir.path().join("main.rs"), "fn main() {}\n").unwrap();

    let initial_provider = MockProvider::new(8);
    let initial_config = default_config();
    index_repository(dir.path(), &initial_provider, &initial_config, "mock-model")
        .await
        .unwrap();

    for name in [
        "one.rs", "two.rs", "three.rs", "four.rs", "five.rs", "six.rs",
    ] {
        fs::write(dir.path().join(name), format!("fn {}() {{}}\n", &name[..3])).unwrap();
    }

    let provider = BatchBoundProvider::new(2);
    let mut config = default_config();
    config.embedding.batch_size = 2;
    config.embedding.max_concurrent_requests = 8;
    config.embedding.max_in_flight_inputs = 4;

    let events = std::sync::Mutex::new(Vec::new());
    let summary =
        update_repository_with_progress(dir.path(), &provider, &config, "mock-model", |event| {
            events.lock().unwrap().push(event)
        })
        .await
        .unwrap();

    assert_eq!(summary.files_added, 6);
    assert_eq!(summary.files_deferred, 0);
    let peak_inputs = provider.peak_inputs.load(Ordering::SeqCst);
    assert!(peak_inputs > 2);
    assert!(peak_inputs <= 4);

    let events = events.into_inner().unwrap();
    assert!(matches!(
        events.first(),
        Some(UpdateProgress::DiscoveryDone { .. })
    ));
    assert!(
        events
            .iter()
            .any(|event| matches!(event, UpdateProgress::ClassificationDone { added: 6, .. }))
    );
    assert!(events.iter().any(|event| matches!(
        event,
        UpdateProgress::ParsingDone {
            file_count: 6,
            chunk_count
        } if *chunk_count >= 6
    )));
    assert!(events.iter().any(|event| matches!(
        event,
        UpdateProgress::EmbeddingProgress { done, total } if done == total && *total >= 6
    )));
    assert!(matches!(events.last(), Some(UpdateProgress::StorageDone)));
}

#[tokio::test]
async fn update_keeps_indexed_data_when_a_discovered_file_cannot_be_read() {
    let (dir, provider, config, _) =
        indexed_repo(&[("main.rs", "fn preserved_symbol() -> u32 { 42 }\n")]).await;
    let idx = index_dir(&dir.path().canonicalize().unwrap());
    let metadata = MetadataStore::open(&idx.join("metadata.db")).unwrap();
    let hash_before = metadata.get_file_hash("main.rs").unwrap();
    let chunks_before: Vec<_> = metadata
        .get_chunks_by_file("main.rs")
        .unwrap()
        .into_iter()
        .map(|chunk| (chunk.id, chunk.content))
        .collect();
    let vectors_before = VectorStore::open(&idx.join("vectors.db"), 8)
        .unwrap()
        .count()
        .unwrap();
    let bm25 = Bm25Index::open(&idx.join("bm25")).unwrap();
    assert!(!bm25.search("preserved_symbol", 10).unwrap().is_empty());

    let source = dir.path().join("main.rs");
    let replaced = std::sync::atomic::AtomicBool::new(false);
    update_repository_with_progress(dir.path(), &provider, &config, "mock-model", |event| {
        if matches!(event, UpdateProgress::DiscoveryDone { .. })
            && !replaced.swap(true, Ordering::SeqCst)
        {
            fs::remove_file(&source).unwrap();
            fs::create_dir(&source).unwrap();
        }
    })
    .await
    .unwrap();

    assert_eq!(metadata.get_file_hash("main.rs").unwrap(), hash_before);
    let chunks_after: Vec<_> = metadata
        .get_chunks_by_file("main.rs")
        .unwrap()
        .into_iter()
        .map(|chunk| (chunk.id, chunk.content))
        .collect();
    assert_eq!(chunks_after, chunks_before);
    assert_eq!(
        VectorStore::open(&idx.join("vectors.db"), 8)
            .unwrap()
            .count()
            .unwrap(),
        vectors_before
    );
    assert!(!bm25.search("preserved_symbol", 10).unwrap().is_empty());
}

#[tokio::test]
async fn update_embedding_failure_preserves_existing_parse_data() {
    let (dir, _provider, config, _) = indexed_repo(&[(
        "types.ts",
        "class Loader {}\nclass CachedLoader extends Loader {}\n",
    )])
    .await;
    let idx = index_dir(&dir.path().canonicalize().unwrap());
    let metadata = MetadataStore::open(&idx.join("metadata.db")).unwrap();
    let hash_before = metadata.get_file_hash("types.ts").unwrap();
    assert_eq!(metadata.find_type_relations("Loader").unwrap().len(), 1);

    fs::write(
        dir.path().join("types.ts"),
        "class Saver {}\nclass CachedSaver extends Saver {}\n",
    )
    .unwrap();

    let error = update_repository(dir.path(), &FailingProvider, &config, "mock-model")
        .await
        .unwrap_err();
    assert!(error.to_string().contains("embedding generation failed"));
    assert_eq!(metadata.get_file_hash("types.ts").unwrap(), hash_before);
    assert_eq!(metadata.find_type_relations("Loader").unwrap().len(), 1);
    assert!(metadata.find_type_relations("Saver").unwrap().is_empty());
}

#[tokio::test]
async fn update_cancellation_stops_embedding_before_publication() {
    let (dir, _provider, config, _) =
        indexed_repo(&[("main.rs", "fn preserved_symbol() -> u32 { 42 }\n")]).await;
    let idx = index_dir(&dir.path().canonicalize().unwrap());
    let metadata = MetadataStore::open(&idx.join("metadata.db")).unwrap();
    let hash_before = metadata.get_file_hash("main.rs").unwrap();
    let chunks_before: Vec<_> = metadata
        .get_chunks_by_file("main.rs")
        .unwrap()
        .into_iter()
        .map(|chunk| (chunk.id, chunk.content))
        .collect();
    fs::write(
        dir.path().join("main.rs"),
        "fn replacement_symbol() -> u32 { 7 }\n",
    )
    .unwrap();

    let started = Arc::new(tokio::sync::Notify::new());
    let provider = BlockingProvider {
        started: Arc::clone(&started),
    };
    let cancellation = CancellationToken::new();
    let operation_cancellation = cancellation.clone();
    let cancel_after_start = async {
        started.notified().await;
        cancellation.cancel();
    };
    let options = UpdateOptions::default();
    let update = update_repository_with_options_and_progress_and_cancellation(
        dir.path(),
        Some(&provider),
        &config,
        "mock-model",
        &options,
        |_| {},
        &operation_cancellation,
    );

    let (result, ()) = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(update, cancel_after_start)
    })
    .await
    .expect("cancellation must stop the active update embedding request");
    let error = result.unwrap_err();
    assert!(format!("{error:#}").contains("cancel"));
    assert_eq!(metadata.get_file_hash("main.rs").unwrap(), hash_before);
    let chunks_after: Vec<_> = metadata
        .get_chunks_by_file("main.rs")
        .unwrap()
        .into_iter()
        .map(|chunk| (chunk.id, chunk.content))
        .collect();
    assert_eq!(chunks_after, chunks_before);
}

#[tokio::test]
async fn update_cancellation_after_embedding_does_not_publish_changes() {
    let (dir, provider, config, _) =
        indexed_repo(&[("main.rs", "fn preserved_symbol() -> u32 { 42 }\n")]).await;
    let idx = index_dir(&dir.path().canonicalize().unwrap());
    let metadata = MetadataStore::open(&idx.join("metadata.db")).unwrap();
    let hash_before = metadata.get_file_hash("main.rs").unwrap();
    fs::write(
        dir.path().join("main.rs"),
        "fn replacement_symbol() -> u32 { 7 }\n",
    )
    .unwrap();

    let cancellation = CancellationToken::new();
    let progress_cancellation = cancellation.clone();
    let error = update_repository_with_options_and_progress_and_cancellation(
        dir.path(),
        Some(&provider),
        &config,
        "mock-model",
        &UpdateOptions::default(),
        move |event| {
            if matches!(event, UpdateProgress::EmbeddingDone { .. }) {
                progress_cancellation.cancel();
            }
        },
        &cancellation,
    )
    .await
    .unwrap_err();

    assert!(error.to_string().contains("cancel"));
    assert_eq!(metadata.get_file_hash("main.rs").unwrap(), hash_before);
    let bm25 = Bm25Index::open(&idx.join("bm25")).unwrap();
    assert!(!bm25.search("preserved_symbol", 10).unwrap().is_empty());
    assert!(bm25.search("replacement_symbol", 10).unwrap().is_empty());
}

#[tokio::test]
async fn update_cleans_partial_added_file_artifacts_before_retry() {
    let (dir, provider, config, _) = indexed_repo(&[("main.rs", "fn main() {}\n")]).await;
    let idx = index_dir(&dir.path().canonicalize().unwrap());
    let metadata = MetadataStore::open(&idx.join("metadata.db")).unwrap();
    let source = "class Loader {}\nclass CachedLoader extends Loader {}\n";
    fs::write(dir.path().join("types.ts"), source).unwrap();

    let (partial_chunks, _, _) = crate::parsing::parse_file_with_diagnostics(
        source,
        "types.ts",
        Language::TypeScript,
        &config.indexing,
    )
    .unwrap();
    metadata.insert_chunks(&partial_chunks).unwrap();
    let partial_vectors: Vec<_> = partial_chunks
        .iter()
        .map(|chunk| (chunk.id.as_str(), vec![0.0; 8]))
        .collect();
    let partial_vector_refs: Vec<_> = partial_vectors
        .iter()
        .map(|(id, vector)| (*id, vector.as_slice()))
        .collect();
    VectorStore::open(&idx.join("vectors.db"), 8)
        .unwrap()
        .insert_batch(&partial_vector_refs)
        .unwrap();
    let bm25 = Bm25Index::open(&idx.join("bm25")).unwrap();
    bm25.insert_chunks(&partial_chunks).unwrap();

    let partial_relation = RawTypeRelation {
        owner: "CachedLoader".to_string(),
        target: "Loader".to_string(),
        line: 2,
        kind: TypeRelationKind::Extends,
    };
    metadata
        .insert_parse_artifacts_batch_borrowed(
            &[],
            &[("types.ts", std::slice::from_ref(&partial_relation))],
        )
        .unwrap();
    metadata
        .insert_file_states(&[FileIndexState {
            file_path: "types.ts".to_string(),
            language: "typescript".to_string(),
            status: FileIndexStatus::Indexed,
            tree_has_error: false,
            tier0_fallback: false,
            chunk_count: 1,
        }])
        .unwrap();
    assert!(metadata.get_file_hash("types.ts").unwrap().is_none());

    let summary = update_repository(dir.path(), &provider, &config, "mock-model")
        .await
        .unwrap();

    assert_eq!(summary.files_added, 1);
    assert_eq!(metadata.find_type_relations("Loader").unwrap().len(), 1);
    assert!(metadata.get_file_hash("types.ts").unwrap().is_some());
    let bm25_results = bm25.search("Loader", 100).unwrap();
    let unique_chunk_ids: HashSet<_> = bm25_results.iter().map(|result| &result.chunk_id).collect();
    assert_eq!(bm25_results.len(), unique_chunk_ids.len());
    assert_eq!(
        VectorStore::open(&idx.join("vectors.db"), 8)
            .unwrap()
            .count()
            .unwrap(),
        metadata.chunk_count().unwrap()
    );
}

#[tokio::test]
async fn update_max_files_defers_and_resumes_in_path_order() {
    let (dir, provider, config, _) = indexed_repo(&[("main.rs", "fn main() {}\n")]).await;

    for name in ["gamma.rs", "alpha.rs", "beta.rs"] {
        fs::write(dir.path().join(name), format!("fn {}() {{}}\n", &name[..4])).unwrap();
    }

    let options = UpdateOptions {
        max_files: Some(2),
        ..Default::default()
    };
    let first = update_repository_with_options_and_progress(
        dir.path(),
        &provider,
        &config,
        "mock-model",
        &options,
        |_| {},
    )
    .await
    .unwrap();

    assert_eq!(first.files_added, 2);
    assert_eq!(first.files_deferred, 1);
    let idx = index_dir(&dir.path().canonicalize().unwrap());
    let metadata = MetadataStore::open(&idx.join("metadata.db")).unwrap();
    assert!(metadata.get_file_hash("alpha.rs").unwrap().is_some());
    assert!(metadata.get_file_hash("beta.rs").unwrap().is_some());
    assert!(metadata.get_file_hash("gamma.rs").unwrap().is_none());

    let second = update_repository_with_options_and_progress(
        dir.path(),
        &provider,
        &config,
        "mock-model",
        &options,
        |_| {},
    )
    .await
    .unwrap();

    assert_eq!(second.files_added, 1);
    assert_eq!(second.files_deferred, 0);
    assert!(metadata.get_file_hash("gamma.rs").unwrap().is_some());
}

#[tokio::test]
async fn update_max_files_prioritizes_modifications_and_always_deletes() {
    let (dir, provider, config, _) = indexed_repo(&[
        ("modified.rs", "fn value() -> u8 { 1 }\n"),
        ("deleted.rs", "fn obsolete() {}\n"),
    ])
    .await;

    let modified_content = "fn value() -> u8 { 2 }\n";
    fs::write(dir.path().join("modified.rs"), modified_content).unwrap();
    fs::remove_file(dir.path().join("deleted.rs")).unwrap();
    fs::write(dir.path().join("added.rs"), "fn added() {}\n").unwrap();

    let options = UpdateOptions {
        max_files: Some(1),
        ..Default::default()
    };
    let summary = update_repository_with_options_and_progress(
        dir.path(),
        &provider,
        &config,
        "mock-model",
        &options,
        |_| {},
    )
    .await
    .unwrap();

    assert_eq!(summary.files_modified, 1);
    assert_eq!(summary.files_added, 0);
    assert_eq!(summary.files_deleted, 1);
    assert_eq!(summary.files_deferred, 1);

    let idx = index_dir(&dir.path().canonicalize().unwrap());
    let metadata = MetadataStore::open(&idx.join("metadata.db")).unwrap();
    assert_eq!(
        metadata.get_file_hash("modified.rs").unwrap().as_deref(),
        Some(content_hash(modified_content).as_str())
    );
    assert!(metadata.get_file_hash("deleted.rs").unwrap().is_none());
    assert!(metadata.get_file_hash("added.rs").unwrap().is_none());
}

// ── Update: file modified ───────────────────────────────────────────

#[cfg(any(unix, windows))]
#[tokio::test]
async fn verify_ignores_forged_matching_stamp() {
    let (dir, provider, config, _) = indexed_repo(&[("lib.rs", "fn before() {}\n")]).await;
    fs::write(dir.path().join("lib.rs"), "fn changed() {}\n").unwrap();
    let root = crate::discovery::open_root_dir(dir.path()).unwrap();
    let stamp = crate::indexing::file_stamp::at(&root, Path::new("lib.rs"))
        .unwrap()
        .unwrap();
    let metadata = MetadataStore::open(&index_dir(dir.path()).join("metadata.db")).unwrap();
    metadata
        .set_file_hashes_with_stamps(&[(
            "lib.rs",
            &content_hash("fn before() {}\n"),
            Some(stamp.value()),
        )])
        .unwrap();
    let normal = update_repository(dir.path(), &provider, &config, "mock-model")
        .await
        .unwrap();
    assert_eq!(normal.files_modified, 0);
    assert_eq!(normal.files_unchanged, 1);
    assert!(
        !crate::indexing::detect_staleness(dir.path(), &config.indexing)
            .unwrap()
            .is_stale()
    );
    let verified = update_repository_with_options_and_progress(
        dir.path(),
        &provider,
        &config,
        "mock-model",
        &UpdateOptions {
            verify: true,
            ..Default::default()
        },
        |_| {},
    )
    .await
    .unwrap();
    assert_eq!(verified.files_modified, 1);
    assert_eq!(
        metadata.get_file_hash("lib.rs").unwrap().as_deref(),
        Some(content_hash("fn changed() {}\n").as_str())
    );
}

#[tokio::test]
async fn update_publishes_the_source_reread_after_classification() {
    let (dir, provider, config, _) = indexed_repo(&[("lib.rs", "fn before() {}\n")]).await;
    fs::write(dir.path().join("lib.rs"), "fn classified() {}\n").unwrap();
    let parsed_source = "fn parsed_later() {}\n";
    let summary = update_repository_with_options_and_progress(
        dir.path(),
        &provider,
        &config,
        "mock-model",
        &UpdateOptions::default(),
        |event| {
            if matches!(event, UpdateProgress::ClassificationDone { .. }) {
                fs::write(dir.path().join("lib.rs"), parsed_source).unwrap();
            }
        },
    )
    .await
    .unwrap();
    assert_eq!(summary.files_modified, 1);
    let metadata = MetadataStore::open(&index_dir(dir.path()).join("metadata.db")).unwrap();
    let fingerprints = metadata.file_fingerprints().unwrap();
    assert_eq!(
        fingerprints["lib.rs"].content_hash,
        content_hash(parsed_source)
    );
    assert!(fingerprints["lib.rs"].file_stamp.is_none());
    assert!(
        metadata
            .get_chunks_by_file("lib.rs")
            .unwrap()
            .iter()
            .any(|chunk| chunk.content.contains("parsed_later"))
    );
}

#[cfg(unix)]
#[tokio::test]
async fn unchanged_update_backfills_and_verify_refreshes_stamps_without_reprocessing() {
    let (dir, provider, config, _) = indexed_repo(&[("lib.rs", "fn before() {}\n")]).await;
    let metadata = MetadataStore::open(&index_dir(dir.path()).join("metadata.db")).unwrap();
    assert!(
        metadata.file_fingerprints().unwrap()["lib.rs"]
            .file_stamp
            .is_none()
    );
    std::thread::sleep(std::time::Duration::from_millis(3100));
    let first = update_repository(dir.path(), &provider, &config, "mock-model")
        .await
        .unwrap();
    assert_eq!(first.files_unchanged, 1);
    assert_eq!(first.files_modified, 0);
    assert!(
        metadata.file_fingerprints().unwrap()["lib.rs"]
            .file_stamp
            .is_some()
    );
    let root = crate::discovery::open_root_dir(dir.path()).unwrap();
    let reads = crate::indexing::file_stamp::read_counter(&root, Path::new("lib.rs"), false);
    update_repository(dir.path(), &provider, &config, "mock-model")
        .await
        .unwrap();
    assert_eq!(
        reads,
        crate::indexing::file_stamp::read_counter(&root, Path::new("lib.rs"), false)
    );
    // A bogus stamp with unchanged content must be refreshed by verification,
    // without parsing or embedding that content again.
    metadata
        .set_file_hashes_with_stamps(&[(
            "lib.rs",
            &content_hash("fn before() {}\n"),
            Some("bogus"),
        )])
        .unwrap();
    let verified = update_repository_with_options_and_progress(
        dir.path(),
        &provider,
        &config,
        "mock-model",
        &UpdateOptions {
            verify: true,
            ..Default::default()
        },
        |_| {},
    )
    .await
    .unwrap();
    assert_eq!(verified.files_modified, 0);
    assert_eq!(verified.files_unchanged, 1);
    let current = crate::indexing::file_stamp::at(&root, Path::new("lib.rs"))
        .unwrap()
        .unwrap();
    assert_eq!(
        metadata.file_fingerprints().unwrap()["lib.rs"]
            .file_stamp
            .as_deref(),
        Some(current.value())
    );
    assert_eq!(
        reads + 1,
        crate::indexing::file_stamp::read_counter(&root, Path::new("lib.rs"), false)
    );
}

#[tokio::test]
async fn update_modified_file() {
    let (dir, provider, config, idx_summary) = indexed_repo(&[
        ("main.rs", "fn main() {\n    println!(\"hello\");\n}\n"),
        ("lib.py", "def greet():\n    print('hi')\n"),
    ])
    .await;
    let _initial_chunks = idx_summary.chunks_created as u64;

    // Modify one file.
    fs::write(
        dir.path().join("main.rs"),
        "fn main() {\n    println!(\"updated content\");\n}\n\nfn helper() {\n    // new function\n}\n",
    )
    .unwrap();

    // Update.
    let update_summary = update_repository(dir.path(), &provider, &config, "mock-model")
        .await
        .unwrap();

    assert_eq!(update_summary.files_modified, 1);
    assert_eq!(update_summary.files_added, 0);
    assert_eq!(update_summary.files_deleted, 0);
    assert_eq!(update_summary.files_unchanged, 1); // lib.py unchanged

    // Verify updated content is in the index.
    let idx = index_dir(&dir.path().canonicalize().unwrap());
    let bm25 = Bm25Index::open(&idx.join("bm25")).unwrap();
    let results = bm25.search("updated content", 10).unwrap();
    assert!(!results.is_empty(), "BM25 should find updated content");

    // Verify helper function is searchable.
    let results = bm25.search("helper", 10).unwrap();
    assert!(!results.is_empty(), "BM25 should find new function");
}

#[tokio::test]
async fn update_detects_rst_include_dependency_changes() {
    let (dir, provider, config, _) = indexed_repo(&[
        (
            "docs/index.rst",
            "Guide\n=====\n\n.. include:: includes/common.rst.inc\n",
        ),
        (
            "docs/includes/common.rst.inc",
            "Original include fragment text.\n",
        ),
    ])
    .await;

    let idx = index_dir(&dir.path().canonicalize().unwrap());
    let metadata = MetadataStore::open(&idx.join("metadata.db")).unwrap();
    let indexed_files = metadata.indexed_files().unwrap();
    assert!(indexed_files.contains(&"docs/index.rst".to_string()));
    assert!(
        !indexed_files.contains(&"docs/includes/common.rst.inc".to_string()),
        "rst include fragments should not be indexed as standalone files"
    );

    fs::write(
        dir.path().join("docs/includes/common.rst.inc"),
        "Updated include fragment text from dependency.\n",
    )
    .unwrap();

    let update_summary = update_repository(dir.path(), &provider, &config, "mock-model")
        .await
        .unwrap();

    assert_eq!(update_summary.files_modified, 1);
    assert_eq!(update_summary.files_added, 0);
    assert_eq!(update_summary.files_deleted, 0);

    let bm25 = Bm25Index::open(&idx.join("bm25")).unwrap();
    let results = bm25
        .search("Updated include fragment text from dependency", 10)
        .unwrap();
    assert!(
        !results.is_empty(),
        "BM25 should reflect updated included RST content"
    );
}

// ── Update: file added ──────────────────────────────────────────────

#[tokio::test]
async fn update_added_file() {
    let (dir, provider, config, idx_summary) =
        indexed_repo(&[("main.rs", "fn main() {\n    println!(\"hello\");\n}\n")]).await;
    let initial_chunks = idx_summary.chunks_created as u64;

    // Add a new file.
    fs::write(
        dir.path().join("utils.py"),
        "def utility_function():\n    return 42\n",
    )
    .unwrap();

    // Update.
    let update_summary = update_repository(dir.path(), &provider, &config, "mock-model")
        .await
        .unwrap();

    assert_eq!(update_summary.files_modified, 0);
    assert_eq!(update_summary.files_added, 1);
    assert_eq!(update_summary.files_deleted, 0);
    assert!(
        update_summary.total_chunks > initial_chunks,
        "total chunks should increase after adding a file"
    );

    // Verify new file content is searchable.
    let idx = index_dir(&dir.path().canonicalize().unwrap());
    let bm25 = Bm25Index::open(&idx.join("bm25")).unwrap();
    let results = bm25.search("utility_function", 10).unwrap();
    assert!(
        !results.is_empty(),
        "BM25 should find content from new file"
    );

    // Verify stats: file count should have increased.
    let metadata = MetadataStore::open(&idx.join("metadata.db")).unwrap();
    let files = metadata.indexed_files().unwrap();
    assert!(files.contains(&"utils.py".to_string()));
}

#[tokio::test]
async fn update_replaces_type_relations_for_modified_file() {
    let (dir, provider, config, _) = indexed_repo(&[(
        "types.ts",
        "interface Loader {}\nclass Repo implements Loader {\n}\n",
    )])
    .await;

    fs::write(
        dir.path().join("types.ts"),
        "interface Saver {}\nclass Repo implements Saver {\n}\n",
    )
    .unwrap();

    update_repository(dir.path(), &provider, &config, "mock-model")
        .await
        .unwrap();

    let idx = index_dir(&dir.path().canonicalize().unwrap());
    let store = MetadataStore::open(&idx.join("metadata.db")).unwrap();
    assert!(store.find_type_relations("Loader").unwrap().is_empty());
    let saver = store.find_type_relations("Saver").unwrap();
    assert_eq!(saver.len(), 1);
    assert_eq!(saver[0].owner, "Repo");
}

// ── Update: file deleted ────────────────────────────────────────────

#[tokio::test]
async fn update_deleted_file() {
    let (dir, provider, config, idx_summary) = indexed_repo(&[
        ("main.rs", "fn main() {\n    println!(\"hello\");\n}\n"),
        ("lib.py", "def greet():\n    print('hi')\n"),
    ])
    .await;
    let initial_chunks = idx_summary.chunks_created as u64;

    // Delete a file.
    fs::remove_file(dir.path().join("lib.py")).unwrap();

    // Update.
    let update_summary = update_repository(dir.path(), &provider, &config, "mock-model")
        .await
        .unwrap();

    assert_eq!(update_summary.files_modified, 0);
    assert_eq!(update_summary.files_added, 0);
    assert_eq!(update_summary.files_deleted, 1);
    assert!(
        update_summary.total_chunks < initial_chunks,
        "total chunks should decrease after deleting a file"
    );

    // Verify deleted content is no longer searchable.
    let idx = index_dir(&dir.path().canonicalize().unwrap());
    let bm25 = Bm25Index::open(&idx.join("bm25")).unwrap();
    let results = bm25.search("greet", 10).unwrap();
    assert!(
        results.is_empty(),
        "BM25 should not find content from deleted file"
    );

    // Verify stats: file count should have decreased.
    let metadata = MetadataStore::open(&idx.join("metadata.db")).unwrap();
    let files = metadata.indexed_files().unwrap();
    assert!(!files.contains(&"lib.py".to_string()));
}

// ── Update: no index exists ─────────────────────────────────────────

#[tokio::test]
async fn update_without_index_fails() {
    let dir = TempDir::new().unwrap();
    fs::write(dir.path().join("main.rs"), "fn main() {}").unwrap();

    let provider = MockProvider::new(8);
    let config = default_config();

    let result = update_repository(dir.path(), &provider, &config, "mock-model").await;
    assert!(result.is_err());
    let err = result.unwrap_err().to_string();
    assert!(
        err.contains("no index found"),
        "should report no index: {err}"
    );
}

// ── Update: consistency with fresh index ────────────────────────────

#[tokio::test]
async fn update_matches_fresh_index() {
    let (dir, provider, config, _) = indexed_repo(&[
        ("main.rs", "fn main() {\n    println!(\"hello\");\n}\n"),
        ("lib.py", "def greet():\n    print('hi')\n"),
        ("config.toml", "[package]\nname = \"test\"\n"),
    ])
    .await;

    // Apply a sequence of changes.
    // 1. Modify main.rs
    fs::write(
        dir.path().join("main.rs"),
        "fn main() {\n    println!(\"updated\");\n}\nfn helper() { 42 }\n",
    )
    .unwrap();
    // 2. Delete lib.py
    fs::remove_file(dir.path().join("lib.py")).unwrap();
    // 3. Add a new file
    fs::write(
        dir.path().join("utils.rs"),
        "pub fn utility() -> i32 {\n    42\n}\n",
    )
    .unwrap();

    // Run update.
    let update_summary = update_repository(dir.path(), &provider, &config, "mock-model")
        .await
        .unwrap();
    assert_eq!(update_summary.files_modified, 1);
    assert_eq!(update_summary.files_added, 1);
    assert_eq!(update_summary.files_deleted, 1);

    // Get stats after update.
    let idx = index_dir(&dir.path().canonicalize().unwrap());
    let updated_metadata = MetadataStore::open(&idx.join("metadata.db")).unwrap();
    let updated_chunk_count = updated_metadata.chunk_count().unwrap();
    let updated_files = updated_metadata.indexed_files().unwrap();
    let updated_languages = updated_metadata.language_stats().unwrap();

    // Now do a fresh index of the same directory.
    let _fresh_summary = index_repository(dir.path(), &provider, &config, "mock-model")
        .await
        .unwrap();

    let fresh_metadata = MetadataStore::open(&idx.join("metadata.db")).unwrap();
    let fresh_chunk_count = fresh_metadata.chunk_count().unwrap();
    let fresh_files = fresh_metadata.indexed_files().unwrap();
    let fresh_languages = fresh_metadata.language_stats().unwrap();

    // Verify consistency.
    assert_eq!(
        updated_chunk_count, fresh_chunk_count,
        "chunk count should match fresh index"
    );
    assert_eq!(
        updated_files, fresh_files,
        "indexed files should match fresh index"
    );
    assert_eq!(
        updated_languages, fresh_languages,
        "language stats should match fresh index"
    );
}

// ── Update: mixed operations ────────────────────────────────────────

#[tokio::test]
async fn update_mixed_add_modify_delete() {
    let (dir, provider, config, _) = indexed_repo(&[
        ("a.rs", "fn a() {}"),
        ("b.py", "def b(): pass"),
        ("c.go", "func c() {}"),
    ])
    .await;

    // Modify a.rs, delete b.py, add d.ts.
    fs::write(dir.path().join("a.rs"), "fn a_updated() { 42 }").unwrap();
    fs::remove_file(dir.path().join("b.py")).unwrap();
    fs::write(dir.path().join("d.ts"), "function d(): void {}").unwrap();

    let update_summary = update_repository(dir.path(), &provider, &config, "mock-model")
        .await
        .unwrap();

    assert_eq!(update_summary.files_modified, 1);
    assert_eq!(update_summary.files_added, 1);
    assert_eq!(update_summary.files_deleted, 1);
    assert_eq!(update_summary.files_unchanged, 1); // c.go

    // Verify the modified content is searchable.
    let idx = index_dir(&dir.path().canonicalize().unwrap());
    let bm25 = Bm25Index::open(&idx.join("bm25")).unwrap();
    let results = bm25.search("a_updated", 10).unwrap();
    assert!(!results.is_empty(), "should find updated function name");

    // Verify deleted content is gone.
    let metadata = MetadataStore::open(&idx.join("metadata.db")).unwrap();
    let files = metadata.indexed_files().unwrap();
    assert!(!files.contains(&"b.py".to_string()));
    assert!(files.contains(&"d.ts".to_string()));
}

// ── Update: vector store consistency ────────────────────────────────

#[tokio::test]
async fn update_repairs_missing_and_orphan_vectors_with_equal_counts() {
    let (dir, provider, config, _) = indexed_repo(&[("main.rs", "fn main() {}")]).await;
    let idx = index_dir(&dir.path().canonicalize().unwrap());
    let metadata = MetadataStore::open(&idx.join("metadata.db")).unwrap();
    let id = metadata.get_chunks_by_file("main.rs").unwrap()[0]
        .id
        .clone();
    let vectors = VectorStore::open(&idx.join("vectors.db"), 8).unwrap();
    assert!(vectors.delete(&id).unwrap());
    vectors.insert("orphan.rs:0", &[0.25; 8]).unwrap();
    assert_eq!(vectors.count().unwrap(), metadata.chunk_count().unwrap());
    drop(vectors);

    let summary = update_repository(dir.path(), &provider, &config, "mock-model")
        .await
        .unwrap();
    assert_eq!(summary.files_modified, 1);
    assert_eq!(
        VectorStore::coverage_gaps(&idx.join("vectors.db"), &idx.join("metadata.db")).unwrap(),
        Some((Vec::new(), Vec::new()))
    );
    assert_eq!(
        VectorStore::stored_chunk_count(&idx.join("vectors.db")).unwrap(),
        metadata.chunk_count().unwrap()
    );
}

#[tokio::test]
async fn update_compaction_cleans_orphaned_vectors() {
    let (dir, provider, config, _) = indexed_repo(&[("main.rs", "fn main() {}")]).await;
    let idx = index_dir(&dir.path().canonicalize().unwrap());
    let dim = MetadataStore::open(&idx.join("metadata.db"))
        .unwrap()
        .get_index_meta("embedding_dim")
        .unwrap()
        .unwrap()
        .parse::<usize>()
        .unwrap();
    // Insert enough orphaned vectors (present in the vector store with no
    // matching metadata chunk) to exceed the compaction dead-slot floor once
    // orphan cleanup deletes them.
    {
        let vectors = VectorStore::open(&idx.join("vectors.db"), dim).unwrap();
        let ids: Vec<String> = (0..6000).map(|n| format!("dangling.rs:{n}")).collect();
        let vec_data = vec![0.0f32; dim];
        let items: Vec<(&str, &[f32])> = ids
            .iter()
            .map(|id| (id.as_str(), vec_data.as_slice()))
            .collect();
        vectors.insert_batch(&items).unwrap();
    }
    fs::write(dir.path().join("main.rs"), "fn changed() {}\n").unwrap();

    let summary = update_repository(dir.path(), &provider, &config, "mock-model")
        .await
        .unwrap();
    assert_eq!(summary.files_modified, 1);
    let conn = rusqlite::Connection::open(idx.join("vectors.db")).unwrap();
    let dangling: bool = conn
        .query_row(
            "SELECT EXISTS(SELECT 1 FROM chunk_id_map WHERE chunk_id LIKE 'dangling.rs:%')",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert!(!dangling);
    let max_rowid: i64 = conn
        .query_row(
            "SELECT seq FROM sqlite_sequence WHERE name = 'chunk_id_map'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(
        max_rowid as u64,
        VectorStore::stored_chunk_count(&idx.join("vectors.db")).unwrap()
    );
    assert_eq!(
        VectorStore::coverage_gaps(&idx.join("vectors.db"), &idx.join("metadata.db")).unwrap(),
        Some((Vec::new(), Vec::new()))
    );
}

#[tokio::test]
async fn update_vector_store_consistent() {
    let (dir, provider, config, _) =
        indexed_repo(&[("main.rs", "fn main() { println!(\"hello\"); }")]).await;

    let idx = index_dir(&dir.path().canonicalize().unwrap());
    let initial_vec_count = VectorStore::open(&idx.join("vectors.db"), 8)
        .unwrap()
        .count()
        .unwrap();

    // Add a file.
    fs::write(dir.path().join("lib.py"), "def lib(): return 1").unwrap();
    update_repository(dir.path(), &provider, &config, "mock-model")
        .await
        .unwrap();

    let after_add_vec_count = VectorStore::open(&idx.join("vectors.db"), 8)
        .unwrap()
        .count()
        .unwrap();
    assert!(
        after_add_vec_count > initial_vec_count,
        "vector count should increase after adding a file"
    );

    // Delete the added file.
    fs::remove_file(dir.path().join("lib.py")).unwrap();
    update_repository(dir.path(), &provider, &config, "mock-model")
        .await
        .unwrap();

    let after_del_vec_count = VectorStore::open(&idx.join("vectors.db"), 8)
        .unwrap()
        .count()
        .unwrap();
    assert_eq!(
        after_del_vec_count, initial_vec_count,
        "vector count should return to initial after delete"
    );

    // Verify metadata and vectors are in sync.
    let metadata = MetadataStore::open(&idx.join("metadata.db")).unwrap();
    assert_eq!(
        metadata.chunk_count().unwrap(),
        after_del_vec_count,
        "metadata chunk count should match vector count"
    );
}

#[tokio::test]
async fn cpp_header_language_is_consistent_after_index_and_update() {
    let (dir, provider, config, _) = indexed_repo(&[(
        "box.h",
        "template<class T> class Box { public: T value; };\n",
    )])
    .await;
    let metadata =
        MetadataStore::open_existing(&index_dir(dir.path()).join("metadata.db")).unwrap();
    assert_eq!(metadata.file_states().unwrap()[0].language, "cpp");
    let assert_chunk_language = |expected| {
        let chunks = metadata.get_chunks_by_file("box.h").unwrap();
        assert!(!chunks.is_empty());
        assert!(chunks.iter().all(|chunk| chunk.language == expected));
    };
    assert_chunk_language(Language::Cpp);
    fs::write(
        dir.path().join("box.h"),
        "template<class T> class Box { public: T updated; };\n",
    )
    .unwrap();
    let summary = update_repository(dir.path(), &provider, &config, "mock-model")
        .await
        .unwrap();
    assert_eq!(summary.files_modified, 1);
    assert_eq!(metadata.file_states().unwrap()[0].language, "cpp");
    assert!(!metadata.file_states().unwrap()[0].tree_has_error);
    assert_chunk_language(Language::Cpp);
    fs::write(dir.path().join("box.h"), "struct box { int value; };\n").unwrap();
    update_repository(dir.path(), &provider, &config, "mock-model")
        .await
        .unwrap();
    assert_eq!(metadata.file_states().unwrap()[0].language, "c");
    assert_chunk_language(Language::C);
}

#[test]
fn discovery_error_prefix_defers_deletions_for_affected_subtree() {
    let dir = TempDir::new().unwrap();
    fs::write(dir.path().join("keep.rs"), "pub fn keep() {}\n").unwrap();
    let mut discovery =
        crate::discovery::discover_files(dir.path(), &crate::config::IndexingConfig::default())
            .unwrap();
    discovery.error_prefixes.push("blocked".to_string());
    let mut stored = std::collections::HashMap::new();
    stored.insert(
        "keep.rs".to_string(),
        crate::storage::metadata::FileFingerprint {
            content_hash: content_hash("pub fn keep() {}\n"),
            file_stamp: None,
        },
    );
    stored.insert(
        "blocked/secret.rs".to_string(),
        crate::storage::metadata::FileFingerprint {
            content_hash: "abc".to_string(),
            file_stamp: None,
        },
    );
    stored.insert(
        "actually_deleted.rs".to_string(),
        crate::storage::metadata::FileFingerprint {
            content_hash: "def".to_string(),
            file_stamp: None,
        },
    );
    let classified = crate::indexing::freshness::classify_files(
        &discovery,
        &stored,
        dir.path(),
        crate::config::IndexingConfig::default().max_file_size_bytes,
        false,
        &CancellationToken::new(),
    )
    .unwrap();
    assert_eq!(classified.deleted, vec!["actually_deleted.rs".to_string()]);
}

#[cfg(unix)]
#[tokio::test]
async fn repair_refuses_to_certify_complete_when_dirty_file_is_unreadable() {
    use std::os::unix::fs::PermissionsExt;

    let (dir, provider, config, _) = indexed_repo(&[
        ("good.rs", "pub fn good() {}\n"),
        ("dirty.rs", "pub fn dirty() {}\n"),
    ])
    .await;
    let idx = index_dir(dir.path());
    let metadata = MetadataStore::open(&idx.join("metadata.db")).unwrap();
    // Simulate an interrupted update that left `dirty.rs` blanked and index incomplete.
    metadata
        .set_index_meta(crate::indexing::freshness::INDEX_COMPLETE_KEY, "0")
        .unwrap();
    metadata.set_file_hash("dirty.rs", "").unwrap();
    drop(metadata);

    let dirty_path = dir.path().join("dirty.rs");
    let orig_mode = fs::metadata(&dirty_path).unwrap().permissions().mode();
    fs::set_permissions(&dirty_path, fs::Permissions::from_mode(0o000)).unwrap();

    // Only assert if the current user cannot still read chmod 000 files (e.g. non-root).
    let unreadable = fs::read(&dirty_path).is_err();
    if unreadable {
        let err = update_repository(dir.path(), &provider, &config, "mock-model")
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("dirty.rs"),
            "expected error naming unreadable dirty file, got: {err:#}"
        );
        let metadata = MetadataStore::open_existing(&idx.join("metadata.db")).unwrap();
        assert_eq!(
            metadata
                .get_index_meta(crate::indexing::freshness::INDEX_COMPLETE_KEY)
                .unwrap()
                .as_deref(),
            Some("0"),
            "incomplete marker must stay 0 when dirty files remain unreadable"
        );
    }

    fs::set_permissions(&dirty_path, fs::Permissions::from_mode(orig_mode)).unwrap();
}
