//! Tests for the indexing pipeline orchestrator.

use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tempfile::TempDir;

use super::*;
use crate::CancellationToken;
use crate::config::VeraConfig;
use crate::embedding::test_helpers::MockProvider;
use crate::embedding::{EmbeddingError, EmbeddingProvider};
use crate::indexing::content_hash;
use crate::storage::bm25::Bm25Index;
use crate::storage::metadata::MetadataStore;
use crate::storage::vector::VectorStore;

fn default_config() -> VeraConfig {
    VeraConfig::default()
}

#[cfg(any(unix, windows))]
#[tokio::test]
async fn full_index_publishes_stamps_for_stable_reads() {
    let root = tempfile::tempdir().unwrap();
    fs::write(root.path().join("lib.rs"), "fn stable() {}\n").unwrap();
    fs::write(root.path().join("guide.rst"), "Guide\n=====\n").unwrap();
    std::thread::sleep(Duration::from_millis(3100));
    index_repository(
        root.path(),
        &MockProvider::new(8),
        &default_config(),
        "mock-model",
    )
    .await
    .unwrap();
    let metadata = MetadataStore::open(&index_dir(root.path()).join("metadata.db")).unwrap();
    let files = metadata.file_fingerprints().unwrap();
    assert!(files["lib.rs"].file_stamp.is_some());
    assert!(files["guide.rst"].file_stamp.is_some());
    assert_eq!(
        files["lib.rs"].content_hash,
        content_hash("fn stable() {}\n")
    );
}

/// Every chunk cites lines that exist in the file it names, whether a page
/// includes a changelog that is indexed anyway or a `.rst.inc` fragment.
#[tokio::test]
async fn rst_includes_are_cited_at_their_real_file_and_line() {
    let root = tempfile::tempdir().unwrap();
    let changelog = format!(
        "Changelog\n=========\n\n{}\nVersion 1.0\n-----------\n\nwalrus support\n",
        "- entry\n".repeat(40)
    );
    let files = [
        (
            "docs/changes.rst",
            "Changes\n=======\n\n.. toctree::\n\n   other\n\nSee :doc:`the\nguide </guide>`.\n\n.. include:: ../CHANGES.rst\n\nafter the include\n\n.. include:: note.rst.inc\n".to_string(),
        ),
        ("CHANGES.rst", changelog),
        ("docs/note.rst.inc", "narwhal fragment\n".to_string()),
    ];
    fs::create_dir(root.path().join("docs")).unwrap();
    for (path, content) in &files {
        fs::write(root.path().join(path), content).unwrap();
    }
    index_repository(
        root.path(),
        &MockProvider::new(8),
        &default_config(),
        "mock-model",
    )
    .await
    .unwrap();

    let metadata = MetadataStore::open(&index_dir(root.path()).join("metadata.db")).unwrap();
    let mut chunks = Vec::new();
    for (path, content) in &files {
        let in_file = metadata.get_chunks_by_file(path).unwrap();
        assert!(!in_file.is_empty(), "{path} is indexed");
        for chunk in &in_file {
            assert!(
                chunk.line_end as usize <= content.lines().count(),
                "{chunk:?}"
            );
        }
        chunks.extend(in_file);
    }
    let cited = |text: &str| {
        let hits: Vec<_> = chunks.iter().filter(|c| c.content.contains(text)).collect();
        assert_eq!(hits.len(), 1, "{text} is stored once");
        let offset = hits[0].content.lines().position(|l| l == text).unwrap();
        (
            hits[0].file_path.clone(),
            hits[0].line_start as usize + offset,
        )
    };
    assert_eq!(cited("walrus support"), ("CHANGES.rst".into(), 48));
    assert_eq!(cited("narwhal fragment"), ("docs/note.rst.inc".into(), 1));
    assert_eq!(cited("after the include"), ("docs/changes.rst".into(), 13));
}

/// Format 3 stored included text under the wrong file and line, and format 4
/// left C++, Lua, and Ruby definitions unnamed. Such an index is refused with the
/// command to run, while one without those languages stays usable and is upgraded
/// by the next update.
#[tokio::test]
async fn older_index_is_refused_only_when_it_holds_a_changed_language() {
    use super::super::freshness::{INDEX_FORMAT_VERSION, INDEX_FORMAT_VERSION_KEY};
    let config = default_config();
    let provider = MockProvider::new(8);
    let filters = crate::types::SearchFilters::default();
    let search = crate::retrieval::search_service::SearchContext::bm25_only();
    for (format, file, content, usable) in [
        ("3", "lib.rs", "fn walrus() {}\n", true),
        ("3", "guide.rst", "Guide\n=====\n\nwalrus\n", false),
        ("3", "pool.cc", "int Pool::walrus() { return 1; }\n", false),
        ("4", "lib.rs", "fn walrus() {}\n", true),
        ("4", "guide.rst", "Guide\n=====\n\nwalrus\n", true),
        ("4", "pool.cc", "int Pool::walrus() { return 1; }\n", false),
        ("4", "pool.lua", "function M.walrus() end\n", false),
        ("4", "pool.rb", "class Sea::Walrus\nend\n", false),
    ] {
        let root = tempfile::tempdir().unwrap();
        fs::write(root.path().join(file), content).unwrap();
        index_repository(root.path(), &provider, &config, "mock-model")
            .await
            .unwrap();
        let idx = index_dir(root.path());
        let store = MetadataStore::open(&idx.join("metadata.db")).unwrap();
        store
            .set_index_meta(INDEX_FORMAT_VERSION_KEY, format)
            .unwrap();
        let health = super::super::check_index_health(root.path());
        assert_eq!(health.is_ok(), usable, "{health:?}");

        let found = search
            .search(&idx, "walrus", None, &config, &filters, 5)
            .await;
        let updated =
            crate::indexing::update_repository(root.path(), &provider, &config, "mock-model").await;
        assert_eq!(super::super::usable_index_exists(root.path()), usable);
        if usable {
            assert_eq!(found.unwrap().0.len(), 1);
            updated.unwrap();
            assert_eq!(
                store
                    .get_index_meta(INDEX_FORMAT_VERSION_KEY)
                    .unwrap()
                    .as_deref(),
                Some(INDEX_FORMAT_VERSION)
            );
        } else {
            for error in [found.err().unwrap(), updated.err().unwrap()] {
                let error = error.to_string();
                assert!(error.contains("Run `vera index "), "{error}");
            }
            // `vera index` replaces it without `--replace`.
            index_repository_with_progress_and_cancellation_with_replace(
                root.path(),
                Some(&provider),
                &config,
                "mock-model",
                |_| {},
                &CancellationToken::new(),
                false,
            )
            .await
            .unwrap();
            assert!(super::super::usable_index_exists(root.path()));
        }
    }
}

#[derive(Clone)]
struct BlockingProvider {
    started: Arc<tokio::sync::Notify>,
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

/// Cancels the token mid-request and then fails, modelling a provider error
/// that completes at the same moment cancellation fires.
struct CancelThenFailProvider;

impl EmbeddingProvider for CancelThenFailProvider {
    async fn embed_batch(&self, _texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        Err(EmbeddingError::ApiError {
            status: 500,
            message: "provider exploded".to_string(),
        })
    }

    async fn embed_batch_cancellable(
        &self,
        texts: &[String],
        cancel: &tokio_util::sync::CancellationToken,
    ) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        cancel.cancel();
        self.embed_batch(texts).await
    }

    fn expected_dim(&self) -> Option<usize> {
        Some(8)
    }
}

#[derive(Clone)]
struct RecordingProvider {
    calls: Arc<Mutex<Vec<usize>>>,
    fail_on_call: Option<usize>,
    dim: usize,
}

impl RecordingProvider {
    fn new(dim: usize) -> Self {
        Self {
            calls: Arc::new(Mutex::new(Vec::new())),
            fail_on_call: None,
            dim,
        }
    }

    fn failing_on_call(dim: usize, call: usize) -> Self {
        Self {
            calls: Arc::new(Mutex::new(Vec::new())),
            fail_on_call: Some(call),
            dim,
        }
    }

    fn call_lengths(&self) -> Vec<usize> {
        self.calls.lock().unwrap().clone()
    }
}

impl EmbeddingProvider for RecordingProvider {
    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        let call = {
            let mut calls = self.calls.lock().unwrap();
            calls.push(texts.len());
            calls.len()
        };
        if self.fail_on_call == Some(call) {
            return Err(EmbeddingError::ApiError {
                // Keep this failure permanent now that transient batches requeue.
                status: 400,
                message: "recording provider failed".to_string(),
            });
        }
        Ok(texts.iter().map(|_| vec![0.5; self.dim]).collect())
    }

    fn expected_dim(&self) -> Option<usize> {
        Some(self.dim)
    }
}

fn write_window_corpus(dir: &Path, file_count: usize) {
    for index in 0..file_count {
        fs::write(
            dir.join(format!("file_{index:02}.rs")),
            format!("fn item_{index}() {{}}\n"),
        )
        .unwrap();
    }
}

fn index_fingerprint(idx_dir: &Path) -> Vec<(String, String)> {
    let store = MetadataStore::open(&idx_dir.join(METADATA_DB)).unwrap();
    let mut fingerprint = Vec::new();
    for file_path in store.indexed_files().unwrap() {
        let hash = store.get_file_hash(&file_path).unwrap().unwrap();
        for chunk in store.get_chunks_by_file(&file_path).unwrap() {
            fingerprint.push((chunk.id, hash.clone()));
        }
    }
    fingerprint
}

#[tokio::test]
async fn reindexing_an_emptied_repo_removes_the_old_index() {
    let dir = TempDir::new().unwrap();
    write_window_corpus(dir.path(), 1);
    let config = default_config();
    let provider = RecordingProvider::new(8);
    index_repository(dir.path(), &provider, &config, "mock-model")
        .await
        .unwrap();
    let idx = index_dir(dir.path());
    assert!(idx.exists());

    fs::remove_file(dir.path().join("file_00.rs")).unwrap();
    let summary = index_repository(dir.path(), &provider, &config, "mock-model")
        .await
        .unwrap();
    assert_eq!(summary.files_parsed, 0);
    assert!(!idx.exists());
}

#[tokio::test]
async fn full_text_only_build_and_mode_conversion() {
    let dir = TempDir::new().unwrap();
    write_window_corpus(dir.path(), 5);
    let config = default_config();
    let provider = RecordingProvider::new(8);
    let idx = index_dir(dir.path());
    assert!(!is_full_text_only(&idx).unwrap());

    // Exercise replacement in both directions through the same staged pipeline.
    index_repository(dir.path(), &provider, &config, "mock-model")
        .await
        .unwrap();
    assert!(!is_full_text_only(&idx).unwrap());
    let events = Mutex::new(Vec::new());
    let summary = index_repository_with_progress_and_cancellation_with_window_target(
        dir.path(),
        None::<&RecordingProvider>,
        &config,
        "unused-model",
        |event| events.lock().unwrap().push(event),
        &CancellationToken::new(),
        2,
    )
    .await
    .unwrap();
    assert!(summary.chunks_created >= 5);
    assert_eq!(summary.embeddings_generated, 0);
    assert_eq!(summary.embedding_requests, 0);
    assert!(
        events
            .lock()
            .unwrap()
            .iter()
            .any(|event| matches!(event, IndexProgress::EmbeddingDone { count: 0 }))
    );
    assert!(is_full_text_only(&idx).unwrap());
    let store = MetadataStore::open_existing(&idx.join(METADATA_DB)).unwrap();
    assert_eq!(
        store.get_index_meta(INDEX_MODE_KEY).unwrap().as_deref(),
        Some(FULL_TEXT_ONLY_MODE)
    );
    for key in ["model_name", "document_prefix", "embedding_dim"] {
        assert_eq!(store.get_index_meta(key).unwrap(), None);
    }
    assert!(!idx.join(VECTOR_DB).exists());
    assert!(!sibling_index_dir(&idx, INDEX_RESUME_SUFFIX).exists());
    drop(store);
    let context = crate::retrieval::search_service::SearchContext::bm25_only();
    let (results, timings) = context
        .search(
            &idx,
            "item_0",
            None,
            &config,
            &crate::types::SearchFilters::default(),
            5,
        )
        .await
        .unwrap();
    assert!(!results.is_empty());
    assert!(timings.semantic_fallback.is_none());

    index_repository(dir.path(), &provider, &config, "mock-model")
        .await
        .unwrap();
    assert!(!is_full_text_only(&idx).unwrap());
    assert!(idx.join(VECTOR_DB).exists());
}

#[tokio::test]
async fn full_index_embeds_bounded_windows_and_preserves_order() {
    let windowed_dir = TempDir::new().unwrap();
    let single_window_dir = TempDir::new().unwrap();
    write_window_corpus(windowed_dir.path(), 9);
    write_window_corpus(single_window_dir.path(), 9);

    let config = default_config();
    let windowed_provider = RecordingProvider::new(8);
    let events = Arc::new(Mutex::new(Vec::new()));
    let events_ref = events.clone();
    let windowed_summary = index_repository_with_progress_and_cancellation_with_window_target(
        windowed_dir.path(),
        Some(&windowed_provider),
        &config,
        "mock-model",
        move |event| events_ref.lock().unwrap().push(event),
        &CancellationToken::new(),
        2,
    )
    .await
    .unwrap();

    let single_window_provider = RecordingProvider::new(8);
    index_repository_with_progress_and_cancellation_with_window_target(
        single_window_dir.path(),
        Some(&single_window_provider),
        &config,
        "mock-model",
        |_| {},
        &CancellationToken::new(),
        1000,
    )
    .await
    .unwrap();

    let windowed_calls = windowed_provider.call_lengths();
    assert!(windowed_calls.len() >= 3, "expected at least three windows");
    assert!(windowed_calls.iter().all(|size| *size <= 2));
    assert_eq!(
        index_fingerprint(&index_dir(windowed_dir.path())),
        index_fingerprint(&index_dir(single_window_dir.path()))
    );

    let events = events.lock().unwrap().clone();
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, IndexProgress::ParsingDone { .. }))
            .count(),
        1
    );
    let parsing_done = events
        .iter()
        .find_map(|event| match event {
            IndexProgress::ParsingDone { chunk_count } => Some(*chunk_count),
            _ => None,
        })
        .unwrap();
    assert_eq!(parsing_done, windowed_summary.chunks_created);

    // Honest-denominator contract (strengthened from the legacy lenient
    // `previous_total >=` assertion): growing per-window totals must never be
    // presented as a fixed denominator. The renderer interprets events via
    // `HonestProgressTracker`: before `ParsingDone` the embed indicator is
    // indeterminate (no percentage/total), after it switches to a fixed total.
    use crate::indexing::progress::{EmbedDisplay, HonestProgressTracker};

    let mut tracker = HonestProgressTracker::new();
    let mut parsing_done_index: Option<usize> = None;
    let mut fixed_total: Option<usize> = None;
    let mut seen_indeterminate = false;
    let mut seen_determinate = false;
    let mut last_done = 0usize;
    let mut last_fixed: Option<usize> = None;

    for (idx, event) in events.iter().enumerate() {
        if let IndexProgress::ParsingDone { chunk_count } = event {
            parsing_done_index = Some(idx);
            fixed_total = Some(*chunk_count);
        }
        if let Some(display) = tracker.handle(event) {
            match display {
                EmbedDisplay::Indeterminate { done } => {
                    assert!(
                        parsing_done_index.is_none(),
                        "indeterminate display must occur before ParsingDone (event {idx})"
                    );
                    assert!(
                        done >= last_done,
                        "done must be monotonic: {done} < {last_done}"
                    );
                    assert!(
                        !display.shows_percentage(),
                        "indeterminate must not show percentage"
                    );
                    seen_indeterminate = true;
                    last_done = done;
                }
                EmbedDisplay::Determinate { done, total } => {
                    assert!(
                        parsing_done_index.is_some(),
                        "determinate display only after ParsingDone (event {idx})"
                    );
                    assert_eq!(
                        total,
                        fixed_total.unwrap(),
                        "fixed total must equal ParsingDone chunk_count and never be restated"
                    );
                    if let Some(prev) = last_fixed {
                        assert_eq!(
                            prev, total,
                            "fixed total must never be restated at a different value"
                        );
                    }
                    last_fixed = Some(total);
                    assert!(
                        done >= last_done,
                        "done must be monotonic after ParsingDone"
                    );
                    assert!(
                        display.shows_percentage(),
                        "determinate must show percentage"
                    );
                    assert!(
                        display.message().contains(&format!("{done}/{total}")),
                        "determinate message must contain done/total"
                    );
                    seen_determinate = true;
                    last_done = done;
                }
                EmbedDisplay::Done { count } => {
                    assert_eq!(count, windowed_summary.chunks_created);
                    assert_eq!(count, windowed_summary.embeddings_generated);
                }
            }
        }
    }

    // Structural overlap: at least one embedding must start while parsing is
    // still in progress (windowed pipeline parses one window ahead).
    assert!(
        seen_indeterminate,
        "windowed pipeline must overlap parse/embed/store: at least one EmbeddingProgress while parsing still in progress"
    );
    assert!(
        seen_determinate,
        "must switch to fixed total after ParsingDone"
    );
    assert_eq!(fixed_total.unwrap(), windowed_summary.chunks_created);
    assert_eq!(last_done, windowed_summary.embeddings_generated);
}

#[tokio::test]
async fn failed_window_keeps_live_index_and_cleans_staging() {
    let dir = TempDir::new().unwrap();
    write_window_corpus(dir.path(), 6);
    let idx_dir = index_dir(dir.path());
    fs::create_dir_all(&idx_dir).unwrap();
    fs::write(idx_dir.join("sentinel"), "previous index").unwrap();

    let provider = RecordingProvider::failing_on_call(8, 2);
    let error = index_repository_with_progress_and_cancellation_with_window_target(
        dir.path(),
        Some(&provider),
        &default_config(),
        "mock-model",
        |_| {},
        &CancellationToken::new(),
        2,
    )
    .await
    .unwrap_err();

    assert!(error.to_string().contains("embedding generation failed"));
    assert_eq!(
        fs::read_to_string(idx_dir.join("sentinel")).unwrap(),
        "previous index"
    );
    assert!(!sibling_index_dir(&idx_dir, "build").exists());
    assert!(!sibling_index_dir(&idx_dir, "old").exists());
}

#[test]
fn stale_staging_and_old_index_are_recovered_on_startup() {
    let dir = TempDir::new().unwrap();
    let idx_dir = index_dir(dir.path());
    let old_dir = sibling_index_dir(&idx_dir, "old");
    let build_dir = sibling_index_dir(&idx_dir, "build");
    fs::create_dir_all(&old_dir).unwrap();
    fs::create_dir_all(&build_dir).unwrap();
    fs::write(old_dir.join("sentinel"), "previous index").unwrap();
    fs::write(build_dir.join("stale"), "discard me").unwrap();

    recover_index_directories(&idx_dir).unwrap();

    assert_eq!(
        fs::read_to_string(idx_dir.join("sentinel")).unwrap(),
        "previous index"
    );
    assert!(!old_dir.exists());
    assert!(!build_dir.exists());
}

#[tokio::test]
async fn index_without_replace_refuses_usable_index_and_allows_explicit_replace() {
    let dir = TempDir::new().unwrap();
    fs::write(dir.path().join("lib.rs"), "pub fn original_symbol() {}\n").unwrap();

    let provider = MockProvider::new(8);
    index_repository(dir.path(), &provider, &default_config(), "mock-model")
        .await
        .unwrap();

    let idx_dir = index_dir(dir.path());
    fs::write(idx_dir.join("sentinel"), "previous index").unwrap();

    let error = index_repository_with_progress_and_cancellation_with_replace(
        dir.path(),
        Some(&provider),
        &default_config(),
        "mock-model",
        |_| {},
        &CancellationToken::new(),
        false,
    )
    .await
    .unwrap_err();
    assert!(error.to_string().contains("index already exists"));
    assert!(error.to_string().contains("--replace"));
    assert_eq!(
        fs::read_to_string(idx_dir.join("sentinel")).unwrap(),
        "previous index"
    );

    index_repository_with_progress_and_cancellation_with_replace(
        dir.path(),
        Some(&provider),
        &default_config(),
        "mock-model",
        |_| {},
        &CancellationToken::new(),
        true,
    )
    .await
    .unwrap();
    assert!(!idx_dir.join("sentinel").exists());
}

#[tokio::test]
async fn index_without_replace_rebuilds_stray_incomplete_and_old_format_indexes() {
    let provider = MockProvider::new(8);

    // Stray `.vera/` directory without index databases.
    let stray = TempDir::new().unwrap();
    fs::write(stray.path().join("lib.rs"), "pub fn rebuilt() {}\n").unwrap();
    let stray_idx = index_dir(stray.path());
    fs::create_dir_all(&stray_idx).unwrap();
    fs::write(stray_idx.join("stray"), "not an index").unwrap();
    index_repository_with_progress_and_cancellation_with_replace(
        stray.path(),
        Some(&provider),
        &default_config(),
        "mock-model",
        |_| {},
        &CancellationToken::new(),
        false,
    )
    .await
    .unwrap();
    assert!(!stray_idx.join("stray").exists());
    assert!(super::super::usable_index_exists(stray.path()));

    // Interrupted update (`index_complete = "0"`).
    let incomplete = TempDir::new().unwrap();
    fs::write(incomplete.path().join("lib.rs"), "pub fn repaired() {}\n").unwrap();
    index_repository(
        incomplete.path(),
        &provider,
        &default_config(),
        "mock-model",
    )
    .await
    .unwrap();
    let incomplete_idx = index_dir(incomplete.path());
    let store = MetadataStore::open(&incomplete_idx.join("metadata.db")).unwrap();
    store
        .set_index_meta(super::super::freshness::INDEX_COMPLETE_KEY, "0")
        .unwrap();
    drop(store);
    assert!(!super::super::usable_index_exists(incomplete.path()));
    index_repository_with_progress_and_cancellation_with_replace(
        incomplete.path(),
        Some(&provider),
        &default_config(),
        "mock-model",
        |_| {},
        &CancellationToken::new(),
        false,
    )
    .await
    .unwrap();
    assert!(super::super::usable_index_exists(incomplete.path()));

    // Older format version (`index_format_version = "1"`).
    let legacy = TempDir::new().unwrap();
    fs::write(legacy.path().join("lib.rs"), "pub fn upgraded() {}\n").unwrap();
    index_repository(legacy.path(), &provider, &default_config(), "mock-model")
        .await
        .unwrap();
    let legacy_idx = index_dir(legacy.path());
    let store = MetadataStore::open(&legacy_idx.join("metadata.db")).unwrap();
    store
        .set_index_meta(super::super::freshness::INDEX_FORMAT_VERSION_KEY, "1")
        .unwrap();
    drop(store);
    assert!(!super::super::usable_index_exists(legacy.path()));
    index_repository_with_progress_and_cancellation_with_replace(
        legacy.path(),
        Some(&provider),
        &default_config(),
        "mock-model",
        |_| {},
        &CancellationToken::new(),
        false,
    )
    .await
    .unwrap();
    assert!(super::super::usable_index_exists(legacy.path()));

    // Corrupt `bm25/meta.json`.
    let corrupt_bm25 = TempDir::new().unwrap();
    fs::write(
        corrupt_bm25.path().join("lib.rs"),
        "pub fn rebuilt_bm25() {}\n",
    )
    .unwrap();
    index_repository(
        corrupt_bm25.path(),
        &provider,
        &default_config(),
        "mock-model",
    )
    .await
    .unwrap();
    let corrupt_idx = index_dir(corrupt_bm25.path());
    fs::write(corrupt_idx.join("bm25/meta.json"), "corrupt").unwrap();
    assert!(!super::super::usable_index_exists(corrupt_bm25.path()));
    index_repository_with_progress_and_cancellation_with_replace(
        corrupt_bm25.path(),
        Some(&provider),
        &default_config(),
        "mock-model",
        |_| {},
        &CancellationToken::new(),
        false,
    )
    .await
    .unwrap();
    assert!(super::super::usable_index_exists(corrupt_bm25.path()));

    // Missing Tantivy segment file with intact `meta.json`.
    let missing_segment = TempDir::new().unwrap();
    fs::write(
        missing_segment.path().join("lib.rs"),
        "pub fn rebuilt_segment() {}\n",
    )
    .unwrap();
    index_repository(
        missing_segment.path(),
        &provider,
        &default_config(),
        "mock-model",
    )
    .await
    .unwrap();
    let bm25_dir = index_dir(missing_segment.path()).join("bm25");
    let segment_file = fs::read_dir(&bm25_dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| path.extension().is_some_and(|ext| ext == "term"))
        .expect("bm25 index should contain a .term segment file");
    fs::remove_file(segment_file).unwrap();
    assert!(!super::super::usable_index_exists(missing_segment.path()));
    index_repository_with_progress_and_cancellation_with_replace(
        missing_segment.path(),
        Some(&provider),
        &default_config(),
        "mock-model",
        |_| {},
        &CancellationToken::new(),
        false,
    )
    .await
    .unwrap();
    assert!(super::super::usable_index_exists(missing_segment.path()));
}

#[tokio::test]
async fn index_without_replace_recovers_old_index_and_refuses_overwrite() {
    let dir = TempDir::new().unwrap();
    fs::write(dir.path().join("lib.rs"), "pub fn preserved() {}\n").unwrap();

    let provider = MockProvider::new(8);
    index_repository(dir.path(), &provider, &default_config(), "mock-model")
        .await
        .unwrap();

    let idx_dir = index_dir(dir.path());
    let old_dir = sibling_index_dir(&idx_dir, "old");
    fs::write(idx_dir.join("sentinel"), "recoverable index").unwrap();
    fs::rename(&idx_dir, &old_dir).unwrap();
    assert!(super::super::usable_index_exists(dir.path()));

    let error = index_repository_with_progress_and_cancellation_with_replace(
        dir.path(),
        Some(&provider),
        &default_config(),
        "mock-model",
        |_| {},
        &CancellationToken::new(),
        false,
    )
    .await
    .unwrap_err();

    assert!(error.to_string().contains("--replace"));
    assert!(!old_dir.exists());
    assert_eq!(
        fs::read_to_string(idx_dir.join("sentinel")).unwrap(),
        "recoverable index"
    );
}

#[tokio::test]
async fn index_simple_repo() {
    let dir = TempDir::new().unwrap();
    fs::write(
        dir.path().join("main.rs"),
        "fn main() {\n    println!(\"hello\");\n}\n",
    )
    .unwrap();
    fs::write(dir.path().join("lib.py"), "def greet():\n    print('hi')\n").unwrap();

    let provider = MockProvider::new(8);
    let config = default_config();
    let summary =
        index_repository_with_progress(dir.path(), &provider, &config, "mock-model", |_| {})
            .await
            .unwrap();

    assert_eq!(summary.files_parsed, 2);
    assert!(summary.chunks_created > 0);
    assert_eq!(summary.chunks_created, summary.embeddings_generated);
    assert_eq!(summary.binary_skipped, 0);
    assert_eq!(summary.error_skipped, 0);
    assert!(summary.elapsed_secs >= 0.0);

    // Verify index artifacts exist on disk.
    let idx = index_dir(dir.path());
    assert!(idx.join("metadata.db").exists());
    assert!(idx.join("vectors.db").exists());
    assert!(idx.join("bm25").exists());
}

#[tokio::test]
async fn pre_cancelled_index_stops_before_creating_artifacts() {
    let dir = TempDir::new().unwrap();
    fs::write(dir.path().join("main.rs"), "fn main() {}\n").unwrap();

    let provider = MockProvider::new(8);
    let config = default_config();
    let cancellation = CancellationToken::new();
    cancellation.cancel();

    let error = super::index_repository_with_progress_and_cancellation(
        dir.path(),
        Some(&provider),
        &config,
        "mock-model",
        |_| {},
        &cancellation,
    )
    .await
    .unwrap_err();

    assert!(error.to_string().contains("operation cancelled"));
    assert!(!index_dir(dir.path()).exists());
}

#[tokio::test]
async fn cancellation_stops_an_in_flight_embedding_request() {
    let dir = TempDir::new().unwrap();
    fs::write(dir.path().join("main.rs"), "fn main() {}\n").unwrap();
    let started = Arc::new(tokio::sync::Notify::new());
    let provider = BlockingProvider {
        started: started.clone(),
    };
    let config = default_config();
    let cancellation = CancellationToken::new();
    let task_cancellation = cancellation.clone();
    let path = dir.path().to_path_buf();

    let task = tokio::spawn(async move {
        super::index_repository_with_progress_and_cancellation(
            &path,
            Some(&provider),
            &config,
            "mock-model",
            |_| {},
            &task_cancellation,
        )
        .await
    });
    started.notified().await;
    cancellation.cancel();

    let error = tokio::time::timeout(Duration::from_millis(250), task)
        .await
        .expect("cancellation must stop the active embedding request")
        .unwrap()
        .unwrap_err();
    assert!(error.to_string().contains("cancel"));
    assert!(!dir.path().join(".vera").exists());
}

#[tokio::test]
async fn cancellation_after_embedding_does_not_publish_index_artifacts() {
    let dir = TempDir::new().unwrap();
    fs::write(dir.path().join("main.rs"), "fn main() {}\n").unwrap();
    let provider = MockProvider::new(8);
    let config = default_config();
    let cancellation = CancellationToken::new();
    let progress_cancellation = cancellation.clone();

    let error = super::index_repository_with_progress_and_cancellation(
        dir.path(),
        Some(&provider),
        &config,
        "mock-model",
        move |event| {
            if matches!(event, IndexProgress::EmbeddingDone { .. }) {
                progress_cancellation.cancel();
            }
        },
        &cancellation,
    )
    .await
    .unwrap_err();

    assert!(error.to_string().contains("operation cancelled"));
    assert!(!dir.path().join(".vera").exists());
}

#[tokio::test]
async fn provider_error_wins_over_simultaneous_cancellation() {
    let dir = TempDir::new().unwrap();
    fs::write(dir.path().join("main.rs"), "fn main() {}\n").unwrap();
    let config = default_config();

    let error = super::index_repository_with_progress_and_cancellation(
        dir.path(),
        Some(&CancelThenFailProvider),
        &config,
        "mock-model",
        |_| {},
        &CancellationToken::new(),
    )
    .await
    .unwrap_err();

    assert!(
        error.to_string().contains("embedding generation failed"),
        "provider error should win over the simultaneous cancellation: {error}"
    );
}

#[tokio::test]
async fn index_invalid_path() {
    let provider = MockProvider::new(8);
    let config = default_config();
    let result = index_repository(
        Path::new("/nonexistent/path/xyz"),
        &provider,
        &config,
        "mock-model",
    )
    .await;

    assert!(result.is_err());
    let err = result.unwrap_err().to_string();
    assert!(
        err.contains("does not exist"),
        "error should mention path does not exist: {err}"
    );
}

#[tokio::test]
async fn index_file_not_directory() {
    let dir = TempDir::new().unwrap();
    let file = dir.path().join("file.txt");
    fs::write(&file, "content").unwrap();

    let provider = MockProvider::new(8);
    let config = default_config();
    let result = index_repository(&file, &provider, &config, "mock-model").await;

    assert!(result.is_err());
    let err = result.unwrap_err().to_string();
    assert!(
        err.contains("not a directory"),
        "error should mention not a directory: {err}"
    );
}

#[tokio::test]
async fn index_empty_repo() {
    let dir = TempDir::new().unwrap();

    let provider = MockProvider::new(8);
    let config = default_config();
    let summary = index_repository(dir.path(), &provider, &config, "mock-model")
        .await
        .unwrap();

    assert_eq!(summary.files_parsed, 0);
    assert_eq!(summary.chunks_created, 0);
    assert_eq!(summary.embeddings_generated, 0);
}

#[tokio::test]
async fn index_skips_binary_files() {
    let dir = TempDir::new().unwrap();
    fs::write(dir.path().join("main.rs"), "fn main() {}").unwrap();
    fs::write(dir.path().join("image.png"), "not real png data").unwrap();
    // File with null bytes (binary content).
    fs::write(dir.path().join("data.dat"), b"some\x00binary").unwrap();

    let provider = MockProvider::new(8);
    let config = default_config();
    let summary = index_repository(dir.path(), &provider, &config, "mock-model")
        .await
        .unwrap();

    assert_eq!(summary.files_parsed, 1);
    assert!(summary.binary_skipped >= 1);
}

#[tokio::test]
async fn index_stores_correct_metadata() {
    let dir = TempDir::new().unwrap();
    fs::write(
        dir.path().join("hello.rs"),
        "fn hello() {\n    println!(\"world\");\n}\n",
    )
    .unwrap();

    let provider = MockProvider::new(8);
    let config = default_config();
    let summary = index_repository(dir.path(), &provider, &config, "mock-model")
        .await
        .unwrap();

    assert!(summary.chunks_created > 0);

    // Verify metadata store contents.
    let idx = index_dir(&dir.path().canonicalize().unwrap());
    let store = MetadataStore::open(&idx.join("metadata.db")).unwrap();
    assert_eq!(store.chunk_count().unwrap(), summary.chunks_created as u64);

    // Verify vector store contents.
    let vstore = VectorStore::open(&idx.join("vectors.db"), 8).unwrap();
    assert_eq!(vstore.count().unwrap(), summary.embeddings_generated as u64);
}

#[tokio::test]
async fn index_stores_type_relations() {
    let dir = TempDir::new().unwrap();
    fs::write(
        dir.path().join("types.ts"),
        "interface Loader {}\nclass Repo implements Loader {\n  run() {}\n}\n",
    )
    .unwrap();

    let provider = MockProvider::new(8);
    let config = default_config();
    index_repository(dir.path(), &provider, &config, "mock-model")
        .await
        .unwrap();

    let idx = index_dir(&dir.path().canonicalize().unwrap());
    let store = MetadataStore::open(&idx.join("metadata.db")).unwrap();
    let relations = store.find_type_relations("Loader").unwrap();
    assert_eq!(relations.len(), 1);
    assert_eq!(relations[0].owner, "Repo");
    assert_eq!(relations[0].file_path, "types.ts");
}

#[tokio::test]
async fn reindex_with_different_embedding_dim_recreates_vector_store() {
    let dir = TempDir::new().unwrap();
    fs::write(dir.path().join("main.rs"), "fn main() {}").unwrap();

    let config = default_config();

    let first_provider = MockProvider::new(8);
    index_repository(dir.path(), &first_provider, &config, "mock-model-8")
        .await
        .unwrap();

    let second_provider = MockProvider::new(4);
    let summary = index_repository(dir.path(), &second_provider, &config, "mock-model-4")
        .await
        .unwrap();

    assert!(summary.embeddings_generated > 0);

    let idx = index_dir(&dir.path().canonicalize().unwrap());
    let vstore = VectorStore::open(&idx.join("vectors.db"), 4).unwrap();
    assert_eq!(vstore.count().unwrap(), summary.embeddings_generated as u64);
}

#[tokio::test]
async fn index_stores_bm25_index() {
    let dir = TempDir::new().unwrap();
    fs::write(
        dir.path().join("app.py"),
        "def authenticate_user(username, password):\n    return True\n",
    )
    .unwrap();

    let provider = MockProvider::new(8);
    let config = default_config();
    let _summary = index_repository(dir.path(), &provider, &config, "mock-model")
        .await
        .unwrap();

    // Verify BM25 index can be searched.
    let idx = index_dir(&dir.path().canonicalize().unwrap());
    let bm25 = Bm25Index::open(&idx.join("bm25")).unwrap();
    let results = bm25.search("authenticate", 10).unwrap();
    assert!(
        !results.is_empty(),
        "BM25 should find 'authenticate' keyword"
    );
}

#[tokio::test]
async fn index_summary_reports_parse_errors() {
    let dir = TempDir::new().unwrap();
    fs::write(dir.path().join("good.rs"), "fn good() {}").unwrap();

    let provider = MockProvider::new(8);
    let config = default_config();
    let summary = index_repository(dir.path(), &provider, &config, "mock-model")
        .await
        .unwrap();

    // No errors expected for a simple valid file.
    assert!(summary.parse_errors.is_empty());
    assert_eq!(summary.files_parsed, 1);
}

#[tokio::test]
async fn index_persists_tree_sitter_health() {
    let dir = TempDir::new().unwrap();
    fs::write(
        dir.path().join("broken.rs"),
        "fn broken( {\n    let x = ;\n}\n",
    )
    .unwrap();

    let provider = MockProvider::new(8);
    let config = default_config();
    let summary = index_repository(dir.path(), &provider, &config, "mock-model")
        .await
        .unwrap();

    assert_eq!(summary.files_with_tree_sitter_errors, 1);

    let idx = index_dir(&dir.path().canonicalize().unwrap());
    let store = MetadataStore::open(&idx.join("metadata.db")).unwrap();
    let states = store.file_states().unwrap();
    assert_eq!(states.len(), 1);
    assert!(states[0].tree_has_error);

    let stats = crate::stats::collect_stats(dir.path()).unwrap();
    assert_eq!(stats.index_health.files_with_tree_sitter_errors, 1);
}

#[tokio::test]
async fn index_handles_mixed_languages() {
    let dir = TempDir::new().unwrap();
    fs::write(dir.path().join("main.rs"), "fn main() {}").unwrap();
    fs::write(dir.path().join("app.py"), "def run(): pass").unwrap();
    fs::write(dir.path().join("index.ts"), "function hello() {}").unwrap();
    fs::write(
        dir.path().join("config.toml"),
        "[package]\nname = \"test\"\n",
    )
    .unwrap();

    let provider = MockProvider::new(8);
    let config = default_config();
    let summary = index_repository(dir.path(), &provider, &config, "mock-model")
        .await
        .unwrap();

    assert_eq!(summary.files_parsed, 4);
    assert!(summary.chunks_created >= 4);
    assert_eq!(summary.chunks_created, summary.embeddings_generated);
}

#[tokio::test]
async fn index_permission_error_continues() {
    let dir = TempDir::new().unwrap();
    fs::write(dir.path().join("good.rs"), "fn good() {}").unwrap();
    let unreadable = dir.path().join("secret.py");
    fs::write(&unreadable, "def secret(): pass").unwrap();

    // Make file unreadable.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&unreadable, fs::Permissions::from_mode(0o000)).unwrap();
    }

    let provider = MockProvider::new(8);
    let config = default_config();
    let summary = index_repository(dir.path(), &provider, &config, "mock-model")
        .await
        .unwrap();

    // Should still complete successfully (exit 0).
    assert!(summary.files_parsed >= 1);

    // Restore permissions for cleanup.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&unreadable, fs::Permissions::from_mode(0o644));
    }
}

/// Freshness keys, duplicated here because `freshness` keeps them private.
const INDEXING_CONFIG_META_KEY: &str = "indexing_config";
const INDEX_REFRESHED_AT_META_KEY: &str = "index_refreshed_at_unix_ms";

/// A completed windowed build publishes hashes and the freshness stamp, the
/// markers `detect_staleness` relies on to treat the index as current.
#[tokio::test]
async fn successful_index_publishes_hashes_and_freshness() {
    let dir = TempDir::new().unwrap();
    write_window_corpus(dir.path(), 3);

    let provider = MockProvider::new(8);
    index_repository(dir.path(), &provider, &default_config(), "mock-model")
        .await
        .unwrap();

    let store = MetadataStore::open(&index_dir(dir.path()).join(METADATA_DB)).unwrap();
    for file_path in store.indexed_files().unwrap() {
        assert!(
            store.get_file_hash(&file_path).unwrap().is_some(),
            "{file_path}: hash missing after a successful build"
        );
    }
    assert!(
        store
            .get_index_meta(INDEX_REFRESHED_AT_META_KEY)
            .unwrap()
            .is_some()
    );
    assert!(
        store
            .get_index_meta(INDEXING_CONFIG_META_KEY)
            .unwrap()
            .is_some()
    );
}

/// `vera doctor` must not call an index healthy when search cannot use it.
#[tokio::test]
async fn health_check_covers_vectors_and_interrupted_updates() {
    let root = tempfile::tempdir().unwrap();
    fs::write(root.path().join("lib.rs"), "fn stable() {}\n").unwrap();
    index_repository(
        root.path(),
        &MockProvider::new(8),
        &default_config(),
        "mock-model",
    )
    .await
    .unwrap();
    let check = || crate::indexing::check_index_health(root.path());
    check().unwrap();

    let dir = index_dir(root.path());
    let metadata = MetadataStore::open(&dir.join("metadata.db")).unwrap();
    metadata.set_index_meta("index_complete", "0").unwrap();
    assert!(check().unwrap_err().to_string().contains("vera update"));
    metadata.set_index_meta("index_complete", "1").unwrap();
    check().unwrap();

    let vectors = fs::read_dir(&dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| path.extension().is_some_and(|ext| ext == "f32"))
        .unwrap();
    fs::write(&vectors, [0u8; 3]).unwrap();
    assert!(check().unwrap_err().to_string().contains("--replace"));
    fs::remove_file(dir.join("vectors.db")).unwrap();
    assert!(check().unwrap_err().to_string().contains("--replace"));
}
