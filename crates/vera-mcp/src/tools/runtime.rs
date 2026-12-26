//! Process-lifetime search runtime, context cache, and repository watchers.
//!
//! Search, first-use auto-indexing, worktree seeding, and background file
//! watchers share a single Tokio runtime and cached embedding provider so
//! multi-repo MCP sessions never duplicate multi-gigabyte local models or
//! per-watcher thread pools.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use vera_core::config::{InferenceBackend, VeraConfig};
use vera_core::retrieval::search_service::SearchContext;

use crate::protocol::ToolCallResult;
use crate::watcher::WatchHandle;

/// Maximum number of simultaneously watched repositories in one MCP server.
const MAX_WATCHERS: usize = 8;

/// Default idle eviction timeout (seconds) for cached local inference sessions
/// (including the cross-encoder reranker). Set `VERA_MCP_IDLE_TIMEOUT_SECS=0`
/// to disable idle eviction.
const DEFAULT_IDLE_EVICT_SECS: u64 = 900;

/// Watcher handles ordered from least-recently-used (front) to most-recently-used (back).
static WATCHERS: OnceLock<Mutex<Vec<(PathBuf, WatchHandle)>>> = OnceLock::new();

/// Per-repository locks that serialize first-use auto-indexing and worktree seeding
/// across concurrent requests in the same process.
static AUTO_INDEX_LOCKS: OnceLock<Mutex<HashMap<PathBuf, Arc<Mutex<()>>>>> = OnceLock::new();

static SEARCH_CONTEXT: Mutex<Option<CachedSearchContext>> = Mutex::new(None);

static SEARCH_RUNTIME: OnceLock<Result<tokio::runtime::Runtime, String>> = OnceLock::new();

struct IdleReaper {
    stop: Arc<(Mutex<bool>, Condvar)>,
    thread: Option<std::thread::JoinHandle<()>>,
}

static IDLE_REAPER: Mutex<Option<IdleReaper>> = Mutex::new(None);

fn watchers() -> &'static Mutex<Vec<(PathBuf, WatchHandle)>> {
    WATCHERS.get_or_init(|| Mutex::new(Vec::new()))
}

fn auto_index_lock(canonical_root: &Path) -> Arc<Mutex<()>> {
    let locks = AUTO_INDEX_LOCKS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = locks.lock().unwrap_or_else(|e| e.into_inner());
    Arc::clone(
        guard
            .entry(canonical_root.to_path_buf())
            .or_insert_with(|| Arc::new(Mutex::new(()))),
    )
}

struct CachedSearchContext {
    key: String,
    context: Arc<SearchContext>,
    last_used: Instant,
    evictable: bool,
}

fn idle_evict_duration() -> Option<Duration> {
    let secs = match std::env::var("VERA_MCP_IDLE_TIMEOUT_SECS") {
        Ok(raw) => match raw.trim().parse::<u64>() {
            Ok(secs) => secs,
            Err(_) => {
                tracing::warn!(
                    value = %raw,
                    "Invalid VERA_MCP_IDLE_TIMEOUT_SECS; using default"
                );
                DEFAULT_IDLE_EVICT_SECS
            }
        },
        Err(_) => DEFAULT_IDLE_EVICT_SECS,
    };
    (secs > 0).then(|| Duration::from_secs(secs))
}

fn ensure_idle_reaper(timeout: Duration) {
    let mut guard = IDLE_REAPER.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_some() {
        return;
    }
    let stop = Arc::new((Mutex::new(false), Condvar::new()));
    let stop_worker = Arc::clone(&stop);
    let thread = std::thread::Builder::new()
        .name("vera-mcp-idle-reaper".to_string())
        .spawn(move || {
            let (lock, cvar) = &*stop_worker;
            let mut stopped = lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if *stopped {
                    break;
                }
                let (next, _) = cvar
                    .wait_timeout(stopped, timeout)
                    .unwrap_or_else(|e| e.into_inner());
                stopped = next;
                if *stopped {
                    break;
                }
                let evicted = {
                    let mut ctx = SEARCH_CONTEXT.lock().unwrap_or_else(|e| e.into_inner());
                    if ctx
                        .as_ref()
                        .is_some_and(|c| c.evictable && c.last_used.elapsed() >= timeout)
                    {
                        ctx.take()
                    } else {
                        None
                    }
                };
                // Drop local ONNX sessions outside the lock.
                if evicted.is_some() {
                    tracing::info!(
                        idle_secs = timeout.as_secs(),
                        "Evicted idle MCP local inference context"
                    );
                }
            }
        })
        .ok();
    if thread.is_some() {
        *guard = Some(IdleReaper { stop, thread });
    }
}

/// Stop all active repository watchers cleanly (cancelling in-flight updates
/// and joining their worker threads) and stop the idle reaper.
///
/// Called when the MCP server exits so background indexing workers never get
/// killed mid-publish.
pub fn shutdown_all_watchers() {
    let handles: Vec<WatchHandle> = {
        let mut guard = watchers().lock().unwrap_or_else(|e| e.into_inner());
        guard.drain(..).map(|(_, handle)| handle).collect()
    };
    // Drop outside the lock so worker joins cannot deadlock against callbacks.
    drop(handles);

    let reaper = {
        let mut guard = IDLE_REAPER.lock().unwrap_or_else(|e| e.into_inner());
        guard.take()
    };
    if let Some(mut reaper) = reaper {
        let (lock, cvar) = &*reaper.stop;
        *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
        cvar.notify_all();
        if let Some(thread) = reaper.thread.take() {
            let _ = thread.join();
        }
    }
}

pub(super) fn ensure_index_and_watcher(root: &Path) -> Result<PathBuf, ToolCallResult> {
    let canonical = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    let repo_lock = auto_index_lock(&canonical);
    let _repo_guard = repo_lock.lock().unwrap_or_else(|e| e.into_inner());

    let seeded_root = seed_worktree_index(root)?;
    let root = seeded_root.as_deref().unwrap_or(root);
    if !vera_core::indexing::index_exists(root) {
        if let Some(reason) = vera_core::indexing::broad_root_reason(root) {
            return Err(ToolCallResult::error(format!(
                "Refusing to auto-index {} because {reason}. Start the MCP server in a project directory, or run `vera index <dir>` to index a directory explicitly.",
                root.display()
            )));
        }
        auto_index_repository(root)?;
        if !vera_core::indexing::index_dir(root).exists() {
            return Err(ToolCallResult::error(
                vera_core::indexing::no_indexable_files_message(root),
            ));
        }
    }

    register_watcher(root);

    Ok(vera_core::indexing::index_dir(root))
}

fn auto_index_repository(root: &Path) -> Result<(), ToolCallResult> {
    let (backend, mut config) = vera_core::config::store::resolve_runtime_backend_and_config(None);
    let explicit_gpu_mem_limit_mb = config.embedding.gpu_mem_limit_mb;
    config.adjust_for_backend(backend);

    let rt = search_runtime()?;
    let context = cached_search_context(rt, &config, backend, explicit_gpu_mem_limit_mb)?;

    // Reuse the shared embedding provider when available so auto-indexing
    // does not load a second copy of a local model.
    let cancel = vera_core::CancellationToken::new();
    let result = if let (Some(provider), Some(model_name)) =
        (context.embedding_provider(), context.model_name())
    {
        rt.block_on(
            vera_core::indexing::pipeline::index_repository_with_progress_and_cancellation_with_replace(
                root,
                Some(provider),
                &config,
                model_name,
                |_| {},
                &cancel,
                false,
            ),
        )
    } else {
        // Surface the real provider construction error instead of silently falling back.
        let (provider, model_name) = rt
            .block_on(vera_core::embedding::create_dynamic_provider(
                &config, backend,
            ))
            .map_err(|e| {
                ToolCallResult::error(format!("Failed to create embedding provider: {e}"))
            })?;
        rt.block_on(
            vera_core::indexing::pipeline::index_repository_with_progress_and_cancellation_with_replace(
                root,
                Some(&provider),
                &config,
                &model_name,
                |_| {},
                &cancel,
                false,
            ),
        )
    };

    match result {
        Ok(_) => {
            crate::staleness::invalidate_repo(root);
            Ok(())
        }
        Err(_) if vera_core::indexing::index_exists(root) => {
            // Another process completed indexing concurrently while we waited.
            Ok(())
        }
        Err(e) => Err(ToolCallResult::error(format!("Auto-indexing failed: {e}"))),
    }
}

fn register_watcher(root: &Path) {
    let watcher_path = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    {
        let mut guard = watchers().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = guard.iter().position(|(path, _)| path == &watcher_path) {
            let entry = guard.remove(pos);
            guard.push(entry);
            return;
        }
    }

    let handle = match crate::watcher::start_watching(root) {
        Ok(handle) => handle,
        Err(e) => {
            tracing::warn!("failed to start file watcher: {e}");
            return;
        }
    };

    let evicted = {
        let mut guard = watchers().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = guard.iter().position(|(path, _)| path == &watcher_path) {
            let entry = guard.remove(pos);
            guard.push(entry);
            Some(handle)
        } else {
            let evicted = if guard.len() >= MAX_WATCHERS {
                let (evicted_path, handle) = guard.remove(0);
                tracing::info!(
                    path = %evicted_path.display(),
                    "Evicting least-recently-used file watcher at capacity"
                );
                Some(handle)
            } else {
                None
            };
            guard.push((watcher_path, handle));
            evicted
        }
    };
    // Drop any evicted or race-duplicate watcher handle outside the lock.
    drop(evicted);
}

/// Seed a linked git worktree from its indexed main checkout using the shared
/// runtime and embedding provider.
///
/// Only called for the primary server repository on auto-indexing tools
/// (`search_code`, `structural_search`, `find_references`) — never on read-only
/// tools or secondary `repo`/`repos` arguments.
pub(super) fn seed_worktree_index(root: &Path) -> Result<Option<PathBuf>, ToolCallResult> {
    let Some(seed) = vera_core::indexing::worktree::WorktreeSeed::prepare(root)
        .map_err(|error| ToolCallResult::error(format!("{error:#}")))?
    else {
        return Ok(None);
    };
    let (backend, mut config) = vera_core::config::store::resolve_runtime_backend_and_config(None);
    let explicit_gpu_mem_limit_mb = config.embedding.gpu_mem_limit_mb;
    config.adjust_for_backend(backend);
    let rt = search_runtime()?;

    let full_text_only = seed
        .is_full_text_only()
        .map_err(|error| ToolCallResult::error(format!("{error:#}")))?;

    let seeded = if full_text_only {
        rt.block_on(seed.update(None::<&vera_core::embedding::DynamicProvider>, &config, ""))
    } else {
        let context = cached_search_context(rt, &config, backend, explicit_gpu_mem_limit_mb)?;
        if let (Some(provider), Some(model_name)) =
            (context.embedding_provider(), context.model_name())
        {
            rt.block_on(seed.update(Some(provider), &config, model_name))
        } else {
            rt.block_on(seed.update_configured(&config, backend))
        }
    }
    .map_err(|error| ToolCallResult::error(format!("{error:#}")))?;

    eprintln!("{}", seeded.note());
    crate::staleness::invalidate_repo(&seeded.root);
    Ok(Some(seeded.root))
}

pub(crate) fn shared_runtime() -> Result<&'static tokio::runtime::Runtime, String> {
    SEARCH_RUNTIME
        .get_or_init(|| tokio::runtime::Runtime::new().map_err(|err| err.to_string()))
        .as_ref()
        .map_err(|err| format!("Failed to create runtime: {err}"))
}

pub(super) fn search_runtime() -> Result<&'static tokio::runtime::Runtime, ToolCallResult> {
    shared_runtime().map_err(ToolCallResult::error)
}

pub(crate) fn shared_search_context_for_watcher(
    config: &VeraConfig,
    backend: InferenceBackend,
    explicit_gpu_mem_limit_mb: u64,
) -> Result<Arc<SearchContext>, anyhow::Error> {
    let rt = shared_runtime().map_err(|err| anyhow::anyhow!(err))?;
    cached_search_context(rt, config, backend, explicit_gpu_mem_limit_mb)
        .map_err(|err| anyhow::anyhow!(err.content[0].text.clone()))
}

pub(super) fn cached_search_context(
    rt: &tokio::runtime::Runtime,
    config: &VeraConfig,
    backend: InferenceBackend,
    explicit_gpu_mem_limit_mb: u64,
) -> Result<Arc<SearchContext>, ToolCallResult> {
    let key = search_context_key(config, backend, explicit_gpu_mem_limit_mb)?;
    let evictable = !matches!(backend, InferenceBackend::Api);
    let context = cached_search_context_with(
        &SEARCH_CONTEXT,
        key,
        evictable,
        || Arc::new(rt.block_on(SearchContext::new(config, backend))),
        |ctx| ctx.embedding_provider().is_some(),
    );
    if evictable
        && context.embedding_provider().is_some()
        && let Some(timeout) = idle_evict_duration()
    {
        ensure_idle_reaper(timeout);
    }
    Ok(context)
}

fn cached_search_context_with(
    slot: &Mutex<Option<CachedSearchContext>>,
    key: String,
    evictable: bool,
    build: impl FnOnce() -> Arc<SearchContext>,
    should_cache: impl FnOnce(&SearchContext) -> bool,
) -> Arc<SearchContext> {
    let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());

    if let Some(cached) = guard.as_mut().filter(|cached| cached.key == key) {
        cached.last_used = Instant::now();
        return Arc::clone(&cached.context);
    }

    // Drop any previous context BEFORE constructing a replacement so two
    // local ONNX / GPU sessions never coexist in VRAM or RSS.
    *guard = None;

    let context = build();
    if should_cache(&context) {
        *guard = Some(CachedSearchContext {
            key,
            context: Arc::clone(&context),
            last_used: Instant::now(),
            evictable,
        });
    }
    context
}

/// Search context for full-text-only indexes. Kept apart from the embedding
/// context so a keyword index never loads a model and alternating between
/// index kinds does not rebuild either context.
pub(super) fn keyword_search_context() -> Arc<SearchContext> {
    static CONTEXT: OnceLock<Arc<SearchContext>> = OnceLock::new();
    Arc::clone(CONTEXT.get_or_init(|| Arc::new(SearchContext::bm25_only())))
}

fn search_context_key(
    config: &VeraConfig,
    backend: InferenceBackend,
    explicit_gpu_mem_limit_mb: u64,
) -> Result<String, ToolCallResult> {
    let mut normalized = config.clone();
    // Auto-probed VRAM limits (when saved config left `gpu_mem_limit_mb == 0`)
    // must not cause cache-key churn across calls as free VRAM fluctuates after
    // loading a model. Preserve explicit non-zero saved or env limits.
    if explicit_gpu_mem_limit_mb == 0 && std::env::var_os("VERA_GPU_MEM_LIMIT_MB").is_none() {
        normalized.embedding.gpu_mem_limit_mb = 0;
    } else if explicit_gpu_mem_limit_mb > 0 {
        normalized.embedding.gpu_mem_limit_mb = explicit_gpu_mem_limit_mb;
    }
    // `SearchContext` does not depend on indexing `batch_size`, and VRAM probing
    // can mutate it dynamically when free memory drops below 3072 MB.
    normalized.embedding.batch_size = 0;
    let config_json = serde_json::to_string(&normalized).map_err(|error| {
        ToolCallResult::error(format!("Failed to serialize search configuration: {error}"))
    })?;
    let env_fingerprint = match backend {
        InferenceBackend::Api => format!(
            "url={}|model={}|q={}|d={}",
            std::env::var("EMBEDDING_MODEL_BASE_URL").unwrap_or_default(),
            std::env::var("EMBEDDING_MODEL_ID").unwrap_or_default(),
            std::env::var("EMBEDDING_QUERY_PREFIX").unwrap_or_default(),
            std::env::var("EMBEDDING_DOCUMENT_PREFIX").unwrap_or_default(),
        ),
        InferenceBackend::OnnxJina(_) => format!(
            "model={}|rev={}|q={}|d={}",
            vera_core::local_models::configured_local_model_name(),
            std::env::var(vera_core::local_models::LOCAL_EMBEDDING_REVISION_ENV)
                .unwrap_or_default(),
            std::env::var(vera_core::local_models::LOCAL_EMBEDDING_QUERY_PREFIX_ENV)
                .or_else(|_| std::env::var("VERA_EMBEDDING_QUERY_PREFIX"))
                .unwrap_or_default(),
            std::env::var(vera_core::local_models::LOCAL_EMBEDDING_DOCUMENT_PREFIX_ENV)
                .unwrap_or_default(),
        ),
        InferenceBackend::PotionCode | InferenceBackend::BlinkCode => String::new(),
    };
    Ok(format!("{backend}|{env_fingerprint}|{config_json}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn cached_search_context_reuses_valid_context_and_drops_old_before_rebuild() {
        let slot = Mutex::new(None);
        let first = cached_search_context_with(
            &slot,
            "key-a".to_string(),
            false,
            || Arc::new(SearchContext::bm25_only()),
            |_| true,
        );
        let second = cached_search_context_with(
            &slot,
            "key-a".to_string(),
            false,
            || panic!("cache hit must not rebuild"),
            |_| true,
        );
        assert!(Arc::ptr_eq(&first, &second));

        // Drop our extra local refs except a weak pointer so we can prove the
        // old cached context is dropped BEFORE the replacement builder runs.
        let weak_first = Arc::downgrade(&first);
        drop(first);
        drop(second);
        assert!(weak_first.upgrade().is_some());

        let old_dropped_before_build = AtomicBool::new(false);
        let third = cached_search_context_with(
            &slot,
            "key-b".to_string(),
            false,
            || {
                old_dropped_before_build.store(weak_first.upgrade().is_none(), Ordering::SeqCst);
                Arc::new(SearchContext::bm25_only())
            },
            |_| true,
        );
        assert!(
            old_dropped_before_build.load(Ordering::SeqCst),
            "previous cached SearchContext must be dropped before building its replacement"
        );
        assert!(weak_first.upgrade().is_none());
        drop(third);
    }

    #[test]
    fn cached_search_context_does_not_permanently_cache_failed_provider_startup() {
        let slot = Mutex::new(None);
        let first = cached_search_context_with(
            &slot,
            "api-unconfigured".to_string(),
            false,
            || Arc::new(SearchContext::bm25_only()),
            |ctx| ctx.embedding_provider().is_some(),
        );
        let second = cached_search_context_with(
            &slot,
            "api-unconfigured".to_string(),
            false,
            || Arc::new(SearchContext::bm25_only()),
            |ctx| ctx.embedding_provider().is_some(),
        );
        assert!(
            !Arc::ptr_eq(&first, &second),
            "transient provider startup failure must not be cached across calls"
        );
    }

    #[test]
    fn search_context_key_ignores_auto_probed_gpu_mem_limit_drift() {
        if std::env::var_os("VERA_GPU_MEM_LIMIT_MB").is_some() {
            return;
        }
        let mut config_a = VeraConfig::default();
        config_a.embedding.gpu_mem_limit_mb = 4096;
        let mut config_b = VeraConfig::default();
        config_b.embedding.gpu_mem_limit_mb = 2800;

        let key_a = search_context_key(
            &config_a,
            InferenceBackend::OnnxJina(vera_core::config::OnnxExecutionProvider::Cpu),
            0,
        )
        .unwrap();
        let key_b = search_context_key(
            &config_b,
            InferenceBackend::OnnxJina(vera_core::config::OnnxExecutionProvider::Cpu),
            0,
        )
        .unwrap();
        assert_eq!(key_a, key_b);

        // Explicit non-zero configured limits stay distinct in the cache key.
        let explicit_a = search_context_key(
            &config_a,
            InferenceBackend::OnnxJina(vera_core::config::OnnxExecutionProvider::Cpu),
            4096,
        )
        .unwrap();
        let explicit_b = search_context_key(
            &config_b,
            InferenceBackend::OnnxJina(vera_core::config::OnnxExecutionProvider::Cpu),
            2800,
        )
        .unwrap();
        assert_ne!(explicit_a, explicit_b);
    }

    #[test]
    fn search_context_key_does_not_collapse_non_finite_config() {
        // serde_json renders non-finite floats as `null` instead of failing,
        // so the key must still distinguish such a config from the default.
        let mut config = VeraConfig::default();
        config.retrieval.rrf_k = f64::NAN;

        let key = search_context_key(&config, InferenceBackend::Api, 0)
            .expect("VeraConfig is always serializable");
        let default_key = search_context_key(&VeraConfig::default(), InferenceBackend::Api, 0)
            .expect("VeraConfig is always serializable");

        assert!(!key.is_empty());
        assert_ne!(key, default_key);
    }
}
