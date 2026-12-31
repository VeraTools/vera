//! Background file watcher for automatic index updates in MCP mode.
//!
//! Watches a project directory for file changes and triggers incremental
//! index updates after a debounce period. This keeps the index fresh
//! without requiring manual update calls.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use notify::Watcher;
use notify::event::{AccessKind, AccessMode, EventKind};
use notify_debouncer_mini::{DebouncedEventKind, new_debouncer_opt};
use tracing::{debug, error, info, warn};

use vera_core::CancellationToken;
use vera_core::config::{IndexingConfig, InferenceBackend, VeraConfig};
use vera_core::discovery::ExclusionMatcher;
use vera_core::indexing::UpdateSummary;
use vera_core::storage::metadata::MetadataStore;

/// Debounce interval: wait this long after the last file change before updating.
const DEBOUNCE_SECS: u64 = 2;
const MAX_UPDATE_PASSES: usize = 8;

#[derive(Default)]
struct WorkerState {
    pending: bool,
    shutdown: bool,
    #[cfg(target_os = "linux")]
    new_dirs: Vec<PathBuf>,
}

type WorkerSignal = Arc<(Mutex<WorkerState>, Condvar)>;
type Debouncer = notify_debouncer_mini::Debouncer<ChangeWatcher>;
type DebouncerSlot = Arc<Mutex<Option<Debouncer>>>;

/// The platform watcher without read events. inotify reports every file open,
/// and the debouncer drops the event kind, so each update would see its own
/// reads as changes and schedule another one.
struct ChangeWatcher(notify::RecommendedWatcher);

impl Watcher for ChangeWatcher {
    fn new<F: notify::EventHandler>(
        mut handler: F,
        config: notify::Config,
    ) -> notify::Result<Self> {
        let forward_changes = move |event: notify::Result<notify::Event>| {
            let is_read = event.as_ref().is_ok_and(|event| {
                matches!(event.kind, EventKind::Access(kind)
                    if kind != AccessKind::Close(AccessMode::Write))
            });
            if !is_read {
                handler.handle_event(event);
            }
        };
        notify::RecommendedWatcher::new(forward_changes, config).map(Self)
    }

    fn watch(&mut self, path: &Path, mode: notify::RecursiveMode) -> notify::Result<()> {
        self.0.watch(path, mode)
    }

    fn unwatch(&mut self, path: &Path) -> notify::Result<()> {
        self.0.unwatch(path)
    }

    fn kind() -> notify::WatcherKind {
        notify::RecommendedWatcher::kind()
    }
}

/// Runs one incremental update. Built once per watcher and reused across cycles,
/// so the embedding model is paid for once rather than per debounce window.
trait IncrementalUpdate: Send + Sync {
    fn update(
        &self,
        repo_path: &Path,
        config: &VeraConfig,
        cancel: &CancellationToken,
    ) -> Result<UpdateSummary, anyhow::Error>;
}

type Engine = Arc<dyn IncrementalUpdate>;
type EngineBuilder = Arc<dyn Fn(&WatchRuntime) -> Result<Engine, anyhow::Error> + Send + Sync>;
type RuntimeResolver = Arc<dyn Fn() -> Result<WatchRuntime, anyhow::Error> + Send + Sync>;

#[derive(Clone)]
struct WatchRuntime {
    config: VeraConfig,
    backend: InferenceBackend,
    explicit_gpu_mem_limit_mb: u64,
    provider_identity: String,
    full_text_only: bool,
}

struct CachedEngine {
    provider_identity: String,
    engine: Engine,
}

/// Holds the update engine for the current provider identity.
///
/// Construction is deferred to the first cycle so starting a watcher never
/// loads a model, and a construction failure stays a per-cycle error that the
/// next cycle can retry instead of killing the watcher.
struct SharedEngine {
    build: EngineBuilder,
    cached: Mutex<Option<CachedEngine>>,
}

impl SharedEngine {
    fn get(&self, runtime: &WatchRuntime) -> Result<Engine, anyhow::Error> {
        let mut guard = self.cached.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cached) = guard.as_ref()
            && cached.provider_identity == runtime.provider_identity
        {
            return Ok(Arc::clone(&cached.engine));
        }
        // Drop the old engine before building its replacement so two local
        // embedding models never coexist in VRAM or RAM.
        *guard = None;
        let engine = (self.build)(runtime)?;
        *guard = Some(CachedEngine {
            provider_identity: runtime.provider_identity.clone(),
            engine: Arc::clone(&engine),
        });
        Ok(engine)
    }
}

/// The production engine: borrows the process-wide Tokio runtime and cached
/// `SearchContext` embedding provider only while an update is actively running
/// so idle watchers never pin local ONNX/GPU models past idle eviction.
struct EmbeddingUpdateEngine {
    backend: InferenceBackend,
    explicit_gpu_mem_limit_mb: u64,
    full_text_only: bool,
}

impl EmbeddingUpdateEngine {
    fn build(runtime_config: &WatchRuntime) -> Result<Self, anyhow::Error> {
        // Ensure the shared Tokio runtime is initialized up front.
        let _ = crate::tools::runtime::shared_runtime().map_err(|err| anyhow::anyhow!(err))?;
        Ok(Self {
            backend: runtime_config.backend,
            explicit_gpu_mem_limit_mb: runtime_config.explicit_gpu_mem_limit_mb,
            full_text_only: runtime_config.full_text_only,
        })
    }
}

impl IncrementalUpdate for EmbeddingUpdateEngine {
    fn update(
        &self,
        repo_path: &Path,
        config: &VeraConfig,
        cancel: &CancellationToken,
    ) -> Result<UpdateSummary, anyhow::Error> {
        let runtime =
            crate::tools::runtime::shared_runtime().map_err(|err| anyhow::anyhow!(err))?;
        if self.full_text_only {
            return runtime.block_on(
                vera_core::indexing::update_repository_with_options_and_progress_and_cancellation(
                    repo_path,
                    None::<&vera_core::embedding::DynamicProvider>,
                    config,
                    "",
                    &vera_core::indexing::UpdateOptions::default(),
                    |_| {},
                    cancel,
                ),
            );
        }
        let context = crate::tools::runtime::shared_search_context_for_watcher(
            config,
            self.backend,
            self.explicit_gpu_mem_limit_mb,
        )?;
        if let Some(provider) = context.embedding_provider()
            && let Some(model_name) = context.model_name()
        {
            return runtime.block_on(
                vera_core::indexing::update_repository_with_options_and_progress_and_cancellation(
                    repo_path,
                    Some(provider),
                    config,
                    model_name,
                    &vera_core::indexing::UpdateOptions::default(),
                    |_| {},
                    cancel,
                ),
            );
        }
        // Surface the real provider construction error when the shared context
        // degraded to BM25-only (e.g., missing credentials or model files).
        let (provider, model_name) = runtime.block_on(
            vera_core::embedding::create_dynamic_provider(config, self.backend),
        )?;
        runtime.block_on(
            vera_core::indexing::update_repository_with_options_and_progress_and_cancellation(
                repo_path,
                Some(&provider),
                config,
                &model_name,
                &vera_core::indexing::UpdateOptions::default(),
                |_| {},
                cancel,
            ),
        )
    }
}

/// Handle to a running file watcher. Dropping it stops the watcher, cancels
/// any in-flight incremental update cooperatively, and joins the worker thread.
pub struct WatchHandle {
    debouncer: DebouncerSlot,
    cancellation: CancellationToken,
    worker_state: WorkerSignal,
    worker_thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for WatchHandle {
    fn drop(&mut self) {
        // Stop filesystem notifications first so no new events arrive.
        let debouncer = self
            .debouncer
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        drop(debouncer);

        // Cooperatively cancel any running incremental update.
        self.cancellation.cancel();

        // Wake the supervised worker thread and wait for it to finish cleanly.
        {
            let (lock, cvar) = &*self.worker_state;
            let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
            state.shutdown = true;
            cvar.notify_all();
        }
        if let Some(handle) = self.worker_thread.take() {
            let _ = handle.join();
        }
    }
}

/// Start watching a project directory for file changes.
///
/// When changes are detected (after debouncing), triggers an incremental
/// index update on a supervised background worker thread. Returns a handle
/// that keeps the watcher alive; drop it to stop watching cleanly.
pub fn start_watching(repo_path: &Path) -> Result<WatchHandle, String> {
    start_watching_internal(repo_path, false)
}

/// Start watching with progress logs printed to stderr.
///
/// Intended for `vera watch` CLI mode where users expect visible activity.
pub fn start_watching_with_progress(repo_path: &Path) -> Result<WatchHandle, String> {
    start_watching_internal(repo_path, true)
}

fn start_watching_internal(repo_path: &Path, progress_logs: bool) -> Result<WatchHandle, String> {
    let runtime = resolve_watch_runtime()
        .map_err(|error| format!("Failed to resolve watcher runtime configuration: {error}"))?;
    let indexing = runtime.config.indexing.clone();
    let index_dir = vera_core::indexing::index_dir(repo_path);
    let resolve: RuntimeResolver = Arc::new(move || {
        let mut runtime = resolve_watch_runtime()?;
        runtime.full_text_only = vera_core::indexing::is_full_text_only(&index_dir)?;
        if runtime.full_text_only {
            runtime.provider_identity = vera_core::indexing::FULL_TEXT_ONLY_MODE.to_string();
        }
        Ok(runtime)
    });
    let build: EngineBuilder =
        Arc::new(|runtime| Ok(Arc::new(EmbeddingUpdateEngine::build(runtime)?) as Engine));

    start_watching_with_runtime(
        repo_path,
        progress_logs,
        Duration::from_secs(DEBOUNCE_SECS),
        &indexing,
        resolve,
        build,
    )
}

#[cfg(test)]
fn start_watching_with(
    repo_path: &Path,
    progress_logs: bool,
    debounce: Duration,
    indexing: &IndexingConfig,
    build: EngineBuilder,
) -> Result<WatchHandle, String> {
    let runtime = WatchRuntime {
        config: VeraConfig {
            indexing: indexing.clone(),
            ..VeraConfig::default()
        },
        backend: InferenceBackend::Api,
        explicit_gpu_mem_limit_mb: 0,
        provider_identity: "test".to_string(),
        full_text_only: false,
    };
    let resolve: RuntimeResolver = Arc::new(move || Ok(runtime.clone()));
    start_watching_with_runtime(repo_path, progress_logs, debounce, indexing, resolve, build)
}

fn start_watching_with_runtime(
    repo_path: &Path,
    progress_logs: bool,
    debounce: Duration,
    indexing: &IndexingConfig,
    resolve: RuntimeResolver,
    build: EngineBuilder,
) -> Result<WatchHandle, String> {
    let repo_path = repo_path
        .canonicalize()
        .map_err(|e| format!("Failed to resolve path: {e}"))?;

    let idx_dir = vera_core::indexing::index_dir(&repo_path);
    if !idx_dir.exists() {
        // This error surfaces to both audiences: `vera watch` (CLI) and the
        // MCP server, so it cannot assume MCP wording.
        return Err(
            "No index found. Run `vera index` (CLI) or call search_code (MCP) first to auto-index."
                .to_string(),
        );
    }

    let initial_exclusions = ExclusionMatcher::new(&repo_path, indexing)
        .map_err(|e| format!("Failed to build watcher exclusions: {e:#}"))?;

    let index_dir = idx_dir.clone();
    let worker_state: WorkerSignal = Arc::new((Mutex::new(WorkerState::default()), Condvar::new()));
    let callback_state = Arc::clone(&worker_state);
    let repo_clone = repo_path.clone();
    let engine = Arc::new(SharedEngine {
        build,
        cached: Mutex::new(None),
    });
    let resolve_callback = Arc::clone(&resolve);

    let mut debouncer: Debouncer = new_debouncer_opt(
        notify_debouncer_mini::Config::default().with_timeout(debounce),
        move |events: Result<Vec<notify_debouncer_mini::DebouncedEvent>, notify::Error>| {
            let events = match events {
                Ok(e) => e,
                Err(e) => {
                    warn!(error = %e, "File watcher error");
                    return;
                }
            };

            let events: Vec<_> = events
                .into_iter()
                .filter(|e| {
                    e.kind == DebouncedEventKind::Any && !is_index_artifact(&index_dir, &e.path)
                })
                .collect();
            if events.is_empty() {
                return;
            }

            let runtime = match resolve_callback() {
                Ok(runtime) => runtime,
                Err(error) => {
                    warn!(error = %error, "Failed to resolve watcher runtime configuration");
                    return;
                }
            };
            let exclusions = match ExclusionMatcher::new(&repo_clone, &runtime.config.indexing) {
                Ok(exclusions) => exclusions,
                Err(error) => {
                    warn!(error = %error, "Failed to resolve watcher exclusions");
                    return;
                }
            };

            #[cfg(target_os = "linux")]
            let mut created_dirs: Vec<PathBuf> = events
                .iter()
                .filter(|e| {
                    e.path.is_dir()
                        && !is_index_artifact(&index_dir, &e.path)
                        && !is_git_dir(&e.path)
                        && !exclusions.is_excluded(&e.path)
                })
                .map(|e| e.path.clone())
                .collect();
            // When .gitignore or .veraignore changes, re-scan repo directories
            // so newly unignored existing directories also get inotify watches.
            #[cfg(target_os = "linux")]
            if events.iter().any(|e| is_ignore_policy_file(&e.path)) {
                created_dirs.push(repo_clone.clone());
            }

            let mut metadata_store: Option<Option<MetadataStore>> = None;

            let has_relevant_changes = events.iter().any(|e| {
                is_relevant_change(&e.path, &exclusions, || {
                    is_path_tracked(&mut metadata_store, &index_dir, &repo_clone, &e.path)
                })
            });

            let (lock, cvar) = &*callback_state;
            let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
            if state.shutdown {
                return;
            }

            let mut should_notify = false;
            #[cfg(target_os = "linux")]
            if !created_dirs.is_empty() {
                state.new_dirs.extend(created_dirs);
                should_notify = true;
            }

            if has_relevant_changes {
                if !state.pending && progress_logs {
                    eprintln!("[watch] file changes detected, scheduling incremental update");
                }
                state.pending = true;
                should_notify = true;
            }

            if should_notify {
                cvar.notify_one();
            }
        },
    )
    .map_err(|e| format!("Failed to create file watcher: {e}"))?;

    register_watches(&mut debouncer, &repo_path, &idx_dir, &initial_exclusions)?;

    let debouncer_slot: DebouncerSlot = Arc::new(Mutex::new(Some(debouncer)));
    let cancellation = CancellationToken::new();

    // Perform an initial freshness check after watches are registered so files
    // edited before watcher registration are caught without loading models when
    // the index is already fresh.
    if vera_core::indexing::detect_staleness(&repo_path, indexing)
        .is_ok_and(|freshness| freshness.is_stale())
    {
        let (lock, cvar) = &*worker_state;
        let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
        state.pending = true;
        cvar.notify_one();
    }

    let worker_thread = spawn_supervised_worker(
        engine,
        repo_path.clone(),
        idx_dir,
        resolve,
        Arc::clone(&worker_state),
        Arc::clone(&debouncer_slot),
        cancellation.clone(),
        progress_logs,
    )
    .map_err(|e| format!("Failed to spawn file watcher worker thread: {e}"))?;

    info!(path = %repo_path.display(), "Started file watcher for auto-indexing");

    Ok(WatchHandle {
        debouncer: debouncer_slot,
        cancellation,
        worker_state,
        worker_thread: Some(worker_thread),
    })
}

/// Register filesystem watches on `repo_path`.
///
/// On Linux (`inotify`), registering a single recursive watch on `repo_path`
/// adds an inotify watch for every subdirectory inside `target/`,
/// `node_modules/`, `.git/`, and `.vera/`, frequently exhausting
/// `fs.inotify.max_user_watches`. Instead, walk only non-excluded directories
/// and watch each non-recursively. On macOS (`FSEvents`) and Windows
/// (`ReadDirectoryChangesW`), a single recursive watch uses one OS handle.
fn register_watches(
    debouncer: &mut Debouncer,
    repo_path: &Path,
    idx_dir: &Path,
    exclusions: &ExclusionMatcher,
) -> Result<(), String> {
    #[cfg(target_os = "linux")]
    {
        for dir in collect_watch_directories(repo_path, idx_dir, exclusions) {
            debouncer
                .watcher()
                .watch(&dir, notify::RecursiveMode::NonRecursive)
                .map_err(|e| watch_failure_message(repo_path, &e))?;
        }
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (idx_dir, exclusions);
        debouncer
            .watcher()
            .watch(repo_path, notify::RecursiveMode::Recursive)
            .map_err(|e| watch_failure_message(repo_path, &e))
    }
}

/// Walk `root` and collect all non-excluded, non-artifact, non-symlink
/// directories to watch on per-directory watch backends (Linux `inotify`).
#[cfg_attr(not(target_os = "linux"), cfg(test))]
fn collect_watch_directories(
    root: &Path,
    idx_dir: &Path,
    exclusions: &ExclusionMatcher,
) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        dirs.push(dir.clone());
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if !ft.is_dir() || ft.is_symlink() {
                continue;
            }
            let path = entry.path();
            if is_index_artifact(idx_dir, &path)
                || is_git_dir(&path)
                || exclusions.is_excluded(&path)
            {
                continue;
            }
            stack.push(path);
        }
    }
    dirs
}

#[cfg_attr(not(target_os = "linux"), cfg(test))]
fn is_git_dir(path: &Path) -> bool {
    path.file_name().and_then(|n| n.to_str()) == Some(".git")
}

/// True when `path` belongs to `.vera`, its staging/checkpoint siblings
/// (`.vera.build`, `.vera.old`, `.vera.resume`), or its lock file (`.vera.lock`).
///
/// Filtered independently of `ExclusionMatcher` so `no_default_excludes` or
/// custom excludes can never cause an infinite watcher self-trigger loop.
fn is_index_artifact(idx_dir: &Path, path: &Path) -> bool {
    if vera_core::indexing::pipeline::path_in_index_artifacts(idx_dir, path) {
        return true;
    }
    let Some(name) = idx_dir.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lock_path = idx_dir.with_file_name(format!("{name}.lock"));
    path.starts_with(&lock_path)
}

fn is_ignore_policy_file(path: &Path) -> bool {
    matches!(
        path.file_name().and_then(|n| n.to_str()),
        Some(".veraignore" | ".gitignore")
    )
}

fn resolve_watch_runtime() -> Result<WatchRuntime, anyhow::Error> {
    let (backend, mut config) = vera_core::config::store::resolve_runtime_backend_and_config(None);
    let explicit_gpu_mem_limit_mb = config.embedding.gpu_mem_limit_mb;
    config.adjust_for_backend(backend);
    let model_name = match backend {
        InferenceBackend::Api => std::env::var("EMBEDDING_MODEL_ID").unwrap_or_default(),
        InferenceBackend::OnnxJina(_) => vera_core::local_models::configured_local_model_name(),
        InferenceBackend::PotionCode | InferenceBackend::BlinkCode => backend
            .static_embedding_model()
            .map(vera_core::local_models::static_model_name)
            .unwrap_or_default(),
    };
    let endpoint = match backend {
        InferenceBackend::Api => std::env::var("EMBEDDING_MODEL_BASE_URL").unwrap_or_default(),
        _ => String::new(),
    };
    let prefix_env = |key: &str| std::env::var(key).unwrap_or_default();
    let (query_prefix, document_prefix) = match backend {
        InferenceBackend::Api => (
            prefix_env("EMBEDDING_QUERY_PREFIX"),
            prefix_env("EMBEDDING_DOCUMENT_PREFIX"),
        ),
        InferenceBackend::OnnxJina(_) => (
            std::env::var(vera_core::local_models::LOCAL_EMBEDDING_QUERY_PREFIX_ENV)
                .or_else(|_| std::env::var("VERA_EMBEDDING_QUERY_PREFIX"))
                .unwrap_or_default(),
            String::new(),
        ),
        InferenceBackend::PotionCode | InferenceBackend::BlinkCode => {
            (String::new(), String::new())
        }
    };
    let provider_identity = format!(
        "{backend}|endpoint={endpoint}|model={model_name}|query_prefix={query_prefix}|document_prefix={document_prefix}|timeout={}|retries={}|gpu_mem_limit={explicit_gpu_mem_limit_mb}|low_vram={}",
        config.embedding.timeout_secs, config.embedding.max_retries, config.embedding.low_vram,
    );
    Ok(WatchRuntime {
        config,
        backend,
        explicit_gpu_mem_limit_mb,
        provider_identity,
        full_text_only: false,
    })
}

/// Convert an event path under `repo_path` into the forward-slash relative path
/// stored in `MetadataStore`.
fn relative_metadata_path(repo_path: &Path, event_path: &Path) -> Option<String> {
    let rel = event_path.strip_prefix(repo_path).ok()?;
    let mut parts = Vec::new();
    for component in rel.components() {
        match component {
            Component::Normal(part) => parts.push(part.to_str()?),
            Component::CurDir => {}
            _ => return None,
        }
    }
    if parts.is_empty() {
        return None;
    }
    Some(parts.join("/"))
}

/// Targeted SQLite point lookup against `metadata.db` instead of loading every
/// tracked file in the repository.
fn is_path_tracked(
    metadata_slot: &mut Option<Option<MetadataStore>>,
    idx_dir: &Path,
    repo_path: &Path,
    event_path: &Path,
) -> bool {
    let Some(rel) = relative_metadata_path(repo_path, event_path) else {
        return false;
    };
    let store = metadata_slot.get_or_insert_with(|| {
        let metadata_path = idx_dir.join("metadata.db");
        MetadataStore::open_existing(&metadata_path).ok()
    });
    store
        .as_ref()
        .is_some_and(|metadata| metadata.get_file_hash(&rel).ok().flatten().is_some())
}

/// Keep excluded descendants quiet, but let ignore-policy files (`.veraignore`,
/// `.gitignore`) and paths that were indexed before becoming excluded reach
/// the incremental scan so old rows can be purged or newly unignored files can
/// be indexed.
fn is_relevant_change(
    path: &Path,
    exclusions: &ExclusionMatcher,
    is_tracked: impl FnOnce() -> bool,
) -> bool {
    (is_ignore_policy_file(path)
        && path
            .parent()
            .is_some_and(|parent| !exclusions.is_excluded(parent)))
        || !exclusions.is_excluded(path)
        || is_tracked()
}

/// Describe a failed `watch()` call, with the remedy for the one failure mode
/// that is both common and fixable: the per-user OS watch limit, which a
/// recursive watch over a repository with build output can exhaust.
fn watch_failure_message(repo_path: &Path, error: &notify::Error) -> String {
    if matches!(error.kind, notify::ErrorKind::MaxFilesWatch) {
        return format!(
            "Failed to watch {}: the OS file watch limit was reached, so the index will not \
             auto-update. Raise it (Linux: sysctl fs.inotify.max_user_watches) or exclude build \
             output directories from the repository.",
            repo_path.display()
        );
    }
    format!("Failed to watch directory: {error}")
}

#[allow(
    clippy::too_many_arguments,
    reason = "Internal watcher worker setup passes distinct owned handles without introducing a wrapper struct."
)]
fn spawn_supervised_worker(
    engine: Arc<SharedEngine>,
    repo: PathBuf,
    idx_dir: PathBuf,
    resolve: RuntimeResolver,
    worker_state: WorkerSignal,
    debouncer: DebouncerSlot,
    cancellation: CancellationToken,
    progress_logs: bool,
) -> std::io::Result<std::thread::JoinHandle<()>> {
    std::thread::Builder::new()
        .name("vera-watcher-worker".to_string())
        .spawn(move || {
            run_worker_loop(
                &engine,
                &repo,
                &idx_dir,
                &resolve,
                &worker_state,
                &debouncer,
                &cancellation,
                progress_logs,
            );
        })
}

#[allow(
    clippy::too_many_arguments,
    reason = "Worker loop operates on distinct borrowed components owned by the supervised thread."
)]
fn run_worker_loop(
    engine: &SharedEngine,
    repo_path: &Path,
    idx_dir: &Path,
    resolve: &RuntimeResolver,
    worker_state: &WorkerSignal,
    debouncer: &DebouncerSlot,
    cancellation: &CancellationToken,
    progress_logs: bool,
) {
    #[cfg(not(target_os = "linux"))]
    let _ = (idx_dir, debouncer);

    let mut last_runtime: Option<WatchRuntime> = None;

    loop {
        #[cfg(target_os = "linux")]
        let dirs_to_watch: Vec<PathBuf>;

        let should_update = {
            let (lock, cvar) = &**worker_state;
            let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if state.shutdown {
                    return;
                }
                #[cfg(target_os = "linux")]
                if state.pending || !state.new_dirs.is_empty() {
                    break;
                }
                #[cfg(not(target_os = "linux"))]
                if state.pending {
                    break;
                }
                state = cvar.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            #[cfg(target_os = "linux")]
            {
                dirs_to_watch = std::mem::take(&mut state.new_dirs);
            }
            let pending = state.pending;
            state.pending = false;
            pending
        };

        let runtime = match resolve() {
            Ok(runtime) => {
                last_runtime = Some(runtime.clone());
                runtime
            }
            Err(error) => {
                warn!(error = %error, "Failed to refresh watcher runtime configuration");
                let Some(prev) = last_runtime.clone() else {
                    #[cfg(target_os = "linux")]
                    let has_retry_work = should_update || !dirs_to_watch.is_empty();
                    #[cfg(not(target_os = "linux"))]
                    let has_retry_work = should_update;
                    if has_retry_work {
                        let (lock, cvar) = &**worker_state;
                        let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
                        state.pending |= should_update;
                        #[cfg(target_os = "linux")]
                        state.new_dirs.extend(dirs_to_watch);
                        if !state.shutdown {
                            let _ = cvar.wait_timeout(state, Duration::from_secs(1));
                        }
                    }
                    continue;
                };
                prev
            }
        };

        #[cfg(target_os = "linux")]
        if !dirs_to_watch.is_empty()
            && let Ok(exclusions) = ExclusionMatcher::new(repo_path, &runtime.config.indexing)
        {
            let mut guard = debouncer.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(debouncer) = guard.as_mut() {
                for root_dir in dirs_to_watch {
                    if !root_dir.is_dir() {
                        continue;
                    }
                    for dir in collect_watch_directories(&root_dir, idx_dir, &exclusions) {
                        if let Err(err) = debouncer
                            .watcher()
                            .watch(&dir, notify::RecursiveMode::NonRecursive)
                        {
                            warn!(path = %dir.display(), error = %err, "Failed to watch new directory");
                        }
                    }
                }
            }
        }

        if !should_update {
            continue;
        }

        for pass in 0..MAX_UPDATE_PASSES {
            if cancellation.is_cancelled() {
                return;
            }
            debug!(path = %repo_path.display(), pass = pass + 1, "Auto-update triggered by file changes");

            let outcome = catch_unwind(AssertUnwindSafe(|| {
                engine
                    .get(&runtime)
                    .and_then(|engine| engine.update(repo_path, &runtime.config, cancellation))
            }));

            match outcome {
                Ok(Ok(summary)) => {
                    crate::staleness::invalidate_repo(repo_path);
                    let changed =
                        summary.files_modified + summary.files_added + summary.files_deleted;
                    if changed > 0 {
                        info!(
                            modified = summary.files_modified,
                            added = summary.files_added,
                            deleted = summary.files_deleted,
                            "Auto-update complete"
                        );
                        if progress_logs {
                            eprintln!(
                                "[watch] update complete: {} modified, {} added, {} deleted",
                                summary.files_modified, summary.files_added, summary.files_deleted
                            );
                        }
                    } else {
                        debug!("Auto-update: no changes detected");
                        if progress_logs {
                            eprintln!("[watch] no indexable changes detected");
                        }
                    }
                }
                Ok(Err(e)) => {
                    if cancellation.is_cancelled() {
                        return;
                    }
                    warn!(error = %e, "Auto-update failed");
                    if progress_logs {
                        eprintln!("[watch] update failed: {e}");
                    }
                }
                Err(_) => {
                    error!(
                        path = %repo_path.display(),
                        "Auto-update panicked; watcher recovered and will handle future changes"
                    );
                    if progress_logs {
                        eprintln!("[watch] update panicked; watcher recovered");
                    }
                }
            }

            let (lock, _) = &**worker_state;
            let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
            if state.shutdown || cancellation.is_cancelled() {
                return;
            }
            if !state.pending {
                break;
            }
            if pass + 1 == MAX_UPDATE_PASSES {
                warn!(
                    path = %repo_path.display(),
                    limit = MAX_UPDATE_PASSES,
                    "Auto-update reached trailing pass limit; refreshing runtime before continuing"
                );
                // Leave `state.pending = true` so the outer loop refreshes
                // runtime configuration before starting the next batch.
                break;
            }
            state.pending = false;
        }
    }
}

#[cfg(test)]
fn test_runtime() -> WatchRuntime {
    WatchRuntime {
        config: VeraConfig::default(),
        backend: InferenceBackend::Api,
        explicit_gpu_mem_limit_mb: 0,
        provider_identity: "test".to_string(),
        full_text_only: false,
    }
}

#[cfg(test)]
fn test_summary() -> UpdateSummary {
    UpdateSummary {
        embeddings_reused: 0,
        embedding_requests: 0,
        embedding_retries: 0,
        embedding_timeouts: 0,
        embedding_failed_batches: 0,
        phase_secs: Default::default(),
        files_modified: 0,
        files_added: 0,
        files_deleted: 0,
        files_unchanged: 0,
        files_with_tree_sitter_errors: 0,
        files_using_tier0_fallback: 0,
        parse_errors: Vec::new(),
        files_deferred: 0,
        files_unreadable: 0,
        total_chunks: 0,
        elapsed_secs: 0.0,
    }
}

#[cfg(test)]
struct BlockingEngine {
    updates: Arc<std::sync::atomic::AtomicUsize>,
    first_started: Arc<std::sync::Barrier>,
    release: Arc<std::sync::Barrier>,
}

#[cfg(test)]
impl IncrementalUpdate for BlockingEngine {
    fn update(
        &self,
        _repo_path: &Path,
        _config: &VeraConfig,
        _cancel: &CancellationToken,
    ) -> Result<UpdateSummary, anyhow::Error> {
        let update_number = self
            .updates
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
            + 1;
        if update_number == 1 {
            self.first_started.wait();
            self.release.wait();
        }
        Ok(test_summary())
    }
}

#[cfg(test)]
struct ContinuousEngine {
    updates: Arc<std::sync::atomic::AtomicUsize>,
    worker_state: WorkerSignal,
}

#[cfg(test)]
impl IncrementalUpdate for ContinuousEngine {
    fn update(
        &self,
        _repo_path: &Path,
        _config: &VeraConfig,
        _cancel: &CancellationToken,
    ) -> Result<UpdateSummary, anyhow::Error> {
        let pass = self
            .updates
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if pass < MAX_UPDATE_PASSES {
            let (lock, cvar) = &*self.worker_state;
            let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
            state.pending = true;
            cvar.notify_one();
        }
        Ok(test_summary())
    }
}

#[cfg(test)]
fn shared_test_engine(engine: Engine) -> SharedEngine {
    let build: EngineBuilder = Arc::new(move |_| Ok(Arc::clone(&engine)));
    SharedEngine {
        build,
        cached: Mutex::new(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::Future;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use vera_core::config::VeraConfig;
    use vera_core::embedding::{EmbeddingError, EmbeddingProvider};
    use vera_core::indexing::{index_repository, update_repository};
    use vera_core::storage::metadata::MetadataStore;

    const TEST_DEBOUNCE: Duration = Duration::from_millis(100);

    /// Stands in for the real engine: records that it was built, and how many
    /// update cycles ran through it.
    struct CountingEngine {
        updates: Arc<AtomicUsize>,
    }

    impl IncrementalUpdate for CountingEngine {
        fn update(
            &self,
            _repo_path: &Path,
            _config: &VeraConfig,
            _cancel: &CancellationToken,
        ) -> Result<UpdateSummary, anyhow::Error> {
            self.updates.fetch_add(1, Ordering::SeqCst);
            Ok(test_summary())
        }
    }

    struct PanicOnceEngine {
        updates: Arc<AtomicUsize>,
        panicked: AtomicBool,
    }

    impl IncrementalUpdate for PanicOnceEngine {
        fn update(
            &self,
            _repo_path: &Path,
            _config: &VeraConfig,
            _cancel: &CancellationToken,
        ) -> Result<UpdateSummary, anyhow::Error> {
            if !self.panicked.swap(true, Ordering::SeqCst) {
                panic!("simulated watcher update panic");
            }
            self.updates.fetch_add(1, Ordering::SeqCst);
            Ok(test_summary())
        }
    }

    struct TestProvider;

    impl EmbeddingProvider for TestProvider {
        async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
            Ok(texts.iter().map(|_| vec![0.0; 8]).collect())
        }

        fn expected_dim(&self) -> Option<usize> {
            Some(8)
        }
    }

    struct IndexingEngine {
        config: VeraConfig,
    }

    impl IncrementalUpdate for IndexingEngine {
        fn update(
            &self,
            repo_path: &Path,
            _config: &VeraConfig,
            _cancel: &CancellationToken,
        ) -> Result<UpdateSummary, anyhow::Error> {
            let rt = crate::tools::runtime::shared_runtime().map_err(|e| anyhow::anyhow!(e))?;
            rt.block_on(update_repository(
                repo_path,
                &TestProvider,
                &self.config,
                "test-model",
            ))
        }
    }

    fn indexing_builder(config: VeraConfig) -> EngineBuilder {
        Arc::new(move |_| {
            Ok(Arc::new(IndexingEngine {
                config: config.clone(),
            }) as Engine)
        })
    }

    fn block_on<T>(future: impl Future<Output = T>) -> T {
        crate::tools::runtime::shared_runtime()
            .expect("shared test runtime")
            .block_on(future)
    }

    #[test]
    fn full_text_only_engine_updates_without_creating_a_provider() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("lib.rs");
        std::fs::write(&source, "pub fn original() {}\n").unwrap();
        let mut runtime = test_runtime();
        runtime.full_text_only = true;
        block_on(
            vera_core::indexing::pipeline::index_repository_with_progress_and_cancellation(
                dir.path(),
                None::<&TestProvider>,
                &runtime.config,
                "",
                |_| {},
                &CancellationToken::new(),
            ),
        )
        .unwrap();
        let engine = EmbeddingUpdateEngine::build(&runtime).unwrap();
        assert!(engine.full_text_only);
        std::fs::write(&source, "pub fn updated() {}\n").unwrap();
        let summary = engine
            .update(dir.path(), &runtime.config, &CancellationToken::new())
            .unwrap();
        assert_eq!(summary.files_modified, 1);
        let index_dir = vera_core::indexing::index_dir(dir.path());
        assert!(vera_core::indexing::is_full_text_only(&index_dir).unwrap());
        assert!(!index_dir.join("vectors.db").exists());
    }

    fn counting_builder(builds: Arc<AtomicUsize>, updates: Arc<AtomicUsize>) -> EngineBuilder {
        Arc::new(move |_| {
            builds.fetch_add(1, Ordering::SeqCst);
            Ok(Arc::new(CountingEngine {
                updates: Arc::clone(&updates),
            }) as Engine)
        })
    }

    /// A repository laid out with the directories the watcher has to tell apart.
    fn repo_fixture() -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::create_dir_all(dir.path().join(".vera")).expect("index dir");
        std::fs::create_dir_all(dir.path().join("src")).expect("src dir");
        std::fs::create_dir_all(dir.path().join("target/debug")).expect("target dir");
        dir
    }

    fn wait_until(timeout: Duration, mut predicate: impl FnMut() -> bool) -> bool {
        let deadline = std::time::Instant::now() + timeout;
        while std::time::Instant::now() < deadline {
            if predicate() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        predicate()
    }

    fn write_and_settle(path: &Path, updates: &AtomicUsize) -> usize {
        std::fs::write(path, "fn real() {}").expect("write");
        assert!(
            wait_until(Duration::from_secs(10), || updates.load(Ordering::SeqCst)
                >= 1),
            "an indexable change must trigger an update cycle"
        );
        std::thread::sleep(TEST_DEBOUNCE * 4);
        updates.load(Ordering::SeqCst)
    }

    #[test]
    fn tracked_paths_are_only_needed_for_excluded_entries_and_veraignore_always_triggers() {
        let repo = repo_fixture();
        let root = repo.path().canonicalize().unwrap();
        let exclusions = ExclusionMatcher::new(&root, &IndexingConfig::default()).unwrap();

        assert!(is_relevant_change(
            &root.join("src/lib.rs"),
            &exclusions,
            || { panic!("non-excluded files must not consult tracked paths") }
        ));
        assert!(is_relevant_change(
            &root.join(".veraignore"),
            &exclusions,
            || panic!(".veraignore edits must always be relevant")
        ));
        // Excluded directories like `target` must NOT blindly bypass exclusions;
        // they only trigger an update if that path was previously tracked as a file.
        assert!(!is_relevant_change(
            &root.join("target"),
            &exclusions,
            || false
        ));
        assert!(is_relevant_change(
            &root.join("target"),
            &exclusions,
            || true
        ));

        let excluded_file = root.join("target/deleted.rs");
        assert!(is_relevant_change(&excluded_file, &exclusions, || true));
        assert!(!is_relevant_change(&excluded_file, &exclusions, || false));
    }

    #[test]
    fn index_artifact_filter_excludes_vera_lock_and_staging_siblings() {
        let repo = repo_fixture();
        let root = repo.path().canonicalize().unwrap();
        let idx_dir = vera_core::indexing::index_dir(&root);

        assert!(is_index_artifact(&idx_dir, &root.join(".vera/metadata.db")));
        assert!(is_index_artifact(&idx_dir, &root.join(".vera.lock")));
        assert!(is_index_artifact(&idx_dir, &root.join(".vera.build/a")));
        assert!(is_index_artifact(&idx_dir, &root.join(".vera.old/b")));
        assert!(is_index_artifact(&idx_dir, &root.join(".vera.resume/c")));
        assert!(!is_index_artifact(&idx_dir, &root.join("src/lib.rs")));
    }

    #[test]
    fn collect_watch_directories_skips_excluded_git_and_index_dirs() {
        let repo = repo_fixture();
        let root = repo.path().canonicalize().unwrap();
        std::fs::create_dir_all(root.join(".git/objects")).unwrap();
        std::fs::create_dir_all(root.join("node_modules/pkg")).unwrap();
        std::fs::create_dir_all(root.join("src/nested")).unwrap();

        let idx_dir = vera_core::indexing::index_dir(&root);
        let exclusions = ExclusionMatcher::new(&root, &IndexingConfig::default()).unwrap();
        let dirs = collect_watch_directories(&root, &idx_dir, &exclusions);

        assert!(dirs.contains(&root));
        assert!(dirs.contains(&root.join("src")));
        assert!(dirs.contains(&root.join("src/nested")));
        assert!(!dirs.iter().any(|d| d.starts_with(root.join("target"))));
        assert!(
            !dirs
                .iter()
                .any(|d| d.starts_with(root.join("node_modules")))
        );
        assert!(!dirs.iter().any(|d| d.starts_with(root.join(".git"))));
        assert!(!dirs.iter().any(|d| d.starts_with(root.join(".vera"))));
    }

    #[test]
    fn event_during_update_triggers_one_trailing_pass() {
        let updates = Arc::new(AtomicUsize::new(0));
        let first_started = Arc::new(std::sync::Barrier::new(2));
        let release = Arc::new(std::sync::Barrier::new(2));
        let engine: Engine = Arc::new(BlockingEngine {
            updates: Arc::clone(&updates),
            first_started: Arc::clone(&first_started),
            release: Arc::clone(&release),
        });
        let shared = Arc::new(shared_test_engine(engine));
        let worker_state: WorkerSignal =
            Arc::new((Mutex::new(WorkerState::default()), Condvar::new()));
        let cancel = CancellationToken::new();
        let debouncer: DebouncerSlot = Arc::new(Mutex::new(None));
        let resolve: RuntimeResolver = Arc::new(|| Ok(test_runtime()));

        let worker = spawn_supervised_worker(
            shared,
            PathBuf::from("/tmp/test-repo"),
            PathBuf::from("/tmp/test-repo/.vera"),
            resolve,
            Arc::clone(&worker_state),
            debouncer,
            cancel.clone(),
            false,
        )
        .unwrap();

        {
            let (lock, cvar) = &*worker_state;
            lock.lock().unwrap().pending = true;
            cvar.notify_one();
        }
        first_started.wait();
        {
            let (lock, cvar) = &*worker_state;
            lock.lock().unwrap().pending = true;
            cvar.notify_one();
        }
        release.wait();

        assert!(wait_until(Duration::from_secs(5), || {
            updates.load(Ordering::SeqCst) == 2 && !worker_state.0.lock().unwrap().pending
        }));

        cancel.cancel();
        {
            let (lock, cvar) = &*worker_state;
            lock.lock().unwrap().shutdown = true;
            cvar.notify_all();
        }
        worker.join().expect("update worker");
        assert_eq!(updates.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn pending_event_at_the_trailing_pass_limit_refreshes_runtime_and_continues() {
        let updates = Arc::new(AtomicUsize::new(0));
        let worker_state: WorkerSignal =
            Arc::new((Mutex::new(WorkerState::default()), Condvar::new()));
        let engine: Engine = Arc::new(ContinuousEngine {
            updates: Arc::clone(&updates),
            worker_state: Arc::clone(&worker_state),
        });
        let shared = Arc::new(shared_test_engine(engine));
        let resolves = Arc::new(AtomicUsize::new(0));
        let resolve: RuntimeResolver = Arc::new({
            let resolves = Arc::clone(&resolves);
            move || {
                resolves.fetch_add(1, Ordering::SeqCst);
                Ok(test_runtime())
            }
        });
        let cancel = CancellationToken::new();
        let debouncer: DebouncerSlot = Arc::new(Mutex::new(None));

        let worker = spawn_supervised_worker(
            shared,
            PathBuf::from("test-repo"),
            PathBuf::from("test-repo/.vera"),
            resolve,
            Arc::clone(&worker_state),
            debouncer,
            cancel.clone(),
            false,
        )
        .unwrap();

        {
            let (lock, cvar) = &*worker_state;
            lock.lock().unwrap().pending = true;
            cvar.notify_one();
        }

        assert!(wait_until(Duration::from_secs(5), || {
            updates.load(Ordering::SeqCst) == MAX_UPDATE_PASSES + 1
        }));
        assert_eq!(
            resolves.load(Ordering::SeqCst),
            2,
            "initial wake + trailing-limit refresh each resolve runtime"
        );

        cancel.cancel();
        {
            let (lock, cvar) = &*worker_state;
            lock.lock().unwrap().shutdown = true;
            cvar.notify_all();
        }
        worker.join().unwrap();
    }

    #[test]
    fn worker_recovers_after_engine_panic_and_processes_next_event() {
        let updates = Arc::new(AtomicUsize::new(0));
        let engine: Engine = Arc::new(PanicOnceEngine {
            updates: Arc::clone(&updates),
            panicked: AtomicBool::new(false),
        });
        let shared = Arc::new(shared_test_engine(engine));
        let worker_state: WorkerSignal =
            Arc::new((Mutex::new(WorkerState::default()), Condvar::new()));
        let cancel = CancellationToken::new();
        let debouncer: DebouncerSlot = Arc::new(Mutex::new(None));
        let resolve: RuntimeResolver = Arc::new(|| Ok(test_runtime()));

        let worker = spawn_supervised_worker(
            shared,
            PathBuf::from("test-repo"),
            PathBuf::from("test-repo/.vera"),
            resolve,
            Arc::clone(&worker_state),
            debouncer,
            cancel.clone(),
            false,
        )
        .unwrap();

        // First trigger panics inside engine.update().
        {
            let (lock, cvar) = &*worker_state;
            lock.lock().unwrap().pending = true;
            cvar.notify_one();
        }
        assert!(wait_until(Duration::from_secs(5), || {
            !worker_state.0.lock().unwrap().pending
        }));

        // Second trigger must still run cleanly instead of wedging forever.
        {
            let (lock, cvar) = &*worker_state;
            lock.lock().unwrap().pending = true;
            cvar.notify_one();
        }
        assert!(wait_until(Duration::from_secs(5), || {
            updates.load(Ordering::SeqCst) == 1
        }));

        cancel.cancel();
        {
            let (lock, cvar) = &*worker_state;
            lock.lock().unwrap().shutdown = true;
            cvar.notify_all();
        }
        worker.join().unwrap();
    }

    #[test]
    fn engine_is_built_once_across_debounce_cycles() {
        let repo = repo_fixture();
        let builds = Arc::new(AtomicUsize::new(0));
        let updates = Arc::new(AtomicUsize::new(0));

        let _handle = start_watching_with(
            repo.path(),
            false,
            TEST_DEBOUNCE,
            &IndexingConfig::default(),
            counting_builder(Arc::clone(&builds), Arc::clone(&updates)),
        )
        .expect("watcher starts");

        std::fs::write(repo.path().join("src/first.rs"), "fn first() {}").expect("write");
        assert!(
            wait_until(Duration::from_secs(10), || updates.load(Ordering::SeqCst)
                >= 1),
            "first change should trigger an update cycle"
        );

        std::fs::write(repo.path().join("src/second.rs"), "fn second() {}").expect("write");
        assert!(
            wait_until(Duration::from_secs(10), || updates.load(Ordering::SeqCst)
                >= 2),
            "second change should trigger another update cycle"
        );

        assert_eq!(
            builds.load(Ordering::SeqCst),
            1,
            "the engine must be built once and reused, not rebuilt per cycle"
        );
    }

    #[test]
    fn engine_rebuilds_when_provider_identity_changes_and_drops_old_first() {
        let builds = Arc::new(AtomicUsize::new(0));
        let updates = Arc::new(AtomicUsize::new(0));
        let shared = SharedEngine {
            build: counting_builder(Arc::clone(&builds), Arc::clone(&updates)),
            cached: Mutex::new(None),
        };
        let runtime_a = WatchRuntime {
            config: VeraConfig::default(),
            backend: InferenceBackend::Api,
            explicit_gpu_mem_limit_mb: 0,
            provider_identity: "model-a".to_string(),
            full_text_only: false,
        };

        let first = shared.get(&runtime_a).expect("first engine");
        let reused = shared.get(&runtime_a).expect("reused engine");
        assert!(Arc::ptr_eq(&first, &reused));
        assert_eq!(builds.load(Ordering::SeqCst), 1);

        let runtime_b = WatchRuntime {
            provider_identity: "model-b".to_string(),
            ..runtime_a
        };
        let rebuilt = shared.get(&runtime_b).expect("rebuilt engine");
        assert!(!Arc::ptr_eq(&first, &rebuilt));
        assert_eq!(builds.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn changes_under_excluded_directories_do_not_trigger_updates() {
        let repo = repo_fixture();
        let builds = Arc::new(AtomicUsize::new(0));
        let updates = Arc::new(AtomicUsize::new(0));

        let _handle = start_watching_with(
            repo.path(),
            false,
            TEST_DEBOUNCE,
            &IndexingConfig::default(),
            counting_builder(Arc::clone(&builds), Arc::clone(&updates)),
        )
        .expect("watcher starts");

        let baseline = write_and_settle(&repo.path().join("src/real.rs"), &updates);

        // Include creating a new nested directory under target/ to prove
        // directory churn under excluded subtrees no longer bypasses exclusions.
        std::fs::create_dir_all(repo.path().join("target/debug/deps")).expect("mkdir");
        for i in 0..5 {
            std::fs::write(
                repo.path().join(format!("target/debug/deps/artifact{i}.o")),
                format!("build output {i}"),
            )
            .expect("write");
        }
        std::thread::sleep(TEST_DEBOUNCE * 4);

        assert_eq!(
            updates.load(Ordering::SeqCst),
            baseline,
            "build output under target/ must not trigger an update cycle"
        );
    }

    #[test]
    fn reading_files_does_not_trigger_updates() {
        let repo = repo_fixture();
        let updates = Arc::new(AtomicUsize::new(0));
        let _handle = start_watching_with(
            repo.path(),
            false,
            TEST_DEBOUNCE,
            &IndexingConfig::default(),
            counting_builder(Arc::default(), Arc::clone(&updates)),
        )
        .expect("watcher starts");
        let source = repo.path().join("src/real.rs");
        let baseline = write_and_settle(&source, &updates);

        std::fs::read(&source).expect("read");
        std::thread::sleep(TEST_DEBOUNCE * 4);

        assert_eq!(updates.load(Ordering::SeqCst), baseline);
    }

    #[test]
    fn index_writes_and_vera_lock_never_trigger_updates_even_without_default_excludes() {
        let repo = repo_fixture();
        let builds = Arc::new(AtomicUsize::new(0));
        let updates = Arc::new(AtomicUsize::new(0));
        let indexing = IndexingConfig {
            no_default_excludes: true,
            ..IndexingConfig::default()
        };

        let _handle = start_watching_with(
            repo.path(),
            false,
            TEST_DEBOUNCE,
            &indexing,
            counting_builder(Arc::clone(&builds), Arc::clone(&updates)),
        )
        .expect("watcher starts");

        let baseline = write_and_settle(&repo.path().join("src/real.rs"), &updates);

        std::fs::write(repo.path().join(".vera.lock"), "lock").expect("lock write");
        for i in 0..5 {
            std::fs::write(
                repo.path().join(format!(".vera/chunk{i}.db")),
                format!("index write {i}"),
            )
            .expect("write");
        }
        std::thread::sleep(TEST_DEBOUNCE * 4);

        assert_eq!(
            updates.load(Ordering::SeqCst),
            baseline,
            "writes into the index directory or .vera.lock must never trigger an update cycle"
        );
    }

    #[test]
    fn staging_dir_writes_never_trigger_updates() {
        let repo = repo_fixture();
        let builds = Arc::new(AtomicUsize::new(0));
        let updates = Arc::new(AtomicUsize::new(0));

        let _handle = start_watching_with(
            repo.path(),
            false,
            TEST_DEBOUNCE,
            &IndexingConfig::default(),
            counting_builder(Arc::clone(&builds), Arc::clone(&updates)),
        )
        .expect("watcher starts");

        let baseline = write_and_settle(&repo.path().join("src/real.rs"), &updates);

        for staging in [".vera.build", ".vera.old"] {
            std::fs::create_dir_all(repo.path().join(staging)).expect("staging dir");
            for i in 0..3 {
                std::fs::write(
                    repo.path().join(format!("{staging}/chunk{i}.json")),
                    format!("staging write {i}"),
                )
                .expect("write");
            }
        }
        std::thread::sleep(TEST_DEBOUNCE * 4);

        assert_eq!(
            updates.load(Ordering::SeqCst),
            baseline,
            "writes into index staging directories must never trigger an update cycle"
        );
    }

    #[test]
    fn initial_stale_repository_triggers_catchup_update_on_start() {
        let dir = crate::test_support::repo_indexed_as(
            "pub fn modified_before_watch() {}\n",
            "pub fn indexed_version() {}\n",
        );
        let builds = Arc::new(AtomicUsize::new(0));
        let updates = Arc::new(AtomicUsize::new(0));

        let _handle = start_watching_with(
            dir.path(),
            false,
            TEST_DEBOUNCE,
            &IndexingConfig::default(),
            counting_builder(Arc::clone(&builds), Arc::clone(&updates)),
        )
        .expect("watcher starts");

        assert!(
            wait_until(Duration::from_secs(5), || updates.load(Ordering::SeqCst)
                >= 1),
            "starting a watcher on an already-stale repo must schedule a catch-up update"
        );
    }

    #[test]
    fn replacing_indexed_file_with_excluded_directory_purges_chunks() {
        let repo = tempfile::tempdir().expect("tempdir");
        let target = repo.path().join("target");
        std::fs::write(&target, "fn stale_target_symbol() {}\n").expect("write source");
        let config = VeraConfig::default();

        block_on(index_repository(
            repo.path(),
            &TestProvider,
            &config,
            "test-model",
        ))
        .expect("initial index");

        let index_dir = vera_core::indexing::index_dir(&repo.path().canonicalize().unwrap());
        let metadata = MetadataStore::open(&index_dir.join("metadata.db")).expect("metadata");
        assert!(
            !metadata
                .get_chunks_by_file("target")
                .expect("initial chunks")
                .is_empty(),
            "the regular file must be indexed before the transition"
        );

        let indexing = config.indexing.clone();
        let _handle = start_watching_with(
            repo.path(),
            false,
            TEST_DEBOUNCE,
            &indexing,
            indexing_builder(config),
        )
        .expect("watcher starts");

        std::fs::remove_file(&target).expect("remove source");
        std::fs::create_dir(&target).expect("replace with excluded directory");

        assert!(
            wait_until(Duration::from_secs(10), || metadata
                .get_chunks_by_file("target")
                .expect("chunks after update")
                .is_empty()),
            "the directory transition must trigger an update that purges stale chunks"
        );
    }
}
