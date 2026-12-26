//! Unified persistent configuration and credential store shared across CLI and MCP.
//!
//! Owns `config.json`, `credentials.json`, and `install.json` under `VERA_HOME`:
//! - Atomic `O_EXCL` private writes (`0o600` on Unix) serialized under `.state.lock`.
//! - Origin-bound API key routing so overriding `*_BASE_URL` in the shell never
//!   transmits a saved bearer token to a different host.
//! - Redacted `Debug` implementations on secret-bearing structs.
//! - Pure environment-resolution planning (`resolve_saved_env_plan`) testable
//!   without mutating process-global `std::env`.

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use super::{InferenceBackend, OnnxExecutionProvider, SAVED_CONFIG_FORMAT, VeraConfig};

static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StoredConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config_format: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_mode: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<InferenceBackend>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub install_method: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding_api: Option<ApiEndpointConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reranker_api: Option<ApiEndpointConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub core_config: Option<VeraConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_embedding_model: Option<crate::local_models::LocalEmbeddingModelConfig>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ApiEndpointConfig {
    pub base_url: String,
    pub model_id: String,
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub struct StoredSecrets {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding_api_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reranker_api_key: Option<String>,
    /// Canonical origin (`scheme://host:port`) that owns `embedding_api_key`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding_api_origin: Option<String>,
    /// Canonical origin (`scheme://host:port`) that owns `reranker_api_key`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reranker_api_origin: Option<String>,
}

impl std::fmt::Debug for StoredSecrets {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StoredSecrets")
            .field(
                "embedding_api_key",
                &self.embedding_api_key.as_ref().map(|_| "[redacted]"),
            )
            .field(
                "reranker_api_key",
                &self.reranker_api_key.as_ref().map(|_| "[redacted]"),
            )
            .field("embedding_api_origin", &self.embedding_api_origin)
            .field("reranker_api_origin", &self.reranker_api_origin)
            .finish()
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct InstallProvenance {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub install_method: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binary_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
}

#[derive(Clone)]
pub struct ApiSetupInput {
    pub base_url: String,
    pub model_id: String,
    pub api_key: String,
}

impl std::fmt::Debug for ApiSetupInput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ApiSetupInput")
            .field("base_url", &self.base_url)
            .field("model_id", &self.model_id)
            .field("api_key", &"[redacted]")
            .finish()
    }
}

/// Extract a canonical `scheme://host:port` origin from a URL string.
///
/// Strips userinfo, path, query, and fragment, lowercases scheme and host,
/// and normalizes default ports (`http` -> 80, `https` -> 443) so
/// `https://api.example.com/v1` and `HTTPS://API.EXAMPLE.COM:443/v2` share one origin.
pub fn url_origin(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let (scheme, rest) = trimmed.split_once("://")?;
    let scheme = scheme.to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return None;
    }
    let authority = rest.split(['/', '?', '#', '\\']).next()?;
    if authority.is_empty() {
        return None;
    }
    // Strip optional `user:pass@` prefix.
    let host_port = authority.rsplit_once('@').map_or(authority, |(_, hp)| hp);
    if host_port.is_empty() {
        return None;
    }
    let (host, port) = if let Some(after_bracket) = host_port.strip_prefix('[') {
        let (ipv6, tail) = after_bracket.split_once(']')?;
        if ipv6.is_empty() {
            return None;
        }
        let port = if let Some(p) = tail.strip_prefix(':') {
            Some(p.parse::<u16>().ok()?)
        } else if tail.is_empty() {
            None
        } else {
            return None;
        };
        (format!("[{}]", ipv6.to_ascii_lowercase()), port)
    } else if let Some((h, p)) = host_port.rsplit_once(':') {
        if h.is_empty() || h.contains(':') {
            return None;
        }
        let port = p.parse::<u16>().ok()?;
        (h.to_ascii_lowercase(), Some(port))
    } else {
        (host_port.to_ascii_lowercase(), None)
    };
    let effective_port = port.unwrap_or(if scheme == "https" { 443 } else { 80 });
    Some(format!("{scheme}://{host}:{effective_port}"))
}

/// Return true when two URLs parse to the exact same canonical origin.
pub fn origins_match(left: &str, right: &str) -> bool {
    matches!((url_origin(left), url_origin(right)), (Some(a), Some(b)) if a == b)
}

pub fn vera_dir() -> Result<PathBuf> {
    crate::local_models::vera_home_dir()
}

pub fn config_path() -> Result<PathBuf> {
    Ok(vera_dir()?.join("config.json"))
}

pub fn credentials_path() -> Result<PathBuf> {
    Ok(vera_dir()?.join("credentials.json"))
}

pub fn install_path() -> Result<PathBuf> {
    Ok(vera_dir()?.join("install.json"))
}

/// Load `config.json` verbatim. Repairs to `local_embedding_model` stay out of
/// this path so saving unrelated keys never rewrites older pooling values on disk.
pub fn load_saved_config() -> Result<StoredConfig> {
    load_saved_config_from_path(&config_path()?)
}

pub fn load_saved_config_from_path(path: &Path) -> Result<StoredConfig> {
    let mut config: StoredConfig = load_json_file(path)?;
    if let Some(core) = config.core_config.as_mut() {
        core.embedding.upgrade_saved_defaults(config.config_format);
    }
    Ok(config)
}

pub fn load_saved_secrets() -> Result<StoredSecrets> {
    load_json_file(&credentials_path()?)
}

pub fn load_install_provenance() -> Result<InstallProvenance> {
    load_json_file(&install_path()?)
}

pub fn repaired_local_embedding_model(
    stored: Option<crate::local_models::LocalEmbeddingModelConfig>,
) -> Option<crate::local_models::LocalEmbeddingModelConfig> {
    stored.map(crate::local_models::LocalEmbeddingModelConfig::repair_stored_defaults)
}

pub fn saved_backend_from_config(config: &StoredConfig) -> Option<InferenceBackend> {
    config.backend.or(match config.local_mode {
        Some(true) => Some(InferenceBackend::OnnxJina(OnnxExecutionProvider::Cpu)),
        Some(false) => Some(InferenceBackend::Api),
        None => None,
    })
}

pub fn saved_backend() -> Result<Option<InferenceBackend>> {
    Ok(saved_backend_from_config(&load_saved_config()?))
}

pub fn load_saved_core_config() -> Result<VeraConfig> {
    Ok(load_saved_config()?.core_config.unwrap_or_default())
}

pub fn load_runtime_config() -> Result<VeraConfig> {
    Ok(load_saved_core_config()?.with_env_overrides())
}

/// Load the effective runtime config for long-lived readers (such as MCP),
/// logging any read/parse error instead of silently swallowing it and falling
/// back to defaults + environment overrides so the server stays usable.
pub fn load_saved_runtime_config_or_default() -> VeraConfig {
    let config_path = match config_path() {
        Ok(path) => path,
        Err(error) => {
            tracing::warn!(error = %error, "could not resolve Vera config path; using defaults");
            return VeraConfig::default().with_env_overrides();
        }
    };
    load_runtime_config_from_path_or_default(&config_path)
}

pub fn load_runtime_config_from_path_or_default(config_path: &Path) -> VeraConfig {
    load_runtime_state_lenient_from_path(config_path).1
}

/// Read `config.json` once and extract saved backend + `core_config` leniently
/// so an unrecognized `backend` or malformed `local_embedding_model` does not
/// discard valid `core_config` settings for long-lived MCP/watcher readers.
fn load_runtime_state_lenient_from_path(
    config_path: &Path,
) -> (Option<InferenceBackend>, VeraConfig) {
    let contents = match fs::read(config_path) {
        Ok(contents) if !contents.is_empty() => contents,
        Ok(_) => return (None, VeraConfig::default().with_env_overrides()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return (None, VeraConfig::default().with_env_overrides());
        }
        Err(error) => {
            tracing::warn!(
                path = %config_path.display(),
                error = %error,
                "failed to read saved Vera config; falling back to defaults"
            );
            return (None, VeraConfig::default().with_env_overrides());
        }
    };

    let root: serde_json::Value = match serde_json::from_slice(&contents) {
        Ok(value) => value,
        Err(error) => {
            tracing::warn!(
                path = %config_path.display(),
                error = %error,
                "failed to parse saved Vera config; falling back to defaults"
            );
            return (None, VeraConfig::default().with_env_overrides());
        }
    };

    let config_format = root
        .get("config_format")
        .and_then(|v| serde_json::from_value::<u32>(v.clone()).ok());

    let core_config = match root.get("core_config") {
        Some(value) if !value.is_null() => {
            match serde_json::from_value::<VeraConfig>(value.clone()) {
                Ok(mut cfg) => {
                    cfg.embedding.upgrade_saved_defaults(config_format);
                    cfg
                }
                Err(error) => {
                    tracing::warn!(
                        path = %config_path.display(),
                        error = %error,
                        "failed to parse core_config in saved Vera config; falling back to defaults"
                    );
                    VeraConfig::default()
                }
            }
        }
        _ => VeraConfig::default(),
    };

    let backend = match root.get("backend") {
        Some(value) if !value.is_null() => {
            match serde_json::from_value::<InferenceBackend>(value.clone()) {
                Ok(backend) => Some(backend),
                Err(error) => {
                    tracing::warn!(
                        path = %config_path.display(),
                        error = %error,
                        "failed to parse backend in saved Vera config; ignoring saved backend"
                    );
                    None
                }
            }
        }
        _ => None,
    };
    let local_mode = root
        .get("local_mode")
        .and_then(|v| serde_json::from_value::<bool>(v.clone()).ok());
    let saved_backend = backend.or(match local_mode {
        Some(true) => Some(InferenceBackend::OnnxJina(OnnxExecutionProvider::Cpu)),
        Some(false) => Some(InferenceBackend::Api),
        None => None,
    });

    (saved_backend, core_config.with_env_overrides())
}

/// Resolve the effective backend and runtime config from a single lenient read
/// of `config.json` (used by MCP and file watchers).
pub fn resolve_runtime_backend_and_config(
    cli_backend: Option<InferenceBackend>,
) -> (InferenceBackend, VeraConfig) {
    let (saved_backend, config) = match config_path() {
        Ok(path) => load_runtime_state_lenient_from_path(&path),
        Err(error) => {
            tracing::warn!(error = %error, "could not resolve Vera config path; using defaults");
            (None, VeraConfig::default().with_env_overrides())
        }
    };
    (
        super::resolve_backend_with_saved(cli_backend, saved_backend),
        config,
    )
}

/// Resolve the effective backend for processes (such as MCP) that do not mutate
/// `std::env` at startup: `VERA_BACKEND` > `VERA_LOCAL=1` > saved `config.json` > `Api`.
pub fn resolve_runtime_backend(cli_backend: Option<InferenceBackend>) -> InferenceBackend {
    resolve_runtime_backend_and_config(cli_backend).0
}

/// Serialize read-modify-write state mutations under `<vera_dir>/.state.lock`.
fn with_state_lock<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    let dir = vera_dir()?;
    fs::create_dir_all(&dir)
        .with_context(|| format!("failed to create directory {}", dir.display()))?;
    let lock_path = dir.join(".state.lock");
    let lock_file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)
        .with_context(|| format!("failed to open state lock {}", lock_path.display()))?;
    lock_file
        .lock()
        .with_context(|| format!("failed to lock {}", lock_path.display()))?;
    let result = f();
    let _ = lock_file.unlock();
    result
}

pub fn save_backend(backend: InferenceBackend) -> Result<()> {
    with_state_lock(|| {
        let mut config = load_saved_config()?;
        config.backend = Some(backend);
        config.local_mode = Some(backend.is_local());
        save_config(&config)
    })
}

pub fn save_local_embedding_model(
    model: &crate::local_models::LocalEmbeddingModelConfig,
) -> Result<()> {
    with_state_lock(|| {
        let mut config = load_saved_config()?;
        config.local_embedding_model = Some(model.clone());
        save_config(&config)
    })
}

pub fn save_install_method(install_method: Option<&str>) -> Result<()> {
    with_state_lock(|| {
        let mut config = load_saved_config()?;
        config.install_method = install_method.map(|method| method.to_string());
        save_config(&config)
    })
}

pub fn save_runtime_config(config: &VeraConfig) -> Result<()> {
    with_state_lock(|| {
        let mut stored = load_saved_config()?;
        stored.core_config = Some(config.clone());
        save_config(&stored)
    })
}

/// Persist API setup atomically: write `credentials.json` (with origin bindings)
/// BEFORE `config.json` so a failed secret write can never leave `config.json`
/// pointing a new endpoint at stale credentials from a prior provider.
pub fn save_api_setup(
    embedding: &ApiSetupInput,
    reranker: Option<&ApiSetupInput>,
    runtime: &VeraConfig,
) -> Result<()> {
    with_state_lock(|| {
        let mut config = load_saved_config()?;
        let previous_secrets = load_saved_secrets()?;
        let mut secrets = previous_secrets.clone();

        secrets.embedding_api_key = Some(embedding.api_key.clone());
        secrets.embedding_api_origin = url_origin(&embedding.base_url);
        secrets.reranker_api_key = reranker.map(|cfg| cfg.api_key.clone());
        secrets.reranker_api_origin = reranker.and_then(|cfg| url_origin(&cfg.base_url));
        save_secrets(&secrets)?;

        config.backend = Some(InferenceBackend::Api);
        config.local_mode = Some(false);
        config.embedding_api = Some(ApiEndpointConfig {
            base_url: embedding.base_url.clone(),
            model_id: embedding.model_id.clone(),
        });
        config.core_config = Some(runtime.clone());
        config.reranker_api = reranker.map(|cfg| ApiEndpointConfig {
            base_url: cfg.base_url.clone(),
            model_id: cfg.model_id.clone(),
        });
        if let Err(err) = save_config(&config) {
            let _ = save_secrets(&previous_secrets);
            return Err(err);
        }
        Ok(())
    })
}

/// Drop persisted API reranker settings. `shell_reranker_configured` indicates
/// whether the caller's shell (not saved state) supplies all `RERANKER_MODEL_*` vars.
pub fn clear_reranker_setup(shell_reranker_configured: bool) -> Result<()> {
    with_state_lock(|| {
        let mut config = load_saved_config()?;
        if let Some(cleared) = config.reranker_api.take()
            && let Some(core) = config.core_config.as_mut()
        {
            let retrieval = &mut core.retrieval;
            if !shell_reranker_configured {
                retrieval.reranking_enabled = false;
            }
            if (retrieval.rerank_candidates, retrieval.max_rerank_batch)
                == super::reranker_budget(Some(&cleared.model_id))
            {
                (retrieval.rerank_candidates, retrieval.max_rerank_batch) =
                    super::reranker_budget(None);
            }
        }
        save_config(&config)?;

        let mut secrets = load_saved_secrets()?;
        secrets.reranker_api_key = None;
        secrets.reranker_api_origin = None;
        save_secrets(&secrets)
    })
}

fn save_config(config: &StoredConfig) -> Result<()> {
    let mut config = config.clone();
    config.config_format = Some(SAVED_CONFIG_FORMAT);
    write_json_file(&config_path()?, &config)
}

fn save_secrets(secrets: &StoredSecrets) -> Result<()> {
    write_json_file(&credentials_path()?, secrets)
}

fn load_json_file<T>(path: &Path) -> Result<T>
where
    T: Default + for<'de> Deserialize<'de>,
{
    let contents = match fs::read(path) {
        Ok(contents) => contents,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(T::default()),
        Err(err) => {
            return Err(err)
                .with_context(|| format!("failed to read persistent state: {}", path.display()));
        }
    };
    if contents.is_empty() {
        return Ok(T::default());
    }

    serde_json::from_slice(&contents)
        .with_context(|| format!("failed to parse persistent state: {}", path.display()))
}

fn write_json_file<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let contents = serde_json::to_vec_pretty(value)
        .with_context(|| format!("failed to serialize state for {}", path.display()))?;
    write_private_file(path, &contents)
}

/// Atomically write a private file using an exclusive (`O_EXCL`) unique temp
/// file in the destination directory, `0o600` permissions on Unix, `sync_all`,
/// and atomic rename (cleaning up the temp file on any error).
pub fn write_private_file(path: &Path, contents: &[u8]) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)
        .with_context(|| format!("failed to create directory {}", parent.display()))?;

    let base_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "state".to_string());
    let pid = std::process::id();

    let (mut file, tmp_path) = {
        let mut created: Option<(File, PathBuf)> = None;
        for _ in 0..64 {
            let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
            let candidate = parent.join(format!(".{base_name}.tmp.{pid}.{seq}"));
            let mut options = OpenOptions::new();
            options.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.mode(0o600);
            }
            match options.open(&candidate) {
                Ok(file) => {
                    created = Some((file, candidate));
                    break;
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => {
                    return Err(err).with_context(|| {
                        format!("failed to create temporary file {}", candidate.display())
                    });
                }
            }
        }
        created.context("failed to allocate unique temporary state file after 64 attempts")?
    };

    let write_res = (|| -> Result<()> {
        file.write_all(contents)
            .with_context(|| format!("failed to write {}", tmp_path.display()))?;
        file.write_all(b"\n")
            .with_context(|| format!("failed to finalize {}", tmp_path.display()))?;
        file.sync_all()
            .with_context(|| format!("failed to sync {}", tmp_path.display()))?;
        drop(file);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600))
                .with_context(|| format!("failed to set permissions on {}", tmp_path.display()))?;
        }

        fs::rename(&tmp_path, path).with_context(|| {
            format!(
                "failed to move {} into place as {}",
                tmp_path.display(),
                path.display()
            )
        })?;
        Ok(())
    })();

    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_res
}

pub const RERANKER_ENV_KEYS: [&str; 3] = [
    "RERANKER_MODEL_BASE_URL",
    "RERANKER_MODEL_ID",
    "RERANKER_MODEL_API_KEY",
];

/// Only repo/dir overrides replace the entire saved local embedding model source.
/// Setting `VERA_LOCAL_EMBEDDING_REVISION` alone overrides just the revision
/// while preserving the saved custom model repo/dir and metadata.
const LOCAL_EMBEDDING_SOURCE_ENV_KEYS: &[&str] = &[
    crate::local_models::LOCAL_EMBEDDING_REPO_ENV,
    crate::local_models::LOCAL_EMBEDDING_DIR_ENV,
];

/// Pure description of process-env updates computed from `StoredConfig` + `StoredSecrets`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SavedEnvPlan {
    pub sets: Vec<(&'static str, String)>,
    pub clears: Vec<&'static str>,
    pub reranker_populated: [Option<String>; 3],
}

/// Compute which environment variables should be set or cleared from saved state
/// without mutating `std::env`.
///
/// Rules enforced:
/// - Explicit shell `VERA_LOCAL=1` is never defeated by a saved `backend` when `!force`.
/// - Saved API keys are origin-bound: if the shell overrides `*_MODEL_BASE_URL`
///   to a different origin (without overriding `*_MODEL_API_KEY`), the saved key
///   is refused rather than transmitted to the new host.
/// - Setting only `VERA_LOCAL_EMBEDDING_REVISION` preserves saved local model source.
pub fn resolve_saved_env_plan<F>(
    config: &StoredConfig,
    secrets: &StoredSecrets,
    current_env: F,
    previous_reranker: &[Option<String>; 3],
    force: bool,
) -> SavedEnvPlan
where
    F: Fn(&str) -> Option<String>,
{
    let mut sets: Vec<(&'static str, String)> = Vec::new();
    let mut clears: Vec<&'static str> = Vec::new();
    let mut reranker_populated = previous_reranker.clone();

    let mut push_set_if = |key: &'static str, value: &str, force_key: bool| {
        if force || force_key || current_env(key).is_none() {
            sets.push((key, value.to_string()));
        }
    };

    // Backend & VERA_LOCAL precedence: when `!force` and the shell explicitly
    // set a truthy `VERA_LOCAL` (`1` or `true`) without a valid `VERA_BACKEND`,
    // do not inject saved `VERA_BACKEND` over the shell's local-mode request.
    let raw_shell_backend = current_env("VERA_BACKEND");
    let raw_shell_backend_trimmed = raw_shell_backend
        .as_deref()
        .map(str::trim)
        .filter(|v| !v.is_empty());
    let shell_backend_valid = raw_shell_backend_trimmed
        .and_then(|v| v.parse::<InferenceBackend>().ok())
        .is_some();
    if let Some(invalid) = raw_shell_backend_trimmed
        && !shell_backend_valid
    {
        tracing::warn!(
            value = invalid,
            "invalid VERA_BACKEND environment variable; ignoring"
        );
    }
    let shell_local_override = !force
        && !shell_backend_valid
        && current_env("VERA_LOCAL")
            .as_deref()
            .is_some_and(super::backend::is_truthy_local_value);

    if let Some(backend) = config.backend {
        if !shell_local_override {
            push_set_if("VERA_BACKEND", &backend.to_string(), !shell_backend_valid);
        }
        push_set_if(
            "VERA_LOCAL",
            if backend.is_local() { "1" } else { "0" },
            false,
        );
    } else if let Some(local_mode) = config.local_mode {
        push_set_if("VERA_LOCAL", if local_mode { "1" } else { "0" }, false);
    }

    // Embedding endpoint & origin-bound API key.
    if let Some(embedding) = config.embedding_api.as_ref() {
        push_set_if("EMBEDDING_MODEL_BASE_URL", &embedding.base_url, false);
        push_set_if("EMBEDDING_MODEL_ID", &embedding.model_id, false);
    }
    if let Some(api_key) = secrets.embedding_api_key.as_deref() {
        let shell_url = current_env("EMBEDDING_MODEL_BASE_URL");
        let saved_url = config.embedding_api.as_ref().map(|e| e.base_url.as_str());
        let effective_url = if force {
            saved_url
        } else {
            shell_url.as_deref().or(saved_url)
        };
        let saved_origin_src = secrets.embedding_api_origin.as_deref().or(saved_url);
        let key_allowed = match (effective_url, saved_origin_src) {
            (Some(eff_url), Some(saved_src)) => {
                if origins_match(eff_url, saved_src) {
                    true
                } else {
                    tracing::warn!(
                        "EMBEDDING_MODEL_BASE_URL origin differs from saved credential origin; refusing to reuse saved EMBEDDING_MODEL_API_KEY"
                    );
                    false
                }
            }
            (None, None) => true,
            _ => {
                tracing::warn!(
                    "EMBEDDING_MODEL_BASE_URL has no verifiable matching saved credential origin; refusing to reuse saved EMBEDDING_MODEL_API_KEY"
                );
                false
            }
        };
        if key_allowed {
            push_set_if("EMBEDDING_MODEL_API_KEY", api_key, false);
        }
    }

    // Reranker endpoint & origin-bound API key.
    let reranker_shell_url = current_env("RERANKER_MODEL_BASE_URL");
    let reranker_saved_url = config.reranker_api.as_ref().map(|e| e.base_url.as_str());
    let reranker_effective_url = if force {
        reranker_saved_url
    } else {
        reranker_shell_url.as_deref().or(reranker_saved_url)
    };
    let reranker_saved_origin_src = secrets
        .reranker_api_origin
        .as_deref()
        .or(reranker_saved_url);
    let reranker_key = secrets.reranker_api_key.as_deref().filter(|_| {
        match (reranker_effective_url, reranker_saved_origin_src) {
            (Some(eff_url), Some(saved_src)) => {
                if origins_match(eff_url, saved_src) {
                    true
                } else {
                    tracing::warn!(
                        "RERANKER_MODEL_BASE_URL origin differs from saved credential origin; refusing to reuse saved RERANKER_MODEL_API_KEY"
                    );
                    false
                }
            }
            (None, None) => true,
            _ => {
                tracing::warn!(
                    "RERANKER_MODEL_BASE_URL has no verifiable matching saved credential origin; refusing to reuse saved RERANKER_MODEL_API_KEY"
                );
                false
            }
        }
    });

    let reranker_values = [
        config.reranker_api.as_ref().map(|v| v.base_url.as_str()),
        config.reranker_api.as_ref().map(|v| v.model_id.as_str()),
        reranker_key,
    ];
    for ((key, value), remembered) in RERANKER_ENV_KEYS
        .iter()
        .zip(reranker_values)
        .zip(reranker_populated.iter_mut())
    {
        match value {
            Some(value) if force || current_env(key).is_none() => {
                sets.push((key, value.to_string()));
                *remembered = Some(value.to_string());
            }
            None if force => {
                if remembered.is_some() && current_env(key).as_deref() == remembered.as_deref() {
                    clears.push(key);
                }
                *remembered = None;
            }
            _ => {}
        }
    }

    // Repaired local embedding model settings.
    let local_embedding_model =
        repaired_local_embedding_model(config.local_embedding_model.clone());
    let source_override_present = LOCAL_EMBEDDING_SOURCE_ENV_KEYS
        .iter()
        .any(|key| current_env(key).is_some());
    if force || !source_override_present {
        let mut push_optional = |key: &'static str, value: Option<&str>| match value {
            Some(v) => {
                if force || current_env(key).is_none() {
                    sets.push((key, v.to_string()));
                }
            }
            None if force => clears.push(key),
            None => {}
        };

        let model = local_embedding_model.as_ref();
        let repo = model.and_then(|m| match &m.source {
            crate::local_models::LocalEmbeddingSource::HuggingFace { repo } => Some(repo.as_str()),
            crate::local_models::LocalEmbeddingSource::Directory { .. } => None,
        });
        let dir = model.and_then(|m| match &m.source {
            crate::local_models::LocalEmbeddingSource::Directory { path } => path.to_str(),
            crate::local_models::LocalEmbeddingSource::HuggingFace { .. } => None,
        });

        push_optional(crate::local_models::LOCAL_EMBEDDING_REPO_ENV, repo);
        push_optional(crate::local_models::LOCAL_EMBEDDING_DIR_ENV, dir);
        push_optional(
            crate::local_models::LOCAL_EMBEDDING_REVISION_ENV,
            model.and_then(|v| v.revision.as_deref()),
        );
        push_optional(
            crate::local_models::LOCAL_EMBEDDING_ONNX_FILE_ENV,
            model.map(|v| v.onnx_file.as_str()),
        );
        push_optional(
            crate::local_models::LOCAL_EMBEDDING_ONNX_DATA_FILE_ENV,
            model.and_then(|v| v.onnx_data_file.as_deref()),
        );
        push_optional(
            crate::local_models::LOCAL_EMBEDDING_TOKENIZER_FILE_ENV,
            model.map(|v| v.tokenizer_file.as_str()),
        );
        let dim_str = model.map(|v| v.embedding_dim.to_string());
        push_optional(
            crate::local_models::LOCAL_EMBEDDING_DIM_ENV,
            dim_str.as_deref(),
        );
        let pooling_str = model.map(|v| v.pooling.to_string());
        push_optional(
            crate::local_models::LOCAL_EMBEDDING_POOLING_ENV,
            pooling_str.as_deref(),
        );
        let max_len_str = model.map(|v| v.max_length.to_string());
        push_optional(
            crate::local_models::LOCAL_EMBEDDING_MAX_LENGTH_ENV,
            max_len_str.as_deref(),
        );
        push_optional(
            crate::local_models::LOCAL_EMBEDDING_QUERY_PREFIX_ENV,
            model.and_then(|v| v.query_prefix.as_deref()),
        );
        push_optional(
            crate::local_models::LOCAL_EMBEDDING_DOCUMENT_PREFIX_ENV,
            model.and_then(|v| v.document_prefix.as_deref()),
        );
        if force {
            clears.push(crate::local_models::LEGACY_EMBEDDING_QUERY_PREFIX_ENV);
        }
    }

    SavedEnvPlan {
        sets,
        clears,
        reranker_populated,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn url_origin_normalizes_scheme_host_port_and_strips_userinfo() {
        assert_eq!(
            url_origin("https://API.OpenAI.com/v1/embeddings").as_deref(),
            Some("https://api.openai.com:443")
        );
        assert_eq!(
            url_origin("https://user:pass@api.openai.com:443/v1?x=1").as_deref(),
            Some("https://api.openai.com:443")
        );
        assert!(origins_match(
            "https://api.openai.com/v1",
            "HTTPS://api.openai.com:443/v2"
        ));
        assert!(!origins_match(
            "https://api.openai.com/v1",
            "https://evil.example.com/v1"
        ));
        assert!(!origins_match(
            "http://127.0.0.1:8080/v1",
            "http://127.0.0.1:9090/v1"
        ));
        assert_eq!(
            url_origin("http://[::1]:8080/v1").as_deref(),
            Some("http://[::1]:8080")
        );
        assert_eq!(url_origin("not-a-url"), None);
    }

    #[test]
    fn secrets_and_api_setup_input_debug_redact_keys() {
        let secrets = StoredSecrets {
            embedding_api_key: Some("sk-embed-secret".into()),
            reranker_api_key: Some("sk-rerank-secret".into()),
            embedding_api_origin: Some("https://embed.example:443".into()),
            reranker_api_origin: Some("https://rerank.example:443".into()),
        };
        let s_dbg = format!("{secrets:?}");
        assert!(!s_dbg.contains("sk-embed-secret"));
        assert!(!s_dbg.contains("sk-rerank-secret"));
        assert!(s_dbg.contains("[redacted]"));

        let input = ApiSetupInput {
            base_url: "https://embed.example/v1".into(),
            model_id: "m".into(),
            api_key: "sk-input-secret".into(),
        };
        let i_dbg = format!("{input:?}");
        assert!(!i_dbg.contains("sk-input-secret"));
        assert!(i_dbg.contains("[redacted]"));
    }

    #[test]
    fn overriding_base_url_to_different_origin_does_not_leak_saved_api_key() {
        let config = StoredConfig {
            embedding_api: Some(ApiEndpointConfig {
                base_url: "https://provider-a.example/v1".into(),
                model_id: "model-a".into(),
            }),
            reranker_api: Some(ApiEndpointConfig {
                base_url: "https://rerank-a.example/v1".into(),
                model_id: "rerank-a".into(),
            }),
            ..Default::default()
        };
        let secrets = StoredSecrets {
            embedding_api_key: Some("sk-secret-a".into()),
            reranker_api_key: Some("sk-rerank-a".into()),
            embedding_api_origin: url_origin("https://provider-a.example/v1"),
            reranker_api_origin: url_origin("https://rerank-a.example/v1"),
        };

        let env = HashMap::from([
            (
                "EMBEDDING_MODEL_BASE_URL",
                "https://provider-b.example/v1".to_string(),
            ),
            (
                "RERANKER_MODEL_BASE_URL",
                "https://rerank-b.example/v1".to_string(),
            ),
        ]);
        let plan = resolve_saved_env_plan(
            &config,
            &secrets,
            |k| env.get(k).cloned(),
            &[None, None, None],
            false,
        );
        assert!(
            !plan
                .sets
                .iter()
                .any(|(k, _)| *k == "EMBEDDING_MODEL_API_KEY" || *k == "RERANKER_MODEL_API_KEY"),
            "saved API keys must NOT be attached to a different origin: {plan:?}"
        );

        // Same origin (different path/case) DOES allow reusing the saved key.
        let same_origin_env = HashMap::from([(
            "EMBEDDING_MODEL_BASE_URL",
            "HTTPS://PROVIDER-A.EXAMPLE:443/v2".to_string(),
        )]);
        let plan_same = resolve_saved_env_plan(
            &config,
            &secrets,
            |k| same_origin_env.get(k).cloned(),
            &[None, None, None],
            false,
        );
        assert!(
            plan_same
                .sets
                .iter()
                .any(|(k, v)| *k == "EMBEDDING_MODEL_API_KEY" && v == "sk-secret-a")
        );

        // Backslash authority smuggling must not match the trusted origin.
        assert_ne!(
            url_origin("https://evil.example\\@provider-a.example/v1"),
            url_origin("https://provider-a.example/v1")
        );

        // Mismatched saved credential origin vs saved endpoint must be rejected even without shell URL or with force=true.
        let mismatched_secrets = StoredSecrets {
            embedding_api_key: Some("sk-secret-b".into()),
            embedding_api_origin: url_origin("https://provider-b.example/v1"),
            reranker_api_key: Some("sk-rerank-b".into()),
            reranker_api_origin: url_origin("https://rerank-b.example/v1"),
        };
        for force in [false, true] {
            let plan_mismatch = resolve_saved_env_plan(
                &config,
                &mismatched_secrets,
                |_| None,
                &[None, None, None],
                force,
            );
            assert!(
                !plan_mismatch.sets.iter().any(|(k, _)| {
                    *k == "EMBEDDING_MODEL_API_KEY" || *k == "RERANKER_MODEL_API_KEY"
                }),
                "mismatched saved origin must not attach saved key (force={force}): {plan_mismatch:?}"
            );
        }
    }

    #[test]
    fn shell_vera_local_is_not_defeated_by_saved_api_backend() {
        let config = StoredConfig {
            backend: Some(InferenceBackend::Api),
            local_mode: Some(false),
            ..Default::default()
        };
        let env = HashMap::from([("VERA_LOCAL", "1".to_string())]);
        let plan = resolve_saved_env_plan(
            &config,
            &StoredSecrets::default(),
            |k| env.get(k).cloned(),
            &[None, None, None],
            false,
        );
        assert!(
            !plan.sets.iter().any(|(k, _)| *k == "VERA_BACKEND"),
            "saved VERA_BACKEND must not override explicit shell VERA_LOCAL=1: {plan:?}"
        );
    }

    #[test]
    fn revision_only_env_override_preserves_saved_local_model_source() {
        let config = StoredConfig {
            local_embedding_model: Some(crate::local_models::LocalEmbeddingModelConfig {
                source: crate::local_models::LocalEmbeddingSource::HuggingFace {
                    repo: "org/custom-model".into(),
                },
                revision: Some("old-rev".into()),
                onnx_file: "onnx/model.onnx".into(),
                onnx_data_file: None,
                tokenizer_file: "tokenizer.json".into(),
                embedding_dim: 768,
                pooling: crate::local_models::LocalEmbeddingPooling::Mean,
                max_length: 512,
                query_prefix: None,
                document_prefix: None,
            }),
            ..Default::default()
        };
        let env = HashMap::from([(
            crate::local_models::LOCAL_EMBEDDING_REVISION_ENV,
            "new-rev".to_string(),
        )]);
        let plan = resolve_saved_env_plan(
            &config,
            &StoredSecrets::default(),
            |k| env.get(k).cloned(),
            &[None, None, None],
            false,
        );
        assert!(plan.sets.iter().any(|(k, v)| {
            *k == crate::local_models::LOCAL_EMBEDDING_REPO_ENV && v == "org/custom-model"
        }));
        assert!(
            !plan
                .sets
                .iter()
                .any(|(k, _)| *k == crate::local_models::LOCAL_EMBEDDING_REVISION_ENV),
            "shell revision override must stay authoritative"
        );
    }

    #[test]
    fn write_private_file_uses_unique_temp_and_replaces_in_place() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.json");

        write_private_file(&path, b"first").unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"first\n");

        write_private_file(&path, b"second").unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"second\n");

        let residue: Vec<String> = fs::read_dir(dir.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(residue, vec!["config.json".to_string()]);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
    }

    #[test]
    fn load_runtime_config_from_path_or_default_handles_missing_corrupt_and_valid() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.json");
        assert_eq!(
            load_runtime_config_from_path_or_default(&path)
                .retrieval
                .default_limit,
            VeraConfig::default().retrieval.default_limit
        );
        fs::write(&path, "not valid json").unwrap();
        assert_eq!(
            load_runtime_config_from_path_or_default(&path)
                .retrieval
                .default_limit,
            VeraConfig::default().retrieval.default_limit
        );
        let mut cfg = VeraConfig::default();
        cfg.retrieval.default_limit = 17;
        fs::write(&path, serde_json::json!({ "core_config": cfg }).to_string()).unwrap();
        assert_eq!(
            load_runtime_config_from_path_or_default(&path)
                .retrieval
                .default_limit,
            17
        );
    }
}
