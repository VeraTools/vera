//! Persistent CLI state backed by `vera_core::config::store`.

use std::ffi::OsString;
use std::path::PathBuf;
use std::sync::Mutex;

use anyhow::{Context, Result};
use vera_core::config::store::{self, RERANKER_ENV_KEYS};

#[cfg(test)]
pub use vera_core::config::store::ApiEndpointConfig;
pub use vera_core::config::store::{
    ApiSetupInput, InstallProvenance, StoredConfig, config_path, credentials_path,
    load_install_provenance, load_runtime_config, load_saved_config, load_saved_core_config,
    load_saved_secrets, save_api_setup, save_backend, save_install_method,
    save_local_embedding_model, save_runtime_config, saved_backend, vera_dir,
};

pub fn user_home_dir() -> Result<PathBuf> {
    if let Ok(path) = std::env::var("VERA_USER_HOME")
        && !path.trim().is_empty()
    {
        return Ok(PathBuf::from(path));
    }
    dirs::home_dir().context("Could not find home directory")
}

// Remember only values Vera populated; shell overrides must survive a local switch.
static RERANKER_ENV_FROM_STATE: Mutex<[Option<OsString>; 3]> = Mutex::new([None, None, None]);

/// Drop persisted API reranker settings. Called when selecting a local
/// backend so local mode cannot silently rerank through a stale saved
/// endpoint; shell-set `RERANKER_MODEL_*` vars still signal explicit intent.
pub fn clear_reranker_setup() -> Result<()> {
    store::clear_reranker_setup(shell_reranker_configured())
}

pub fn apply_saved_env() -> Result<()> {
    apply_saved_env_impl(false)
}

pub fn apply_saved_env_force() -> Result<()> {
    apply_saved_env_impl(true)
}

fn apply_saved_env_impl(force: bool) -> Result<()> {
    let config = load_saved_config()?;
    let secrets = load_saved_secrets()?;

    let mut populated = RERANKER_ENV_FROM_STATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let prev_strings: [Option<String>; 3] = [
        populated[0]
            .as_ref()
            .and_then(|v| v.to_str().map(ToString::to_string)),
        populated[1]
            .as_ref()
            .and_then(|v| v.to_str().map(ToString::to_string)),
        populated[2]
            .as_ref()
            .and_then(|v| v.to_str().map(ToString::to_string)),
    ];

    let plan = store::resolve_saved_env_plan(
        &config,
        &secrets,
        |key| std::env::var(key).ok(),
        &prev_strings,
        force,
    );

    for (key, value) in &plan.sets {
        set_process_env(key, value);
    }
    for key in &plan.clears {
        clear_process_env(key);
    }
    for (slot, value) in populated.iter_mut().zip(plan.reranker_populated) {
        *slot = value.map(OsString::from);
    }

    Ok(())
}

/// Whether the shell, not saved state, supplies every `RERANKER_MODEL_*` value.
/// Blank values count as unset, matching how setup reads them.
fn shell_reranker_configured() -> bool {
    let populated = RERANKER_ENV_FROM_STATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    RERANKER_ENV_KEYS
        .iter()
        .zip(populated.iter())
        .all(|(key, remembered)| {
            std::env::var_os(key).is_some_and(|value| {
                value.to_str().is_some_and(|text| !text.trim().is_empty())
                    && Some(&value) != remembered.as_ref()
            })
        })
}

fn set_process_env(key: &str, value: &str) {
    // SAFETY: Called only during single-threaded CLI startup (`main.rs`) or
    // after setup/repair drop their download runtimes and before native
    // inference or background worker threads are spawned. Tests run these
    // paths in isolated child processes rather than mutating shared libtest env.
    unsafe {
        std::env::set_var(key, value);
    }
}

fn clear_process_env(key: &str) {
    // SAFETY: Shares `set_process_env`'s single-threaded startup/setup boundary.
    unsafe {
        std::env::remove_var(key);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    /// Spawn an isolated child test binary with a clean temporary `VERA_HOME`
    /// and explicit environment overrides — never mutating process-global env
    /// across sibling libtest threads.
    fn run_isolated_probe(
        probe_name: &str,
        config_json: Option<&str>,
        extra_env: &[(&str, Option<&str>)],
    ) {
        let dir = tempfile::tempdir().unwrap();
        if let Some(contents) = config_json {
            fs::write(dir.path().join("config.json"), contents).unwrap();
        }
        let mut command = std::process::Command::new(std::env::current_exe().unwrap());
        command
            .args([probe_name, "--exact", "--ignored", "--nocapture"])
            .env("VERA_HOME", dir.path());
        for key in [
            "VERA_BACKEND",
            "VERA_LOCAL",
            "EMBEDDING_MODEL_BASE_URL",
            "EMBEDDING_MODEL_ID",
            "EMBEDDING_MODEL_API_KEY",
            "RERANKER_MODEL_BASE_URL",
            "RERANKER_MODEL_ID",
            "RERANKER_MODEL_API_KEY",
            vera_core::local_models::LOCAL_EMBEDDING_REPO_ENV,
            vera_core::local_models::LOCAL_EMBEDDING_DIR_ENV,
            vera_core::local_models::LOCAL_EMBEDDING_REVISION_ENV,
            vera_core::local_models::LOCAL_EMBEDDING_ONNX_FILE_ENV,
            vera_core::local_models::LOCAL_EMBEDDING_ONNX_DATA_FILE_ENV,
            vera_core::local_models::LOCAL_EMBEDDING_TOKENIZER_FILE_ENV,
            vera_core::local_models::LOCAL_EMBEDDING_DIM_ENV,
            vera_core::local_models::LOCAL_EMBEDDING_POOLING_ENV,
            vera_core::local_models::LOCAL_EMBEDDING_MAX_LENGTH_ENV,
            vera_core::local_models::LOCAL_EMBEDDING_QUERY_PREFIX_ENV,
            vera_core::local_models::LOCAL_EMBEDDING_DOCUMENT_PREFIX_ENV,
            vera_core::local_models::LEGACY_EMBEDDING_QUERY_PREFIX_ENV,
        ] {
            command.env_remove(key);
        }
        for (key, value) in extra_env {
            match value {
                Some(v) => {
                    command.env(key, v);
                }
                None => {
                    command.env_remove(key);
                }
            }
        }
        let output = command.output().unwrap();
        assert!(
            output.status.success(),
            "child {probe_name} failed: {}\n{}\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    const LEGACY_JINA_CONFIG: &str = r#"{
      "local_embedding_model": {
        "source": {"source": "hugging-face",
                   "repo": "jinaai/jina-embeddings-v5-text-nano-retrieval"},
        "onnx_file": "onnx/model_quantized.onnx",
        "onnx_data_file": "onnx/model_quantized.onnx_data",
        "tokenizer_file": "tokenizer.json",
        "embedding_dim": 768,
        "pooling": "mean",
        "max_length": 512
      }
    }"#;

    const STORED_DOCUMENT_PREFIX_CONFIG: &str = r#"{
      "local_embedding_model": {
        "source": {"source": "hugging-face",
                   "repo": "jinaai/jina-embeddings-v5-text-nano-retrieval"},
        "onnx_file": "onnx/model_quantized.onnx",
        "onnx_data_file": "onnx/model_quantized.onnx_data",
        "tokenizer_file": "tokenizer.json",
        "embedding_dim": 768,
        "pooling": "last-token",
        "max_length": 512,
        "query_prefix": "Query:",
        "document_prefix": "Passage:"
      }
    }"#;

    const STORED_QUERY_PREFIX_ONLY_CONFIG: &str = r#"{
      "local_embedding_model": {
        "source": {"source": "hugging-face",
                   "repo": "jinaai/jina-embeddings-v5-text-nano-retrieval"},
        "onnx_file": "onnx/model_quantized.onnx",
        "tokenizer_file": "tokenizer.json",
        "embedding_dim": 384,
        "pooling": "cls",
        "max_length": 256,
        "query_prefix": "Ask:"
      }
    }"#;

    const STORED_REVISION_CONFIG: &str = r#"{
      "local_embedding_model": {
        "source": {"source": "hugging-face",
                   "repo": "org/model"},
        "revision": "d59c919d0159aea2c19ed7d04288fcdd048d0f9c",
        "onnx_file": "onnx/model.onnx",
        "tokenizer_file": "tokenizer.json",
        "embedding_dim": 768,
        "pooling": "mean",
        "max_length": 512
      }
    }"#;

    fn stored_pooling_on_disk() -> String {
        let raw = fs::read(config_path().unwrap()).unwrap();
        let value: serde_json::Value = serde_json::from_slice(&raw).unwrap();
        value["local_embedding_model"]["pooling"]
            .as_str()
            .expect("stored config should still carry a pooling field")
            .to_string()
    }

    #[test]
    fn config_edits_do_not_save_environment_overrides() {
        for value in [Some("valid"), None, Some("invalid")] {
            let mut env: Vec<(&str, Option<&str>)> = Vec::new();
            for (key, valid) in [
                ("VERA_RANKING_DEFINITION_BOOST", "0"),
                ("VERA_MAX_OUTPUT_CHARS", "777"),
                ("VERA_RERANK_TIMEOUT_SECS", "9"),
                ("VERA_LOCAL", "1"),
            ] {
                let mapped = match value {
                    Some("valid") => Some(valid),
                    Some(other) => Some(other),
                    None => None,
                };
                env.push((key, mapped));
            }
            run_isolated_probe(
                "state::tests::config_edits_do_not_save_environment_overrides_probe",
                None,
                &env,
            );
        }
    }

    #[test]
    #[ignore = "driven by config_edits_do_not_save_environment_overrides"]
    fn config_edits_do_not_save_environment_overrides_probe() {
        let mut expected = vera_core::config::VeraConfig::default();
        expected.retrieval.default_limit = 7;
        crate::commands::config::run(
            &["set".into(), "retrieval.default_limit".into(), "7".into()],
            false,
        )
        .unwrap();
        let raw: serde_json::Value =
            serde_json::from_slice(&fs::read(config_path().unwrap()).unwrap()).unwrap();
        assert_eq!(raw["core_config"], serde_json::to_value(&expected).unwrap());

        crate::commands::config::run(
            &[
                "set".into(),
                "retrieval.max_output_chars".into(),
                "321".into(),
            ],
            false,
        )
        .unwrap();
        expected.retrieval.max_output_chars = 321;
        let saved = load_saved_core_config().unwrap();
        assert_eq!(
            serde_json::to_value(&saved).unwrap(),
            serde_json::to_value(&expected).unwrap()
        );
        let runtime = load_runtime_config().unwrap();
        if std::env::var("VERA_MAX_OUTPUT_CHARS").as_deref() == Ok("777") {
            assert_eq!(runtime.retrieval.max_output_chars, 777);
            assert_eq!(runtime.retrieval.reranker_timeout_secs, 9);
            assert!(!runtime.retrieval.ranking_definition_boost);
        } else {
            assert_eq!(runtime.retrieval.max_output_chars, 321);
            assert_eq!(runtime.retrieval.reranker_timeout_secs, 30);
            assert!(runtime.retrieval.ranking_definition_boost);
        }

        let embedding = ApiSetupInput {
            base_url: "https://embedding.example".into(),
            model_id: "embedding".into(),
            api_key: "fixture-key".into(),
        };
        save_api_setup(&embedding, None, &saved).unwrap();
        let raw: serde_json::Value =
            serde_json::from_slice(&fs::read(config_path().unwrap()).unwrap()).unwrap();
        assert_eq!(raw["core_config"], serde_json::to_value(expected).unwrap());
    }

    #[test]
    fn saved_state_lifecycle_and_env_propagation() {
        run_isolated_probe("state::tests::saved_state_lifecycle_probe", Some("{}"), &[]);
        run_isolated_probe(
            "state::tests::legacy_jina_repair_probe",
            Some(LEGACY_JINA_CONFIG),
            &[(
                vera_core::local_models::LOCAL_EMBEDDING_REVISION_ENV,
                Some("stale-revision"),
            )],
        );
        run_isolated_probe(
            "state::tests::stored_prefix_and_revision_probe",
            Some(STORED_DOCUMENT_PREFIX_CONFIG),
            &[],
        );
        run_isolated_probe(
            "state::tests::stored_query_prefix_only_probe",
            Some(STORED_QUERY_PREFIX_ONLY_CONFIG),
            &[(
                vera_core::local_models::LOCAL_EMBEDDING_DOCUMENT_PREFIX_ENV,
                Some("Stale-Passage-Marker:"),
            )],
        );
        run_isolated_probe(
            "state::tests::stored_revision_probe",
            Some(STORED_REVISION_CONFIG),
            &[],
        );
        run_isolated_probe(
            "state::tests::shell_reranker_preservation_probe",
            Some("{}"),
            &[
                (
                    "RERANKER_MODEL_BASE_URL",
                    Some("https://shell-reranker.example"),
                ),
                ("RERANKER_MODEL_ID", Some("shell-reranker")),
                ("RERANKER_MODEL_API_KEY", Some("shell-reranker-key")),
            ],
        );
        run_isolated_probe(
            "state::tests::blank_shell_reranker_and_stale_revision_probe",
            Some(STORED_QUERY_PREFIX_ONLY_CONFIG),
            &[
                ("RERANKER_MODEL_BASE_URL", Some("   ")),
                ("RERANKER_MODEL_ID", Some("shell-reranker")),
                ("RERANKER_MODEL_API_KEY", Some("shell-reranker-key")),
                (
                    vera_core::local_models::LOCAL_EMBEDDING_REVISION_ENV,
                    Some("stale-revision"),
                ),
            ],
        );
    }

    #[test]
    #[ignore = "driven by saved_state_lifecycle_and_env_propagation"]
    fn saved_state_lifecycle_probe() {
        // Pre-v2 pinned defaults upgrade once and explicit values stay.
        let mut dump = vera_core::config::VeraConfig::default();
        dump.embedding.max_concurrent_requests = 2;
        dump.embedding.max_in_flight_inputs = 16;
        dump.embedding.timeout_secs = 60;
        fs::write(
            config_path().unwrap(),
            serde_json::json!({ "core_config": dump }).to_string(),
        )
        .unwrap();
        let current = vera_core::config::VeraConfig::default()
            .with_env_overrides()
            .embedding;
        let upgraded = load_runtime_config().unwrap().embedding;
        assert_eq!(upgraded.max_in_flight_inputs, current.max_in_flight_inputs);
        assert_eq!(upgraded.timeout_secs, current.timeout_secs);
        assert_eq!(upgraded.max_concurrent_requests, 2);

        let mut explicit = load_saved_core_config().unwrap();
        explicit.embedding.max_in_flight_inputs = 16;
        explicit.embedding.timeout_secs = 60;
        save_runtime_config(&explicit).unwrap();
        let reloaded = load_runtime_config().unwrap().embedding;
        assert_eq!(reloaded.max_in_flight_inputs, 16);
        assert_eq!(reloaded.timeout_secs, 60);

        // Disabling saved reranker clears loaded values when no shell override exists.
        let embedding = ApiSetupInput {
            base_url: "https://embedding.example".into(),
            model_id: "embedding".into(),
            api_key: "embedding-key".into(),
        };
        let reranker = ApiSetupInput {
            base_url: "https://reranker.example".into(),
            model_id: "reranker".into(),
            api_key: "reranker-key".into(),
        };
        let mut runtime = vera_core::config::VeraConfig::default();
        runtime.retrieval.reranking_enabled = true;
        save_api_setup(&embedding, Some(&reranker), &runtime).unwrap();
        apply_saved_env().unwrap();
        assert!(
            RERANKER_ENV_KEYS
                .iter()
                .all(|key| std::env::var_os(key).is_some())
        );
        clear_reranker_setup().unwrap();
        assert!(
            !load_saved_core_config()
                .unwrap()
                .retrieval
                .reranking_enabled
        );
        apply_saved_env_force().unwrap();
        for key in RERANKER_ENV_KEYS {
            assert!(std::env::var_os(key).is_none(), "{key}");
        }

        // Explicitly emptied prefix survives save and reload.
        let mut model = vera_core::local_models::LocalEmbeddingModelConfig::jina();
        model.query_prefix = Some(String::new());
        model.document_prefix = Some(String::new());
        save_local_embedding_model(&model).unwrap();
        apply_saved_env_force().unwrap();
        let reloaded_model =
            vera_core::local_models::LocalEmbeddingModelConfig::from_env().unwrap();
        assert_eq!(reloaded_model.query_prefix, None);
        assert_eq!(reloaded_model.document_prefix, None);
    }

    #[test]
    #[ignore = "driven by saved_state_lifecycle_and_env_propagation"]
    fn legacy_jina_repair_probe() {
        assert_eq!(stored_pooling_on_disk(), "mean");
        save_backend(vera_core::config::InferenceBackend::OnnxJina(
            vera_core::config::OnnxExecutionProvider::Cpu,
        ))
        .unwrap();
        assert_eq!(stored_pooling_on_disk(), "mean");

        apply_saved_env_force().unwrap();
        assert_eq!(
            std::env::var(vera_core::local_models::LOCAL_EMBEDDING_POOLING_ENV).unwrap(),
            "last-token"
        );
        assert_eq!(
            std::env::var(vera_core::local_models::LOCAL_EMBEDDING_REVISION_ENV).unwrap(),
            "ac5d898c8d382b17167c33e5c8af644a3519b47d"
        );
        assert_eq!(stored_pooling_on_disk(), "mean");
    }

    #[test]
    #[ignore = "driven by saved_state_lifecycle_and_env_propagation"]
    fn stored_prefix_and_revision_probe() {
        apply_saved_env_force().unwrap();
        let model = vera_core::local_models::LocalEmbeddingModelConfig::from_env().unwrap();
        assert_eq!(model.document_prefix.as_deref(), Some("Passage:"));
    }

    #[test]
    #[ignore = "driven by saved_state_lifecycle_and_env_propagation"]
    fn stored_query_prefix_only_probe() {
        apply_saved_env_force().unwrap();
        assert!(
            std::env::var_os(vera_core::local_models::LOCAL_EMBEDDING_DOCUMENT_PREFIX_ENV)
                .is_none()
        );
        let model = vera_core::local_models::LocalEmbeddingModelConfig::from_env().unwrap();
        assert_eq!(model.query_prefix.as_deref(), Some("Ask:"));
        assert_eq!(model.document_prefix, None);
    }

    #[test]
    #[ignore = "driven by saved_state_lifecycle_and_env_propagation"]
    fn stored_revision_probe() {
        apply_saved_env_force().unwrap();
        let model = vera_core::local_models::LocalEmbeddingModelConfig::from_env().unwrap();
        assert_eq!(
            model.revision.as_deref(),
            Some("d59c919d0159aea2c19ed7d04288fcdd048d0f9c")
        );
    }

    #[test]
    #[ignore = "driven by saved_state_lifecycle_and_env_propagation"]
    fn shell_reranker_preservation_probe() {
        let embedding = ApiSetupInput {
            base_url: "https://embedding.example".into(),
            model_id: "embedding".into(),
            api_key: "embedding-key".into(),
        };
        let reranker = ApiSetupInput {
            base_url: "https://reranker.example".into(),
            model_id: "reranker".into(),
            api_key: "reranker-key".into(),
        };
        let mut runtime = vera_core::config::VeraConfig::default();
        runtime.retrieval.reranking_enabled = true;
        save_api_setup(&embedding, Some(&reranker), &runtime).unwrap();
        apply_saved_env().unwrap();
        clear_reranker_setup().unwrap();
        assert!(
            load_saved_core_config()
                .unwrap()
                .retrieval
                .reranking_enabled,
            "shell-provided RERANKER_MODEL_* must keep reranking_enabled true"
        );
    }

    #[test]
    #[ignore = "driven by saved_state_lifecycle_and_env_propagation"]
    fn blank_shell_reranker_and_stale_revision_probe() {
        let embedding = ApiSetupInput {
            base_url: "https://embedding.example".into(),
            model_id: "embedding".into(),
            api_key: "embedding-key".into(),
        };
        let reranker = ApiSetupInput {
            base_url: "https://reranker.example".into(),
            model_id: "reranker".into(),
            api_key: "reranker-key".into(),
        };
        let mut runtime = vera_core::config::VeraConfig::default();
        runtime.retrieval.reranking_enabled = true;
        save_api_setup(&embedding, Some(&reranker), &runtime).unwrap();
        clear_reranker_setup().unwrap();
        assert!(
            !load_saved_core_config()
                .unwrap()
                .retrieval
                .reranking_enabled,
            "blank shell RERANKER_MODEL_BASE_URL must not count as configured"
        );

        apply_saved_env_force().unwrap();
        assert!(
            std::env::var_os(vera_core::local_models::LOCAL_EMBEDDING_REVISION_ENV).is_none(),
            "forced apply must clear stale revision when stored config has none"
        );
    }

    #[test]
    fn stored_config_and_secrets_defaults_are_empty() {
        let config = StoredConfig::default();
        assert!(config.local_mode.is_none());
        assert!(config.backend.is_none());
        assert!(config.install_method.is_none());
        assert!(config.embedding_api.is_none());
        assert!(config.reranker_api.is_none());
        assert!(config.core_config.is_none());
        assert!(config.local_embedding_model.is_none());

        let secrets = vera_core::config::store::StoredSecrets::default();
        assert!(secrets.embedding_api_key.is_none());
        assert!(secrets.reranker_api_key.is_none());

        let provenance = InstallProvenance::default();
        assert!(provenance.install_method.is_none());
        assert!(provenance.version.is_none());
        assert!(provenance.binary_path.is_none());
    }
}
