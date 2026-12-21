//! Embedding limits and compatible model identities.

use serde::{Deserialize, Serialize};

/// Configuration for the embedding provider.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingConfig {
    /// Batch size for embedding API calls.
    pub batch_size: usize,
    /// Maximum number of concurrent embedding API requests.
    pub max_concurrent_requests: usize,
    /// Hard limit on the total number of embedding inputs that may be active
    /// across concurrent API requests. This bounds abandoned backend work when
    /// an indexing client disconnects.
    #[serde(default = "default_max_in_flight_inputs")]
    pub max_in_flight_inputs: usize,
    /// Request timeout in seconds.
    pub timeout_secs: u64,
    /// Maximum retries on transient errors.
    pub max_retries: u32,
    /// Maximum stored vector dimensionality.
    ///
    /// If the embedding model produces vectors larger than this, they
    /// are truncated to this dimensionality before storage. Qwen3 models
    /// support Matryoshka-style truncation, so lower dimensions still
    /// yield good retrieval quality while dramatically reducing index size.
    /// Set to 0 to store full-dimensionality vectors.
    pub max_stored_dim: usize,
    /// GPU memory limit in MB for ONNX CUDA sessions.
    /// 0 means no limit (ORT default: use all available VRAM).
    #[serde(default)]
    pub gpu_mem_limit_mb: u64,
    /// When true, forces conservative GPU settings (batch_size=1, low mem limit).
    #[serde(default)]
    pub low_vram: bool,
    /// Optional API query prefix override.
    #[serde(default)]
    pub query_prefix: Option<String>,
    /// Optional API document prefix override.
    #[serde(default)]
    pub document_prefix: Option<String>,
    /// Equivalent embedding model names.
    ///
    /// OpenAI-compatible providers sometimes expose a deployment alias while the
    /// embedding response, stored index metadata, or another compatible gateway
    /// reports the canonical upstream model name. Each inner list is one
    /// equivalence class. When two model names normalize into the same list, Vera
    /// treats them as index-compatible after the existing dimension check passes.
    /// Only alias models you have verified produce compatible embeddings.
    ///
    /// Can also be supplied with `VERA_EMBEDDING_MODEL_ALIASES`, using
    /// semicolon-separated groups of comma-separated aliases:
    /// `text-embedding-3-large,text-embedding-3-large-2;model-a,model-a-prod`
    #[serde(default)]
    pub model_aliases: Vec<Vec<String>>,
}

impl Default for EmbeddingConfig {
    fn default() -> Self {
        // Local backends set their own batching in `adjust_for_backend`.
        Self {
            batch_size: 128,
            max_concurrent_requests: 8,
            max_in_flight_inputs: default_max_in_flight_inputs(),
            timeout_secs: 120,
            max_retries: 3,
            max_stored_dim: 1024,
            gpu_mem_limit_mb: 0,
            low_vram: false,
            query_prefix: None,
            document_prefix: None,
            model_aliases: Vec::new(),
        }
    }
}

fn default_max_in_flight_inputs() -> usize {
    256
}

/// Saved-config format written by this version. Configs saved without it
/// predate 2.0, when every save pinned the embedding defaults below.
pub const SAVED_CONFIG_FORMAT: u32 = 2;
const V1_MAX_IN_FLIGHT_INPUTS: usize = 16;
const V1_TIMEOUT_SECS: u64 = 60;

impl EmbeddingConfig {
    /// Move values still equal to the pre-2.0 defaults (16 in-flight inputs,
    /// 60 s timeout) to the current defaults in a config saved without
    /// `SAVED_CONFIG_FORMAT`. Those defaults sent one 16-input API request at a
    /// time and failed whole runs on a single slow response.
    pub fn upgrade_saved_defaults(&mut self, format: Option<u32>) {
        if format.is_some() {
            return;
        }
        let current = Self::default();
        if self.max_in_flight_inputs == V1_MAX_IN_FLIGHT_INPUTS {
            self.max_in_flight_inputs = current.max_in_flight_inputs;
        }
        if self.timeout_secs == V1_TIMEOUT_SECS {
            self.timeout_secs = current.timeout_secs;
        }
    }

    /// Clamp configured batching so the product of batch size and concurrency
    /// never exceeds `max_in_flight_inputs`.
    pub fn bounded_parallelism(&self) -> (usize, usize) {
        let max_in_flight = self.max_in_flight_inputs.max(1);
        let batch_size = self.batch_size.max(1).min(max_in_flight);
        let max_concurrent_requests = self
            .max_concurrent_requests
            .max(1)
            .min((max_in_flight / batch_size).max(1));
        (batch_size, max_concurrent_requests)
    }
}

/// Check whether two model names refer to the same model, using configured
/// alias groups plus aliases supplied by `VERA_EMBEDDING_MODEL_ALIASES`.
///
/// Structured local model identities (containing `|` or starting with `dir:` or
/// `hf:`) are compared by their full normalized identity so distinct ONNX models
/// sharing a relative filename such as `onnx/model.onnx` never collide.
/// Plain provider model names may differ only by an org/repo prefix (e.g.
/// `"jinaai/jina-embeddings-v5-text-nano-retrieval"` vs
/// `"jina-embeddings-v5-text-nano-retrieval"`).
pub fn model_names_match_with_aliases(a: &str, b: &str, aliases: &[Vec<String>]) -> bool {
    let a = normalize_model_name(a);
    let b = normalize_model_name(b);
    a == b || aliases_match(&a, &b, aliases) || aliases_match_env(&a, &b)
}

fn is_structured_model_identity(s: &str) -> bool {
    let trimmed = s.trim();
    trimmed.contains('|') || trimmed.starts_with("dir:") || trimmed.starts_with("hf:")
}

fn normalize_model_name(s: &str) -> String {
    let trimmed = s.trim();
    if is_structured_model_identity(trimmed) {
        if let Some(rest) = trimmed.strip_prefix("hf:") {
            // HuggingFace repo IDs are case-insensitive; preserve any remaining
            // pipe-delimited path/prefix segments as written.
            if let Some((repo, tail)) = rest.split_once('|') {
                return format!("hf:{}|{tail}", repo.to_ascii_lowercase());
            }
            return format!("hf:{}", rest.to_ascii_lowercase());
        }
        return trimmed.to_string();
    }
    trimmed
        .rsplit('/')
        .next()
        .unwrap_or(trimmed)
        .trim()
        .to_ascii_lowercase()
}

fn aliases_match(a: &str, b: &str, aliases: &[Vec<String>]) -> bool {
    aliases.iter().any(|group| {
        let mut has_a = false;
        let mut has_b = false;
        for alias in group {
            let normalized = normalize_model_name(alias);
            has_a |= normalized == a;
            has_b |= normalized == b;
        }
        has_a && has_b
    })
}

fn aliases_match_env(a: &str, b: &str) -> bool {
    std::env::var("VERA_EMBEDDING_MODEL_ALIASES")
        .ok()
        .map(|value| aliases_match(a, b, &parse_model_alias_groups(&value)))
        .unwrap_or(false)
}

fn parse_model_alias_groups(value: &str) -> Vec<Vec<String>> {
    value
        .split(';')
        .filter_map(|group| {
            let aliases = group
                .split(',')
                .map(str::trim)
                .filter(|alias| !alias.is_empty())
                .map(ToOwned::to_owned)
                .collect::<Vec<_>>();
            (aliases.len() >= 2).then_some(aliases)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_env::run_env_test;

    #[test]
    fn embedding_parallelism_clamps_batch_and_concurrency() {
        let config = EmbeddingConfig {
            batch_size: 128,
            max_concurrent_requests: 8,
            max_in_flight_inputs: 16,
            ..EmbeddingConfig::default()
        };

        assert_eq!(config.bounded_parallelism(), (16, 1));
    }

    #[test]
    fn api_defaults_send_two_full_batches_at_once() {
        let config = EmbeddingConfig {
            batch_size: 128,
            max_concurrent_requests: 8,
            ..EmbeddingConfig::default()
        };

        assert_eq!(config.bounded_parallelism(), (128, 2));
    }

    #[test]
    fn unversioned_saved_config_moves_only_old_defaults() {
        let mut legacy = EmbeddingConfig {
            max_in_flight_inputs: 16,
            timeout_secs: 60,
            ..EmbeddingConfig::default()
        };
        legacy.upgrade_saved_defaults(None);
        assert_eq!(legacy.max_in_flight_inputs, default_max_in_flight_inputs());
        assert_eq!(legacy.timeout_secs, 120);

        let mut custom = EmbeddingConfig {
            max_in_flight_inputs: 128,
            timeout_secs: 90,
            ..EmbeddingConfig::default()
        };
        custom.upgrade_saved_defaults(None);
        assert_eq!(
            (custom.max_in_flight_inputs, custom.timeout_secs),
            (128, 90)
        );

        let mut current = EmbeddingConfig {
            max_in_flight_inputs: 16,
            timeout_secs: 60,
            ..EmbeddingConfig::default()
        };
        current.upgrade_saved_defaults(Some(SAVED_CONFIG_FORMAT));
        assert_eq!(
            (current.max_in_flight_inputs, current.timeout_secs),
            (16, 60)
        );
    }

    #[test]
    fn embedding_parallelism_normalizes_zero_values_to_one() {
        let config = EmbeddingConfig {
            batch_size: 0,
            max_concurrent_requests: 0,
            max_in_flight_inputs: 0,
            ..EmbeddingConfig::default()
        };

        assert_eq!(config.bounded_parallelism(), (1, 1));
    }

    #[test]
    fn max_in_flight_environment_value_normalizes_zero_to_one() {
        run_env_test(
            "config::embedding::tests::max_in_flight_environment_value_normalizes_zero_to_one_probe",
            &[("VERA_MAX_IN_FLIGHT_INPUTS", Some("0"))],
        );
    }

    #[test]
    #[ignore = "driven by max_in_flight_environment_value_normalizes_zero_to_one"]
    fn max_in_flight_environment_value_normalizes_zero_to_one_probe() {
        assert_eq!(default_max_in_flight_inputs(), 256);
        let config = crate::config::VeraConfig::default().with_env_overrides();
        assert_eq!(config.embedding.max_in_flight_inputs, 1);
    }

    /// Shorthand for matching without configured alias groups.
    fn model_names_match(a: &str, b: &str) -> bool {
        model_names_match_with_aliases(a, b, &[])
    }

    #[test]
    fn model_names_match_exact() {
        assert!(model_names_match(
            "jina-embeddings-v5",
            "jina-embeddings-v5"
        ));
    }

    #[test]
    fn model_names_match_with_org_prefix() {
        assert!(model_names_match(
            "jinaai/jina-embeddings-v5-text-nano-retrieval",
            "jina-embeddings-v5-text-nano-retrieval"
        ));
    }

    #[test]
    fn model_names_match_case_insensitive() {
        assert!(model_names_match(
            "Jina-Embeddings-V5",
            "jina-embeddings-v5"
        ));
    }

    #[test]
    fn model_names_match_different_models() {
        assert!(!model_names_match("jina-embeddings-v5", "jina-reranker-v2"));
    }

    #[test]
    fn structured_local_identities_with_same_onnx_filename_do_not_collide() {
        let model_a = "dir:/models/alpha|onnx=onnx/model.onnx|dim=768|pooling=mean";
        let model_b = "dir:/models/beta|onnx=onnx/model.onnx|dim=768|pooling=mean";
        assert!(!model_names_match(model_a, model_b));
        assert!(model_names_match(model_a, model_a));

        let hf_a = "hf:org-a/model-one|revision=abc|onnx=onnx/model.onnx";
        let hf_b = "hf:org-b/model-two|revision=abc|onnx=onnx/model.onnx";
        assert!(!model_names_match(hf_a, hf_b));

        let potion = "minishlab/potion-code-16M-v2|revision=e9d2a44";
        let blink = "minishlab/blink-code-16M-int8|revision=fab6ed2";
        assert!(!model_names_match(potion, blink));
    }

    #[test]
    fn model_names_match_configured_alias_group() {
        let aliases = vec![vec![
            "text-embedding-3-large".to_string(),
            "text-embedding-3-large-2".to_string(),
        ]];

        assert!(model_names_match_with_aliases(
            "text-embedding-3-large",
            "text-embedding-3-large-2",
            &aliases
        ));
        assert!(!model_names_match_with_aliases(
            "text-embedding-3-large",
            "text-embedding-3-small",
            &aliases
        ));
    }

    #[test]
    fn model_names_match_env_alias_group() {
        run_env_test(
            "config::embedding::tests::model_names_match_env_alias_group_probe",
            &[(
                "VERA_EMBEDDING_MODEL_ALIASES",
                Some("text-embedding-3-large,text-embedding-3-large-2;other,other-prod"),
            )],
        );
    }

    #[test]
    #[ignore = "driven by model_names_match_env_alias_group"]
    fn model_names_match_env_alias_group_probe() {
        assert!(model_names_match(
            "text-embedding-3-large",
            "text-embedding-3-large-2"
        ));
        assert!(model_names_match("other", "other-prod"));
        assert!(!model_names_match(
            "text-embedding-3-large",
            "text-embedding-3-small"
        ));
    }

    #[test]
    fn model_alias_groups_ignore_single_entry_groups() {
        assert!(parse_model_alias_groups("solo;").is_empty());
        assert_eq!(
            parse_model_alias_groups("a,b; c , d").len(),
            2,
            "whitespace-tolerant groups parse"
        );
    }
}
