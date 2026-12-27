//! Embedding provider abstraction and OpenAI-compatible implementation.

use std::collections::{HashMap, VecDeque, hash_map::RandomState};
use std::hash::BuildHasher;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime};

use anyhow::{Context, Result};
use futures::stream::{FuturesUnordered, StreamExt};
use regex::Regex;
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};

use super::EmbeddingStats;
use crate::app_title::app_title_headers;
use crate::chunk_text;
use crate::http_errors::{describe_transport_error, sanitize_error_body_with_secrets};
use crate::indexing::checkpoint::EmbeddingCheckpoint;
use crate::local_models::CODERANK_QUERY_PREFIX;
use crate::types::Chunk;

// ── Error types ──────────────────────────────────────────────────────

/// Errors specific to the embedding pipeline.
#[derive(Debug, thiserror::Error)]
pub enum EmbeddingError {
    /// Authentication failure (invalid or missing API key).
    #[error("embedding API authentication failed: {message}")]
    AuthError { message: String },

    /// Cannot reach the embedding endpoint.
    #[error("embedding API connection failed: {message}")]
    ConnectionError { message: String },

    /// The request exceeded its client-side timeout. Retrying could duplicate
    /// work when an upstream proxy continues processing after disconnect.
    #[error("embedding API request timed out: {message}")]
    TimeoutError { message: String },

    /// The API returned a non-auth, non-connection error.
    #[error("embedding API error (status {status}): {message}")]
    ApiError { status: u16, message: String },

    /// Rate limit exceeded.
    #[error("embedding API rate limit exceeded: {message}")]
    RateLimitError {
        message: String,
        retry_after: Option<Duration>,
    },

    /// Unexpected response format.
    #[error("unexpected embedding API response: {message}")]
    ResponseError { message: String },

    /// Request was cancelled because the client disconnected.
    #[error("embedding cancelled")]
    Cancelled,
}

/// Wrap an internal failure as an `ApiError` with status 500 (local pipeline
/// errors surface through the same variant as remote API errors).
pub(crate) fn api_err(error: impl std::fmt::Display) -> EmbeddingError {
    EmbeddingError::ApiError {
        status: 500,
        message: error.to_string(),
    }
}

// ── Provider trait ───────────────────────────────────────────────────

/// Trait abstracting an embedding provider.
///
/// Implementations must be able to embed a batch of text inputs and return
/// one vector per input. Vectors must have consistent dimensionality.
#[allow(
    async_fn_in_trait,
    reason = "Provider futures retain the existing static-dispatch trait contract; callers await them in their current task."
)]
pub trait EmbeddingProvider: Send + Sync {
    /// API request counters, when this provider sends HTTP embedding requests.
    fn stats(&self) -> Option<&EmbeddingStats> {
        None
    }

    /// Delay before a batch that failed with `error` is resent from the end
    /// of the queue.
    fn requeue_delay(&self, attempt: u32, error: &EmbeddingError) -> Duration {
        delay_after_error(attempt, error, RetryPolicy::default())
    }

    /// Persist costly API embeddings across failed indexing attempts.
    fn checkpoints_embeddings(&self) -> bool {
        false
    }

    /// Embed a batch of text inputs, returning one vector per input.
    ///
    /// The returned vectors must all have the same dimensionality.
    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError>;

    /// Return the expected vector dimensionality (if known ahead of time).
    fn expected_dim(&self) -> Option<usize>;

    /// Rewrite query text for providers that require asymmetric query prefixes.
    fn prepare_query_text(&self, query: &str) -> String {
        query.to_string()
    }

    /// Rewrite passage text for providers that require asymmetric document
    /// prefixes. Applied on the indexing path only.
    fn prepare_document_text(&self, document: &str) -> String {
        document.to_string()
    }

    /// Identity of the document-side text preparation, stored in the index
    /// metadata so a changed document prefix trips the stale-index guard
    /// instead of silently mixing vector spaces. The empty string means
    /// documents embed unprefixed. Local providers may leave the default:
    /// their stored model identity already covers prefix configuration.
    fn document_prefix_identity(&self) -> String {
        String::new()
    }

    /// Return the maximum number of inputs the provider accepts per request.
    ///
    /// `None` means Vera should use the configured batch size as-is.
    fn max_batch_size(&self) -> Option<usize> {
        None
    }

    /// Return the most input bytes to send in one request.
    ///
    /// `None` means only the input count limits a batch.
    fn max_batch_bytes(&self) -> Option<usize> {
        None
    }

    /// Like `embed_batch`, but aborts between sub-batches if `cancel` is fired.
    ///
    /// The default implementation ignores the token and delegates to `embed_batch`.
    /// Providers that run blocking inference in sub-batch loops should override this
    /// to check `cancel.is_cancelled()` between iterations so client disconnects
    /// stop GPU work without waiting for the entire request to finish.
    async fn embed_batch_cancellable(
        &self,
        texts: &[String],
        cancel: &CancellationToken,
    ) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        let _ = cancel;
        self.embed_batch(texts).await
    }
}

// ── Configuration ────────────────────────────────────────────────────

/// Configuration for an OpenAI-compatible embedding provider.
#[derive(Clone)]
pub struct EmbeddingProviderConfig {
    /// Base URL for the API (e.g. <https://api.openai.com/v1>).
    pub base_url: String,
    /// Model identifier (e.g. "Qwen/Qwen3-Embedding-8B").
    pub model_id: String,
    /// API key (never logged or exposed).
    api_key: String,
    /// Request timeout.
    pub timeout: Duration,
    /// Maximum retries on transient errors.
    pub max_retries: u32,
    /// Optional prefix prepended to query text for asymmetric embedding models.
    /// Read from `EMBEDDING_QUERY_PREFIX` env var.
    pub query_prefix: Option<String>,
    /// Optional prefix prepended to indexed passage text for asymmetric
    /// embedding models. Read from `EMBEDDING_DOCUMENT_PREFIX` env var.
    pub document_prefix: Option<String>,
}

impl std::fmt::Debug for EmbeddingProviderConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EmbeddingProviderConfig")
            .field("base_url", &self.base_url)
            .field("model_id", &self.model_id)
            .field("api_key", &"[REDACTED]")
            .field("timeout", &self.timeout)
            .field("max_retries", &self.max_retries)
            .finish()
    }
}

impl EmbeddingProviderConfig {
    /// Create a new config. The API key is stored opaquely and never exposed.
    pub fn new(base_url: String, model_id: String, api_key: String) -> Self {
        let query_prefix = default_query_prefix_for_known_model(&model_id);
        let document_prefix = default_document_prefix_for_model(&model_id);
        Self {
            base_url,
            model_id,
            api_key,
            timeout: Duration::from_secs(30),
            max_retries: 3,
            query_prefix,
            document_prefix,
        }
    }

    /// Create config from environment variables.
    ///
    /// Reads:
    /// - `EMBEDDING_MODEL_BASE_URL`
    /// - `EMBEDDING_MODEL_ID`
    /// - `EMBEDDING_MODEL_API_KEY`
    /// - `EMBEDDING_QUERY_PREFIX` (optional override; auto-detected from model ID if unset)
    /// - `EMBEDDING_DOCUMENT_PREFIX` (optional override; auto-detected from model ID if unset)
    pub fn from_env() -> Result<Self> {
        let base_url = std::env::var("EMBEDDING_MODEL_BASE_URL")
            .context("EMBEDDING_MODEL_BASE_URL not set")?;
        let model_id = std::env::var("EMBEDDING_MODEL_ID").context("EMBEDDING_MODEL_ID not set")?;
        let api_key =
            std::env::var("EMBEDDING_MODEL_API_KEY").context("EMBEDDING_MODEL_API_KEY not set")?;
        let query_prefix = std::env::var("EMBEDDING_QUERY_PREFIX")
            .ok()
            .filter(|s| !s.is_empty())
            .or_else(|| default_query_prefix_for_model(&model_id));
        let document_prefix = std::env::var("EMBEDDING_DOCUMENT_PREFIX")
            .ok()
            .filter(|s| !s.is_empty())
            .or_else(|| default_document_prefix_for_model(&model_id));

        let mut config = Self::new(base_url, model_id, api_key);
        config.query_prefix = query_prefix;
        config.document_prefix = document_prefix;
        Ok(config)
    }

    /// Create config from environment variables without blocking an async
    /// runtime worker on the best-effort HuggingFace lookup.
    pub async fn from_env_async() -> Result<Self> {
        let base_url = std::env::var("EMBEDDING_MODEL_BASE_URL")
            .context("EMBEDDING_MODEL_BASE_URL not set")?;
        let model_id = std::env::var("EMBEDDING_MODEL_ID").context("EMBEDDING_MODEL_ID not set")?;
        let api_key =
            std::env::var("EMBEDDING_MODEL_API_KEY").context("EMBEDDING_MODEL_API_KEY not set")?;
        let query_prefix = std::env::var("EMBEDDING_QUERY_PREFIX")
            .ok()
            .filter(|s| !s.is_empty())
            .or_else(|| default_query_prefix_for_known_model(&model_id));
        let query_prefix = match query_prefix {
            Some(prefix) => Some(prefix),
            None => fetch_query_prefix_from_hf_async(&model_id).await,
        };
        let document_prefix = std::env::var("EMBEDDING_DOCUMENT_PREFIX")
            .ok()
            .filter(|s| !s.is_empty())
            .or_else(|| default_document_prefix_for_model(&model_id));

        let mut config = Self::new(base_url, model_id, api_key);
        config.query_prefix = query_prefix;
        config.document_prefix = document_prefix;
        Ok(config)
    }

    /// Set the request timeout.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Set the maximum retry count.
    pub fn with_max_retries(mut self, max_retries: u32) -> Self {
        self.max_retries = max_retries;
        self
    }
}

// ── Query prefix auto-detection ──────────────────────────────────────

/// Auto-detect the query prefix for known asymmetric embedding model families.
///
/// Returns `None` for symmetric models or unrecognized model IDs.
/// Users can always override via `EMBEDDING_QUERY_PREFIX` env var.
fn default_query_prefix_for_model(model_id: &str) -> Option<String> {
    default_query_prefix_for_known_model(model_id)
        .or_else(|| fetch_query_prefix_off_runtime(model_id))
}

fn fetch_query_prefix_off_runtime(model_id: &str) -> Option<String> {
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        let model_id = model_id.to_string();
        return match handle.runtime_flavor() {
            tokio::runtime::RuntimeFlavor::MultiThread => tokio::task::block_in_place(|| {
                handle
                    .block_on(tokio::task::spawn_blocking(move || {
                        fetch_query_prefix_from_hf(&model_id)
                    }))
                    .ok()
                    .flatten()
            }),
            tokio::runtime::RuntimeFlavor::CurrentThread => {
                std::thread::spawn(move || fetch_query_prefix_from_hf(&model_id))
                    .join()
                    .ok()
                    .flatten()
            }
            _ => std::thread::spawn(move || fetch_query_prefix_from_hf(&model_id))
                .join()
                .ok()
                .flatten(),
        };
    }

    fetch_query_prefix_from_hf(model_id)
}

fn default_query_prefix_for_known_model(model_id: &str) -> Option<String> {
    let id = model_id.to_lowercase();
    if id.contains("qwen3-embedding") || id.contains("qwen3_embedding") {
        Some("Instruct: Given a code search query, retrieve relevant code snippets that match the query\nQuery: ".into())
    } else if id.contains("coderankembed") {
        // `prepare_query_text` concatenates without a separator, so the
        // trailing space belongs here rather than in the shared constant.
        Some(format!("{CODERANK_QUERY_PREFIX} "))
    } else if id.contains("e5-") || id.contains("e5_") {
        Some("query: ".into())
    } else if id.contains("bge-") || id.contains("bge_") {
        Some("Represent this sentence for searching relevant passages: ".into())
    } else {
        None
    }
}

/// Auto-detect a documented passage prefix for known asymmetric models.
fn default_document_prefix_for_model(model_id: &str) -> Option<String> {
    let id = model_id.to_lowercase();
    if id.contains("e5-") || id.contains("e5_") {
        Some("passage: ".into())
    } else {
        // BGE and the other known API presets document a query instruction but
        // no passage prefix, so leave indexed text unchanged.
        None
    }
}

/// Validate that `model_id` is a strict `owner/repo` HuggingFace identifier
/// containing only safe path-segment characters (no `..`, query strings, or whitespace).
fn is_valid_hf_repo_id(model_id: &str) -> bool {
    let mut parts = model_id.split('/');
    let (Some(owner), Some(repo), None) = (parts.next(), parts.next(), parts.next()) else {
        return false;
    };
    let valid_part = |part: &str| {
        !part.is_empty()
            && part != "."
            && part != ".."
            && part
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    };
    valid_part(owner) && valid_part(repo)
}

fn parse_hf_query_prefix(model_id: &str, body: &str) -> Option<String> {
    let config: serde_json::Value = serde_json::from_str(body).ok()?;
    let prompt = config
        .get("prompts")
        .and_then(|p| p.get("retrieval").or_else(|| p.get("query")))
        .and_then(|v| v.as_str())
        .or_else(|| config.get("default_prompt").and_then(|v| v.as_str()));

    prompt.map(|p| {
        debug!(model_id, prefix = %p, "auto-detected query prefix from HuggingFace");
        format!("{p} ")
    })
}

/// Try to fetch the default query prompt from a model's HuggingFace `tokenizer_config.json`.
///
/// Many HuggingFace models store a default retrieval prompt under
/// `prompts.retrieval` or `default_prompt` in their tokenizer config.
/// All non-5xx, non-429 responses are cached so transient network
/// timeouts, 429s, or 5xx errors do not poison a long-lived process.
fn fetch_query_prefix_from_hf(model_id: &str) -> Option<String> {
    if !is_valid_hf_repo_id(model_id) {
        return None;
    }
    let cache = QUERY_PREFIX_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(cached) = cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(model_id)
        .cloned()
    {
        return cached;
    }

    let url = format!("https://huggingface.co/{model_id}/resolve/main/tokenizer_config.json");
    debug!(model_id, url = %url, "fetching query prefix from HuggingFace");

    crate::init_tls();
    let response = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(5))
        .build()
        .ok()?
        .get(&url)
        .send()
        .ok()?;
    let status = response.status();
    if !status.is_success() && !matches!(status.as_u16(), 401 | 403 | 404 | 410) {
        return None;
    }
    let result = if status.is_success() {
        let body = response.text().ok()?;
        parse_hf_query_prefix(model_id, &body)
    } else {
        None
    };
    cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(model_id.to_string(), result.clone());
    result
}

async fn fetch_query_prefix_from_hf_async(model_id: &str) -> Option<String> {
    if !is_valid_hf_repo_id(model_id) {
        return None;
    }
    let cache = QUERY_PREFIX_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(cached) = cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(model_id)
        .cloned()
    {
        return cached;
    }

    static HF_PREFIX_CLIENT: OnceLock<Option<reqwest::Client>> = OnceLock::new();
    let client = HF_PREFIX_CLIENT
        .get_or_init(|| {
            crate::init_tls();
            reqwest::Client::builder()
                .timeout(Duration::from_secs(5))
                .build()
                .ok()
        })
        .as_ref()?;
    let url = format!("https://huggingface.co/{model_id}/resolve/main/tokenizer_config.json");
    debug!(model_id, url = %url, "fetching query prefix from HuggingFace");
    let response = client.get(&url).send().await.ok()?;
    let status = response.status();
    if !status.is_success() && !matches!(status.as_u16(), 401 | 403 | 404 | 410) {
        return None;
    }
    let result = if status.is_success() {
        let body = response.text().await.ok()?;
        parse_hf_query_prefix(model_id, &body)
    } else {
        None
    };
    cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(model_id.to_string(), result.clone());
    result
}

type QueryPrefixCache = Mutex<HashMap<String, Option<String>>>;

static QUERY_PREFIX_CACHE: OnceLock<QueryPrefixCache> = OnceLock::new();

#[cfg(test)]
fn cached_lookup_or_fetch<F>(cache: &QueryPrefixCache, model_id: &str, fetch: F) -> Option<String>
where
    F: FnOnce() -> Option<String>,
{
    if let Some(cached) = cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(model_id)
        .cloned()
    {
        return cached;
    }
    let result = fetch();
    cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(model_id.to_string(), result.clone());
    result
}

// ── OpenAI-compatible provider ───────────────────────────────────────

#[derive(Clone, Copy)]
pub(crate) struct RetryPolicy {
    base_delay: Duration,
    max_delay: Duration,
    max_retry_after: Duration,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            base_delay: Duration::from_millis(500),
            max_delay: Duration::from_secs(30),
            max_retry_after: Duration::from_secs(60),
        }
    }
}

impl RetryPolicy {
    fn for_error(mut self, error: &EmbeddingError) -> Self {
        if matches!(error, EmbeddingError::RateLimitError { .. }) {
            self.base_delay = Duration::from_secs(2);
        }
        self
    }
}

/// Backoff after `error`: its `Retry-After` when given, else the policy
/// (slower for rate limits).
fn delay_after_error(attempt: u32, error: &EmbeddingError, policy: RetryPolicy) -> Duration {
    let retry_after = match error {
        EmbeddingError::RateLimitError { retry_after, .. } => *retry_after,
        _ => None,
    };
    retry_delay(
        attempt,
        retry_after,
        &policy.for_error(error),
        retry_jitter(),
    )
}

fn retry_delay(
    attempt: u32,
    retry_after: Option<Duration>,
    policy: &RetryPolicy,
    jitter: f64,
) -> Duration {
    if let Some(wait) = retry_after {
        return wait.min(policy.max_retry_after);
    }
    let delay = 1u32
        .checked_shl(attempt.saturating_sub(1))
        .map(|factor| policy.base_delay.saturating_mul(factor))
        .unwrap_or(policy.max_delay)
        .min(policy.max_delay);
    delay.mul_f64(0.5 + jitter * 0.5)
}

fn retry_jitter() -> f64 {
    static RANDOM: OnceLock<RandomState> = OnceLock::new();
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let bits = RANDOM
        .get_or_init(RandomState::new)
        .hash_one(COUNTER.fetch_add(1, Ordering::Relaxed));
    (bits >> 11) as f64 / (1u64 << 53) as f64
}

fn parse_retry_after(value: &str, now: SystemTime) -> Option<Duration> {
    let value = value.trim();
    if let Ok(seconds) = value.parse::<u64>() {
        return Some(Duration::from_secs(seconds));
    }
    httpdate::parse_http_date(value)
        .ok()
        .map(|date| date.duration_since(now).unwrap_or_default())
}

fn parse_retry_after_body(body: &str) -> Option<Duration> {
    static NEBIUS_RE: OnceLock<Regex> = OnceLock::new();
    static OPENAI_RE: OnceLock<Regex> = OnceLock::new();
    let lower = body.to_ascii_lowercase();
    let nebius_re =
        NEBIUS_RE.get_or_init(|| Regex::new(r"retry the request after ([0-9]+) sec\b").unwrap());
    if let Some(caps) = nebius_re.captures(&lower) {
        return caps[1].parse().ok().map(Duration::from_secs);
    }
    let openai_re = OPENAI_RE
        .get_or_init(|| Regex::new(r"try again in ([0-9]+(?:\.[0-9]+)?)(ms|s)\b").unwrap());
    let caps = openai_re.captures(&lower)?;
    let mut seconds = caps[1].parse::<f64>().ok()?;
    if &caps[2] == "ms" {
        seconds /= 1000.0;
    }
    Duration::try_from_secs_f64(seconds).ok()
}

/// OpenAI-compatible embedding provider.
///
/// Works with any API that implements the OpenAI `/v1/embeddings` endpoint,
/// including Nebius, Together, Fireworks, vLLM, etc.
pub struct OpenAiProvider {
    client: reqwest::Client,
    auth_header: reqwest::header::HeaderValue,
    config: EmbeddingProviderConfig,
    retry_policy: RetryPolicy,
    stats: Arc<EmbeddingStats>,
}

impl OpenAiProvider {
    /// Create a new provider from configuration.
    pub fn new(config: EmbeddingProviderConfig) -> Result<Self> {
        let mut auth_header =
            reqwest::header::HeaderValue::from_str(&format!("Bearer {}", config.api_key))
                .context("invalid characters in embedding API key header")?;
        auth_header.set_sensitive(true);

        crate::init_tls();
        let client = reqwest::Client::builder()
            .timeout(config.timeout)
            .build()
            .context("failed to create HTTP client")?;

        Ok(Self {
            client,
            auth_header,
            config,
            retry_policy: RetryPolicy::default(),
            stats: Arc::new(EmbeddingStats::default()),
        })
    }

    #[cfg(test)]
    pub(crate) fn with_retry_policy(mut self, policy: RetryPolicy) -> Self {
        self.retry_policy = policy;
        self
    }

    /// Build the embeddings endpoint URL.
    fn endpoint_url(&self) -> String {
        let base = self.config.base_url.trim_end_matches('/');
        format!("{base}/embeddings")
    }

    /// Execute a single embedding API call with retry logic.
    ///
    /// Rate limit errors (429) get extra retries with longer backoffs
    /// to respect API quotas while still completing the operation.
    async fn call_api(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        let url = self.endpoint_url();
        let body = EmbeddingRequest {
            model: &self.config.model_id,
            input: texts,
        };

        let mut last_err = None;
        let mut retries = 0;
        loop {
            if retries > 0 {
                let is_rate_limit = matches!(last_err, Some(EmbeddingError::RateLimitError { .. }));
                let delay = delay_after_error(
                    retries,
                    last_err.as_ref().expect("retry follows a failed request"),
                    self.retry_policy,
                );
                debug!(
                    attempt = retries + 1,
                    delay_ms = delay.as_millis(),
                    rate_limited = is_rate_limit,
                    "retrying embedding API"
                );
                tokio::time::sleep(delay).await;
                self.stats.retries.fetch_add(1, Ordering::Relaxed);
            }

            match self.send_request(&url, &body).await {
                Ok(vectors) => return Ok(vectors),
                Err(e) => {
                    // A timed-out request may still be running behind a proxy,
                    // so replaying it can create an abandoned-work queue.
                    // Context-size and multi-input token-quota errors are
                    // handled by embed_batch_resilient.
                    if !is_retryable_error(&e) || (texts.len() > 1 && is_token_quota_error(&e)) {
                        return Err(e);
                    }

                    let retry_limit = retry_limit_for_error(&e, self.config.max_retries);
                    warn!(
                        attempt = retries + 1,
                        max = retry_limit + 1,
                        error = %e,
                        "embedding API call failed"
                    );
                    if retries >= retry_limit {
                        return Err(e);
                    }
                    last_err = Some(e);
                    retries += 1;
                }
            }
        }
    }

    /// Send a single HTTP request and parse the response.
    async fn send_request(
        &self,
        url: &str,
        body: &EmbeddingRequest<'_>,
    ) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        self.stats.requests.fetch_add(1, Ordering::Relaxed);
        let result = self.send_request_inner(url, body).await;
        if matches!(result, Err(EmbeddingError::TimeoutError { .. })) {
            self.stats.timeouts.fetch_add(1, Ordering::Relaxed);
        }
        result
    }

    async fn send_request_inner(
        &self,
        url: &str,
        body: &EmbeddingRequest<'_>,
    ) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        let response = self
            .client
            .post(url)
            .header(reqwest::header::AUTHORIZATION, self.auth_header.clone())
            .header("Content-Type", "application/json")
            .headers(app_title_headers(url))
            .json(body)
            .send()
            .await
            .map_err(|e| {
                if e.is_timeout() {
                    EmbeddingError::TimeoutError {
                        message: format!(
                            "request to embedding API timed out: {}",
                            describe_transport_error(e)
                        ),
                    }
                } else if e.is_connect() {
                    EmbeddingError::ConnectionError {
                        message: format!(
                            "failed to connect to embedding API: {}",
                            describe_transport_error(e)
                        ),
                    }
                } else {
                    EmbeddingError::ConnectionError {
                        message: format!("request failed: {}", describe_transport_error(e)),
                    }
                }
            })?;

        let status = response.status().as_u16();
        let secrets = [self.config.api_key.as_str()];
        let retry_after = if matches!(status, 429 | 503) {
            response
                .headers()
                .get(reqwest::header::RETRY_AFTER)
                .and_then(|value| value.to_str().ok())
                .and_then(|value| parse_retry_after(value, SystemTime::now()))
        } else {
            None
        };

        if status == 401 || status == 403 {
            let text =
                read_error_response_text(response, "failed to read authentication error response")
                    .await?;
            return Err(EmbeddingError::AuthError {
                message: sanitize_error_body_with_secrets(&text, &secrets),
            });
        }

        if status == 429 || (status == 503 && retry_after.is_some()) {
            let text =
                read_error_response_text(response, "failed to read rate limit response").await?;
            return Err(EmbeddingError::RateLimitError {
                message: sanitize_error_body_with_secrets(&text, &secrets),
                retry_after: retry_after.or_else(|| parse_retry_after_body(&text)),
            });
        }

        if !response.status().is_success() {
            let text =
                read_error_response_text(response, "failed to read embedding error response")
                    .await?;
            // Some providers return 400 with "Unable to process" for transient
            // overload conditions. Treat these as rate limits so they get retried.
            if status == 400 && text.contains("Unable to process") {
                return Err(EmbeddingError::RateLimitError {
                    message: sanitize_error_body_with_secrets(&text, &secrets),
                    retry_after: None,
                });
            }
            return Err(EmbeddingError::ApiError {
                status,
                message: sanitize_error_body_with_secrets(&text, &secrets),
            });
        }

        let resp: EmbeddingResponse = response
            .json()
            .await
            .map_err(|error| response_read_error(error, "failed to parse embedding response"))?;

        resp.into_vectors(body.input.len())
    }
}

fn response_read_error(error: reqwest::Error, context: &str) -> EmbeddingError {
    let timed_out = error.is_timeout();
    let message = format!("{context}: {}", describe_transport_error(error));
    if timed_out {
        EmbeddingError::TimeoutError { message }
    } else {
        EmbeddingError::ResponseError { message }
    }
}

async fn read_error_response_text(
    response: reqwest::Response,
    context: &str,
) -> Result<String, EmbeddingError> {
    match response.text().await {
        Ok(text) => Ok(text),
        Err(error) if error.is_timeout() => Err(response_read_error(error, context)),
        Err(error) => Ok(format!("{context}: {error}")),
    }
}

impl EmbeddingProvider for OpenAiProvider {
    fn stats(&self) -> Option<&EmbeddingStats> {
        Some(&self.stats)
    }

    fn requeue_delay(&self, attempt: u32, error: &EmbeddingError) -> Duration {
        delay_after_error(attempt, error, self.retry_policy)
    }

    fn checkpoints_embeddings(&self) -> bool {
        true
    }

    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        self.call_api(texts).await
    }

    fn expected_dim(&self) -> Option<usize> {
        None
    }

    fn prepare_query_text(&self, query: &str) -> String {
        match &self.config.query_prefix {
            Some(prefix) => format!("{prefix}{query}"),
            None => query.to_string(),
        }
    }

    fn prepare_document_text(&self, document: &str) -> String {
        match self.effective_document_prefix() {
            Some(prefix) => format!("{prefix}{document}"),
            None => document.to_string(),
        }
    }

    fn document_prefix_identity(&self) -> String {
        self.effective_document_prefix().unwrap_or("").to_string()
    }

    fn max_batch_size(&self) -> Option<usize> {
        provider_batch_limit(&self.config)
    }

    fn max_batch_bytes(&self) -> Option<usize> {
        Some(API_BATCH_BYTES)
    }
}

impl OpenAiProvider {
    fn effective_document_prefix(&self) -> Option<&str> {
        self.config
            .document_prefix
            .as_deref()
            .filter(|prefix| !prefix.trim().is_empty())
    }
}

// ── Cached embedding provider ────────────────────────────────────────

/// An in-memory LRU cache wrapper around any `EmbeddingProvider`.
///
/// Caches `query_text → embedding_vector` so that repeated identical queries
/// (common during interactive search sessions) skip the API call entirely.
/// Concurrent cold misses for the same key coalesce behind a single provider call.
type InFlightResult = Result<Vec<f32>, String>;
type InFlightMap = HashMap<String, tokio::sync::watch::Sender<Option<InFlightResult>>>;

pub struct CachedEmbeddingProvider<P> {
    inner: P,
    cache: Mutex<LruCache>,
    in_flight: Mutex<InFlightMap>,
    /// Namespace prefix for cache keys (typically the model id or provider URL).
    /// Prevents cross-model cache poisoning when the same query text is embedded
    /// by different models producing incompatible vectors.
    namespace: String,
}

/// Simple bounded cache with least-recently-used eviction.
struct LruCache {
    entries: HashMap<String, CacheEntry>,
    max_entries: usize,
    access_tick: u64,
}

struct CacheEntry {
    vector: Vec<f32>,
    last_used: u64,
}

impl LruCache {
    fn new(max_entries: usize) -> Self {
        Self {
            entries: HashMap::with_capacity(max_entries),
            max_entries: max_entries.max(1),
            access_tick: 0,
        }
    }

    fn next_tick(&mut self) -> u64 {
        self.access_tick = self.access_tick.wrapping_add(1);
        self.access_tick
    }

    fn get(&mut self, key: &str) -> Option<Vec<f32>> {
        let tick = self.next_tick();
        self.entries.get_mut(key).map(|entry| {
            entry.last_used = tick;
            entry.vector.clone()
        })
    }

    fn insert(&mut self, key: String, vector: Vec<f32>) {
        // Evict least-recently-used entry if at capacity and this is a new key.
        if self.entries.len() >= self.max_entries
            && !self.entries.contains_key(&key)
            && let Some(oldest_key) = self
                .entries
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| k.clone())
        {
            self.entries.remove(&oldest_key);
        }
        let tick = self.next_tick();
        self.entries.insert(
            key,
            CacheEntry {
                vector,
                last_used: tick,
            },
        );
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }
}

struct InFlightGuard<'a> {
    map: &'a Mutex<InFlightMap>,
    key: String,
    tx: tokio::sync::watch::Sender<Option<InFlightResult>>,
    finished: bool,
}

impl InFlightGuard<'_> {
    fn complete(mut self, outcome: InFlightResult) {
        self.finished = true;
        let _ = self.tx.send(Some(outcome));
        self.map
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&self.key);
    }
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.tx.send(None);
            self.map
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&self.key);
        }
    }
}

impl<P: EmbeddingProvider> CachedEmbeddingProvider<P> {
    /// Create a new cached provider wrapping the given inner provider.
    ///
    /// `max_entries` controls the maximum number of cached embeddings.
    /// A reasonable default for interactive use is 256–1024.
    ///
    /// `namespace` is a stable identifier for the embedding model (e.g.,
    /// model name, provider URL, or config key). It prefixes every cache key
    /// so that switching models invalidates the cache instead of silently
    /// returning vectors from the wrong model.
    pub fn new(inner: P, max_entries: usize) -> Self {
        Self {
            inner,
            cache: Mutex::new(LruCache::new(max_entries)),
            in_flight: Mutex::new(HashMap::new()),
            namespace: String::new(),
        }
    }

    /// Create a cached provider with an explicit namespace for cache key isolation.
    pub fn with_namespace(inner: P, max_entries: usize, namespace: impl Into<String>) -> Self {
        Self {
            inner,
            cache: Mutex::new(LruCache::new(max_entries)),
            in_flight: Mutex::new(HashMap::new()),
            namespace: namespace.into(),
        }
    }

    /// Return the number of currently cached entries.
    #[cfg(test)]
    pub fn cache_size(&self) -> usize {
        self.cache.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// Build a cache key that includes the namespace (model identity) so that
    /// switching embedding models invalidates the cache rather than silently
    /// returning vectors from a different model.
    fn make_cache_key(&self, query: &str) -> String {
        if self.namespace.is_empty() {
            query.to_string()
        } else {
            format!("{}\0{}", self.namespace, query)
        }
    }

    async fn embed_single_coalesced(
        &self,
        texts: &[String],
        cancel: Option<&CancellationToken>,
    ) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        let key = self.make_cache_key(&texts[0]);
        loop {
            if let Some(cached) = self
                .cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&key)
            {
                debug!("embedding cache hit for query");
                return Ok(vec![cached]);
            }

            let wait_or_lead = {
                let mut map = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(existing) = map.get(&key) {
                    // `watch::Sender::subscribe` records the current generation
                    // while the mutex is held, so a racing leader completion
                    // can never lose the wakeup.
                    Err(existing.subscribe())
                } else {
                    let (tx, _rx) = tokio::sync::watch::channel(None);
                    map.insert(key.clone(), tx.clone());
                    Ok(InFlightGuard {
                        map: &self.in_flight,
                        key: key.clone(),
                        tx,
                        finished: false,
                    })
                }
            };

            match wait_or_lead {
                Err(mut rx) => {
                    let wait = async {
                        loop {
                            if let Some(outcome) = rx.borrow().clone() {
                                return Some(outcome);
                            }
                            if rx.changed().await.is_err() {
                                return rx.borrow().clone();
                            }
                        }
                    };
                    let outcome = if let Some(token) = cancel {
                        tokio::select! {
                            biased;
                            _ = token.cancelled() => return Err(EmbeddingError::Cancelled),
                            outcome = wait => outcome,
                        }
                    } else {
                        wait.await
                    };
                    match outcome {
                        Some(Ok(vector)) => return Ok(vec![vector]),
                        Some(Err(message)) => {
                            return Err(EmbeddingError::ResponseError { message });
                        }
                        None => continue,
                    }
                }
                Ok(guard) => {
                    // Re-check cache after winning leadership to close the narrow window.
                    if let Some(cached) = self
                        .cache
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .get(&key)
                    {
                        debug!("embedding cache hit for query");
                        guard.complete(Ok(cached.clone()));
                        return Ok(vec![cached]);
                    }
                    let result = match cancel {
                        Some(token) => self.inner.embed_batch_cancellable(texts, token).await,
                        None => self.inner.embed_batch(texts).await,
                    };
                    match result {
                        Ok(vectors) => {
                            if vectors.len() == 1 {
                                self.cache
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .insert(key, vectors[0].clone());
                                debug!("embedding cached for query");
                                guard.complete(Ok(vectors[0].clone()));
                            }
                            return Ok(vectors);
                        }
                        Err(err) => {
                            if !matches!(err, EmbeddingError::Cancelled) {
                                guard.complete(Err(err.to_string()));
                            }
                            return Err(err);
                        }
                    }
                }
            }
        }
    }
}

impl<P: EmbeddingProvider> EmbeddingProvider for CachedEmbeddingProvider<P> {
    fn stats(&self) -> Option<&EmbeddingStats> {
        self.inner.stats()
    }

    fn requeue_delay(&self, attempt: u32, error: &EmbeddingError) -> Duration {
        self.inner.requeue_delay(attempt, error)
    }

    fn checkpoints_embeddings(&self) -> bool {
        self.inner.checkpoints_embeddings()
    }

    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        if texts.len() == 1 {
            return self.embed_single_coalesced(texts, None).await;
        }
        self.inner.embed_batch(texts).await
    }

    async fn embed_batch_cancellable(
        &self,
        texts: &[String],
        cancel: &CancellationToken,
    ) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        if texts.len() == 1 {
            return self.embed_single_coalesced(texts, Some(cancel)).await;
        }
        self.inner.embed_batch_cancellable(texts, cancel).await
    }

    fn expected_dim(&self) -> Option<usize> {
        self.inner.expected_dim()
    }

    fn prepare_query_text(&self, query: &str) -> String {
        self.inner.prepare_query_text(query)
    }

    fn prepare_document_text(&self, document: &str) -> String {
        self.inner.prepare_document_text(document)
    }

    fn document_prefix_identity(&self) -> String {
        self.inner.document_prefix_identity()
    }

    fn max_batch_size(&self) -> Option<usize> {
        self.inner.max_batch_size()
    }

    fn max_batch_bytes(&self) -> Option<usize> {
        self.inner.max_batch_bytes()
    }
}

// ── Batch embedding orchestrator ─────────────────────────────────────

const TRUNCATED_EMBEDDING_MARKER: &str = "\n\n[truncated for embedding]";

/// Input bytes per API request. Some endpoints apply the model's context length
/// (32K tokens for common embedding models) to the whole request, not to each
/// input. Code averages about four bytes per token, so this leaves headroom.
const API_BATCH_BYTES: usize = 80_000;

fn provider_batch_limit(config: &EmbeddingProviderConfig) -> Option<usize> {
    let base_url = config.base_url.to_ascii_lowercase();
    let model_id = config.model_id.to_ascii_lowercase();

    if base_url.contains("generativelanguage.googleapis.com")
        || base_url.contains("ai.google.dev")
        || (base_url.contains("googleapis.com") && model_id.contains("gemini"))
        || model_id.contains("gemini")
    {
        return Some(100);
    }

    // Voyage AI enforces both a per-batch input count cap (128) and a
    // per-batch token cap (120k for voyage-code-3). The token cap is handled
    // adaptively via context_size_info; this caps input count as a safety net.
    if base_url.contains("api.voyageai.com") || model_id.starts_with("voyage-") {
        return Some(128);
    }

    None
}

fn effective_batch_size<P: EmbeddingProvider>(provider: &P, configured_batch_size: usize) -> usize {
    let configured_batch_size = configured_batch_size.max(1);
    match provider.max_batch_size().filter(|limit| *limit > 0) {
        Some(provider_limit) if provider_limit < configured_batch_size => {
            debug!(
                configured_batch_size,
                provider_limit,
                effective_batch_size = provider_limit,
                "clamped embedding batch size to provider limit"
            );
            provider_limit
        }
        _ => configured_batch_size,
    }
}

/// Group items in order, closing a batch at `batch_size` items or before it
/// would exceed the provider's byte limit. An oversized item is sent alone.
fn pack_batches<P: EmbeddingProvider>(
    provider: &P,
    items: Vec<EmbeddingBatchItem>,
    batch_size: usize,
) -> Vec<Vec<EmbeddingBatchItem>> {
    let max_bytes = provider.max_batch_bytes().unwrap_or(usize::MAX);
    let mut batches: Vec<Vec<EmbeddingBatchItem>> = Vec::new();
    let mut bytes = 0usize;
    for item in items {
        let len = item.text.len();
        match batches.last_mut() {
            Some(batch) if batch.len() < batch_size && bytes.saturating_add(len) <= max_bytes => {
                bytes += len;
                batch.push(item);
            }
            _ => {
                bytes = len;
                batches.push(vec![item]);
            }
        }
    }
    batches
}

fn retry_limit_for_error(error: &EmbeddingError, configured_retries: u32) -> u32 {
    if matches!(error, EmbeddingError::RateLimitError { .. }) {
        configured_retries.saturating_add(4)
    } else {
        configured_retries
    }
}

fn is_token_quota_error(error: &EmbeddingError) -> bool {
    let EmbeddingError::RateLimitError { message, .. } = error else {
        return false;
    };
    let lower = message.to_ascii_lowercase();
    lower.contains("exceeded your tokens quota")
}

fn is_retryable_error(error: &EmbeddingError) -> bool {
    matches!(
        error,
        EmbeddingError::ConnectionError { .. }
            | EmbeddingError::RateLimitError { .. }
            | EmbeddingError::ApiError {
                status: 408 | 500..=599,
                ..
            }
    ) && !is_context_size_error(error)
}

fn is_transient_batch_error(error: &EmbeddingError) -> bool {
    matches!(error, EmbeddingError::TimeoutError { .. }) || is_retryable_error(error)
}

#[derive(Clone)]
struct EmbeddingBatchItem {
    original_index: usize,
    chunk_id: String,
    text: String,
    truncation_attempts: u32,
}

const MAX_REQUEUES: u32 = 2;
const MAX_TRUNCATION_ATTEMPTS: u32 = 16;

struct PendingBatch {
    index: usize,
    requeues: u32,
    /// Wait before resending, chosen from the error that requeued the batch.
    delay: Duration,
    items: Vec<EmbeddingBatchItem>,
}

fn embedding_error_message(error: &EmbeddingError) -> &str {
    match error {
        EmbeddingError::AuthError { message }
        | EmbeddingError::ConnectionError { message }
        | EmbeddingError::TimeoutError { message }
        | EmbeddingError::ApiError { message, .. }
        | EmbeddingError::RateLimitError { message, .. }
        | EmbeddingError::ResponseError { message } => message,
        EmbeddingError::Cancelled => "embedding cancelled",
    }
}

struct ContextSizeInfo {
    max_tokens: usize,
    input_tokens: Option<usize>,
}

fn context_size_info(error: &EmbeddingError) -> Option<ContextSizeInfo> {
    let message = embedding_error_message(error);
    let lower = message.to_ascii_lowercase();
    if !lower.contains("context size")
        && !lower.contains("exceed_context_size_error")
        && !lower.contains("\"n_ctx\"")
        && !lower.contains("too large to process")
        && !lower.contains("max allowed tokens per submitted batch")
        && !lower.contains("maximum input length")
        && !lower.contains("exceeds model maximum")
        && !lower.contains("input length")
    {
        return None;
    }

    static N_CTX_RE: OnceLock<Regex> = OnceLock::new();
    static MAX_CONTEXT_RE: OnceLock<Regex> = OnceLock::new();
    static BATCH_SIZE_RE: OnceLock<Regex> = OnceLock::new();
    static INPUT_TOKENS_RE: OnceLock<Regex> = OnceLock::new();
    static N_PROMPT_RE: OnceLock<Regex> = OnceLock::new();
    static MAX_BATCH_TOKENS_RE: OnceLock<Regex> = OnceLock::new();
    static BATCH_TOKENS_RE: OnceLock<Regex> = OnceLock::new();
    static MAX_INPUT_LENGTH_RE: OnceLock<Regex> = OnceLock::new();
    static MODEL_MAXIMUM_RE: OnceLock<Regex> = OnceLock::new();
    static INPUT_LENGTH_RE: OnceLock<Regex> = OnceLock::new();
    let n_ctx_re = N_CTX_RE.get_or_init(|| Regex::new(r#""n_ctx"\s*:\s*(\d+)"#).unwrap());
    let max_context_re =
        MAX_CONTEXT_RE.get_or_init(|| Regex::new(r"max context size \((\d+)").unwrap());
    let batch_size_re = BATCH_SIZE_RE.get_or_init(|| Regex::new(r"batch size:\s*(\d+)").unwrap());
    let input_tokens_re =
        INPUT_TOKENS_RE.get_or_init(|| Regex::new(r"input \((\d+) tokens?\)").unwrap());
    let n_prompt_re =
        N_PROMPT_RE.get_or_init(|| Regex::new(r#""n_prompt_tokens"\s*:\s*(\d+)"#).unwrap());
    let max_batch_tokens_re = MAX_BATCH_TOKENS_RE
        .get_or_init(|| Regex::new(r"max allowed tokens per submitted batch is (\d+)").unwrap());
    let batch_tokens_re =
        BATCH_TOKENS_RE.get_or_init(|| Regex::new(r"your batch has (\d+) tokens?").unwrap());
    // OpenAI: `Invalid 'input[3]': maximum input length is 8192 tokens.`
    let max_input_length_re =
        MAX_INPUT_LENGTH_RE.get_or_init(|| Regex::new(r"maximum input length is (\d+)").unwrap());
    let model_maximum_re =
        MODEL_MAXIMUM_RE.get_or_init(|| Regex::new(r"model maximum (\d+)").unwrap());
    let input_length_re =
        INPUT_LENGTH_RE.get_or_init(|| Regex::new(r"input length (\d+)").unwrap());

    let max_tokens = n_ctx_re
        .captures(&lower)
        .and_then(|caps| caps.get(1))
        .or_else(|| max_context_re.captures(&lower).and_then(|caps| caps.get(1)))
        .or_else(|| batch_size_re.captures(&lower).and_then(|caps| caps.get(1)))
        .or_else(|| {
            max_batch_tokens_re
                .captures(&lower)
                .and_then(|caps| caps.get(1))
        })
        .or_else(|| {
            max_input_length_re
                .captures(&lower)
                .and_then(|caps| caps.get(1))
        })
        .or_else(|| {
            model_maximum_re
                .captures(&lower)
                .and_then(|caps| caps.get(1))
        })
        .and_then(|capture| capture.as_str().parse::<usize>().ok())
        .or(Some(8192))?;

    let input_tokens = n_prompt_re
        .captures(&lower)
        .and_then(|caps| caps.get(1))
        .or_else(|| {
            input_tokens_re
                .captures(&lower)
                .and_then(|caps| caps.get(1))
        })
        .or_else(|| {
            batch_tokens_re
                .captures(&lower)
                .and_then(|caps| caps.get(1))
        })
        .or_else(|| {
            input_length_re
                .captures(&lower)
                .and_then(|caps| caps.get(1))
        })
        .and_then(|capture| capture.as_str().parse::<usize>().ok());

    Some(ContextSizeInfo {
        max_tokens,
        input_tokens,
    })
}

fn is_context_size_error(error: &EmbeddingError) -> bool {
    context_size_info(error).is_some()
}

fn truncate_to_char_boundary(text: &str, max_chars: usize) -> &str {
    if text.chars().count() <= max_chars {
        return text;
    }

    text.char_indices()
        .nth(max_chars)
        .map(|(idx, _)| &text[..idx])
        .unwrap_or(text)
}

fn shrink_text_for_context_limit(
    text: &str,
    max_tokens: usize,
    input_tokens: Option<usize>,
) -> String {
    let current_chars = text.chars().count();
    let marker_chars = TRUNCATED_EMBEDDING_MARKER.chars().count();
    let max_body_chars = current_chars.saturating_sub(marker_chars.saturating_add(1));
    if max_body_chars == 0 {
        return text.to_string();
    }

    let safe_limit = (max_tokens as f64 * 0.85) as usize;
    let raw_target = if let Some(actual_tokens) = input_tokens.filter(|&t| t > safe_limit && t > 0)
    {
        // We know the current text exceeded the safe token target; scale down proportionally.
        let ratio = current_chars as f64 / actual_tokens as f64;
        (safe_limit as f64 * ratio) as usize
    } else {
        // No reliable token count or reported tokens <= safe_limit: fall back to 75% shrink
        // so truncation always makes strict forward progress.
        current_chars.saturating_mul(3) / 4
    };
    let target_chars = raw_target
        .saturating_sub(marker_chars)
        .max(1)
        .min(max_body_chars);

    let truncated = truncate_to_char_boundary(text, target_chars).trim_end();
    if truncated.is_empty() {
        return text.to_string();
    }

    let mut shrunk = truncated.to_string();
    shrunk.push_str(TRUNCATED_EMBEDDING_MARKER);
    if shrunk.chars().count() >= current_chars {
        return text.to_string();
    }
    shrunk
}

fn split_embedding_batch(
    mut batch: Vec<EmbeddingBatchItem>,
    pending: &mut Vec<Vec<EmbeddingBatchItem>>,
) {
    let second_half = batch.split_off(batch.len() / 2);
    pending.push(second_half);
    pending.push(batch);
}

/// Embed texts in input order, in batches no larger than the provider allows,
/// splitting them further on context-size or recognized token-quota errors.
/// When the provider rejects a single text as over its context limit, the
/// error is returned instead of retrying a shortened text. Providers that
/// truncate input themselves, such as local models, still do so.
///
/// Texts are sent without adding query or document prefixes. Cancellation stops
/// the active request and any remaining sub-batches.
pub async fn embed_texts_resilient<P: EmbeddingProvider>(
    provider: &P,
    texts: &[String],
    cancel: &CancellationToken,
) -> Result<Vec<Vec<f32>>, EmbeddingError> {
    if texts.is_empty() {
        return Ok(Vec::new());
    }

    let items: Vec<_> = texts
        .iter()
        .enumerate()
        .map(|(original_index, text)| EmbeddingBatchItem {
            original_index,
            chunk_id: String::new(),
            text: text.clone(),
            truncation_attempts: 0,
        })
        .collect();
    let mut completed = Vec::with_capacity(texts.len());
    let batch_size = effective_batch_size(provider, texts.len());
    for mut batch in pack_batches(provider, items, batch_size) {
        embed_batch_resilient(provider, &mut batch, &mut completed, cancel, false).await?;
    }
    completed.sort_by_key(|(index, _, _)| *index);
    Ok(completed.into_iter().map(|(_, _, vector)| vector).collect())
}

/// Embed `items`, splitting batches that exceed the provider context or token quota.
///
/// Finished vectors are appended to `completed` as they arrive. On failure,
/// `items` holds every item not yet embedded, so callers can keep the finished
/// sub-batches and resend only the rest.
async fn embed_batch_resilient<P: EmbeddingProvider>(
    provider: &P,
    items: &mut Vec<EmbeddingBatchItem>,
    completed: &mut Vec<(usize, String, Vec<f32>)>,
    cancel: &CancellationToken,
    truncate: bool,
) -> Result<(), EmbeddingError> {
    let mut pending = vec![std::mem::take(items)];

    let mut seen_dim = completed.first().map(|(_, _, v)| v.len());
    while let Some(batch) = pending.pop() {
        let error = if cancel.is_cancelled() {
            EmbeddingError::Cancelled
        } else {
            let texts: Vec<String> = batch.iter().map(|item| item.text.clone()).collect();
            let result = tokio::select! {
                biased;
                result = provider.embed_batch_cancellable(&texts, cancel) => result,
                _ = cancel.cancelled() => Err(EmbeddingError::Cancelled),
            };
            match result {
                Ok(vectors) if vectors.len() != batch.len() => EmbeddingError::ResponseError {
                    message: format!("expected {} embeddings, got {}", batch.len(), vectors.len()),
                },
                Ok(vectors) => {
                    let dim_mismatch = vectors.iter().find_map(|v| match seen_dim {
                        Some(expected) if v.len() != expected => Some((expected, v.len())),
                        None => {
                            seen_dim = Some(v.len());
                            None
                        }
                        _ => None,
                    });
                    if let Some((expected, got)) = dim_mismatch {
                        return Err(EmbeddingError::ResponseError {
                            message: format!(
                                "embedding dimension mismatch across split batches: expected {expected}, got {got}"
                            ),
                        });
                    }
                    completed.extend(
                        batch
                            .into_iter()
                            .zip(vectors)
                            .map(|(item, vector)| (item.original_index, item.chunk_id, vector)),
                    );
                    continue;
                }
                Err(error) => error,
            }
        };

        if batch.len() > 1
            && (is_token_quota_error(&error)
                || is_context_size_error(&error)
                || matches!(error, EmbeddingError::ApiError { status: 413, .. }))
        {
            debug!(
                batch_size = batch.len(),
                "embedding batch exceeded the provider's payload, context, or token limit, retrying in smaller batches"
            );
            split_embedding_batch(batch, &mut pending);
            continue;
        }

        if let Some(info) = context_size_info(&error).filter(|_| truncate) {
            let item = &batch[0];
            if item.truncation_attempts < MAX_TRUNCATION_ATTEMPTS {
                let shrunk_text =
                    shrink_text_for_context_limit(&item.text, info.max_tokens, info.input_tokens);
                if shrunk_text != item.text {
                    warn!(
                        chunk_id = %item.chunk_id,
                        token_limit = info.max_tokens,
                        input_tokens = ?info.input_tokens,
                        original_chars = item.text.chars().count(),
                        shrunk_chars = shrunk_text.chars().count(),
                        attempt = item.truncation_attempts + 1,
                        "embedding input exceeded provider context limit; retrying with a truncated text"
                    );
                    pending.push(vec![EmbeddingBatchItem {
                        text: shrunk_text,
                        truncation_attempts: item.truncation_attempts + 1,
                        ..item.clone()
                    }]);
                    continue;
                }
            }
        }

        *items = batch
            .into_iter()
            .chain(pending.into_iter().flatten())
            .collect();
        return Err(error);
    }
    Ok(())
}

/// Embed all chunks using the given provider with concurrent batch processing.
///
/// Splits chunks into batches and sends up to `max_concurrent` batches
/// simultaneously. This significantly reduces wall-clock time for large
/// repositories where the embedding API is the bottleneck.
///
/// Returns a vector of `(chunk_id, embedding)` pairs in the same order
/// as the input chunks.
pub async fn embed_chunks_concurrent<P: EmbeddingProvider>(
    provider: &P,
    chunks: &[Chunk],
    batch_size: usize,
    max_concurrent: usize,
    max_chunk_bytes: usize,
) -> Result<Vec<(String, Vec<f32>)>, EmbeddingError> {
    embed_chunks_concurrent_with_progress_and_cancellation(
        provider,
        chunks,
        batch_size,
        max_concurrent,
        max_chunk_bytes,
        &CancellationToken::new(),
        None,
        |_, _| {},
    )
    .await
}

/// Embed chunks concurrently while allowing the caller to cancel active batches.
///
/// The token remains owned by the indexing operation. Cancellation drops every
/// active provider future and returns [`EmbeddingError::Cancelled`] without
/// reporting further progress.
#[allow(
    clippy::too_many_arguments,
    reason = "Keeps checkpointing optional without changing existing embedding controls."
)]
pub(crate) async fn embed_chunks_concurrent_with_progress_and_cancellation<P, F>(
    provider: &P,
    chunks: &[Chunk],
    batch_size: usize,
    max_concurrent: usize,
    max_chunk_bytes: usize,
    cancel: &CancellationToken,
    checkpoint: Option<&EmbeddingCheckpoint>,
    on_progress: F,
) -> Result<Vec<(String, Vec<f32>)>, EmbeddingError>
where
    P: EmbeddingProvider,
    F: Fn(usize, usize),
{
    if chunks.is_empty() {
        return Ok(Vec::new());
    }

    let batch_size = effective_batch_size(provider, batch_size);
    let max_concurrent = max_concurrent.max(1);
    let total = chunks.len();

    let mut indexed_chunks: Vec<(usize, &Chunk)> = chunks.iter().enumerate().collect();
    indexed_chunks.sort_by_key(|(_, c)| c.content.len());

    let body_budget = budget_after_prefix(max_chunk_bytes, document_prefix_overhead(provider));

    let mut items: Vec<EmbeddingBatchItem> = indexed_chunks
        .iter()
        .map(|(orig_idx, chunk)| EmbeddingBatchItem {
            original_index: *orig_idx,
            chunk_id: chunk.id.clone(),
            text: provider.prepare_document_text(&chunk_to_embedding_text(chunk, body_budget)),
            truncation_attempts: 0,
        })
        .collect();

    let mut all_results: Vec<(usize, String, Vec<f32>)> = Vec::with_capacity(total);
    let mut done_count: usize = 0;

    let mut keys = Vec::new();
    if let Some(checkpoint) = checkpoint {
        keys.resize(total, [0; 32]);
        let lookup_keys: Vec<_> = items
            .iter()
            .map(|item| {
                let key = EmbeddingCheckpoint::key(&item.text);
                keys[item.original_index] = key;
                key
            })
            .collect();
        let hits = checkpoint
            .lookup_async(lookup_keys, provider.expected_dim())
            .await;
        if cancel.is_cancelled() {
            return Err(EmbeddingError::Cancelled);
        }
        let mut misses = Vec::new();
        for (item, hit) in items.into_iter().zip(hits) {
            if let Some(vector) = hit {
                all_results.push((item.original_index, item.chunk_id, vector));
            } else {
                misses.push(item);
            }
        }
        done_count = all_results.len();
        if done_count > 0 {
            on_progress(done_count, total);
        }
        items = misses;
    }
    let batch_inputs = pack_batches(provider, items, batch_size);
    let total_batches = batch_inputs.len();
    debug!(
        total_chunks = total,
        batch_size, total_batches, max_concurrent, "starting concurrent embedding"
    );

    let mut pending: VecDeque<_> = batch_inputs
        .into_iter()
        .enumerate()
        .map(|(index, items)| PendingBatch {
            index,
            requeues: 0,
            delay: Duration::ZERO,
            items,
        })
        .collect();
    let run_batch = |mut batch: PendingBatch| async move {
        let mut embedded = Vec::new();
        let result = async {
            if batch.requeues > 0 {
                tokio::select! {
                    biased;
                    _ = cancel.cancelled() => return Err(EmbeddingError::Cancelled),
                    _ = tokio::time::sleep(batch.delay) => {}
                }
                if cancel.is_cancelled() {
                    return Err(EmbeddingError::Cancelled);
                }
                if let Some(stats) = provider.stats() {
                    stats.retries.fetch_add(1, Ordering::Relaxed);
                }
            }
            debug!(batch = batch.index + 1, total_batches, "embedding batch");
            embed_batch_resilient(provider, &mut batch.items, &mut embedded, cancel, true).await
        }
        .await;
        (batch, embedded, result)
    };
    let mut in_flight = FuturesUnordered::new();
    let mut terminal_error = None;
    // A provider error already received wins over cancellation, so the caller
    // sees the real failure; cancellation still stops without draining.
    let stop = |terminal_error: Option<EmbeddingError>| {
        Err(terminal_error.unwrap_or(EmbeddingError::Cancelled))
    };
    loop {
        if cancel.is_cancelled() {
            return stop(terminal_error);
        }
        // Refill each freed slot, rather than waiting for the slowest batch.
        // A terminal failure drains only the already-launched siblings.
        if terminal_error.is_none() {
            while in_flight.len() < max_concurrent {
                let Some(batch) = pending.pop_front() else {
                    break;
                };
                in_flight.push(run_batch(batch));
            }
        }
        let completed = tokio::select! {
            biased;
            _ = cancel.cancelled() => return stop(terminal_error),
            completed = in_flight.next() => completed,
        };
        let Some((mut batch, embedded, result)) = completed else {
            break;
        };
        if matches!(result, Err(EmbeddingError::Cancelled)) {
            return stop(terminal_error);
        }
        if let Err(error) = result {
            if let Some(stats) = provider.stats() {
                stats.failed_batches.fetch_add(1, Ordering::Relaxed);
            }
            if terminal_error.is_none() {
                // Only the items still unembedded go back on the queue.
                if !cancel.is_cancelled()
                    && is_transient_batch_error(&error)
                    && batch.requeues < MAX_REQUEUES
                {
                    batch.requeues += 1;
                    batch.delay = provider.requeue_delay(batch.requeues, &error);
                    // The request itself may exceed the rate window, so resend
                    // it as two smaller ones.
                    if matches!(error, EmbeddingError::RateLimitError { .. })
                        && batch.items.len() > 1
                    {
                        let items = batch.items.split_off(batch.items.len() / 2);
                        pending.push_back(PendingBatch { items, ..batch });
                    }
                    pending.push_back(batch);
                } else {
                    terminal_error = Some(error);
                }
            }
        }
        // Keep sub-batches that finished before a split batch failed.
        if !embedded.is_empty() {
            if cancel.is_cancelled() {
                return stop(terminal_error);
            }
            if let Some(checkpoint) = checkpoint {
                let saved: Vec<_> = embedded
                    .iter()
                    .map(|(index, _, vector)| (keys[*index], vector.as_slice()))
                    .collect();
                // Always await the local SQLite checkpoint commit so cancelling
                // never detaches a blocking write handle past IndexLock drop.
                checkpoint.store(&saved).await;
            }
            if cancel.is_cancelled() {
                return stop(terminal_error);
            }
            done_count += embedded.len();
            all_results.extend(embedded);
            on_progress(done_count, total);
        }
    }
    if let Some(error) = terminal_error {
        return Err(error);
    }

    all_results.sort_by_key(|(orig_idx, _, _)| *orig_idx);

    let results: Vec<(String, Vec<f32>)> = all_results
        .into_iter()
        .map(|(_, id, vec)| (id, vec))
        .collect();

    Ok(results)
}

/// Format a chunk's content for embedding.
///
/// Prepends metadata context (language, symbol info) to help the model
/// produce more code-aware embeddings. When `max_bytes > 0`, the code
/// content is truncated so the total text fits within the budget.
fn chunk_to_embedding_text(chunk: &Chunk, max_bytes: usize) -> String {
    if max_bytes > 0 {
        chunk_text::build_embedding_text_bounded(chunk, max_bytes)
    } else {
        chunk_text::build_embedding_text(chunk)
    }
}

/// Measure how many bytes `prepare_document_text` adds to a passage.
///
/// Read off the provider rather than off the model config, so it stays correct
/// for any implementation of the hook, including the identity default.
fn document_prefix_overhead<P: EmbeddingProvider>(provider: &P) -> usize {
    const PROBE: &str = "x";
    provider
        .prepare_document_text(PROBE)
        .len()
        .saturating_sub(PROBE.len())
}

/// Shrink the chunk byte budget so the document prefix fits inside it.
///
/// The prefix spends the same context window the budget exists to protect, so
/// it has to be reserved before truncation rather than added after it.
///
/// `0` means "unbounded" to [`chunk_to_embedding_text`], so a prefix at least
/// as large as the budget floors at 1 instead of saturating to 0, which would
/// silently switch truncation off entirely.
fn budget_after_prefix(max_chunk_bytes: usize, prefix_overhead: usize) -> usize {
    if max_chunk_bytes == 0 {
        return 0;
    }
    max_chunk_bytes.saturating_sub(prefix_overhead).max(1)
}

// ── Sanitization ─────────────────────────────────────────────────────

// ── API request/response types ───────────────────────────────────────

#[derive(Serialize)]
struct EmbeddingRequest<'a> {
    model: &'a str,
    input: &'a [String],
}

#[derive(Deserialize)]
struct EmbeddingResponse {
    data: Vec<EmbeddingData>,
}

impl EmbeddingResponse {
    fn into_vectors(mut self, expected: usize) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        if self.data.len() != expected {
            return Err(EmbeddingError::ResponseError {
                message: format!("expected {expected} embeddings, got {}", self.data.len()),
            });
        }
        self.data.sort_by_key(|item| item.index);
        if self
            .data
            .iter()
            .enumerate()
            .any(|(index, item)| item.index != index)
        {
            return Err(EmbeddingError::ResponseError {
                message: format!("expected embedding indices 0..{expected}, got invalid indices"),
            });
        }
        let mut expected_dim: Option<usize> = None;
        let mut vectors = Vec::with_capacity(self.data.len());
        for item in self.data {
            if item.embedding.is_empty() {
                return Err(EmbeddingError::ResponseError {
                    message: format!("embedding at index {} was empty", item.index),
                });
            }
            if !item.embedding.iter().all(|v| v.is_finite()) {
                return Err(EmbeddingError::ResponseError {
                    message: format!(
                        "embedding at index {} contained non-finite values",
                        item.index
                    ),
                });
            }
            match expected_dim {
                Some(dim) if item.embedding.len() != dim => {
                    return Err(EmbeddingError::ResponseError {
                        message: format!(
                            "inconsistent embedding dimensions in batch: expected {dim}, got {} at index {}",
                            item.embedding.len(),
                            item.index
                        ),
                    });
                }
                None => expected_dim = Some(item.embedding.len()),
                _ => {}
            }
            vectors.push(item.embedding);
        }
        Ok(vectors)
    }
}

#[derive(Deserialize)]
struct EmbeddingData {
    embedding: Vec<f32>,
    index: usize,
}

#[cfg(test)]
pub(crate) mod test_helpers {
    use super::*;

    /// A mock embedding provider for unit testing.
    ///
    /// Returns deterministic vectors based on the input text length.
    pub struct MockProvider {
        pub dim: usize,
        pub fail_with: Option<EmbeddingError>,
    }

    impl MockProvider {
        pub fn new(dim: usize) -> Self {
            Self {
                dim,
                fail_with: None,
            }
        }

        pub fn failing(error: EmbeddingError) -> Self {
            Self {
                dim: 4,
                fail_with: Some(error),
            }
        }
    }

    impl EmbeddingProvider for MockProvider {
        async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
            if let Some(ref err) = self.fail_with {
                // Re-create the error since EmbeddingError is not Clone.
                return Err(match err {
                    EmbeddingError::AuthError { message } => EmbeddingError::AuthError {
                        message: message.clone(),
                    },
                    EmbeddingError::ConnectionError { message } => {
                        EmbeddingError::ConnectionError {
                            message: message.clone(),
                        }
                    }
                    EmbeddingError::TimeoutError { message } => EmbeddingError::TimeoutError {
                        message: message.clone(),
                    },
                    EmbeddingError::ApiError { status, message } => EmbeddingError::ApiError {
                        status: *status,
                        message: message.clone(),
                    },
                    EmbeddingError::RateLimitError {
                        message,
                        retry_after,
                    } => EmbeddingError::RateLimitError {
                        message: message.clone(),
                        retry_after: *retry_after,
                    },
                    EmbeddingError::ResponseError { message } => EmbeddingError::ResponseError {
                        message: message.clone(),
                    },
                    EmbeddingError::Cancelled => EmbeddingError::Cancelled,
                });
            }

            Ok(texts
                .iter()
                .map(|text| {
                    // Deterministic hash-based seed from text content.
                    let mut hash: u64 = 5381;
                    for byte in text.bytes() {
                        hash = hash.wrapping_mul(33).wrapping_add(byte as u64);
                    }
                    let seed = hash as f32;
                    (0..self.dim)
                        .map(|i| {
                            let x = seed * (i as f32 + 1.0) * 0.001;
                            (x.sin() + 1.0) / 2.0
                        })
                        .collect()
                })
                .collect())
        }

        fn expected_dim(&self) -> Option<usize> {
            Some(self.dim)
        }
    }
}

#[cfg(test)]
#[path = "retry_tests.rs"]
mod retry_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[test]
    fn response_requires_exact_input_indices() {
        for indices in [vec![0, 0], vec![0, 2], vec![1, 2], vec![0], vec![0, 1, 2]] {
            let count = indices.len();
            let response = EmbeddingResponse {
                data: indices
                    .into_iter()
                    .map(|index| EmbeddingData {
                        index,
                        embedding: vec![index as f32],
                    })
                    .collect(),
            };
            let Err(EmbeddingError::ResponseError { message }) = response.into_vectors(2) else {
                panic!("expected invalid response error");
            };
            if count != 2 {
                assert_eq!(message, format!("expected 2 embeddings, got {count}"));
            } else {
                assert_eq!(
                    message,
                    "expected embedding indices 0..2, got invalid indices"
                );
            }
        }
        let response = EmbeddingResponse {
            data: vec![
                EmbeddingData {
                    index: 1,
                    embedding: vec![1.0],
                },
                EmbeddingData {
                    index: 0,
                    embedding: vec![0.0],
                },
            ],
        };
        assert_eq!(
            response.into_vectors(2).unwrap(),
            vec![vec![0.0], vec![1.0]]
        );
    }

    #[tokio::test]
    async fn resilient_batch_rejects_wrong_vector_count_without_losing_items() {
        struct ShortProvider;
        impl EmbeddingProvider for ShortProvider {
            async fn embed_batch(&self, _: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
                Ok(Vec::new())
            }

            fn expected_dim(&self) -> Option<usize> {
                Some(1)
            }
        }
        let mut items = vec![EmbeddingBatchItem {
            original_index: 0,
            chunk_id: "chunk".into(),
            text: "text".into(),
            truncation_attempts: 0,
        }];
        let mut completed = Vec::new();
        assert!(matches!(
            embed_batch_resilient(
                &ShortProvider,
                &mut items,
                &mut completed,
                &CancellationToken::new(),
                true,
            )
            .await,
            Err(EmbeddingError::ResponseError { .. })
        ));
        assert_eq!(items.len(), 1);
        assert!(completed.is_empty());
    }

    #[tokio::test]
    async fn checkpoint_saves_successful_siblings_before_returning_a_group_error() {
        use crate::embedding::test_helpers::CheckpointProvider;
        let root = tempfile::tempdir().unwrap();
        let checkpoint =
            EmbeddingCheckpoint::open(&root.path().join(".vera"), "model\npassage:").unwrap();
        let chunks = checkpoint_test_chunks(3);
        let failing = CheckpointProvider::new(Some(1));
        let error = embed_chunks_concurrent_with_progress_and_cancellation(
            &failing,
            &chunks,
            1,
            3,
            200,
            &CancellationToken::new(),
            Some(&checkpoint),
            |_, _| {},
        )
        .await
        .unwrap_err();
        assert!(matches!(
            error,
            EmbeddingError::ApiError { status: 400, .. }
        ));
        assert_eq!(failing.request_count(), 3);
        assert_eq!(checkpoint.saved_count(), 2);
        let healthy = CheckpointProvider::new(None);
        let progress = Mutex::new(Vec::new());
        let resumed = embed_chunks_concurrent_with_progress_and_cancellation(
            &healthy,
            &chunks,
            2,
            3,
            200,
            &CancellationToken::new(),
            Some(&checkpoint),
            |done, total| progress.lock().unwrap().push((done, total)),
        )
        .await
        .unwrap();
        assert_eq!(healthy.inputs(), vec![failing.inputs()[0].clone()]);
        assert_eq!(*progress.lock().unwrap(), vec![(2, 3), (3, 3)]);
        let uninterrupted = embed_chunks_concurrent_with_progress_and_cancellation(
            &CheckpointProvider::new(None),
            &chunks,
            3,
            1,
            200,
            &CancellationToken::new(),
            None,
            |_, _| {},
        )
        .await
        .unwrap();
        assert_eq!(resumed, uninterrupted);
        assert_eq!(
            resumed
                .iter()
                .map(|(id, _)| id.as_str())
                .collect::<Vec<_>>(),
            vec!["chunk-0", "chunk-1", "chunk-2"]
        );
    }

    fn checkpoint_test_chunks(count: u32) -> Vec<Chunk> {
        (0..count)
            .map(|index| Chunk {
                id: format!("chunk-{index}"),
                file_path: "test.rs".into(),
                line_start: index + 1,
                line_end: index + 1,
                content: format!("fn item_{index}() {{}}"),
                language: crate::types::Language::Rust,
                symbol_type: None,
                symbol_name: None,
                part_index: None,
            })
            .collect()
    }

    #[tokio::test]
    async fn checkpoint_keeps_finished_halves_of_a_split_batch_that_fails() {
        use crate::embedding::test_helpers::CheckpointProvider;
        let root = tempfile::tempdir().unwrap();
        let checkpoint =
            EmbeddingCheckpoint::open(&root.path().join(".vera"), "model\npassage:").unwrap();
        let chunks = checkpoint_test_chunks(4);
        // Call 1 splits on context size, call 2 embeds the first half, call 3 fails.
        let mut failing = CheckpointProvider::new(Some(3));
        failing.max_batch = 2;
        let cancel = CancellationToken::new();
        let embed = |provider, checkpoint| {
            embed_chunks_concurrent_with_progress_and_cancellation(
                provider,
                &chunks,
                4,
                1,
                200,
                &cancel,
                checkpoint,
                |_, _| {},
            )
        };
        let error = embed(&failing, Some(&checkpoint)).await.unwrap_err();
        assert!(matches!(
            error,
            EmbeddingError::ApiError { status: 400, .. }
        ));
        assert_eq!(failing.request_count(), 3);
        assert_eq!(checkpoint.saved_count(), 2);

        let healthy = CheckpointProvider::new(None);
        let resumed = embed(&healthy, Some(&checkpoint)).await.unwrap();
        let failed_half = failing.inputs()[6..].to_vec();
        assert_eq!(healthy.inputs(), failed_half);
        assert_eq!(
            resumed,
            embed(&CheckpointProvider::new(None), None).await.unwrap()
        );
    }

    #[tokio::test]
    async fn requeue_resends_only_the_unfinished_part_of_a_split_batch() {
        use crate::embedding::test_helpers::CheckpointProvider;
        let chunks = checkpoint_test_chunks(4);
        let mut provider = CheckpointProvider::new(Some(3));
        provider.max_batch = 2;
        provider.fail_status = 503;
        let results = embed_chunks_concurrent_with_progress_and_cancellation(
            &provider,
            &chunks,
            4,
            1,
            200,
            &CancellationToken::new(),
            None,
            |_, _| {},
        )
        .await
        .unwrap();
        assert_eq!(results.len(), 4);
        let inputs = provider.inputs();
        assert_eq!(provider.request_count(), 4);
        assert_eq!(inputs[8..], inputs[6..8]);
    }

    async fn provider_with_truncated_error_body(
        status: &'static str,
    ) -> (OpenAiProvider, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = [0_u8; 2048];
            let _ = stream.read(&mut request).await;
            let response = format!(
                "HTTP/1.1 {status}\r\nContent-Length: 32\r\nConnection: close\r\n\r\nshort"
            );
            stream.write_all(response.as_bytes()).await.unwrap();
            stream.shutdown().await.unwrap();
        });
        let config = EmbeddingProviderConfig::new(
            format!("http://{address}"),
            "test-model".into(),
            "test-key".into(),
        )
        .with_max_retries(0);
        (OpenAiProvider::new(config).unwrap(), server)
    }

    /// Cancels the token mid-request but still returns vectors, modelling an
    /// embedding response that completes at the same moment cancellation fires.
    struct CancelThenSucceedProvider;

    impl EmbeddingProvider for CancelThenSucceedProvider {
        async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
            Ok(vec![vec![0.0; 8]; texts.len()])
        }

        async fn embed_batch_cancellable(
            &self,
            texts: &[String],
            cancel: &CancellationToken,
        ) -> Result<Vec<Vec<f32>>, EmbeddingError> {
            cancel.cancel();
            self.embed_batch(texts).await
        }

        fn expected_dim(&self) -> Option<usize> {
            Some(8)
        }
    }

    struct CancellationAwareProvider;

    impl EmbeddingProvider for CancellationAwareProvider {
        async fn embed_batch(&self, _texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
            Err(EmbeddingError::ResponseError {
                message: "non-cancellable path used".to_string(),
            })
        }

        async fn embed_batch_cancellable(
            &self,
            _texts: &[String],
            cancel: &CancellationToken,
        ) -> Result<Vec<Vec<f32>>, EmbeddingError> {
            if cancel.is_cancelled() {
                return Err(EmbeddingError::Cancelled);
            }
            Ok(vec![vec![1.0]])
        }

        fn expected_dim(&self) -> Option<usize> {
            Some(1)
        }
    }

    #[test]
    fn prepare_query_text_with_prefix() {
        let mut config = EmbeddingProviderConfig::new("http://x".into(), "m".into(), "k".into());
        config.query_prefix = Some("Instruct: search\nQuery: ".into());
        let provider = OpenAiProvider::new(config).unwrap();
        assert_eq!(
            provider.prepare_query_text("find foo"),
            "Instruct: search\nQuery: find foo"
        );
    }

    #[test]
    fn prepare_query_text_without_prefix() {
        let config = EmbeddingProviderConfig::new("http://x".into(), "m".into(), "k".into());
        let provider = OpenAiProvider::new(config).unwrap();
        assert_eq!(provider.prepare_query_text("find foo"), "find foo");
    }

    #[test]
    fn document_prefix_identity_matches_effective_prefix_and_defaults_to_empty() {
        let mut config =
            EmbeddingProviderConfig::new("http://x".into(), "vendor/model".into(), "k".into());
        let bare = OpenAiProvider::new(config.clone()).unwrap();
        assert_eq!(bare.document_prefix_identity(), "");
        assert_eq!(bare.prepare_document_text("code"), "code");

        config.document_prefix = Some("passage: ".into());
        let spaced = OpenAiProvider::new(config.clone()).unwrap();
        assert_eq!(spaced.document_prefix_identity(), "passage: ");
        assert_eq!(spaced.prepare_document_text("code"), "passage: code");

        config.document_prefix = Some("passage:".into());
        let tight = OpenAiProvider::new(config.clone()).unwrap();
        assert_eq!(tight.document_prefix_identity(), "passage:");
        assert_eq!(tight.prepare_document_text("code"), "passage:code");
        assert_ne!(
            spaced.document_prefix_identity(),
            tight.document_prefix_identity()
        );

        // A whitespace-only prefix embeds documents unprefixed and shares the bare identity.
        config.document_prefix = Some("   ".into());
        let blank = OpenAiProvider::new(config).unwrap();
        assert_eq!(blank.document_prefix_identity(), "");
        assert_eq!(blank.prepare_document_text("code"), "code");
    }

    #[test]
    fn api_document_prefix_matches_known_model_conventions() {
        let mut e5_config = EmbeddingProviderConfig::new(
            "http://x".into(),
            "intfloat/e5-large-v2".into(),
            "k".into(),
        );
        e5_config.document_prefix = default_document_prefix_for_model(&e5_config.model_id);
        let e5 = OpenAiProvider::new(e5_config).unwrap();
        assert_eq!(
            e5.prepare_document_text("fn main() {}"),
            "passage: fn main() {}"
        );

        for model_id in [
            "jinaai/jina-embeddings-v5-text-nano-retrieval",
            "minishlab/potion-code-16M-v2",
        ] {
            let mut config =
                EmbeddingProviderConfig::new("http://x".into(), model_id.into(), "k".into());
            config.document_prefix = default_document_prefix_for_model(&config.model_id);
            let provider = OpenAiProvider::new(config).unwrap();
            assert_eq!(
                provider.prepare_document_text("fn main() {}"),
                "fn main() {}"
            );
        }
    }

    #[tokio::test]
    async fn cached_provider_forwards_cancellation_on_cache_miss() {
        let cached = CachedEmbeddingProvider::new(CancellationAwareProvider, 8);
        let cancel = CancellationToken::new();
        cancel.cancel();

        let result = cached
            .embed_batch_cancellable(&["uncached query".to_string()], &cancel)
            .await;

        assert!(matches!(result, Err(EmbeddingError::Cancelled)));
        assert_eq!(cached.cache_size(), 0);
    }

    #[test]
    fn auto_detect_qwen3_prefix() {
        let prefix = default_query_prefix_for_model("Qwen/Qwen3-Embedding-8B");
        assert!(prefix.is_some());
        assert!(prefix.unwrap().contains("Query: "));
    }

    #[test]
    fn auto_detect_coderankembed_prefix() {
        let prefix = default_query_prefix_for_model("krlvi/CodeRankEmbed");
        // Exact: the published prompt in the model's
        // `config_sentence_transformers.json`, trailing space included.
        assert_eq!(
            prefix.as_deref(),
            Some("Represent this query for searching relevant code: ")
        );
    }

    /// The local ONNX path and the API path must embed the same query
    /// identically. They apply the prefix differently (`query_text` trims the
    /// *prefix* and rejoins it with one space, `prepare_query_text`
    /// concatenates a prefix that already carries its own trailing space), so
    /// this pins the resulting text rather than the constant.
    ///
    /// Neither path touches the query itself, so an un-normalized query has to
    /// survive verbatim and identically on both sides; that case is covered
    /// here so a one-sided `trim()` cannot be added without failing.
    #[test]
    fn coderankembed_query_text_matches_across_local_and_api_paths() {
        let cases = [
            (
                "find router code",
                "Represent this query for searching relevant code: find router code",
            ),
            (
                "  find router code  ",
                "Represent this query for searching relevant code:   find router code  ",
            ),
        ];

        for (query, expected) in cases {
            let local =
                crate::local_models::LocalEmbeddingModelConfig::coderankembed().query_text(query);

            let mut config = EmbeddingProviderConfig::new(
                "http://x".into(),
                "krlvi/CodeRankEmbed".into(),
                "k".into(),
            );
            config.query_prefix = default_query_prefix_for_model(&config.model_id);
            let api = OpenAiProvider::new(config)
                .unwrap()
                .prepare_query_text(query);

            assert_eq!(local, api, "paths diverged on {query:?}");
            assert_eq!(local, expected, "unexpected prefixed text for {query:?}");
        }
    }

    #[test]
    fn auto_detect_e5_prefix() {
        let prefix = default_query_prefix_for_model("intfloat/e5-large-v2");
        assert!(prefix.is_some());
        assert_eq!(prefix.unwrap(), "query: ");
    }

    #[test]
    fn auto_detect_bge_prefix() {
        let prefix = default_query_prefix_for_model("BAAI/bge-large-en-v1.5");
        assert!(prefix.is_some());
        assert!(prefix.unwrap().contains("Represent this sentence"));
    }

    #[test]
    fn auto_detect_unknown_model_no_prefix() {
        // Unknown model without '/' won't attempt HF fetch.
        let prefix = default_query_prefix_for_model("some-unknown-model");
        assert!(prefix.is_none());
    }

    #[test]
    fn query_prefix_cache_caches_negative_results() {
        let cache: QueryPrefixCache = Mutex::new(HashMap::new());
        let fetches = AtomicUsize::new(0);

        assert_eq!(
            cached_lookup_or_fetch(&cache, "acme/unknown", || {
                fetches.fetch_add(1, Ordering::SeqCst);
                None
            }),
            None
        );
        assert_eq!(
            cached_lookup_or_fetch(&cache, "acme/unknown", || {
                fetches.fetch_add(1, Ordering::SeqCst);
                Some("should not be used".to_string())
            }),
            None
        );
        assert_eq!(fetches.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn query_prefix_cache_single_flights_each_model_without_serializing_models() {
        let cache = Arc::new(Mutex::new(HashMap::new()));
        let first_started = std::sync::Arc::new(std::sync::Barrier::new(2));
        let first_release = std::sync::Arc::new(std::sync::Barrier::new(2));
        let cache_for_thread = cache.clone();
        let first_started_for_thread = first_started.clone();
        let first_release_for_thread = first_release.clone();

        let first = std::thread::spawn(move || {
            cached_lookup_or_fetch(&cache_for_thread, "acme/slow", || {
                first_started_for_thread.wait();
                first_release_for_thread.wait();
                Some("slow".to_string())
            })
        });

        first_started.wait();
        assert_eq!(
            cached_lookup_or_fetch(&cache, "acme/fast", || Some("fast".to_string())),
            Some("fast".to_string())
        );
        first_release.wait();
        assert_eq!(first.join().unwrap(), Some("slow".to_string()));
    }

    #[test]
    fn detect_gemini_batch_limit_from_base_url() {
        let config = EmbeddingProviderConfig::new(
            "https://generativelanguage.googleapis.com/v1beta/openai".into(),
            "text-embedding-004".into(),
            "k".into(),
        );
        let provider = OpenAiProvider::new(config).unwrap();
        assert_eq!(provider.max_batch_size(), Some(100));
    }

    #[test]
    fn detect_gemini_batch_limit_from_model_id() {
        let config = EmbeddingProviderConfig::new(
            "http://localhost:4000/v1".into(),
            "gemini-embedding-001".into(),
            "k".into(),
        );
        let provider = OpenAiProvider::new(config).unwrap();
        assert_eq!(provider.max_batch_size(), Some(100));
    }

    #[test]
    fn non_gemini_provider_has_no_batch_limit_override() {
        let config = EmbeddingProviderConfig::new(
            "https://api.openai.com/v1".into(),
            "text-embedding-3-small".into(),
            "k".into(),
        );
        let provider = OpenAiProvider::new(config).unwrap();
        assert_eq!(provider.max_batch_size(), None);
    }

    #[test]
    fn detect_voyage_batch_limit_from_base_url() {
        let config = EmbeddingProviderConfig::new(
            "https://api.voyageai.com/v1".into(),
            "voyage-code-3".into(),
            "k".into(),
        );
        let provider = OpenAiProvider::new(config).unwrap();
        assert_eq!(provider.max_batch_size(), Some(128));
    }

    #[test]
    fn detect_voyage_batch_limit_from_model_id() {
        let config = EmbeddingProviderConfig::new(
            "http://localhost:4000/v1".into(),
            "voyage-code-3".into(),
            "k".into(),
        );
        let provider = OpenAiProvider::new(config).unwrap();
        assert_eq!(provider.max_batch_size(), Some(128));
    }

    #[test]
    fn context_size_info_parses_voyage_batch_token_error() {
        let err = EmbeddingError::ApiError {
            status: 400,
            message: "{\"detail\":\"Request to model 'voyage-code-3' failed. The max allowed tokens per submitted batch is 120000. Your batch has 124417 tokens after truncation. Please lower the number of tokens in the batch.\"}".to_string(),
        };
        let info = context_size_info(&err).expect("should recognize voyage batch token error");
        assert_eq!(info.max_tokens, 120000);
        assert_eq!(info.input_tokens, Some(124417));
        assert!(is_context_size_error(&err));
    }

    #[test]
    fn context_size_info_parses_openai_max_input_length_error() {
        // OpenAI reports only the limit, not the input token count. See issue #21.
        let err = EmbeddingError::ApiError {
            status: 400,
            message: "{\"error\":{\"message\":\"Invalid 'input[3]': maximum input length is 8192 tokens.\",\"type\":\"invalid_request_error\",\"param\":null,\"code\":null}}".to_string(),
        };
        let info = context_size_info(&err).expect("should recognize openai max input length error");
        assert_eq!(info.max_tokens, 8192);
        assert_eq!(info.input_tokens, None);
        assert!(is_context_size_error(&err));
    }

    #[test]
    fn requeue_delay_keeps_retry_after_and_the_rate_limit_base() {
        let policy = RetryPolicy::default();
        let limited = |retry_after| EmbeddingError::RateLimitError {
            message: "busy".into(),
            retry_after,
        };
        assert_eq!(
            delay_after_error(1, &limited(Some(Duration::from_secs(7))), policy),
            Duration::from_secs(7)
        );
        assert!(delay_after_error(1, &limited(None), policy) >= Duration::from_secs(1));
        let refused = EmbeddingError::ConnectionError {
            message: "refused".into(),
        };
        assert!(delay_after_error(1, &refused, policy) <= Duration::from_millis(500));
    }

    #[test]
    fn rate_limits_receive_only_the_documented_extra_retries() {
        let error = EmbeddingError::RateLimitError {
            message: "busy".into(),
            retry_after: None,
        };
        assert_eq!(retry_limit_for_error(&error, 3), 7);
    }

    #[test]
    fn ordinary_failures_do_not_receive_rate_limit_retries() {
        let error = EmbeddingError::ConnectionError {
            message: "refused".into(),
        };
        assert_eq!(retry_limit_for_error(&error, 3), 3);
    }

    #[test]
    fn timeouts_are_not_retried() {
        let timeout = EmbeddingError::TimeoutError {
            message: "upstream may still be working".into(),
        };
        let connection = EmbeddingError::ConnectionError {
            message: "connection refused".into(),
        };

        assert!(!is_retryable_error(&timeout));
        assert!(is_retryable_error(&connection));
    }

    #[tokio::test]
    async fn delayed_rate_limit_body_is_a_non_retryable_timeout() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let request_count = Arc::new(AtomicUsize::new(0));
        let server_request_count = request_count.clone();

        let server = tokio::spawn(async move {
            loop {
                let (mut stream, _) = listener.accept().await.unwrap();
                server_request_count.fetch_add(1, Ordering::SeqCst);
                tokio::spawn(async move {
                    let mut request = [0_u8; 2048];
                    let _ = stream.read(&mut request).await;
                    stream
                        .write_all(
                            b"HTTP/1.1 429 Too Many Requests\r\nContent-Length: 4\r\nConnection: close\r\n\r\n",
                        )
                        .await
                        .unwrap();
                    tokio::time::sleep(Duration::from_millis(200)).await;
                    let _ = stream.write_all(b"slow").await;
                });
            }
        });

        let config = EmbeddingProviderConfig::new(
            format!("http://{address}"),
            "test-model".into(),
            "test-key".into(),
        )
        .with_timeout(Duration::from_millis(50))
        .with_max_retries(3);
        let provider = OpenAiProvider::new(config).unwrap();

        let error = tokio::time::timeout(
            Duration::from_secs(1),
            provider.embed_batch(&["input".to_string()]),
        )
        .await
        .expect("a body timeout must not enter rate-limit backoff")
        .unwrap_err();

        assert!(matches!(error, EmbeddingError::TimeoutError { .. }));
        assert_eq!(request_count.load(Ordering::SeqCst), 1);
        server.abort();
    }

    #[tokio::test]
    async fn truncated_auth_body_preserves_authentication_classification() {
        let (provider, server) = provider_with_truncated_error_body("401 Unauthorized").await;
        let texts = ["input".to_string()];
        let body = EmbeddingRequest {
            model: &provider.config.model_id,
            input: &texts,
        };

        let error = provider
            .send_request(&provider.endpoint_url(), &body)
            .await
            .unwrap_err();

        assert!(matches!(error, EmbeddingError::AuthError { .. }));
        server.await.unwrap();
    }

    #[tokio::test]
    async fn truncated_rate_limit_body_preserves_rate_limit_classification() {
        let (provider, server) = provider_with_truncated_error_body("429 Too Many Requests").await;
        let texts = ["input".to_string()];
        let body = EmbeddingRequest {
            model: &provider.config.model_id,
            input: &texts,
        };

        let error = provider
            .send_request(&provider.endpoint_url(), &body)
            .await
            .unwrap_err();

        assert!(matches!(error, EmbeddingError::RateLimitError { .. }));
        server.await.unwrap();
    }

    #[tokio::test]
    async fn cancellation_after_completed_batch_suppresses_further_progress() {
        let chunks = vec![crate::types::Chunk {
            id: "chunk-0".to_string(),
            file_path: "src/main.rs".to_string(),
            line_start: 1,
            line_end: 1,
            content: "fn main() {}".to_string(),
            language: crate::types::Language::Rust,
            symbol_type: None,
            symbol_name: None,
            part_index: None,
        }];
        let progress_events = AtomicUsize::new(0);

        let result = embed_chunks_concurrent_with_progress_and_cancellation(
            &CancelThenSucceedProvider,
            &chunks,
            1,
            1,
            0,
            &CancellationToken::new(),
            None,
            |_, _| {
                progress_events.fetch_add(1, Ordering::SeqCst);
            },
        )
        .await;

        assert!(matches!(result, Err(EmbeddingError::Cancelled)));
        assert_eq!(progress_events.load(Ordering::SeqCst), 0);
    }

    /// Records the texts it is asked to embed and prefixes passages, so the
    /// test can prove the indexing funnel actually calls the document hook
    /// rather than merely defining it.
    struct RecordingProvider {
        seen: Mutex<Vec<String>>,
    }

    impl EmbeddingProvider for RecordingProvider {
        async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
            self.seen.lock().unwrap().extend(texts.iter().cloned());
            Ok(texts.iter().map(|_| vec![0.0]).collect())
        }

        fn expected_dim(&self) -> Option<usize> {
            Some(1)
        }

        fn prepare_document_text(&self, document: &str) -> String {
            format!("Document: {document}")
        }

        fn prepare_query_text(&self, query: &str) -> String {
            format!("Query: {query}")
        }
    }

    #[tokio::test]
    async fn indexing_applies_the_document_prefix_and_not_the_query_prefix() {
        let chunks = vec![crate::types::Chunk {
            id: "chunk-0".to_string(),
            file_path: "src/main.rs".to_string(),
            line_start: 1,
            line_end: 1,
            content: "fn main() {}".to_string(),
            language: crate::types::Language::Rust,
            symbol_type: None,
            symbol_name: None,
            part_index: None,
        }];
        let provider = RecordingProvider {
            seen: Mutex::new(Vec::new()),
        };

        embed_chunks_concurrent_with_progress_and_cancellation(
            &provider,
            &chunks,
            1,
            1,
            0,
            &CancellationToken::new(),
            None,
            |_, _| {},
        )
        .await
        .expect("embedding should succeed");

        let seen = provider.seen.lock().unwrap();
        assert_eq!(seen.len(), 1, "expected exactly one embedded passage");
        assert!(
            seen[0].starts_with("Document: "),
            "indexing path did not apply the document prefix: {:?}",
            seen[0]
        );
        assert!(
            !seen[0].contains("Query: "),
            "indexed passage was given the query prefix: {:?}",
            seen[0]
        );
        assert!(
            seen[0].contains("fn main() {}"),
            "prefix replaced the chunk body instead of prefixing it: {:?}",
            seen[0]
        );
    }

    #[tokio::test]
    async fn the_document_prefix_fits_inside_the_chunk_byte_budget() {
        const BUDGET: usize = 200;
        let chunks = vec![crate::types::Chunk {
            id: "chunk-0".to_string(),
            file_path: "src/main.rs".to_string(),
            line_start: 1,
            line_end: 200,
            // Far past the budget, so the bounded builder is the thing that
            // decides the length. Short lines keep the line-boundary cut from
            // landing well inside the budget and hiding the overshoot.
            content: "ab\n".repeat(400),
            language: crate::types::Language::Rust,
            symbol_type: None,
            symbol_name: None,
            part_index: None,
        }];
        let provider = RecordingProvider {
            seen: Mutex::new(Vec::new()),
        };

        embed_chunks_concurrent_with_progress_and_cancellation(
            &provider,
            &chunks,
            1,
            1,
            BUDGET,
            &CancellationToken::new(),
            None,
            |_, _| {},
        )
        .await
        .expect("embedding should succeed");

        let seen = provider.seen.lock().unwrap();
        assert_eq!(seen.len(), 1, "expected exactly one embedded passage");
        assert!(
            seen[0].starts_with("Document: "),
            "the passage lost its document prefix: {:?}",
            seen[0]
        );
        assert!(
            seen[0].contains("Code:\nab\nab"),
            "the reservation ate the chunk body: {:?}",
            seen[0]
        );
        assert!(
            seen[0].len() <= BUDGET,
            "prefixed passage is {} bytes against a {BUDGET}-byte budget",
            seen[0].len()
        );
    }

    #[test]
    fn a_prefix_larger_than_the_budget_still_leaves_a_budget() {
        // 0 means "unbounded" to chunk_to_embedding_text, so saturating to it
        // would turn an over-long prefix into no truncation at all.
        assert_eq!(budget_after_prefix(8, 10), 1);
        assert_eq!(budget_after_prefix(8, 8), 1);
        assert_eq!(budget_after_prefix(200, 10), 190);
        // An unbounded budget stays unbounded.
        assert_eq!(budget_after_prefix(0, 10), 0);
    }

    #[test]
    fn the_prefix_overhead_is_measured_from_the_provider() {
        let provider = RecordingProvider {
            seen: Mutex::new(Vec::new()),
        };
        assert_eq!(document_prefix_overhead(&provider), "Document: ".len());
        // A provider that takes the identity default reserves nothing.
        assert_eq!(document_prefix_overhead(&CancelThenSucceedProvider), 0);
    }

    #[test]
    fn shrink_text_for_context_limit_strictly_reduces_chars_even_below_safe_limit() {
        let input = "a".repeat(2000);
        // Previously, actual_tokens=433 <= safe_limit=435 caused target_chars=1982
        // + 27-char marker = 2009 chars (> 2000), looping infinitely.
        let shrunk = shrink_text_for_context_limit(&input, 512, Some(433));
        assert!(shrunk.chars().count() < input.chars().count());
        assert!(shrunk.ends_with(TRUNCATED_EMBEDDING_MARKER));

        // Repeated shrinking must converge instead of growing.
        let mut current = input;
        for _ in 0..20 {
            let next = shrink_text_for_context_limit(&current, 512, Some(433));
            if next == current {
                break;
            }
            assert!(next.chars().count() < current.chars().count());
            current = next;
        }
    }

    #[test]
    fn embedding_response_rejects_empty_ragged_and_non_finite_vectors() {
        let empty = EmbeddingResponse {
            data: vec![EmbeddingData {
                embedding: vec![],
                index: 0,
            }],
        };
        assert!(empty.into_vectors(1).is_err());

        let ragged = EmbeddingResponse {
            data: vec![
                EmbeddingData {
                    embedding: vec![1.0, 2.0],
                    index: 0,
                },
                EmbeddingData {
                    embedding: vec![1.0],
                    index: 1,
                },
            ],
        };
        assert!(ragged.into_vectors(2).is_err());

        let non_finite = EmbeddingResponse {
            data: vec![EmbeddingData {
                embedding: vec![1.0, f32::NAN],
                index: 0,
            }],
        };
        assert!(non_finite.into_vectors(1).is_err());
    }

    #[test]
    fn openai_provider_rejects_control_characters_in_api_key_at_construction() {
        let config = EmbeddingProviderConfig::new(
            "http://127.0.0.1:8080/v1".into(),
            "model".into(),
            "sk-secret\r\nX-Injected: 1".into(),
        );
        assert!(OpenAiProvider::new(config).is_err());
    }

    #[test]
    fn hf_repo_id_validator_rejects_traversal_and_query_strings() {
        assert!(is_valid_hf_repo_id("jinaai/jina-embeddings-v5"));
        assert!(is_valid_hf_repo_id("BAAI/bge-small-en-v1.5"));
        assert!(!is_valid_hf_repo_id("plain-model"));
        assert!(!is_valid_hf_repo_id("../evil/repo"));
        assert!(!is_valid_hf_repo_id("org/repo?foo=bar"));
        assert!(!is_valid_hf_repo_id("org/repo/extra"));
    }

    #[tokio::test]
    async fn cached_provider_forwards_checkpointing_evicts_lru_and_coalesces_cold_misses() {
        struct SlowCountingProvider {
            calls: AtomicUsize,
        }
        impl EmbeddingProvider for SlowCountingProvider {
            fn checkpoints_embeddings(&self) -> bool {
                true
            }
            async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(25)).await;
                Ok(texts.iter().map(|t| vec![t.len() as f32]).collect())
            }
            fn expected_dim(&self) -> Option<usize> {
                Some(1)
            }
        }

        let cached = Arc::new(CachedEmbeddingProvider::new(
            SlowCountingProvider {
                calls: AtomicUsize::new(0),
            },
            2,
        ));
        assert!(cached.checkpoints_embeddings());

        // Concurrent cold misses for the same query coalesce into 1 provider call.
        let alpha = ["alpha".to_string()];
        let (r1, r2) = tokio::join!(cached.embed_batch(&alpha), cached.embed_batch(&alpha));
        assert_eq!(r1.unwrap(), r2.unwrap());
        assert_eq!(cached.inner.calls.load(Ordering::SeqCst), 1);

        // True LRU: access "alpha" after inserting "beta", then insert "gamma";
        // "beta" (least recently used) must be evicted while "alpha" stays cached.
        cached.embed_batch(&["beta".to_string()]).await.unwrap();
        cached.embed_batch(&alpha).await.unwrap();
        cached.embed_batch(&["gamma".to_string()]).await.unwrap();
        let before = cached.inner.calls.load(Ordering::SeqCst);
        cached.embed_batch(&alpha).await.unwrap();
        assert_eq!(cached.inner.calls.load(Ordering::SeqCst), before);
    }
}
