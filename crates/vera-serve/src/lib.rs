//! Vera HTTP API server.
//!
//! Exposes OpenAI-compatible inference endpoints for standard vera clients:
//!
//! ```text
//! POST /v1/embeddings   OpenAI format  (EMBEDDING_MODEL_BASE_URL)
//! POST /v1/rerank       Cohere/Jina format  (RERANKER_MODEL_BASE_URL)
//! GET  /v1/health       liveness + model info
//! ```
//!
//! A regular vera client configured with `vera setup --api` pointing at
//! `http://host:port/v1` will work without any modifications.

mod handlers;
mod provider_cache;
pub mod types;

use std::sync::Arc;
use std::time::Duration;

use anyhow::{Result, bail};
use axum::{
    Json, Router,
    extract::DefaultBodyLimit,
    http::StatusCode,
    middleware,
    routing::{get, post},
};
use tokio::sync::Semaphore;
use tokio_util::sync::CancellationToken;
use vera_core::config::{InferenceBackend, VeraConfig};
use vera_core::embedding::{DynamicProvider, EmbeddingProvider};
use vera_core::retrieval::DynamicReranker;

pub use provider_cache::CacheMode;
use provider_cache::ModelSlot;
use types::ApiError;

pub(crate) type AcquireError = (StatusCode, Json<ApiError>);

/// Shared state injected into every handler.
pub struct AppState {
    pub api_key: Option<String>,
    /// Config used to create providers on-demand.
    pub config: VeraConfig,
    pub backend: InferenceBackend,
    /// Human-readable model name reported in /v1/health and embeddings responses.
    pub model_name: String,
    /// Whether a reranker is configured at startup (loaded on first request).
    pub reranker_available: bool,
    /// The embedding model, cached independently of the reranker.
    pub(crate) embedding: Arc<ModelSlot<DynamicProvider, AcquireError>>,
    /// The reranker, cached independently of the embedding model.
    pub(crate) reranker: Arc<ModelSlot<DynamicReranker, AcquireError>>,
    /// Concurrency limiter for embedding requests.
    pub(crate) embedding_permits: Arc<Semaphore>,
    /// Concurrency limiter for rerank requests.
    pub(crate) reranker_permits: Arc<Semaphore>,
    /// Known output dimension of the loaded embedding model, if fixed.
    pub(crate) expected_dim: Option<usize>,
    /// Server-wide shutdown token; child tokens cancel in-flight requests on shutdown.
    pub(crate) shutdown_cancel: CancellationToken,
}

/// Format `host` and `port` into a valid TCP bind address, bracketing bare IPv6
/// literals (e.g. `"::1"` -> `"[::1]:8080"`).
pub(crate) fn format_bind_addr(host: &str, port: u16) -> String {
    let trimmed = host.trim();
    if trimmed.contains(':') && !trimmed.starts_with('[') {
        format!("[{trimmed}]:{port}")
    } else {
        format!("{trimmed}:{port}")
    }
}

/// Detect when an upstream API base URL points back at this `vera serve` bind
/// address/port, which would cause an infinite self-forwarding proxy loop.
pub(crate) fn is_self_referential_upstream(
    upstream_url: &str,
    bind_host: &str,
    bind_port: u16,
) -> bool {
    let trimmed = upstream_url.trim();
    let Some((scheme, rest)) = trimmed.split_once("://") else {
        return false;
    };
    let scheme_lower = scheme.to_ascii_lowercase();
    if scheme_lower != "http" && scheme_lower != "https" {
        return false;
    }
    let Some(authority) = rest.split(['/', '?', '#']).next() else {
        return false;
    };
    let host_port = authority.rsplit_once('@').map_or(authority, |(_, hp)| hp);
    let (up_host, up_port) = if let Some(after_bracket) = host_port.strip_prefix('[') {
        let Some((ipv6, tail)) = after_bracket.split_once(']') else {
            return false;
        };
        let port = if let Some(p) = tail.strip_prefix(':') {
            p.parse::<u16>().ok()
        } else if tail.is_empty() {
            None
        } else {
            return false;
        };
        (ipv6.to_ascii_lowercase(), port)
    } else if let Some((h, p)) = host_port.rsplit_once(':') {
        (h.to_ascii_lowercase(), p.parse::<u16>().ok())
    } else {
        (host_port.to_ascii_lowercase(), None)
    };
    let effective_port = up_port.unwrap_or(if scheme_lower == "https" { 443 } else { 80 });
    if effective_port != bind_port {
        return false;
    }

    let norm_bind = bind_host
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_ascii_lowercase();
    let is_v4_loopback = |h: &str| h == "127.0.0.1";
    let is_v6_loopback = |h: &str| h == "::1";
    let is_localhost = |h: &str| h == "localhost";
    let is_v4_wildcard = |h: &str| h == "0.0.0.0";
    let is_v6_wildcard = |h: &str| h == "::";

    up_host == norm_bind
        || (is_localhost(&up_host)
            && (is_v4_loopback(&norm_bind)
                || is_v6_loopback(&norm_bind)
                || is_v4_wildcard(&norm_bind)
                || is_v6_wildcard(&norm_bind)))
        || (is_v4_loopback(&up_host)
            && (is_localhost(&norm_bind)
                || is_v4_wildcard(&norm_bind)
                || is_v6_wildcard(&norm_bind)))
        || (is_v6_loopback(&up_host) && (is_localhost(&norm_bind) || is_v6_wildcard(&norm_bind)))
        || (is_v4_wildcard(&up_host)
            && (is_v4_loopback(&norm_bind)
                || is_localhost(&norm_bind)
                || is_v4_wildcard(&norm_bind)
                || is_v6_wildcard(&norm_bind)))
        || (is_v6_wildcard(&up_host)
            && (is_v6_loopback(&norm_bind)
                || is_localhost(&norm_bind)
                || is_v6_wildcard(&norm_bind)))
}

fn validate_no_self_forwarding(
    config: &VeraConfig,
    backend: InferenceBackend,
    host: &str,
    port: u16,
) -> Result<()> {
    if backend == InferenceBackend::Api
        && let Ok(embed_url) = std::env::var("EMBEDDING_MODEL_BASE_URL")
        && is_self_referential_upstream(&embed_url, host, port)
    {
        bail!(
            "EMBEDDING_MODEL_BASE_URL ({embed_url}) points to this `vera serve` address ({}); \
             pass a local backend flag (e.g. `--blink-code-cpu`, `--onnx-jina-cpu`, `--onnx-jina-cuda`) \
             or point EMBEDDING_MODEL_BASE_URL at a different upstream server",
            format_bind_addr(host, port)
        );
    }
    if vera_core::retrieval::reranker_kind(config, backend) == Some("api")
        && let Ok(rerank_url) = std::env::var("RERANKER_MODEL_BASE_URL")
        && !rerank_url.trim().is_empty()
        && is_self_referential_upstream(&rerank_url, host, port)
    {
        bail!(
            "RERANKER_MODEL_BASE_URL ({rerank_url}) points to this `vera serve` address ({}); \
             unset RERANKER_MODEL_BASE_URL or point it at a different upstream server",
            format_bind_addr(host, port)
        );
    }
    Ok(())
}

pub(crate) fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/v1/embeddings", post(handlers::embeddings))
        .route("/v1/rerank", post(handlers::rerank))
        .route("/v1/health", get(handlers::health))
        // Auth runs before body buffering/JSON deserialization, and body size
        // is capped across all endpoints.
        .layer(DefaultBodyLimit::max(handlers::MAX_REQUEST_BODY_SIZE))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            handlers::auth_middleware,
        ))
        .with_state(state)
}

async fn wait_for_interrupt_signal() {
    let ctrl_c = async {
        if tokio::signal::ctrl_c().await.is_err() {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}

async fn shutdown_signal(cancel: CancellationToken) {
    wait_for_interrupt_signal().await;
    eprintln!("vera serve: shutting down… (press Ctrl-C again to force exit)");
    cancel.cancel();
    // Allow a second Ctrl-C / SIGTERM to force-exit if draining stalls.
    tokio::spawn(async {
        wait_for_interrupt_signal().await;
        std::process::exit(130);
    });
}

/// Start the Vera HTTP server.
///
/// Loads the embedding model at startup to validate the config, then listens
/// for connections on `host:port`. The embedding model is kept according to
/// `cache_mode`. The reranker is configured at startup without loading it;
/// its first request loads it, then `cache_mode` controls how long it stays loaded.
///
/// - `config`     — vera retrieval/embedding config
/// - `backend`    — compute backend (API, CPU, GPU)
/// - `api_key`    — optional bearer token; `None` disables auth, `Some("")` is rejected
/// - `host`       — bind address (e.g. `"127.0.0.1"`, `"0.0.0.0"`, or `"::1"`)
/// - `port`       — TCP port to listen on
/// - `cache_mode` — how long a loaded model stays resident
pub async fn run_server(
    mut config: VeraConfig,
    backend: InferenceBackend,
    api_key: Option<String>,
    host: &str,
    port: u16,
    cache_mode: CacheMode,
) -> Result<()> {
    if let Some(ref key) = api_key
        && key.trim().is_empty()
    {
        bail!("--api-key / VERA_SERVE_KEY must not be empty; omit it to disable authentication");
    }

    validate_no_self_forwarding(&config, backend, host, port)?;
    config.adjust_for_backend(backend);

    eprintln!(
        "vera serve: initializing {} backend…",
        backend_label(backend)
    );

    // Probe-load to validate the config and obtain the model name.
    let (probe, model_name) = vera_core::embedding::create_dynamic_provider(&config, backend)
        .await
        .map_err(|e| anyhow::anyhow!("failed to load embedding model: {e}"))?;
    let expected_dim = probe.expected_dim();

    eprintln!("vera serve: embedding model ready ({})", model_name);

    let embedding: Arc<ModelSlot<DynamicProvider, AcquireError>> =
        Arc::new(ModelSlot::new(cache_mode));
    let reranker: Arc<ModelSlot<DynamicReranker, AcquireError>> =
        Arc::new(ModelSlot::new(cache_mode));

    // The probe already paid for a full load, so hand it to the slot rather than
    // dropping it and making the first request load the same model again. Seeded
    // here so `PerRequest` — where `seed` is a no-op —
    // still releases it before anything else is loaded.
    embedding.seed(Arc::new(probe)).await;

    // Configuration selects availability without loading the model. The slot loads
    // on first use and retries failed loads on later requests.
    let reranker_available = vera_core::retrieval::reranker_kind(&config, backend).is_some();

    if reranker_available {
        eprintln!("vera serve: reranker configured (loads on first request)");
    }

    if api_key.is_some() {
        eprintln!("vera serve: API key authentication enabled");
    } else {
        eprintln!("vera serve: no API key set — unauthenticated access allowed");
    }

    match cache_mode {
        CacheMode::PerRequest => eprintln!(
            "vera serve: model cache disabled (--idle-timeout 0); every request rebuilds the model"
        ),
        CacheMode::Forever => eprintln!("vera serve: models stay loaded (no idle timeout)"),
        CacheMode::Idle(d) => eprintln!(
            "vera serve: models unload after {}s of inactivity",
            d.as_secs()
        ),
    }

    let shutdown_cancel = CancellationToken::new();

    // Background task: unload each model after `cache_mode`'s idle timeout.
    let evictor = if let CacheMode::Idle(timeout) = cache_mode {
        let embedding = Arc::clone(&embedding);
        let reranker = Arc::clone(&reranker);
        let cancel = shutdown_cancel.clone();
        Some(tokio::spawn(async move {
            let check_interval = (timeout / 4).max(Duration::from_secs(1));
            loop {
                tokio::select! {
                    _ = cancel.cancelled() => break,
                    _ = tokio::time::sleep(check_interval) => {}
                }
                if embedding.evict_if_idle().await {
                    eprintln!("vera serve: embedding model unloaded (idle timeout reached)");
                }
                if reranker.evict_if_idle().await {
                    eprintln!("vera serve: reranker unloaded (idle timeout reached)");
                }
            }
        }))
    } else {
        None
    };

    let embed_concurrency = if backend.is_local() {
        1
    } else {
        config.embedding.max_concurrent_requests.max(1)
    };
    let rerank_concurrency = if backend.is_local() { 1 } else { 4 };

    let state = Arc::new(AppState {
        api_key,
        config,
        backend,
        model_name,
        reranker_available,
        embedding,
        reranker,
        embedding_permits: Arc::new(Semaphore::new(embed_concurrency)),
        reranker_permits: Arc::new(Semaphore::new(rerank_concurrency)),
        expected_dim,
        shutdown_cancel: shutdown_cancel.clone(),
    });

    let app = build_router(state);

    let addr = format_bind_addr(host, port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    eprintln!("vera serve: listening on http://{addr}");
    eprintln!();
    eprintln!("  Client setup:");
    eprintln!("    vera setup --api  (then set EMBEDDING_MODEL_BASE_URL=http://{addr}/v1)");
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal(shutdown_cancel.clone()))
        .await?;
    shutdown_cancel.cancel();
    if let Some(handle) = evictor {
        let _ = handle.await;
    }
    Ok(())
}

fn backend_label(backend: InferenceBackend) -> &'static str {
    use vera_core::config::OnnxExecutionProvider;
    match backend {
        InferenceBackend::Api => "api",
        InferenceBackend::PotionCode => "potion-code (CPU)",
        InferenceBackend::BlinkCode => "blink-code (CPU)",
        InferenceBackend::OnnxJina(OnnxExecutionProvider::Cpu) => "cpu",
        InferenceBackend::OnnxJina(OnnxExecutionProvider::Cuda) => "cuda (GPU)",
        InferenceBackend::OnnxJina(OnnxExecutionProvider::Rocm) => "rocm (AMD GPU)",
        InferenceBackend::OnnxJina(OnnxExecutionProvider::DirectMl) => "directml (GPU)",
        InferenceBackend::OnnxJina(OnnxExecutionProvider::CoreMl) => "coreml (Apple GPU)",
        InferenceBackend::OnnxJina(OnnxExecutionProvider::OpenVino) => "openvino (Intel GPU)",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_bind_addr_brackets_ipv6_literals() {
        assert_eq!(format_bind_addr("127.0.0.1", 8080), "127.0.0.1:8080");
        assert_eq!(format_bind_addr("0.0.0.0", 8080), "0.0.0.0:8080");
        assert_eq!(format_bind_addr("::1", 8080), "[::1]:8080");
        assert_eq!(format_bind_addr("[::1]", 8080), "[::1]:8080");
        assert_eq!(format_bind_addr("::", 8080), "[::]:8080");
    }

    #[test]
    fn detects_self_referential_upstream_urls() {
        assert!(is_self_referential_upstream(
            "http://127.0.0.1:8080/v1",
            "127.0.0.1",
            8080
        ));
        assert!(is_self_referential_upstream(
            "http://localhost:8080/v1",
            "0.0.0.0",
            8080
        ));
        assert!(is_self_referential_upstream(
            "http://[::1]:8080/v1",
            "::",
            8080
        ));
        assert!(!is_self_referential_upstream(
            "http://127.0.0.1:9090/v1",
            "127.0.0.1",
            8080
        ));
        assert!(!is_self_referential_upstream(
            "http://127.0.0.1:8080/v1",
            "::1",
            8080
        ));
        assert!(!is_self_referential_upstream(
            "http://[::1]:8080/v1",
            "127.0.0.1",
            8080
        ));
        assert!(!is_self_referential_upstream(
            "https://api.openai.com/v1",
            "127.0.0.1",
            8080
        ));
    }

    #[tokio::test]
    async fn empty_api_key_is_rejected_instead_of_failing_open() {
        let err = run_server(
            VeraConfig::default(),
            InferenceBackend::Api,
            Some("".to_string()),
            "127.0.0.1",
            0,
            CacheMode::Forever,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("must not be empty"), "{err}");
    }

    #[tokio::test]
    async fn router_rejects_unauthenticated_rerank_before_json_parsing_and_caps_empty_rerank() {
        let state = Arc::new(AppState {
            api_key: Some("secret-token".to_string()),
            config: VeraConfig::default(),
            backend: InferenceBackend::BlinkCode,
            model_name: "test-model".to_string(),
            reranker_available: true,
            embedding: Arc::new(ModelSlot::new(CacheMode::Forever)),
            reranker: Arc::new(ModelSlot::new(CacheMode::Forever)),
            embedding_permits: Arc::new(Semaphore::new(1)),
            reranker_permits: Arc::new(Semaphore::new(1)),
            expected_dim: Some(256),
            shutdown_cancel: CancellationToken::new(),
        });
        let app = build_router(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        async fn send_http(addr: std::net::SocketAddr, req: &str) -> String {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
            stream.write_all(req.as_bytes()).await.unwrap();
            let mut buf = Vec::new();
            stream.read_to_end(&mut buf).await.unwrap();
            String::from_utf8_lossy(&buf).into_owned()
        }

        // Send INVALID JSON without Authorization -> must return 401 (auth runs before JSON parse).
        let unauth_body = "{invalid json";
        let unauth = send_http(
            addr,
            &format!(
                "POST /v1/rerank HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                unauth_body.len(),
                unauth_body
            ),
        )
        .await;
        assert!(unauth.starts_with("HTTP/1.1 401"), "{unauth}");

        // Authorized empty rerank documents returns 200 without cold-loading a reranker.
        let empty_body = r#"{"query":"q","documents":[]}"#;
        let empty = send_http(
            addr,
            &format!(
                "POST /v1/rerank HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-token\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                empty_body.len(),
                empty_body
            ),
        )
        .await;
        assert!(empty.starts_with("HTTP/1.1 200"), "{empty}");

        // Authorized batch exceeding MAX_EMBEDDING_INPUTS returns 400.
        let mut huge = String::from(r#"{"input":["#);
        for i in 0..=handlers::MAX_EMBEDDING_INPUTS {
            if i > 0 {
                huge.push(',');
            }
            huge.push_str("\"a\"");
        }
        huge.push_str("]}");
        let capped = send_http(
            addr,
            &format!(
                "POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-token\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                huge.len(),
                huge
            ),
        )
        .await;
        assert!(capped.starts_with("HTTP/1.1 400"), "{capped}");

        // dimensions: 0, oversized dimensions (> expected_dim 256), and non-float encoding_format return 400 before model load.
        for bad_body in [
            r#"{"input":"hello","dimensions":0}"#,
            r#"{"input":"hello","dimensions":512}"#,
            r#"{"input":"hello","encoding_format":"base64"}"#,
        ] {
            let resp = send_http(
                addr,
                &format!(
                    "POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-token\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    bad_body.len(),
                    bad_body
                ),
            )
            .await;
            assert!(
                resp.starts_with("HTTP/1.1 400"),
                "body={bad_body} resp={resp}"
            );
        }

        // encoding_format: "float" passes validation (fails only at downstream model acquisition, not 400).
        let float_body = r#"{"input":"hello","encoding_format":"float","dimensions":128}"#;
        let float_resp = send_http(
            addr,
            &format!(
                "POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-token\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                float_body.len(),
                float_body
            ),
        )
        .await;
        assert!(
            !float_resp.starts_with("HTTP/1.1 400"),
            "valid float encoding_format must not be rejected with 400: {float_resp}"
        );

        server.abort();
    }
}
