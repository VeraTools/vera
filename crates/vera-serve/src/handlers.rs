//! Axum route handlers and middleware for the Vera HTTP API.

use std::sync::Arc;
use std::time::Duration;

use axum::{
    Json,
    extract::{Request, State},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    middleware::Next,
    response::{IntoResponse, Response},
};
use tracing::error;
use vera_core::embedding::{
    DynamicProvider, EmbeddingError, EmbeddingProvider, embed_texts_resilient,
};
use vera_core::retrieval::{DynamicReranker, Reranker, RerankerError};

use crate::{
    AcquireError, AppState,
    provider_cache::ModelLease,
    types::{
        ApiError, EmbeddingObject, EmbeddingsRequest, EmbeddingsResponse, EmbeddingsUsage,
        HealthResponse, RerankDocument, RerankRequest, RerankResponse, RerankResult,
    },
};

pub(crate) const MAX_REQUEST_BODY_SIZE: usize = 2 * 1024 * 1024;
pub(crate) const MAX_EMBEDDING_INPUTS: usize = 2048;
pub(crate) const MAX_RERANK_DOCUMENTS: usize = 1000;

// ── Provider cache helpers ────────────────────────────────────────────────────

fn embedding_unavailable() -> AcquireError {
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(ApiError::new("embedding model unavailable", "server_error")),
    )
}

fn reranker_unavailable() -> (StatusCode, Json<ApiError>) {
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(ApiError::new(
            "reranker not available on this server",
            "server_error",
        )),
    )
}

/// Acquire a leased embedding provider from its cache slot.
async fn acquire_embedding(state: &AppState) -> Result<ModelLease<DynamicProvider>, AcquireError> {
    let config = state.config.clone();
    let backend = state.backend;
    state
        .embedding
        .acquire_lease(move || async move {
            let (embedding, _) = vera_core::embedding::create_dynamic_provider(&config, backend)
                .await
                .map_err(|e| {
                    error!(error = %e, "failed to load embedding model");
                    embedding_unavailable()
                })?;
            Ok(Some(Arc::new(embedding)))
        })
        .await?
        .ok_or_else(embedding_unavailable)
}

/// Acquire a leased reranker from its cache slot. A failed load yields `None`
/// and is not cached so subsequent requests retry.
async fn acquire_reranker(
    state: &AppState,
) -> Result<Option<ModelLease<DynamicReranker>>, AcquireError> {
    if !state.reranker_available {
        return Ok(None);
    }

    let config = state.config.clone();
    let backend = state.backend;
    state
        .reranker
        .acquire_lease(move || async move {
            Ok(
                vera_core::retrieval::create_dynamic_reranker(&config, backend)
                    .await
                    .unwrap_or_else(|e| {
                        error!(error = %e, "failed to load reranker");
                        None
                    })
                    .map(Arc::new),
            )
        })
        .await
}

// ── Auth middleware ───────────────────────────────────────────────────────────

/// Constant-time byte comparison (prevents timing-oracle prefix attacks).
fn constant_time_eq(a: &str, b: &str) -> bool {
    let a = a.as_bytes();
    let b = b.as_bytes();
    let mut difference = a.len() ^ b.len();
    for index in 0..a.len().max(b.len()) {
        difference |= usize::from(
            a.get(index).copied().unwrap_or_default() ^ b.get(index).copied().unwrap_or_default(),
        );
    }
    difference == 0
}

fn check_auth(state: &AppState, headers: &HeaderMap) -> Option<(StatusCode, Json<ApiError>)> {
    let key = state.api_key.as_ref()?;
    let provided = headers
        .get("Authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .unwrap_or("");
    if !constant_time_eq(provided, key) {
        Some((
            StatusCode::UNAUTHORIZED,
            Json(ApiError::new(
                "invalid or missing API key",
                "authentication_error",
            )),
        ))
    } else {
        None
    }
}

/// Router-level authentication middleware executed BEFORE body buffering or
/// JSON deserialization on every endpoint.
pub(crate) async fn auth_middleware(
    State(state): State<Arc<AppState>>,
    request: Request,
    next: Next,
) -> Response {
    if let Some(err) = check_auth(&state, request.headers()) {
        return err.into_response();
    }
    next.run(request).await
}

fn cancelled_response() -> Response {
    (
        StatusCode::from_u16(499).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
        Json(ApiError::new("request cancelled", "server_error")),
    )
        .into_response()
}

fn rate_limit_response(retry_after: Option<Duration>) -> Response {
    let mut response = (
        StatusCode::TOO_MANY_REQUESTS,
        Json(ApiError::new(
            "upstream rate limit exceeded",
            "rate_limit_error",
        )),
    )
        .into_response();
    if let Some(wait) = retry_after {
        let secs = wait.as_secs().max(1);
        if let Ok(value) = HeaderValue::from_str(&secs.to_string()) {
            response.headers_mut().insert(header::RETRY_AFTER, value);
        }
    }
    response
}

fn upstream_4xx_response(status: u16) -> Option<Response> {
    if (400..500).contains(&status) {
        let code = StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_REQUEST);
        return Some(
            (
                code,
                Json(ApiError::new(
                    format!("upstream rejected request (HTTP {status})"),
                    "invalid_request_error",
                )),
            )
                .into_response(),
        );
    }
    None
}

fn truncate_and_normalize_embedding(mut vec: Vec<f32>, target_dim: usize) -> Result<Vec<f32>, ()> {
    if target_dim == 0 || target_dim > vec.len() {
        return Err(());
    }
    if target_dim == vec.len() {
        return Ok(vec);
    }
    vec.truncate(target_dim);
    vec.shrink_to_fit();
    let norm_sq: f64 = vec.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    if norm_sq > 0.0 && norm_sq.is_finite() {
        let inv = 1.0 / norm_sq.sqrt();
        for v in &mut vec {
            *v = (f64::from(*v) * inv) as f32;
        }
    }
    Ok(vec)
}

// ── OpenAI-compatible /v1/embeddings ─────────────────────────────────────────

pub async fn embeddings(
    State(state): State<Arc<AppState>>,
    Json(req): Json<EmbeddingsRequest>,
) -> impl IntoResponse {
    if req.input.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(ApiError::new(
                "input must not be empty",
                "invalid_request_error",
            )),
        )
            .into_response();
    }
    if req.input.len() > MAX_EMBEDDING_INPUTS {
        return (
            StatusCode::BAD_REQUEST,
            Json(ApiError::new(
                format!("input exceeds maximum batch size of {MAX_EMBEDDING_INPUTS}"),
                "invalid_request_error",
            )),
        )
            .into_response();
    }
    if let Some(ref fmt) = req.encoding_format
        && !fmt.eq_ignore_ascii_case("float")
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(ApiError::new(
                format!("unsupported encoding_format '{fmt}'; only 'float' is supported"),
                "invalid_request_error",
            )),
        )
            .into_response();
    }
    if let Some(target_dim) = req.dimensions {
        if target_dim == 0 {
            return (
                StatusCode::BAD_REQUEST,
                Json(ApiError::new(
                    "dimensions must be greater than 0",
                    "invalid_request_error",
                )),
            )
                .into_response();
        }
        if let Some(known_dim) = state.expected_dim
            && target_dim > known_dim
        {
            return (
                StatusCode::BAD_REQUEST,
                Json(ApiError::new(
                    format!(
                        "requested dimensions {target_dim} exceeds model output dimension ({known_dim})"
                    ),
                    "invalid_request_error",
                )),
            )
                .into_response();
        }
    }

    let total_chars: usize = req.input.iter().map(|s| s.len()).sum();

    let cancel = state.shutdown_cancel.child_token();
    let _guard = cancel.clone().drop_guard();

    let _permit = tokio::select! {
        _ = cancel.cancelled() => return cancelled_response(),
        permit = Arc::clone(&state.embedding_permits).acquire_owned() => match permit {
            Ok(permit) => permit,
            Err(_) => return embedding_unavailable().into_response(),
        }
    };
    if cancel.is_cancelled() {
        return cancelled_response();
    }

    let provider = match acquire_embedding(&state).await {
        Ok(p) => p,
        Err((status, body)) => return (status, body).into_response(),
    };

    if let Some(target_dim) = req.dimensions
        && let Some(known_dim) = provider.expected_dim()
        && target_dim > known_dim
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(ApiError::new(
                format!(
                    "requested dimensions {target_dim} exceeds model output dimension ({known_dim})"
                ),
                "invalid_request_error",
            )),
        )
            .into_response();
    }

    match embed_texts_resilient(&*provider, &req.input, &cancel).await {
        Ok(vecs) => {
            let mut data = Vec::with_capacity(vecs.len());
            for (index, embedding) in vecs.into_iter().enumerate() {
                let embedding = if let Some(target_dim) = req.dimensions {
                    match truncate_and_normalize_embedding(embedding, target_dim) {
                        Ok(v) => v,
                        Err(()) => {
                            return (
                                StatusCode::BAD_REQUEST,
                                Json(ApiError::new(
                                    format!(
                                        "requested dimensions {target_dim} exceeds model output dimension"
                                    ),
                                    "invalid_request_error",
                                )),
                            )
                                .into_response();
                        }
                    }
                } else {
                    embedding
                };
                data.push(EmbeddingObject {
                    object: "embedding",
                    embedding,
                    index,
                });
            }
            Json(EmbeddingsResponse {
                object: "list",
                data,
                model: state.model_name.clone(),
                usage: EmbeddingsUsage {
                    prompt_tokens: total_chars / 4,
                    total_tokens: total_chars / 4,
                },
            })
            .into_response()
        }
        Err(EmbeddingError::Cancelled) => cancelled_response(),
        Err(EmbeddingError::RateLimitError { retry_after, .. }) => rate_limit_response(retry_after),
        Err(EmbeddingError::ApiError { status, .. }) if (400..500).contains(&status) => {
            upstream_4xx_response(status).unwrap_or_else(|| {
                (
                    StatusCode::BAD_REQUEST,
                    Json(ApiError::new(
                        "upstream rejected request",
                        "invalid_request_error",
                    )),
                )
                    .into_response()
            })
        }
        Err(EmbeddingError::AuthError { .. }) => {
            error!("upstream embedding API authentication failed");
            (
                StatusCode::BAD_GATEWAY,
                Json(ApiError::new(
                    "upstream authentication failed",
                    "server_error",
                )),
            )
                .into_response()
        }
        Err(e) => {
            error!(error = %e, "embedding inference failed");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ApiError::new("internal server error", "server_error")),
            )
                .into_response()
        }
    }
}

// ── Cohere/Jina-compatible /v1/rerank ────────────────────────────────────────

pub async fn rerank(
    State(state): State<Arc<AppState>>,
    Json(req): Json<RerankRequest>,
) -> impl IntoResponse {
    if req.documents.len() > MAX_RERANK_DOCUMENTS {
        return (
            StatusCode::BAD_REQUEST,
            Json(ApiError::new(
                format!("documents exceeds maximum count of {MAX_RERANK_DOCUMENTS}"),
                "invalid_request_error",
            )),
        )
            .into_response();
    }
    if !state.reranker_available {
        return reranker_unavailable().into_response();
    }
    // Avoid cold-loading the reranker when no scores can be returned.
    if req.documents.is_empty() || req.top_n == Some(0) {
        return Json(RerankResponse {
            results: Vec::new(),
        })
        .into_response();
    }

    let cancel = state.shutdown_cancel.child_token();
    let _guard = cancel.clone().drop_guard();

    let _permit = tokio::select! {
        _ = cancel.cancelled() => return cancelled_response(),
        permit = Arc::clone(&state.reranker_permits).acquire_owned() => match permit {
            Ok(permit) => permit,
            Err(_) => return reranker_unavailable().into_response(),
        }
    };
    if cancel.is_cancelled() {
        return cancelled_response();
    }

    let reranker_opt = match acquire_reranker(&state).await {
        Ok(p) => p,
        Err((status, body)) => return (status, body).into_response(),
    };
    let Some(reranker) = reranker_opt else {
        return reranker_unavailable().into_response();
    };

    let top_n = req.top_n;

    match reranker
        .rerank_cancellable(&req.query, &req.documents, &cancel)
        .await
    {
        Ok(mut scores) => {
            scores.sort_by(|a, b| b.relevance_score.total_cmp(&a.relevance_score));
            if let Some(n) = top_n {
                scores.truncate(n);
            }
            let return_documents = req.return_documents.unwrap_or(false);
            let results = scores
                .into_iter()
                .map(|s| RerankResult {
                    index: s.index,
                    relevance_score: s.relevance_score,
                    document: if return_documents {
                        req.documents
                            .get(s.index)
                            .cloned()
                            .map(|text| RerankDocument { text })
                    } else {
                        None
                    },
                })
                .collect();
            Json(RerankResponse { results }).into_response()
        }
        Err(RerankerError::Cancelled) => cancelled_response(),
        Err(RerankerError::RateLimitError { retry_after, .. }) => rate_limit_response(retry_after),
        Err(RerankerError::ApiError { status, .. }) if (400..500).contains(&status) => {
            upstream_4xx_response(status).unwrap_or_else(|| {
                (
                    StatusCode::BAD_REQUEST,
                    Json(ApiError::new(
                        "upstream rejected request",
                        "invalid_request_error",
                    )),
                )
                    .into_response()
            })
        }
        Err(RerankerError::AuthError { .. }) => {
            error!("upstream reranker API authentication failed");
            (
                StatusCode::BAD_GATEWAY,
                Json(ApiError::new(
                    "upstream authentication failed",
                    "server_error",
                )),
            )
                .into_response()
        }
        Err(e) => {
            error!(error = %e, "rerank inference failed");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ApiError::new("internal server error", "server_error")),
            )
                .into_response()
        }
    }
}

// ── /v1/health ────────────────────────────────────────────────────────────────

pub async fn health(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(HealthResponse {
        status: "ok",
        version: env!("CARGO_PKG_VERSION"),
        model: state.model_name.clone(),
        backend: format!("{}", state.backend),
    })
    .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::extract::FromRequest;

    #[test]
    fn constant_time_eq_checks_length_without_an_early_return() {
        assert!(constant_time_eq("same", "same"));
        assert!(!constant_time_eq("same", "different"));
        assert!(!constant_time_eq("same", "sam"));
    }

    #[tokio::test]
    async fn embeddings_json_extraction_rejects_oversized_body() {
        let body = format!(r#"{{"input":"{}"}}"#, "x".repeat(MAX_REQUEST_BODY_SIZE));
        let mut request = Request::builder()
            .header("content-type", "application/json")
            .body(axum::body::Body::from(body))
            .expect("request");
        axum::extract::DefaultBodyLimit::max(MAX_REQUEST_BODY_SIZE).apply(&mut request);

        let result = Json::<EmbeddingsRequest>::from_request(request, &()).await;

        assert!(result.is_err());
    }

    #[test]
    fn truncate_and_normalize_embedding_enforces_bounds() {
        assert!(truncate_and_normalize_embedding(vec![3.0, 4.0], 0).is_err());
        assert!(truncate_and_normalize_embedding(vec![3.0, 4.0], 3).is_err());
        let out = truncate_and_normalize_embedding(vec![3.0, 4.0, 10.0], 2).unwrap();
        assert_eq!(out.len(), 2);
        assert!((out[0] - 0.6).abs() < 1e-5);
        assert!((out[1] - 0.8).abs() < 1e-5);
    }
}
