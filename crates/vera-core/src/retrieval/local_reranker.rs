use crate::config::OnnxExecutionProvider;
use crate::retrieval::reranker::{RerankScore, Reranker, RerankerError};
use anyhow::{Context, Result};
use ort::session::{Session, builder::GraphOptimizationLevel};
use std::sync::{Arc, Mutex};
use tokenizers::{Encoding, Tokenizer};
use tokio::task;
use tokio_util::sync::CancellationToken;

const MAX_RERANK_BATCH_SIZE: usize = 8;

struct TokenizedCandidate {
    index: usize,
    encoding: Encoding,
}

#[derive(Clone)]
pub struct LocalReranker {
    session: Arc<Mutex<Session>>,
    tokenizer: Arc<Tokenizer>,
}

impl LocalReranker {
    pub async fn new_with_ep(ep: OnnxExecutionProvider) -> Result<Self, RerankerError> {
        // Resolve before acquiring anything. No prebuilt reranker export runs
        // on the CoreML GPU, so `reranker_execution_provider` maps CoreMl to
        // Cpu; acquiring and dependency-checking the requested provider's
        // library would validate one library and then build a session that
        // wants another. `ensure_ort_runtime` is a process-wide OnceLock, so
        // only the first path passed to it in a process is actually loaded,
        // which makes that mismatch silent rather than loud.
        let requested_ep = ep;
        let ep = crate::local_models::reranker_execution_provider(requested_ep);
        // A CoreML embedding provider may have already initialized ORT with
        // its CoreML-capable runtime. The reranker is CPU-only under CoreML,
        // but that process-wide runtime is still valid for its CPU session;
        // requiring the separate CPU cache here would make initialization
        // depend on an unused download. A cold start still acquires the CPU
        // runtime, and other providers retain their existing acquisition path.
        let ort_path = if should_acquire_ort_library(
            requested_ep,
            crate::local_models::ort::ort_runtime_initialized(),
        ) {
            Some(
                crate::local_models::ensure_ort_library_for_ep(ep)
                    .await
                    .map_err(|e| RerankerError::ApiError {
                        status: 500,
                        message: e.to_string(),
                    })?,
            )
        } else {
            None
        };
        if let Some(ort_path) = ort_path.as_deref() {
            crate::local_models::ensure_ort_runtime(Some(ort_path)).map_err(|e| {
                RerankerError::ApiError {
                    status: 500,
                    message: e.to_string(),
                }
            })?;
            crate::local_models::ensure_provider_dependencies(ep, ort_path).map_err(|e| {
                RerankerError::ApiError {
                    status: 500,
                    message: e.to_string(),
                }
            })?;
        }

        let components = load_reranker_components(ep).await;
        let (session, tokenizer) = match components {
            Ok(components) => components,
            Err(error) if ep != OnnxExecutionProvider::Cpu => {
                tracing::warn!(
                    backend = %ep,
                    error = %error,
                    "selected ONNX execution provider failed; retrying reranker session on CPU"
                );
                load_reranker_components(OnnxExecutionProvider::Cpu)
                    .await
                    .map_err(|fallback_error| RerankerError::ApiError {
                        status: 500,
                        message: format!(
                            "{}\nCPU fallback also failed: {}",
                            crate::local_models::wrap_ort_error(error),
                            crate::local_models::wrap_ort_error(fallback_error)
                        ),
                    })?
            }
            Err(error) => {
                return Err(RerankerError::ApiError {
                    status: 500,
                    message: crate::local_models::wrap_ort_error(error),
                });
            }
        };

        Ok(Self {
            session: Arc::new(Mutex::new(session)),
            tokenizer: Arc::new(tokenizer),
        })
    }

    pub fn probe_session(ep: OnnxExecutionProvider) -> Result<()> {
        let ep = crate::local_models::reranker_execution_provider(ep);
        let ort_path = crate::local_models::ort_library_path_for_ep(ep)?;
        crate::local_models::ensure_ort_runtime(Some(&ort_path))?;
        let (onnx_path, _) = default_asset_paths()?;
        let _ = build_session(ep, onnx_path)?;
        Ok(())
    }

    pub fn probe_inference(ep: OnnxExecutionProvider) -> Result<()> {
        let ep = crate::local_models::reranker_execution_provider(ep);
        let ort_path = crate::local_models::ort_library_path_for_ep(ep)?;
        crate::local_models::ensure_ort_runtime(Some(&ort_path))?;
        let (onnx_path, tokenizer_path) = default_asset_paths()?;
        let mut session = build_session(ep, onnx_path)?;
        let tokenizer = load_tokenizer(tokenizer_path)?;
        run_probe_inference(&mut session, &tokenizer)
    }

    #[allow(
        clippy::needless_range_loop,
        reason = "Token IDs and attention masks fill corresponding columns of two dense ONNX input tensors."
    )]
    fn do_rerank_batch(&self, candidates: &[TokenizedCandidate]) -> Result<Vec<RerankScore>> {
        let batch_size = candidates.len();
        let mut max_len = candidates
            .iter()
            .map(|candidate| candidate.encoding.get_ids().len())
            .max()
            .unwrap_or(0);
        if max_len == 0 {
            max_len = 1;
        }

        let truncate_len = 512;
        if max_len > truncate_len {
            max_len = truncate_len;
        }

        let mut input_ids = ndarray::Array2::<i64>::zeros((batch_size, max_len));
        let mut attention_mask = ndarray::Array2::<i64>::zeros((batch_size, max_len));

        for (i, candidate) in candidates.iter().enumerate() {
            let ids = candidate.encoding.get_ids();
            let mask = candidate.encoding.get_attention_mask();
            if ids.len() > max_len && max_len >= 2 {
                // Preserve the trailing `[SEP]` token if an encoding exceeded `max_len`.
                let prefix_len = max_len - 1;
                for j in 0..prefix_len {
                    input_ids[[i, j]] = ids[j] as i64;
                    attention_mask[[i, j]] = mask[j] as i64;
                }
                input_ids[[i, max_len - 1]] = ids[ids.len() - 1] as i64;
                attention_mask[[i, max_len - 1]] = mask[mask.len() - 1] as i64;
            } else {
                let len = std::cmp::min(ids.len(), max_len);
                for j in 0..len {
                    input_ids[[i, j]] = ids[j] as i64;
                    attention_mask[[i, j]] = mask[j] as i64;
                }
            }
        }

        let input_ids_tensor = ort::value::Tensor::from_array(input_ids)
            .map_err(|e| anyhow::anyhow!("Tensor error: {}", e))?;
        let attention_mask_tensor = ort::value::Tensor::from_array(attention_mask)
            .map_err(|e| anyhow::anyhow!("Tensor error: {}", e))?;

        let inputs = ort::inputs![
            "input_ids" => input_ids_tensor,
            "attention_mask" => attention_mask_tensor,
        ];

        let mut session = crate::local_models::inference::lock_session(&self.session)?;
        let outputs = session.run(inputs)?;

        let output_value = outputs
            .values()
            .next()
            .context("reranker model produced no outputs")?;
        let (shape, data) = output_value
            .try_extract_tensor::<f32>()
            .context("reranker output must be a float32 tensor")?;
        rerank_scores_from_tensor(candidates, shape, data)
    }

    fn do_rerank_cancellable(
        &self,
        query: &str,
        documents: &[String],
        cancel: &CancellationToken,
    ) -> Result<Vec<RerankScore>, RerankerError> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }

        let mut candidates = Vec::with_capacity(documents.len());
        for (index, document) in documents.iter().enumerate() {
            if cancel.is_cancelled() {
                return Err(RerankerError::Cancelled);
            }
            let encoding = self
                .tokenizer
                .encode((query, document.as_str()), true)
                .map_err(|e| RerankerError::ApiError {
                    status: 500,
                    message: format!("Tokenizer error: {e}"),
                })?;
            candidates.push(TokenizedCandidate { index, encoding });
        }
        sort_candidates_by_tokenized_length(&mut candidates);

        let mut combined = Vec::with_capacity(documents.len());
        for batch in candidates.chunks(MAX_RERANK_BATCH_SIZE) {
            if cancel.is_cancelled() {
                return Err(RerankerError::Cancelled);
            }
            let scores = self
                .do_rerank_batch(batch)
                .map_err(|e| RerankerError::ApiError {
                    status: 500,
                    message: e.to_string(),
                })?;
            combined.extend(scores);
        }

        combined.sort_by(|a, b| b.relevance_score.total_cmp(&a.relevance_score));
        Ok(combined)
    }
}

fn rerank_scores_from_tensor(
    candidates: &[TokenizedCandidate],
    shape: &[i64],
    data: &[f32],
) -> Result<Vec<RerankScore>> {
    let batch_size = candidates.len();
    crate::local_models::inference::validate_batch_tensor(shape, data.len(), batch_size)?;
    let ndim = shape.len();

    let mut results = if ndim == 2 {
        let dim = shape[1] as usize;
        map_scores_to_original_indices(candidates, (0..batch_size).map(|i| data[i * dim]))
    } else if ndim == 1 {
        map_scores_to_original_indices(candidates, (0..batch_size).map(|i| data[i]))
    } else {
        anyhow::bail!("Unexpected tensor shape for reranker: {:?}", shape);
    };

    if let Some(bad) = results.iter().find(|r| !r.relevance_score.is_finite()) {
        anyhow::bail!(
            "reranker produced non-finite relevance score ({}) for candidate {}",
            bad.relevance_score,
            bad.index
        );
    }

    results.sort_by(|a, b| b.relevance_score.total_cmp(&a.relevance_score));

    Ok(results)
}

fn map_scores_to_original_indices(
    candidates: &[TokenizedCandidate],
    scores: impl Iterator<Item = f32>,
) -> Vec<RerankScore> {
    candidates
        .iter()
        .zip(scores)
        .map(|(candidate, score)| RerankScore {
            index: candidate.index,
            relevance_score: score as f64,
        })
        .collect()
}

fn sort_candidates_by_tokenized_length(candidates: &mut [TokenizedCandidate]) {
    candidates.sort_unstable_by_key(|candidate| candidate.encoding.get_ids().len());
}

async fn load_reranker_components(ep: OnnxExecutionProvider) -> Result<(Session, Tokenizer)> {
    let config = crate::local_models::LocalRerankerConfig::from_env()?;
    let paths = crate::local_models::ensure_local_reranker_assets(&config)
        .await
        .with_context(|| format!("Failed to download reranker model from {}", config.repo))?;
    let crate::local_models::LocalRerankerAssetPaths {
        onnx_path,
        tokenizer_path,
    } = paths;

    let tokenizer = task::spawn_blocking(move || load_tokenizer(tokenizer_path)).await??;
    let session = task::spawn_blocking(move || build_session(ep, onnx_path)).await??;

    Ok((session, tokenizer))
}

fn default_asset_paths() -> Result<(std::path::PathBuf, std::path::PathBuf)> {
    let paths = crate::local_models::LocalRerankerConfig::from_env()?.cached_asset_paths()?;
    Ok((paths.onnx_path, paths.tokenizer_path))
}

fn load_tokenizer(tokenizer_path: std::path::PathBuf) -> Result<Tokenizer> {
    let mut tokenizer = Tokenizer::from_file(&tokenizer_path)
        .map_err(|e| anyhow::anyhow!("Tokenizer init failed: {}", e))?;
    // Configure LongestFirst truncation to 512 tokens so both query and
    // document retain budget and the trailing `[SEP]` token is preserved.
    let _ = tokenizer.with_truncation(Some(tokenizers::TruncationParams {
        max_length: 512,
        strategy: tokenizers::TruncationStrategy::LongestFirst,
        ..Default::default()
    }));
    Ok(tokenizer)
}

/// Build a session on an already-resolved execution provider.
///
/// `ep` must come from `reranker_execution_provider`. Resolving again here
/// would put the same contract in two places that could drift apart; all three
/// callers resolve at their entry point.
fn build_session(ep: OnnxExecutionProvider, onnx_path: std::path::PathBuf) -> Result<Session> {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let builder = Session::builder(crate::local_models::ort::ort_environment()?)?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(ort::Error::<()>::from)?
        .with_intra_threads(threads)
        .map_err(ort::Error::<()>::from)?;
    let mut builder = register_execution_provider(builder, ep)?;
    builder
        .commit_from_file(&onnx_path)
        .with_context(|| format!("failed to load reranker model {}", onnx_path.display()))
}

fn run_probe_inference(session: &mut Session, tokenizer: &Tokenizer) -> Result<()> {
    let encoding = tokenizer
        .encode(
            (
                "vera doctor probe".to_string(),
                "diagnose the selected execution provider".to_string(),
            ),
            true,
        )
        .map_err(|e| anyhow::anyhow!("Tokenizer error: {}", e))?;

    let ids = encoding.get_ids();
    let mask = encoding.get_attention_mask();
    let max_len = ids.len().max(1);
    let mut input_ids = ndarray::Array2::<i64>::zeros((1, max_len));
    let mut attention_mask = ndarray::Array2::<i64>::zeros((1, max_len));

    for (index, token_id) in ids.iter().enumerate() {
        input_ids[[0, index]] = *token_id as i64;
    }
    for (index, mask_value) in mask.iter().enumerate() {
        attention_mask[[0, index]] = *mask_value as i64;
    }

    let inputs = ort::inputs![
        "input_ids" => ort::value::Tensor::from_array(input_ids)?,
        "attention_mask" => ort::value::Tensor::from_array(attention_mask)?,
    ];

    let outputs = session.run(inputs)?;
    let output = outputs
        .values()
        .next()
        .context("reranker model produced no outputs")?;
    let (_, data) = output.try_extract_tensor::<f32>()?;
    if data.is_empty() {
        anyhow::bail!("reranker output tensor was empty");
    }
    if !data.iter().all(|value| value.is_finite()) {
        anyhow::bail!("reranker output contained non-finite values");
    }
    Ok(())
}

impl Reranker for LocalReranker {
    async fn rerank(
        &self,
        query: &str,
        documents: &[String],
    ) -> Result<Vec<RerankScore>, RerankerError> {
        let provider = self.clone();
        let query = query.to_string();
        let documents = documents.to_vec();

        task::spawn_blocking(move || {
            provider.do_rerank_cancellable(&query, &documents, &CancellationToken::new())
        })
        .await
        .map_err(|e| RerankerError::ApiError {
            status: 500,
            message: e.to_string(),
        })?
    }

    async fn rerank_cancellable(
        &self,
        query: &str,
        documents: &[String],
        cancel: &CancellationToken,
    ) -> Result<Vec<RerankScore>, RerankerError> {
        let provider = self.clone();
        let query = query.to_string();
        let documents = documents.to_vec();
        let cancel = cancel.clone();

        task::spawn_blocking(move || provider.do_rerank_cancellable(&query, &documents, &cancel))
            .await
            .map_err(|e| RerankerError::ApiError {
                status: 500,
                message: e.to_string(),
            })?
    }
}

/// Register the appropriate ONNX execution provider on a session builder.
fn register_execution_provider(
    builder: ort::session::builder::SessionBuilder,
    ep: OnnxExecutionProvider,
) -> ort::Result<ort::session::builder::SessionBuilder> {
    match ep {
        OnnxExecutionProvider::Cpu => Ok(builder),
        OnnxExecutionProvider::Cuda => {
            builder.with_execution_providers([ort::ep::CUDA::default().build()])
        }
        OnnxExecutionProvider::Rocm => {
            builder.with_execution_providers([ort::ep::ROCm::default().build()])
        }
        OnnxExecutionProvider::DirectMl => {
            builder.with_execution_providers([ort::ep::DirectML::default().build()])
        }
        OnnxExecutionProvider::CoreMl => {
            builder.with_execution_providers([ort::ep::CoreML::default().build()])
        }
        OnnxExecutionProvider::OpenVino => {
            builder.with_execution_providers([ort::ep::OpenVINO::default().build()])
        }
    }
    .map_err(ort::Error::from)
}

fn should_acquire_ort_library(
    requested_ep: OnnxExecutionProvider,
    runtime_initialized: bool,
) -> bool {
    requested_ep != OnnxExecutionProvider::CoreMl || !runtime_initialized
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_reranker_tensors_return_errors() {
        let candidates = [candidate(4, 2), candidate(2, 2)];
        for (shape, len) in [
            (vec![], 0),
            (vec![1], 1),
            (vec![2, 0], 0),
            (vec![2, -1], 0),
            (vec![2, 2], 3),
            (vec![2, 1, 1], 2),
            (vec![2, i64::MAX], 1),
        ] {
            let result = rerank_scores_from_tensor(&candidates, &shape, &vec![1.0; len]);
            assert!(result.is_err(), "shape {shape:?} must return an error");
        }
        assert!(rerank_scores_from_tensor(&candidates, &[2], &[f32::NAN, 1.0]).is_err());
        assert!(rerank_scores_from_tensor(&candidates, &[2], &[f32::INFINITY, 1.0]).is_err());
    }

    #[test]
    fn valid_reranker_tensors_preserve_scores_and_original_indices() {
        let candidates = [candidate(4, 2), candidate(2, 2)];
        for (shape, data) in [
            (vec![2], vec![3.0, 4.0]),
            (vec![2, 2], vec![3.0, 100.0, 4.0, 0.0]),
        ] {
            let scores = rerank_scores_from_tensor(&candidates, &shape, &data).unwrap();
            assert_eq!(
                scores
                    .iter()
                    .map(|score| (score.index, score.relevance_score))
                    .collect::<Vec<_>>(),
                vec![(2, 4.0), (4, 3.0)]
            );
        }
    }

    fn candidate(index: usize, token_count: usize) -> TokenizedCandidate {
        TokenizedCandidate {
            index,
            encoding: Encoding::new(
                vec![0; token_count],
                vec![0; token_count],
                vec![String::new(); token_count],
                vec![None; token_count],
                vec![(0, 0); token_count],
                vec![0; token_count],
                vec![1; token_count],
                Vec::new(),
                Default::default(),
            ),
        }
    }

    /// Loads neither model assets nor ONNX Runtime, so it always runs and
    /// always asserts. Deliberate: `test_local_reranker` below early-returns
    /// when ONNX Runtime is not on the default lookup path, and would pass
    /// without checking anything on a machine that lacks it.
    #[test]
    fn resolution_is_idempotent_so_build_session_need_not_repeat_it() {
        use crate::config::OnnxExecutionProvider as Ep;
        use crate::local_models::reranker_execution_provider as resolve;

        // `build_session` no longer re-resolves; it trusts what the entry
        // points pass. Resolving an already-resolved provider must therefore
        // be a no-op, or a second pass anywhere would change the answer.
        for requested in [Ep::CoreMl, Ep::Cpu, Ep::Cuda] {
            let once = resolve(requested);
            assert_eq!(once, resolve(once), "resolving {requested} twice differed");
        }

        // The mapping this exists for: no prebuilt reranker export runs on the
        // CoreML GPU, so CoreML must resolve to CPU before any library is
        // acquired. Other providers are left alone.
        assert_eq!(resolve(Ep::CoreMl), Ep::Cpu);
        assert_eq!(resolve(Ep::Cuda), Ep::Cuda);
        assert_eq!(resolve(Ep::Cpu), Ep::Cpu);
    }

    #[test]
    fn coreml_reranker_reuses_an_initialized_runtime_without_cpu_acquisition() {
        use crate::config::OnnxExecutionProvider as Ep;

        assert!(!should_acquire_ort_library(Ep::CoreMl, true));
        assert!(should_acquire_ort_library(Ep::CoreMl, false));
        assert!(should_acquire_ort_library(Ep::Cpu, true));
        assert!(should_acquire_ort_library(Ep::Cuda, true));
        assert!(should_acquire_ort_library(Ep::Rocm, true));
        assert!(should_acquire_ort_library(Ep::OpenVino, true));
        assert!(should_acquire_ort_library(Ep::DirectMl, true));
    }

    #[test]
    fn reranker_groups_batches_by_length_and_restores_original_indices() {
        let mut candidates = vec![
            candidate(0, 7),
            candidate(1, 2),
            candidate(2, 9),
            candidate(3, 4),
            candidate(4, 1),
            candidate(5, 8),
            candidate(6, 3),
            candidate(7, 6),
            candidate(8, 5),
            candidate(9, 10),
        ];

        sort_candidates_by_tokenized_length(&mut candidates);

        let batches: Vec<Vec<usize>> = candidates
            .chunks(MAX_RERANK_BATCH_SIZE)
            .map(|batch| batch.iter().map(|candidate| candidate.index).collect())
            .collect();
        assert_eq!(batches, vec![vec![4, 1, 6, 3, 8, 7, 0, 5], vec![2, 9]]);

        let mut scores = Vec::new();
        for (batch_index, batch) in candidates.chunks(MAX_RERANK_BATCH_SIZE).enumerate() {
            scores.extend(map_scores_to_original_indices(
                batch,
                (0..batch.len()).map(|offset| (batch_index * 100 + offset) as f32),
            ));
        }
        scores.sort_by_key(|score| score.index);

        assert_eq!(
            scores.iter().map(|score| score.index).collect::<Vec<_>>(),
            (0..10).collect::<Vec<_>>()
        );
        assert_eq!(
            scores
                .iter()
                .map(|score| score.relevance_score)
                .collect::<Vec<_>>(),
            vec![6.0, 1.0, 100.0, 3.0, 0.0, 7.0, 2.0, 5.0, 4.0, 101.0]
        );
    }

    #[tokio::test]
    async fn test_local_reranker() {
        // Skip if ONNX Runtime is not installed (requires libonnxruntime.so)
        if crate::local_models::ensure_ort_runtime(None).is_err() {
            eprintln!("Skipping: ONNX Runtime not available");
            return;
        }
        let reranker = LocalReranker::new_with_ep(OnnxExecutionProvider::Cpu)
            .await
            .unwrap();
        let query = "How to parse JSON".to_string();
        let docs = vec![
            "This is a random document about cars.".to_string(),
            "JSON parsing in Rust can be done using serde_json::from_str.".to_string(),
        ];
        let scores = reranker.rerank(&query, &docs).await.unwrap();
        assert_eq!(scores.len(), 2);

        let relevant_score = scores
            .iter()
            .find(|s| s.index == 1)
            .unwrap()
            .relevance_score;
        let irrelevant_score = scores
            .iter()
            .find(|s| s.index == 0)
            .unwrap()
            .relevance_score;
        assert!(relevant_score > irrelevant_score);

        // Assert sorting is descending
        assert_eq!(scores[0].index, 1);
        assert_eq!(scores[1].index, 0);
        assert!(scores[0].relevance_score > scores[1].relevance_score);
    }
}
