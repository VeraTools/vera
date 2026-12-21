use crate::config::OnnxExecutionProvider;
use crate::embedding::provider::{EmbeddingError, EmbeddingProvider, api_err};
use crate::local_models::{LocalEmbeddingModelConfig, LocalEmbeddingPooling};
use anyhow::{Context, Result};
use ort::session::{Session, builder::GraphOptimizationLevel};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use tokenizers::{Encoding, Tokenizer};
use tokio::task;
use tokio_util::sync::CancellationToken;

const ADAPTIVE_BATCH_SCALER_STATE_VERSION: u32 = 1;
static BATCH_SCALER_TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Clone)]
pub struct LocalEmbeddingProvider {
    session: Arc<Mutex<Session>>,
    tokenizer: Arc<Tokenizer>,
    config: Arc<LocalEmbeddingModelConfig>,
    batch_scaler: Option<Arc<PersistedAdaptiveBatchScaler>>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
struct BatchBucketWindow {
    max_safe_batch: Option<usize>,
    min_failed_batch: Option<usize>,
    #[serde(skip)]
    loaded_from_disk: bool,
}

/// Reference model size (MB) for cold-start batch scaling. Models larger than
/// this get proportionally smaller initial batch estimates.
const REFERENCE_MODEL_SIZE_MB: u64 = 100;

#[derive(Debug, Clone, Default)]
struct AdaptiveBatchScaler {
    max_length: usize,
    /// ONNX model file size in MB, used to dampen cold-start batch estimates
    /// for large models.
    model_size_mb: u64,
    buckets: BTreeMap<usize, BatchBucketWindow>,
}

impl AdaptiveBatchScaler {
    fn new(max_length: usize, model_size_mb: u64) -> Self {
        Self {
            max_length: max_length.max(1),
            model_size_mb,
            buckets: BTreeMap::new(),
        }
    }

    fn recommend_batch_len(&self, requested: usize, seq_len: usize) -> usize {
        let requested = requested.max(1);
        let bucket = self.bucket_for(seq_len);
        let seq_guided = self.sequence_guided_batch_len(requested, bucket);
        let learned = match self.buckets.get(&bucket) {
            Some(window) => match (window.max_safe_batch, window.min_failed_batch) {
                (Some(safe), Some(failed)) if safe + 1 < failed => (safe + failed) / 2,
                (Some(safe), Some(_)) => safe,
                (Some(safe), None) if window.loaded_from_disk => safe,
                (Some(safe), None) => safe.saturating_add(safe.div_ceil(2)),
                (None, Some(failed)) => failed.saturating_div(2).max(1),
                (None, None) => seq_guided,
            },
            None => seq_guided,
        };
        learned.clamp(1, requested)
    }

    fn note_success(&mut self, seq_len: usize, batch_len: usize) {
        let window = self.buckets.entry(self.bucket_for(seq_len)).or_default();
        window.loaded_from_disk = false;
        window.max_safe_batch = Some(
            window
                .max_safe_batch
                .map_or(batch_len, |current| current.max(batch_len)),
        );
        if window
            .min_failed_batch
            .is_some_and(|failed| batch_len >= failed)
        {
            window.min_failed_batch = None;
        }
    }

    fn note_failure(&mut self, seq_len: usize, batch_len: usize) {
        let window = self.buckets.entry(self.bucket_for(seq_len)).or_default();
        window.loaded_from_disk = false;
        window.min_failed_batch = Some(
            window
                .min_failed_batch
                .map_or(batch_len, |current| current.min(batch_len)),
        );
        if window.max_safe_batch.is_some_and(|safe| safe >= batch_len) {
            window.max_safe_batch = batch_len.checked_sub(1);
        }
    }

    fn bucket_for(&self, seq_len: usize) -> usize {
        let width = (self.max_length / 8).max(1);
        seq_len.max(1).div_ceil(width) * width
    }

    fn sequence_guided_batch_len(&self, requested: usize, seq_len: usize) -> usize {
        let reference_len = (self.max_length / 2).max(1) as u64;
        let seq_len = seq_len.max(1) as u64;
        let requested = requested.max(1) as u64;
        let scaled = requested
            .saturating_mul(reference_len.saturating_mul(reference_len))
            .div_ceil(seq_len.saturating_mul(seq_len));
        // Dampen for large models: if the model is bigger than the reference
        // size, reduce the cold-start estimate proportionally.
        let scaled = if self.model_size_mb > REFERENCE_MODEL_SIZE_MB {
            let ratio = REFERENCE_MODEL_SIZE_MB.max(1) as f64 / self.model_size_mb as f64;
            (scaled as f64 * ratio).ceil() as u64
        } else {
            scaled
        };
        scaled.clamp(1, requested) as usize
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct AdaptiveBatchScalerProfile {
    key: String,
    backend: OnnxExecutionProvider,
    device_fingerprint: String,
    model_identity: String,
    max_length: usize,
}

#[derive(Debug, Clone)]
struct AdaptiveBatchScalerPersistenceTarget {
    path: PathBuf,
    profile: AdaptiveBatchScalerProfile,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct PersistedAdaptiveBatchScalerRegistry {
    #[serde(default = "default_adaptive_batch_scaler_state_version")]
    version: u32,
    #[serde(default)]
    profiles: BTreeMap<String, PersistedAdaptiveBatchScalerRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedAdaptiveBatchScalerRecord {
    backend: OnnxExecutionProvider,
    device_fingerprint: String,
    model_identity: String,
    max_length: usize,
    updated_at_secs: u64,
    #[serde(default)]
    buckets: BTreeMap<usize, BatchBucketWindow>,
}

#[derive(Debug)]
struct PersistedAdaptiveBatchScaler {
    inner: Mutex<PersistedAdaptiveBatchScalerState>,
}

#[derive(Debug)]
struct PersistedAdaptiveBatchScalerState {
    scaler: AdaptiveBatchScaler,
    persistence: Option<AdaptiveBatchScalerPersistenceTarget>,
    dirty_buckets: BTreeSet<usize>,
}

impl PersistedAdaptiveBatchScaler {
    fn load_or_new(
        max_length: usize,
        model_size_mb: u64,
        persistence: Option<AdaptiveBatchScalerPersistenceTarget>,
    ) -> Self {
        let mut scaler = AdaptiveBatchScaler::new(max_length, model_size_mb);

        if let Some(target) = persistence.as_ref() {
            match load_persisted_batch_scaler(&target.path, &target.profile) {
                Ok(Some(loaded)) => {
                    tracing::info!(
                        backend = %target.profile.backend,
                        device = %target.profile.device_fingerprint,
                        buckets = loaded.buckets.len(),
                        "loaded persisted adaptive batch scaler"
                    );
                    scaler = loaded;
                    scaler.model_size_mb = model_size_mb;
                }
                Ok(None) => {}
                Err(error) => {
                    tracing::warn!(
                        path = %target.path.display(),
                        error = %error,
                        "failed to load persisted adaptive batch scaler"
                    );
                }
            }
        }

        Self {
            inner: Mutex::new(PersistedAdaptiveBatchScalerState {
                scaler,
                persistence,
                dirty_buckets: BTreeSet::new(),
            }),
        }
    }

    fn recommend_batch_len(&self, requested: usize, seq_len: usize) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .scaler
            .recommend_batch_len(requested, seq_len)
    }

    fn note_success(&self, seq_len: usize, batch_len: usize) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let bucket = inner.scaler.bucket_for(seq_len);
        inner.scaler.note_success(seq_len, batch_len);
        inner.dirty_buckets.insert(bucket);
    }

    fn note_failure(&self, seq_len: usize, batch_len: usize) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let bucket = inner.scaler.bucket_for(seq_len);
        inner.scaler.note_failure(seq_len, batch_len);
        inner.dirty_buckets.insert(bucket);
    }

    fn flush(&self) -> Result<()> {
        let (persistence, updated_buckets) = {
            let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if inner.dirty_buckets.is_empty() {
                return Ok(());
            }
            let buckets: BTreeMap<usize, BatchBucketWindow> = inner
                .dirty_buckets
                .iter()
                .filter_map(|bucket| {
                    inner
                        .scaler
                        .buckets
                        .get(bucket)
                        .map(|w| (*bucket, w.clone()))
                })
                .collect();
            (inner.persistence.clone(), buckets)
        };
        if updated_buckets.is_empty() {
            return Ok(());
        }
        let Some(persistence) = persistence else {
            return Ok(());
        };

        save_persisted_batch_scaler_buckets(
            &persistence.path,
            &persistence.profile,
            &updated_buckets,
        )
    }
}

impl Drop for PersistedAdaptiveBatchScaler {
    fn drop(&mut self) {
        if let Err(error) = self.flush() {
            tracing::warn!(error = %error, "failed to save adaptive batch scaler state");
        }
    }
}

fn default_adaptive_batch_scaler_state_version() -> u32 {
    ADAPTIVE_BATCH_SCALER_STATE_VERSION
}

impl LocalEmbeddingProvider {
    pub async fn new_with_ep_and_mem_limit(
        ep: OnnxExecutionProvider,
        gpu_mem_limit_mb: u64,
    ) -> Result<Self, EmbeddingError> {
        let base_config = LocalEmbeddingModelConfig::from_env().map_err(api_err)?;
        let mut config = base_config.clone();
        config.adjust_for_gpu(ep);
        let ep = crate::local_models::embedding_execution_provider(ep, &config);
        let ort_path = crate::local_models::ensure_ort_library_for_ep(ep)
            .await
            .map_err(api_err)?;
        crate::local_models::ensure_ort_runtime(Some(&ort_path)).map_err(api_err)?;
        let dep_check_path = ort_path.clone();
        task::spawn_blocking(move || {
            crate::local_models::ensure_provider_dependencies(ep, &dep_check_path)
        })
        .await
        .map_err(api_err)?
        .map_err(api_err)?;
        let components = load_embedding_components(ep, &config, gpu_mem_limit_mb).await;
        let (session, tokenizer, model_size_mb, active_ep) = match components {
            Ok((session, tokenizer, model_size_mb)) => (session, tokenizer, model_size_mb, ep),
            Err(error) if ep != OnnxExecutionProvider::Cpu => {
                tracing::warn!(
                    backend = %ep,
                    error = %error,
                    "selected ONNX execution provider failed; retrying embedding session on CPU"
                );
                config = base_config;
                let (session, tokenizer, model_size_mb) =
                    load_embedding_components(OnnxExecutionProvider::Cpu, &config, 0)
                        .await
                        .map_err(|fallback_error| {
                            api_err(format!(
                                "{}\nHint: run `vera repair --onnx-jina-{ep}`.\nCPU fallback also failed: {}\nHint: run `vera repair --onnx-jina-cpu`.",
                                crate::local_models::wrap_ort_error(error),
                                crate::local_models::wrap_ort_error(fallback_error),
                            ))
                        })?;
                (
                    session,
                    tokenizer,
                    model_size_mb,
                    OnnxExecutionProvider::Cpu,
                )
            }
            Err(error) => {
                return Err(api_err(format!(
                    "{}\nHint: run `vera repair --onnx-jina-{ep}`.",
                    crate::local_models::wrap_ort_error(error)
                )));
            }
        };

        let batch_scaler = if active_ep == OnnxExecutionProvider::Cpu {
            None
        } else {
            let persistence = match build_batch_scaler_persistence_target(active_ep, &config) {
                Ok(target) => target,
                Err(error) => {
                    tracing::warn!(
                        error = %error,
                        "failed to configure adaptive batch scaler persistence; continuing with in-memory state"
                    );
                    None
                }
            };
            let effective_size_mb =
                effective_model_size_for_adaptive_batching(active_ep, model_size_mb);
            Some(Arc::new(PersistedAdaptiveBatchScaler::load_or_new(
                config.max_length,
                effective_size_mb,
                persistence,
            )))
        };

        Ok(Self {
            session: Arc::new(Mutex::new(session)),
            tokenizer: Arc::new(tokenizer),
            config: Arc::new(config),
            batch_scaler,
        })
    }

    pub fn probe_provider_registration(ep: OnnxExecutionProvider) -> Result<()> {
        let config = LocalEmbeddingModelConfig::from_env()?;
        let ep = crate::local_models::embedding_execution_provider(ep, &config);
        let builder = Session::builder(crate::local_models::ort::ort_environment()?)?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(ort::Error::<()>::from)?
            .with_intra_threads(1)
            .map_err(ort::Error::<()>::from)?;
        let _ = register_execution_provider(builder, ep, 0)?;
        Ok(())
    }

    pub fn probe_session(ep: OnnxExecutionProvider) -> Result<()> {
        let mut config = LocalEmbeddingModelConfig::from_env()?;
        config.adjust_for_gpu(ep);
        let ep = crate::local_models::embedding_execution_provider(ep, &config);
        let ort_path = crate::local_models::ort_library_path_for_ep(ep)?;
        crate::local_models::ensure_ort_runtime(Some(&ort_path))?;
        let asset_paths = config.cached_asset_paths()?;
        let _ = build_session(ep, asset_paths.onnx_path, 0)?;
        Ok(())
    }

    pub fn probe_inference(ep: OnnxExecutionProvider) -> Result<()> {
        let mut config = LocalEmbeddingModelConfig::from_env()?;
        config.adjust_for_gpu(ep);
        let ep = crate::local_models::embedding_execution_provider(ep, &config);
        let ort_path = crate::local_models::ort_library_path_for_ep(ep)?;
        crate::local_models::ensure_ort_runtime(Some(&ort_path))?;
        let asset_paths = config.cached_asset_paths()?;
        let mut session = build_session(ep, asset_paths.onnx_path, 0)?;
        let tokenizer = load_tokenizer(asset_paths.tokenizer_path, config.max_length)?;
        run_probe_inference(&mut session, &tokenizer)
    }

    fn do_embed_cancellable(
        &self,
        texts: &[String],
        cancel: &CancellationToken,
    ) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        let encodings = self.tokenize_texts(texts).map_err(api_err)?;

        if encodings.is_empty() {
            return Ok(Vec::new());
        }

        if let Some(scaler) = self.batch_scaler.as_ref() {
            // Sort ascending by token length so padded sub-batches minimize wasted
            // attention work and greedy bucket planning uses each sub-batch's real max length.
            let mut indexed: Vec<(usize, Encoding)> = encodings.into_iter().enumerate().collect();
            indexed.sort_by_key(|(_, encoding)| encoding.get_ids().len());
            let (original_indices, sorted_encodings): (Vec<usize>, Vec<Encoding>) =
                indexed.into_iter().unzip();

            let mut sorted_results = Vec::with_capacity(sorted_encodings.len());
            let mut start = 0;
            while start < sorted_encodings.len() {
                if cancel.is_cancelled() {
                    return Err(EmbeddingError::Cancelled);
                }
                let remaining = sorted_encodings.len() - start;
                let mut end = start + 1;
                while end < sorted_encodings.len() {
                    let candidate_len = end - start + 1;
                    let candidate_seq_len = sorted_encodings[end].get_ids().len();
                    if scaler.recommend_batch_len(remaining, candidate_seq_len) >= candidate_len {
                        end += 1;
                    } else {
                        break;
                    }
                }
                let seq_len = sorted_encodings[end - 1].get_ids().len();
                tracing::debug!(
                    requested_batch_size = remaining,
                    planned_batch_size = end - start,
                    seq_len,
                    "planning local ONNX embedding sub-batch"
                );
                let batch = self
                    .embed_with_adaptive_batching(&sorted_encodings[start..end])
                    .map_err(api_err)?;
                sorted_results.extend(batch);
                start = end;
            }
            let mut results = vec![Vec::new(); original_indices.len()];
            for (original_idx, vector) in original_indices.into_iter().zip(sorted_results) {
                results[original_idx] = vector;
            }
            Ok(results)
        } else {
            if cancel.is_cancelled() {
                return Err(EmbeddingError::Cancelled);
            }
            self.do_embed_once(&encodings).map_err(api_err)
        }
    }

    #[allow(
        clippy::needless_range_loop,
        reason = "Token IDs and attention masks fill corresponding columns of two dense ONNX input tensors."
    )]
    fn do_embed_once(&self, encodings: &[Encoding]) -> Result<Vec<Vec<f32>>> {
        let batch_size = encodings.len();
        let mut max_len = batch_max_len(encodings);
        if max_len == 0 {
            max_len = 1;
        }

        let mut input_ids = ndarray::Array2::<i64>::zeros((batch_size, max_len));
        let mut attention_mask = ndarray::Array2::<i64>::zeros((batch_size, max_len));

        for (i, encoding) in encodings.iter().enumerate() {
            let ids = encoding.get_ids();
            let mask = encoding.get_attention_mask();
            let len = ids.len();
            for j in 0..len {
                input_ids[[i, j]] = ids[j] as i64;
                attention_mask[[i, j]] = mask[j] as i64;
            }
        }

        let input_ids_tensor = ort::value::TensorRef::from_array_view(input_ids.view())
            .map_err(|e| anyhow::anyhow!("Tensor error: {}", e))?;
        let attention_mask_tensor = ort::value::TensorRef::from_array_view(attention_mask.view())
            .map_err(|e| anyhow::anyhow!("Tensor error: {}", e))?;

        let inputs = ort::inputs![
            "input_ids" => input_ids_tensor,
            "attention_mask" => attention_mask_tensor,
        ];

        let t0 = std::time::Instant::now();
        let mut session = crate::local_models::inference::lock_session(&self.session)?;
        let outputs = session.run(inputs)?;
        tracing::debug!(
            batch_size,
            seq_len = max_len,
            elapsed_ms = t0.elapsed().as_millis(),
            "ort session.run"
        );

        let output_value = outputs
            .values()
            .next()
            .context("embedding model produced no outputs")?;
        let (shape, data) = output_value
            .try_extract_tensor::<f32>()
            .context("embedding output must be a float32 tensor")?;
        let vectors = embeddings_from_tensor(shape, data, &attention_mask, self.config.pooling)?;
        if let Some(bad_dim) = vectors
            .iter()
            .map(Vec::len)
            .find(|&dim| dim != self.config.embedding_dim)
        {
            anyhow::bail!(
                "local ONNX model returned {bad_dim}-dim vectors, expected configured embedding_dim {}",
                self.config.embedding_dim
            );
        }
        Ok(vectors)
    }

    fn tokenize_texts(&self, texts: &[String]) -> Result<Vec<Encoding>> {
        if texts.len() > 1 {
            let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
            return self
                .tokenizer
                .encode_batch(refs, true)
                .map_err(|e| anyhow::anyhow!("Tokenizer error: {}", e));
        }
        let mut encodings = Vec::with_capacity(texts.len());
        for text in texts {
            let encoding = self
                .tokenizer
                .encode(text.as_str(), true)
                .map_err(|e| anyhow::anyhow!("Tokenizer error: {}", e))?;
            encodings.push(encoding);
        }
        Ok(encodings)
    }

    fn embed_with_adaptive_batching(&self, encodings: &[Encoding]) -> Result<Vec<Vec<f32>>> {
        match self.do_embed_once(encodings) {
            Ok(results) => {
                self.note_batch_success(encodings);
                Ok(results)
            }
            Err(error) if encodings.len() > 1 && is_retryable_onnx_allocation_error(&error) => {
                self.note_batch_failure(encodings);
                let split_at = self.retry_split_at(encodings);
                tracing::warn!(
                    batch_size = encodings.len(),
                    seq_len = batch_max_len(encodings),
                    split_at,
                    error = %error,
                    "embedding batch hit an ONNX allocation error, retrying with smaller batches"
                );
                let mut left = self.embed_with_adaptive_batching(&encodings[..split_at])?;
                let mut right = self.embed_with_adaptive_batching(&encodings[split_at..])?;
                left.append(&mut right);
                Ok(left)
            }
            Err(error) if encodings.len() == 1 && is_retryable_onnx_allocation_error(&error) => {
                self.note_batch_failure(encodings);
                let seq_len = batch_max_len(encodings);
                tracing::error!(
                    seq_len,
                    "GPU out of memory even with batch_size=1. \
                     The model is too large for available VRAM. \
                     Try: (1) use CPU mode instead of GPU, \
                     (2) use a smaller/quantized model, \
                     (3) free GPU memory from other applications"
                );
                Err(error.context(
                    "GPU out of memory with batch_size=1: model too large for available VRAM. \
                     Try CPU mode, a smaller model, or free GPU memory from other applications",
                ))
            }
            Err(error) => Err(error),
        }
    }

    fn retry_split_at(&self, encodings: &[Encoding]) -> usize {
        if encodings.len() <= 1 {
            return 1;
        }
        let seq_len = batch_max_len(encodings);
        let suggested = self
            .batch_scaler
            .as_ref()
            .map(|scaler| scaler.recommend_batch_len(encodings.len() - 1, seq_len))
            .unwrap_or_else(|| encodings.len() / 2);
        suggested.clamp(1, encodings.len() - 1)
    }

    fn note_batch_success(&self, encodings: &[Encoding]) {
        if let Some(scaler) = &self.batch_scaler {
            scaler.note_success(batch_max_len(encodings), encodings.len());
        }
    }

    fn note_batch_failure(&self, encodings: &[Encoding]) {
        if let Some(scaler) = &self.batch_scaler {
            scaler.note_failure(batch_max_len(encodings), encodings.len());
        }
    }
}

fn total_model_size_mb(asset_paths: &crate::local_models::LocalEmbeddingAssetPaths) -> u64 {
    let mut total_bytes = fs::metadata(&asset_paths.onnx_path)
        .map(|m| m.len())
        .unwrap_or(0);
    if let Some(data_path) = asset_paths.onnx_data_path.as_ref() {
        total_bytes =
            total_bytes.saturating_add(fs::metadata(data_path).map(|m| m.len()).unwrap_or(0));
        if let (Some(parent), Some(name)) = (
            data_path.parent(),
            data_path.file_name().and_then(|n| n.to_str()),
        ) {
            for index in 1.. {
                let shard = parent.join(format!("{name}_{index}"));
                match fs::metadata(&shard) {
                    Ok(meta) => total_bytes = total_bytes.saturating_add(meta.len()),
                    Err(_) => break,
                }
            }
        }
    }
    total_bytes / (1024 * 1024)
}

async fn load_embedding_components(
    ep: OnnxExecutionProvider,
    config: &LocalEmbeddingModelConfig,
    gpu_mem_limit_mb: u64,
) -> Result<(Session, Tokenizer, u64)> {
    let asset_paths = crate::local_models::ensure_local_embedding_assets(config).await?;
    let model_size_mb = total_model_size_mb(&asset_paths);
    let onnx_path = asset_paths.onnx_path;
    let tokenizer_path = asset_paths.tokenizer_path;
    let tokenizer_max_length = config.max_length;

    let tokenizer =
        task::spawn_blocking(move || load_tokenizer(tokenizer_path, tokenizer_max_length))
            .await??;
    let session =
        task::spawn_blocking(move || build_session(ep, onnx_path, gpu_mem_limit_mb)).await??;

    Ok((session, tokenizer, model_size_mb))
}

fn build_batch_scaler_persistence_target(
    ep: OnnxExecutionProvider,
    config: &LocalEmbeddingModelConfig,
) -> Result<Option<AdaptiveBatchScalerPersistenceTarget>> {
    let path = crate::local_models::vera_home_dir()?.join("adaptive-batch-scaler.json");
    let gpu_info = crate::config::detect_gpu_info(ep);
    let device_fingerprint = gpu_info.fingerprint;
    let model_identity = config.model_identity();
    let max_length = config.max_length;
    let key =
        format!("{ep}|device={device_fingerprint}|model={model_identity}|max_length={max_length}");
    Ok(Some(AdaptiveBatchScalerPersistenceTarget {
        path,
        profile: AdaptiveBatchScalerProfile {
            key,
            backend: ep,
            device_fingerprint,
            model_identity,
            max_length,
        },
    }))
}

fn load_persisted_batch_scaler(
    path: &Path,
    profile: &AdaptiveBatchScalerProfile,
) -> Result<Option<AdaptiveBatchScaler>> {
    if !path.exists() {
        return Ok(None);
    }

    let data = fs::read(path).with_context(|| {
        format!(
            "failed to read adaptive batch scaler state {}",
            path.display()
        )
    })?;
    let registry: PersistedAdaptiveBatchScalerRegistry = serde_json::from_slice(&data)
        .with_context(|| {
            format!(
                "failed to parse adaptive batch scaler state {}",
                path.display()
            )
        })?;
    if registry.version != ADAPTIVE_BATCH_SCALER_STATE_VERSION {
        return Ok(None);
    }

    let Some(record) = registry.profiles.get(&profile.key) else {
        return Ok(None);
    };
    if record.backend != profile.backend
        || record.device_fingerprint != profile.device_fingerprint
        || record.model_identity != profile.model_identity
        || record.max_length != profile.max_length
    {
        return Ok(None);
    }

    Ok(Some(AdaptiveBatchScaler {
        max_length: record.max_length.max(1),
        model_size_mb: 0, // will be overwritten by caller
        buckets: record
            .buckets
            .iter()
            .map(|(bucket, window)| {
                let mut window = window.clone();
                window.loaded_from_disk = true;
                window.max_safe_batch = window.max_safe_batch.map(persisted_batch_margin);
                (*bucket, window)
            })
            .collect(),
    }))
}

#[cfg(test)]
fn save_persisted_batch_scaler(
    path: &Path,
    profile: &AdaptiveBatchScalerProfile,
    scaler: &AdaptiveBatchScaler,
) -> Result<()> {
    save_persisted_batch_scaler_buckets(path, profile, &scaler.buckets)
}

fn save_persisted_batch_scaler_buckets(
    path: &Path,
    profile: &AdaptiveBatchScalerProfile,
    updated_buckets: &BTreeMap<usize, BatchBucketWindow>,
) -> Result<()> {
    // Serialize read-modify-write operations with an OS file lock (released
    // automatically by the kernel on crash/SIGKILL), then publish atomically.
    let lock_path = path.with_extension("json.lock");
    let _lock = acquire_batch_scaler_lock(&lock_path)?;
    let mut registry = if path.exists() {
        let data = fs::read(path).with_context(|| {
            format!(
                "failed to read adaptive batch scaler state before saving {}",
                path.display()
            )
        })?;
        serde_json::from_slice::<PersistedAdaptiveBatchScalerRegistry>(&data).with_context(
            || {
                format!(
                    "failed to parse adaptive batch scaler state before saving {}",
                    path.display()
                )
            },
        )?
    } else {
        PersistedAdaptiveBatchScalerRegistry::default()
    };
    registry.version = ADAPTIVE_BATCH_SCALER_STATE_VERSION;
    let mut merged_buckets = registry
        .profiles
        .get(&profile.key)
        .filter(|existing| {
            existing.backend == profile.backend
                && existing.device_fingerprint == profile.device_fingerprint
                && existing.model_identity == profile.model_identity
                && existing.max_length == profile.max_length
        })
        .map(|existing| existing.buckets.clone())
        .unwrap_or_default();
    for (bucket, window) in updated_buckets {
        merged_buckets.insert(*bucket, window.clone());
    }
    registry.profiles.insert(
        profile.key.clone(),
        PersistedAdaptiveBatchScalerRecord {
            backend: profile.backend,
            device_fingerprint: profile.device_fingerprint.clone(),
            model_identity: profile.model_identity.clone(),
            max_length: profile.max_length,
            updated_at_secs: now_unix_secs(),
            buckets: merged_buckets,
        },
    );

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).with_context(|| {
            format!(
                "failed to create adaptive batch scaler directory {}",
                parent.display()
            )
        })?;
    }
    let json = serde_json::to_vec_pretty(&registry)
        .context("failed to serialize adaptive batch scaler state")?;
    let temp_id = BATCH_SCALER_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let temp_path = path.with_extension(format!("json.tmp.{}.{}", std::process::id(), temp_id));
    let mut file = fs::File::create(&temp_path).with_context(|| {
        format!(
            "failed to create temporary adaptive batch scaler state {}",
            temp_path.display()
        )
    })?;
    file.write_all(&json).with_context(|| {
        format!(
            "failed to write temporary adaptive batch scaler state {}",
            temp_path.display()
        )
    })?;
    file.sync_all().with_context(|| {
        format!(
            "failed to sync temporary adaptive batch scaler state {}",
            temp_path.display()
        )
    })?;
    drop(file);
    fs::rename(&temp_path, path).with_context(|| {
        format!(
            "failed to replace adaptive batch scaler state {}",
            path.display()
        )
    })
}

fn acquire_batch_scaler_lock(path: &Path) -> Result<fs::File> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create lock directory {}", parent.display()))?;
    }
    let file = fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(path)
        .with_context(|| {
            format!(
                "failed to open adaptive batch scaler lock {}",
                path.display()
            )
        })?;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(1);
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(file),
            Err(fs::TryLockError::WouldBlock) => {
                if std::time::Instant::now() >= deadline {
                    anyhow::bail!(
                        "timed out acquiring adaptive batch scaler lock {}",
                        path.display()
                    );
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            Err(fs::TryLockError::Error(error)) => {
                return Err(error).with_context(|| {
                    format!("failed to lock adaptive batch scaler {}", path.display())
                });
            }
        }
    }
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

fn persisted_batch_margin(batch_len: usize) -> usize {
    let margin = batch_len.div_ceil(8).max(1);
    batch_len.saturating_sub(margin).max(1)
}

// The model-size dampener protects discrete GPU backends from VRAM cold-start
// overestimates. CoreML runs on unified memory, so file size is not a useful
// proxy and can make Apple Silicon indexing start at batch 1 for long chunks.
fn effective_model_size_for_adaptive_batching(
    ep: OnnxExecutionProvider,
    model_size_mb: u64,
) -> u64 {
    if ep == OnnxExecutionProvider::CoreMl {
        0
    } else {
        model_size_mb
    }
}

fn batch_max_len(encodings: &[Encoding]) -> usize {
    encodings
        .iter()
        .map(|encoding| encoding.get_ids().len())
        .max()
        .unwrap_or(0)
}

fn is_retryable_onnx_allocation_error(error: &anyhow::Error) -> bool {
    let message = error.to_string().to_ascii_lowercase();
    message.contains("failed to allocate memory")
        || message.contains("cuda out of memory")
        || message.contains("out of memory")
        || message.contains("bfcarena")
}

fn load_tokenizer(tokenizer_path: std::path::PathBuf, max_length: usize) -> Result<Tokenizer> {
    let mut tokenizer = Tokenizer::from_file(&tokenizer_path)
        .map_err(|e| anyhow::anyhow!("Tokenizer init failed: {}", e))?;
    tokenizer.with_padding(None);
    tokenizer
        .with_truncation(Some(tokenizers::TruncationParams {
            max_length,
            strategy: tokenizers::TruncationStrategy::LongestFirst,
            ..Default::default()
        }))
        .map_err(|e| anyhow::anyhow!("Tokenizer truncation init failed: {}", e))?;
    Ok(tokenizer)
}

fn embeddings_from_tensor(
    shape: &[i64],
    data: &[f32],
    attention_mask: &ndarray::Array2<i64>,
    pooling: LocalEmbeddingPooling,
) -> Result<Vec<Vec<f32>>> {
    let batch_size = attention_mask.nrows();
    let max_len = attention_mask.ncols();
    crate::local_models::inference::validate_batch_tensor(shape, data.len(), batch_size)?;
    let ndim = shape.len();
    let mut result = Vec::with_capacity(batch_size);

    if ndim == 2 {
        let dim = shape[1] as usize;
        for i in 0..batch_size {
            let start = i * dim;
            let mut emb = data[start..start + dim].to_vec();
            normalize_embedding(&mut emb)?;
            result.push(emb);
        }
    } else if ndim == 3 {
        let seq_len = shape[1] as usize;
        let dim = shape[2] as usize;
        anyhow::ensure!(
            pooling == LocalEmbeddingPooling::Cls
                || seq_len >= max_len
                || attention_mask
                    .rows()
                    .into_iter()
                    .all(|row| row.iter().skip(seq_len).all(|mask| *mask != 1)),
            "embedding output has fewer token positions than the attention mask"
        );
        for i in 0..batch_size {
            let mut emb = match pooling {
                LocalEmbeddingPooling::Cls => {
                    data[i * seq_len * dim..(i * seq_len + 1) * dim].to_vec()
                }
                LocalEmbeddingPooling::Mean => {
                    let mut emb = vec![0.0_f32; dim];
                    let mut valid_tokens = 0.0_f32;
                    let row_base = i * seq_len * dim;
                    for j in 0..max_len {
                        if attention_mask[[i, j]] == 1 {
                            valid_tokens += 1.0;
                            let token_offset = row_base + j * dim;
                            let token_slice = &data[token_offset..token_offset + dim];
                            for (acc, &val) in emb.iter_mut().zip(token_slice) {
                                *acc += val;
                            }
                        }
                    }
                    if valid_tokens > 0.0 {
                        for value in &mut emb {
                            *value /= valid_tokens;
                        }
                    }
                    emb
                }
                LocalEmbeddingPooling::LastToken => {
                    let last = last_unpadded_index(attention_mask, i, max_len);
                    let start = i * seq_len * dim + last * dim;
                    data[start..start + dim].to_vec()
                }
            };
            normalize_embedding(&mut emb)?;
            result.push(emb);
        }
    } else {
        anyhow::bail!("Unexpected tensor shape: {:?}", shape);
    }

    Ok(result)
}

/// Index of the final unpadded token in row `row` of `attention_mask`.
///
/// Scanning for the highest set position rather than counting ones keeps this
/// correct under both left and right padding. An all-padding row yields 0.
fn last_unpadded_index(attention_mask: &ndarray::Array2<i64>, row: usize, len: usize) -> usize {
    (0..len)
        .rev()
        .find(|&j| attention_mask[[row, j]] == 1)
        .unwrap_or(0)
}

fn normalize_embedding(embedding: &mut [f32]) -> Result<()> {
    anyhow::ensure!(
        embedding.iter().all(|value| value.is_finite()),
        "local ONNX embedding contained non-finite values"
    );
    let norm = embedding
        .iter()
        .map(|&value| {
            let v = f64::from(value);
            v * v
        })
        .sum::<f64>()
        .sqrt();
    if norm > 1e-6 {
        for value in embedding.iter_mut() {
            let scaled = (f64::from(*value) / norm) as f32;
            anyhow::ensure!(
                scaled.is_finite(),
                "normalized local ONNX embedding contained non-finite values"
            );
            *value = scaled;
        }
    }
    Ok(())
}

fn build_session(
    ep: OnnxExecutionProvider,
    onnx_path: std::path::PathBuf,
    gpu_mem_limit_mb: u64,
) -> Result<Session> {
    let available = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let threads = if ep == OnnxExecutionProvider::Cpu {
        available.clamp(1, 8)
    } else {
        available.min(4)
    };
    tracing::info!(
        threads,
        available,
        model = %onnx_path.display(),
        "building ONNX session"
    );
    let builder = Session::builder(crate::local_models::ort::ort_environment()?)?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(ort::Error::<()>::from)?
        .with_inter_threads(1)
        .map_err(ort::Error::<()>::from)?
        .with_intra_threads(threads)
        .map_err(ort::Error::<()>::from)?;
    let mut builder = register_execution_provider(builder, ep, gpu_mem_limit_mb)?;
    builder
        .commit_from_file(&onnx_path)
        .with_context(|| format!("failed to load embedding model {}", onnx_path.display()))
}

fn run_probe_inference(session: &mut Session, tokenizer: &Tokenizer) -> Result<()> {
    let encoding = tokenizer
        .encode("vera doctor probe", true)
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
        .context("embedding model produced no outputs")?;
    let (_, data) = output.try_extract_tensor::<f32>()?;
    if data.is_empty() {
        anyhow::bail!("embedding output tensor was empty");
    }
    if !data.iter().all(|value| value.is_finite()) {
        anyhow::bail!("embedding output contained non-finite values");
    }
    Ok(())
}

impl EmbeddingProvider for LocalEmbeddingProvider {
    fn expected_dim(&self) -> Option<usize> {
        Some(self.config.embedding_dim)
    }

    fn prepare_document_text(&self, document: &str) -> String {
        self.config.document_text(document)
    }

    fn prepare_query_text(&self, query: &str) -> String {
        self.config.query_text(query)
    }

    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        let provider = self.clone();
        let texts = texts.to_vec();

        task::spawn_blocking(move || {
            provider.do_embed_cancellable(&texts, &CancellationToken::new())
        })
        .await
        .map_err(api_err)?
    }

    async fn embed_batch_cancellable(
        &self,
        texts: &[String],
        cancel: &CancellationToken,
    ) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let provider = self.clone();
        let texts = texts.to_vec();
        let cancel = cancel.clone();

        task::spawn_blocking(move || provider.do_embed_cancellable(&texts, &cancel))
            .await
            .map_err(api_err)?
    }
}

/// Register the appropriate ONNX execution provider on a session builder.
///
/// `gpu_mem_limit_mb`: if >0, caps GPU memory arena for CUDA/ROCm.
fn register_execution_provider(
    builder: ort::session::builder::SessionBuilder,
    ep: OnnxExecutionProvider,
    gpu_mem_limit_mb: u64,
) -> ort::Result<ort::session::builder::SessionBuilder> {
    match ep {
        OnnxExecutionProvider::Cpu => {
            tracing::info!("using CPU execution provider");
            Ok(builder)
        }
        OnnxExecutionProvider::Cuda => {
            tracing::info!("registering CUDA execution provider");
            let mut cuda_ep = ort::ep::CUDA::default();
            if gpu_mem_limit_mb > 0 {
                let limit_bytes = gpu_mem_limit_mb as usize * 1024 * 1024;
                tracing::info!("setting CUDA memory limit: {gpu_mem_limit_mb}MB");
                cuda_ep = cuda_ep.with_memory_limit(limit_bytes);
            }
            builder.with_execution_providers([cuda_ep.build().error_on_failure()])
        }
        OnnxExecutionProvider::Rocm => {
            tracing::info!("registering ROCm execution provider");
            builder.with_execution_providers([ort::ep::ROCm::default().build().error_on_failure()])
        }
        OnnxExecutionProvider::DirectMl => {
            tracing::info!("registering DirectML execution provider");
            builder
                .with_execution_providers([ort::ep::DirectML::default().build().error_on_failure()])
        }
        OnnxExecutionProvider::CoreMl => {
            tracing::info!("registering CoreML execution provider");
            builder
                .with_execution_providers([ort::ep::CoreML::default().build().error_on_failure()])
        }
        OnnxExecutionProvider::OpenVino => {
            tracing::info!("registering OpenVINO execution provider");
            builder
                .with_execution_providers([ort::ep::OpenVINO::default().build().error_on_failure()])
        }
    }
    .map_err(ort::Error::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_embedding_tensors_return_errors() {
        let mask = ndarray::arr2(&[[1i64, 1], [1, 0]]);
        for (shape, len) in [
            (vec![], 0),
            (vec![1, 2], 2),
            (vec![2, 0], 0),
            (vec![2, -1], 0),
            (vec![2, 2], 3),
            (vec![2], 2),
            (vec![2, i64::MAX, i64::MAX], 1),
        ] {
            let result =
                embeddings_from_tensor(&shape, &vec![1.0; len], &mask, LocalEmbeddingPooling::Mean);
            assert!(result.is_err(), "shape {shape:?} must return an error");
        }
        for pooling in [
            LocalEmbeddingPooling::Mean,
            LocalEmbeddingPooling::LastToken,
        ] {
            assert!(
                embeddings_from_tensor(&[2, 1, 2], &[3.0, 4.0, 0.0, 2.0], &mask, pooling).is_err()
            );
        }
    }

    #[test]
    fn embedding_tensor_pooling_preserves_valid_outputs() {
        let mask = ndarray::arr2(&[[1i64, 1], [1, 0]]);
        let rows = embeddings_from_tensor(
            &[2, 2],
            &[3.0, 4.0, 0.0, 2.0],
            &mask,
            LocalEmbeddingPooling::Mean,
        )
        .unwrap();
        assert_eq!(rows, vec![vec![0.6, 0.8], vec![0.0, 1.0]]);
        let data = [3.0, 0.0, 0.0, 3.0, 0.0, 2.0, 0.0, 100.0];
        let cls =
            embeddings_from_tensor(&[2, 2, 2], &data, &mask, LocalEmbeddingPooling::Cls).unwrap();
        assert_eq!(cls, vec![vec![1.0, 0.0], vec![0.0, 1.0]]);
        let last =
            embeddings_from_tensor(&[2, 2, 2], &data, &mask, LocalEmbeddingPooling::LastToken)
                .unwrap();
        assert_eq!(last, vec![vec![0.0, 1.0], vec![0.0, 1.0]]);
        let mean =
            embeddings_from_tensor(&[2, 2, 2], &data, &mask, LocalEmbeddingPooling::Mean).unwrap();
        for value in &mean[0] {
            assert!((*value - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
        }
        assert_eq!(mean[1], vec![0.0, 1.0]);
    }

    #[test]
    fn shortened_token_outputs_allow_only_referenced_token_positions() {
        let mask = ndarray::arr2(&[[1i64, 0], [1, 0]]);
        let data = [3.0, 4.0, 0.0, 2.0];
        for pooling in [
            LocalEmbeddingPooling::Mean,
            LocalEmbeddingPooling::LastToken,
        ] {
            let rows = embeddings_from_tensor(&[2, 1, 2], &data, &mask, pooling).unwrap();
            assert_eq!(rows, vec![vec![0.6, 0.8], vec![0.0, 1.0]]);
        }
        let fully_attended = ndarray::arr2(&[[1i64, 1], [1, 1]]);
        assert!(
            embeddings_from_tensor(
                &[2, 1, 2],
                &data,
                &fully_attended,
                LocalEmbeddingPooling::Cls
            )
            .is_ok()
        );
    }

    use tempfile::tempdir;

    /// Right padding: the model's real final token sits before the pad run.
    #[test]
    fn last_unpadded_index_right_padded() {
        let mask = ndarray::arr2(&[[1i64, 1, 1, 0, 0]]);
        assert_eq!(last_unpadded_index(&mask, 0, 5), 2);
    }

    /// Left padding: the real final token is the last column. Counting set
    /// bits would answer 2 here, which is a pad position.
    #[test]
    fn last_unpadded_index_left_padded() {
        let mask = ndarray::arr2(&[[0i64, 0, 1, 1, 1]]);
        assert_eq!(last_unpadded_index(&mask, 0, 5), 4);
    }

    #[test]
    fn last_unpadded_index_full_row_and_single_token() {
        assert_eq!(
            last_unpadded_index(&ndarray::arr2(&[[1i64, 1, 1]]), 0, 3),
            2
        );
        assert_eq!(last_unpadded_index(&ndarray::arr2(&[[1i64]]), 0, 1), 0);
    }

    #[test]
    fn last_unpadded_index_is_per_row() {
        let mask = ndarray::arr2(&[[1i64, 1, 0, 0], [1, 1, 1, 1]]);
        assert_eq!(last_unpadded_index(&mask, 0, 4), 1);
        assert_eq!(last_unpadded_index(&mask, 1, 4), 3);
    }

    #[test]
    fn last_unpadded_index_all_padding_falls_back_to_zero() {
        let mask = ndarray::arr2(&[[0i64, 0, 0]]);
        assert_eq!(last_unpadded_index(&mask, 0, 3), 0);
    }

    #[tokio::test]
    async fn test_local_embedding_provider() {
        // Skip if ONNX Runtime is not installed (requires libonnxruntime.so)
        if crate::local_models::ensure_ort_runtime(None).is_err() {
            eprintln!("Skipping: ONNX Runtime not available");
            return;
        }
        // Since test downloads ~150MB, this could take a moment.
        let provider =
            LocalEmbeddingProvider::new_with_ep_and_mem_limit(OnnxExecutionProvider::Cpu, 0)
                .await
                .unwrap();
        let texts = vec!["Hello world".to_string(), "Another test".to_string()];
        let embeddings = provider.embed_batch(&texts).await.unwrap();
        assert_eq!(embeddings.len(), 2);
        assert_eq!(embeddings[0].len(), provider.expected_dim().unwrap());

        assert!(embeddings[0].iter().all(|x| x.is_finite()));
        let sum_abs: f32 = embeddings[0].iter().map(|x| x.abs()).sum();
        assert!(sum_abs > 0.1);
    }

    #[test]
    fn adaptive_batch_scaler_shrinks_long_batches_quadratically() {
        let scaler = AdaptiveBatchScaler::new(512, 0);
        assert_eq!(scaler.recommend_batch_len(128, 64), 128);
        assert_eq!(scaler.recommend_batch_len(128, 512), 32);
    }

    #[test]
    fn adaptive_batch_scaler_dampens_cold_start_for_large_models() {
        // A 400MB model (4x reference) should get ~1/4 the cold-start batch size.
        let small = AdaptiveBatchScaler::new(512, 50);
        let large = AdaptiveBatchScaler::new(512, 400);
        let small_batch = small.recommend_batch_len(128, 512);
        let large_batch = large.recommend_batch_len(128, 512);
        assert!(
            large_batch < small_batch,
            "large model ({large_batch}) should get smaller cold-start batch than small model ({small_batch})"
        );
        // 400MB is 4x reference (100MB), so batch should be ~1/4 of 32 = 8.
        assert_eq!(large_batch, 8);
    }

    #[test]
    fn coreml_adaptive_batching_ignores_model_size_cold_start_dampening() {
        let cuda_size =
            effective_model_size_for_adaptive_batching(OnnxExecutionProvider::Cuda, 400);
        let coreml_size =
            effective_model_size_for_adaptive_batching(OnnxExecutionProvider::CoreMl, 400);

        let cuda = AdaptiveBatchScaler::new(512, cuda_size);
        let coreml = AdaptiveBatchScaler::new(512, coreml_size);

        assert_eq!(cuda.recommend_batch_len(16, 512), 1);
        assert_eq!(coreml.recommend_batch_len(16, 512), 4);
    }

    #[test]
    fn adaptive_batch_scaler_learns_safe_windows_per_length_bucket() {
        let mut scaler = AdaptiveBatchScaler::new(512, 0);
        assert_eq!(scaler.recommend_batch_len(128, 512), 32);

        scaler.note_success(512, 32);
        assert_eq!(scaler.recommend_batch_len(128, 512), 48);

        scaler.note_failure(512, 48);
        assert_eq!(scaler.recommend_batch_len(128, 512), 40);

        scaler.note_success(512, 40);
        assert_eq!(scaler.recommend_batch_len(128, 512), 44);
    }

    #[test]
    fn adaptive_batch_scaler_keeps_short_and_long_buckets_independent() {
        let mut scaler = AdaptiveBatchScaler::new(512, 0);
        scaler.note_failure(512, 48);

        assert_eq!(scaler.recommend_batch_len(128, 512), 24);
        assert_eq!(scaler.recommend_batch_len(128, 128), 128);
    }

    #[test]
    fn persisted_scaler_round_trips_by_profile_key() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("adaptive-batch-scaler.json");
        let profile = AdaptiveBatchScalerProfile {
            key: "cuda|device=rtx-4080|model=jina|max_length=512".to_string(),
            backend: OnnxExecutionProvider::Cuda,
            device_fingerprint: "rtx-4080".to_string(),
            model_identity: "jina".to_string(),
            max_length: 512,
        };
        let mut scaler = AdaptiveBatchScaler::new(512, 0);
        scaler.note_success(512, 40);
        scaler.note_failure(512, 48);

        save_persisted_batch_scaler(&path, &profile, &scaler).unwrap();
        let loaded = load_persisted_batch_scaler(&path, &profile)
            .unwrap()
            .unwrap();

        assert_eq!(loaded.recommend_batch_len(128, 512), 41);
    }

    #[test]
    fn persisted_scaler_ignores_mismatched_device_or_model() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("adaptive-batch-scaler.json");
        let profile = AdaptiveBatchScalerProfile {
            key: "cuda|device=rtx-4080|model=jina|max_length=512".to_string(),
            backend: OnnxExecutionProvider::Cuda,
            device_fingerprint: "rtx-4080".to_string(),
            model_identity: "jina".to_string(),
            max_length: 512,
        };
        let mut scaler = AdaptiveBatchScaler::new(512, 0);
        scaler.note_success(512, 40);
        save_persisted_batch_scaler(&path, &profile, &scaler).unwrap();

        let mismatched = AdaptiveBatchScalerProfile {
            key: "cuda|device=rtx-4090|model=jina|max_length=512".to_string(),
            device_fingerprint: "rtx-4090".to_string(),
            ..profile
        };

        assert!(
            load_persisted_batch_scaler(&path, &mismatched)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn persisted_scaler_applies_margin_before_first_reuse() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("adaptive-batch-scaler.json");
        let profile = AdaptiveBatchScalerProfile {
            key: "cuda|device=rtx-4080|model=jina|max_length=512".to_string(),
            backend: OnnxExecutionProvider::Cuda,
            device_fingerprint: "rtx-4080".to_string(),
            model_identity: "jina".to_string(),
            max_length: 512,
        };
        let mut scaler = AdaptiveBatchScaler::new(512, 0);
        scaler.note_success(512, 128);

        save_persisted_batch_scaler(&path, &profile, &scaler).unwrap();
        let loaded = load_persisted_batch_scaler(&path, &profile)
            .unwrap()
            .unwrap();

        assert_eq!(loaded.recommend_batch_len(128, 512), 112);
    }

    #[test]
    fn concurrent_persisted_scaler_saves_keep_all_profiles() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("adaptive-batch-scaler.json");
        let profiles = (0..8)
            .map(|index| AdaptiveBatchScalerProfile {
                key: format!("cuda|device=rtx-{index}|model=jina|max_length=512"),
                backend: OnnxExecutionProvider::Cuda,
                device_fingerprint: format!("rtx-{index}"),
                model_identity: "jina".to_string(),
                max_length: 512,
            })
            .collect::<Vec<_>>();

        std::thread::scope(|scope| {
            for profile in &profiles {
                let path = &path;
                scope.spawn(move || {
                    let mut scaler = AdaptiveBatchScaler::new(512, 0);
                    scaler.note_success(512, 40);
                    save_persisted_batch_scaler(path, profile, &scaler).unwrap();
                });
            }
        });

        let registry: PersistedAdaptiveBatchScalerRegistry =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(registry.profiles.len(), profiles.len());
        for profile in profiles {
            assert!(registry.profiles.contains_key(&profile.key));
        }
    }

    #[test]
    fn retryable_onnx_allocation_error_detection_matches_cuda_oom_messages() {
        let error = anyhow::anyhow!(
            "Non-zero status code returned while running MultiHeadAttention node. \
             Status Message: BFCArena::AllocateRawInternal Failed to allocate memory"
        );
        assert!(is_retryable_onnx_allocation_error(&error));

        let non_oom = anyhow::anyhow!("invalid graph input");
        assert!(!is_retryable_onnx_allocation_error(&non_oom));
    }

    #[test]
    fn normalize_embedding_uses_f64_norm_and_rejects_non_finite_values() {
        // Large values whose squares overflow f32::MAX (~3.4e38) must normalize cleanly in f64.
        let mut large = vec![3.0e20_f32, 4.0e20_f32];
        normalize_embedding(&mut large).unwrap();
        assert!((large[0] - 0.6).abs() < 1e-6);
        assert!((large[1] - 0.8).abs() < 1e-6);

        assert!(normalize_embedding(&mut [f32::NAN, 1.0]).is_err());
        assert!(normalize_embedding(&mut [f32::INFINITY, 1.0]).is_err());
    }

    #[test]
    fn persisted_scaler_does_not_decay_untouched_buckets_across_sessions() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("adaptive-batch-scaler.json");
        let profile = AdaptiveBatchScalerProfile {
            key: "cuda|device=rtx-4080|model=jina|max_length=512".to_string(),
            backend: OnnxExecutionProvider::Cuda,
            device_fingerprint: "rtx-4080".to_string(),
            model_identity: "jina".to_string(),
            max_length: 512,
        };
        let target = AdaptiveBatchScalerPersistenceTarget {
            path: path.clone(),
            profile: profile.clone(),
        };

        // Session 1 learns bucket 512 = 16.
        {
            let scaler = PersistedAdaptiveBatchScaler::load_or_new(512, 0, Some(target.clone()));
            scaler.note_success(512, 16);
            scaler.flush().unwrap();
        }
        // Session 2 only touches bucket 64; bucket 512 on disk must stay 16 (not decay to 14).
        {
            let scaler = PersistedAdaptiveBatchScaler::load_or_new(512, 0, Some(target));
            scaler.note_success(64, 16);
            scaler.flush().unwrap();
        }
        let registry: PersistedAdaptiveBatchScalerRegistry =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(
            registry.profiles[&profile.key].buckets[&512].max_safe_batch,
            Some(16)
        );
    }
}
