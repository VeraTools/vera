use std::path::PathBuf;
use std::sync::Arc;

use model2vec_rs::model::StaticModel;
use tokio::task;

use crate::embedding::provider::{EmbeddingError, EmbeddingProvider};
use crate::local_models::StaticEmbeddingModel;

const CANCELLABLE_BATCH_SIZE: usize = 256;

pub struct Model2VecProvider {
    model: Arc<StaticModel>,
    label: &'static str,
    dim: usize,
    max_length: usize,
    batch_size: usize,
}

impl Model2VecProvider {
    /// Fetch (if needed) and load a pinned static model such as Potion Code
    /// or Blink Code.
    pub async fn new(spec: &'static StaticEmbeddingModel) -> anyhow::Result<Self> {
        let model_dir = crate::local_models::ensure_static_model_assets(spec).await?;
        Self::from_cached_dir(spec, model_dir).await
    }

    pub async fn from_cached_dir(
        spec: &'static StaticEmbeddingModel,
        model_dir: PathBuf,
    ) -> anyhow::Result<Self> {
        let load_dir = model_dir.clone();
        let model = task::spawn_blocking(move || {
            StaticModel::from_pretrained(load_dir, None, Some(true), None)
        })
        .await
        .map_err(|err| anyhow::anyhow!("failed to join {} loader: {err}", spec.label))??;

        Ok(Self {
            model: Arc::new(model),
            label: spec.label,
            dim: spec.dim,
            max_length: spec.max_length,
            batch_size: 1024,
        })
    }

    pub fn probe_inference(spec: &StaticEmbeddingModel) -> anyhow::Result<()> {
        let model_dir = crate::local_models::static_model_dir(spec)?;
        for asset in crate::local_models::inspect_static_model_files(spec)? {
            if !asset.exists {
                anyhow::bail!("missing {} at {}", asset.name, asset.path.display());
            }
        }

        let model = StaticModel::from_pretrained(model_dir, None, Some(true), None)?;
        let vector = model.encode_single("vera doctor probe");
        if vector.len() != spec.dim || !vector.iter().all(|value| value.is_finite()) {
            anyhow::bail!(
                "{} returned invalid embedding: dim={}, expected={}",
                spec.label,
                vector.len(),
                spec.dim
            );
        }
        Ok(())
    }

    async fn encode_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        let model = Arc::clone(&self.model);
        let texts = texts.to_vec();
        let input_len = texts.len();
        let max_length = self.max_length;
        let expected_dim = self.dim;
        let label = self.label;

        let vectors = task::spawn_blocking(move || {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                // model2vec encodes each text independently and in parallel.
                model.encode_with_args(&texts, Some(max_length), texts.len().max(1))
            }))
            .map_err(|_| EmbeddingError::ResponseError {
                message: format!("{label} tokenization failed"),
            })
        })
        .await
        .map_err(|err| EmbeddingError::ConnectionError {
            message: format!("{label} worker failed: {err}"),
        })??;

        if vectors.len() != input_len {
            return Err(EmbeddingError::ResponseError {
                message: format!(
                    "{label} returned {} vectors for {} inputs",
                    vectors.len(),
                    input_len
                ),
            });
        }

        if let Some(bad_dim) = vectors
            .iter()
            .map(Vec::len)
            .find(|&dim| dim != expected_dim)
        {
            return Err(EmbeddingError::ResponseError {
                message: format!("{label} returned {bad_dim}-dim vectors, expected {expected_dim}"),
            });
        }

        if vectors
            .iter()
            .any(|vector| !vector.iter().all(|value| value.is_finite()))
        {
            return Err(EmbeddingError::ResponseError {
                message: format!("{label} returned non-finite embedding values"),
            });
        }

        Ok(vectors)
    }
}

impl EmbeddingProvider for Model2VecProvider {
    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        self.encode_batch(texts).await
    }

    async fn embed_batch_cancellable(
        &self,
        texts: &[String],
        cancel: &tokio_util::sync::CancellationToken,
    ) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        if cancel.is_cancelled() {
            return Err(EmbeddingError::Cancelled);
        }

        let model = Arc::clone(&self.model);
        let texts = texts.to_vec();
        let max_length = self.max_length;
        let expected_dim = self.dim;
        let label = self.label;
        let chunk_size = self.batch_size.clamp(1, CANCELLABLE_BATCH_SIZE);
        let cancel = cancel.clone();

        task::spawn_blocking(move || {
            let mut all_vectors = Vec::with_capacity(texts.len());
            for chunk in texts.chunks(chunk_size) {
                if cancel.is_cancelled() {
                    return Err(EmbeddingError::Cancelled);
                }
                let vectors = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    model.encode_with_args(chunk, Some(max_length), chunk.len().max(1))
                }))
                .map_err(|_| EmbeddingError::ResponseError {
                    message: format!("{label} tokenization failed"),
                })?;

                if vectors.len() != chunk.len() {
                    return Err(EmbeddingError::ResponseError {
                        message: format!(
                            "{label} returned {} vectors for {} inputs",
                            vectors.len(),
                            chunk.len()
                        ),
                    });
                }
                if let Some(bad_dim) = vectors
                    .iter()
                    .map(Vec::len)
                    .find(|&dim| dim != expected_dim)
                {
                    return Err(EmbeddingError::ResponseError {
                        message: format!(
                            "{label} returned {bad_dim}-dim vectors, expected {expected_dim}"
                        ),
                    });
                }
                if vectors
                    .iter()
                    .any(|vector| !vector.iter().all(|value| value.is_finite()))
                {
                    return Err(EmbeddingError::ResponseError {
                        message: format!("{label} returned non-finite embedding values"),
                    });
                }
                all_vectors.extend(vectors);
            }
            if cancel.is_cancelled() {
                return Err(EmbeddingError::Cancelled);
            }
            Ok(all_vectors)
        })
        .await
        .map_err(|err| EmbeddingError::ConnectionError {
            message: format!("{label} worker failed: {err}"),
        })?
    }

    fn expected_dim(&self) -> Option<usize> {
        Some(self.dim)
    }

    fn max_batch_size(&self) -> Option<usize> {
        Some(self.batch_size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::local_models::{BLINK_CODE_MODEL, POTION_CODE_MODEL};

    async fn assert_vectors_do_not_depend_on_batch_neighbors(spec: &'static StaticEmbeddingModel) {
        let model_dir = crate::local_models::static_model_dir(spec).unwrap();
        let provider = Model2VecProvider::from_cached_dir(spec, model_dir)
            .await
            .unwrap();
        let short = "fn add(a: i32) -> i32".to_string();
        let long = "pub fn parse_configuration_file(path: &Path) -> Result<Config> { ".repeat(20);
        let alone = provider
            .embed_batch(std::slice::from_ref(&short))
            .await
            .unwrap();
        let batched = provider.embed_batch(&[long, short]).await.unwrap();
        assert_eq!(alone[0].len(), spec.dim);
        assert_eq!(alone[0], batched[1]);
    }

    #[tokio::test]
    #[ignore = "requires the cached Potion Code model"]
    async fn vectors_do_not_depend_on_batch_neighbors() {
        assert_vectors_do_not_depend_on_batch_neighbors(&POTION_CODE_MODEL).await;
    }

    #[tokio::test]
    #[ignore = "requires the cached Blink Code model"]
    async fn blink_vectors_do_not_depend_on_batch_neighbors() {
        // Blink ships int8 weights; this proves the shared loader decodes them
        // into finite, batch-independent vectors of the declared dimension.
        assert_vectors_do_not_depend_on_batch_neighbors(&BLINK_CODE_MODEL).await;
        crate::embedding::Model2VecProvider::probe_inference(&BLINK_CODE_MODEL).unwrap();
    }
}
