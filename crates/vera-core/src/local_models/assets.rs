//! Local model asset download, validation, and inspection.

use crate::config::OnnxExecutionProvider;
use anyhow::{Context, Result};
use futures::StreamExt;
use reqwest::{Response, StatusCode};
use std::fs::File;
use std::io::IsTerminal;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::Ordering;
use tokio::fs;
use tokio::io::AsyncWriteExt;

use super::ort::*;
use super::*;

const DOWNLOAD_FAILED: &str = "could not download a model file. If this machine is offline or blocks downloads, install the files by hand (https://github.com/VeraTools/Vera/blob/master/docs/manual-install.md) or run `vera index . --full-text-only`, which needs no model";

fn download_failed(error: reqwest::Error) -> anyhow::Error {
    anyhow::anyhow!("{DOWNLOAD_FAILED} ({error})")
}

/// Download a file from HuggingFace Hub using atomic writes.
pub async fn ensure_model_file(repo_id: &str, file_path: &str) -> Result<PathBuf> {
    ensure_model_file_with_kind(repo_id, file_path, asset_kind_for_file(file_path)).await
}

pub(super) async fn ensure_model_file_with_kind(
    repo_id: &str,
    file_path: &str,
    asset_kind: LocalModelAssetKind,
) -> Result<PathBuf> {
    ensure_model_file_impl(repo_id, file_path, asset_kind, HUB_URL, None).await
}

pub(super) async fn ensure_model_file_with_revision(
    repo_id: &str,
    file_path: &str,
    asset_kind: LocalModelAssetKind,
    revision: Option<&str>,
) -> Result<PathBuf> {
    ensure_model_file_impl_with_revision(repo_id, file_path, asset_kind, HUB_URL, None, revision)
        .await
}

pub fn configured_local_model_name() -> String {
    LocalEmbeddingModelConfig::from_env()
        .map(|config| config.model_identity())
        .unwrap_or_else(|_| EMBEDDING_REPO.to_string())
}

pub fn static_model_dir(model: &StaticEmbeddingModel) -> Result<PathBuf> {
    model_cache_dir(&vera_home_dir()?, model.repo, Some(model.revision))
}

/// Identity stored in the index metadata. The pinned revision is part of it,
/// so an index built on older weights (or a different model entirely) trips
/// the re-index guard instead of being queried with incompatible vectors.
pub fn static_model_name(model: &StaticEmbeddingModel) -> String {
    format!("{}|revision={}", model.repo, model.revision)
}

pub async fn ensure_static_model_assets(model: &StaticEmbeddingModel) -> Result<PathBuf> {
    for (_, file) in model.assets {
        ensure_model_file_with_revision(
            model.repo,
            file,
            LocalModelAssetKind::Other,
            Some(model.revision),
        )
        .await?;
    }
    static_model_dir(model)
}

pub fn inspect_static_model_files(
    model: &StaticEmbeddingModel,
) -> Result<Vec<LocalModelAssetStatus>> {
    let model_dir = static_model_dir(model)?;
    Ok(model
        .assets
        .into_iter()
        .map(|(name, file)| inspect_asset(name, model_dir.join(file), LocalModelAssetKind::Other))
        .collect())
}

pub fn potion_code_model_dir() -> Result<PathBuf> {
    static_model_dir(&POTION_CODE_MODEL)
}

pub fn potion_code_model_name() -> String {
    static_model_name(&POTION_CODE_MODEL)
}

pub async fn ensure_potion_code_assets() -> Result<PathBuf> {
    ensure_static_model_assets(&POTION_CODE_MODEL).await
}

pub fn inspect_potion_code_model_files() -> Result<Vec<LocalModelAssetStatus>> {
    inspect_static_model_files(&POTION_CODE_MODEL)
}

pub async fn ensure_local_embedding_assets(
    config: &LocalEmbeddingModelConfig,
) -> Result<LocalEmbeddingAssetPaths> {
    let revision = normalize_optional_model_revision(config.revision.as_deref())?;
    match &config.source {
        LocalEmbeddingSource::HuggingFace { repo } => Ok(LocalEmbeddingAssetPaths {
            onnx_path: ensure_model_file_with_revision(
                repo,
                &config.onnx_file,
                LocalModelAssetKind::Onnx,
                revision.as_deref(),
            )
            .await?,
            onnx_data_path: match config.onnx_data_file.as_deref() {
                Some(path) => {
                    let primary = ensure_model_file_with_revision(
                        repo,
                        path,
                        LocalModelAssetKind::Other,
                        revision.as_deref(),
                    )
                    .await?;
                    if !is_pinned_preset_external_data(repo, revision.as_deref(), path) {
                        ensure_external_data_shards(repo, path, &primary, revision.as_deref())
                            .await?;
                    }
                    Some(primary)
                }
                None => None,
            },
            tokenizer_path: ensure_model_file_with_revision(
                repo,
                &config.tokenizer_file,
                LocalModelAssetKind::Other,
                revision.as_deref(),
            )
            .await?,
        }),
        LocalEmbeddingSource::Directory { .. } => {
            if revision.is_some() {
                anyhow::bail!("embedding revision cannot be used with a directory source");
            }
            verify_local_embedding_assets(config)
        }
    }
}

pub async fn ensure_local_reranker_assets(
    config: &LocalRerankerConfig,
) -> Result<LocalRerankerAssetPaths> {
    let revision = normalize_optional_model_revision(config.revision.as_deref())?;
    Ok(LocalRerankerAssetPaths {
        onnx_path: ensure_model_file_with_revision(
            &config.repo,
            &config.onnx_file,
            LocalModelAssetKind::Onnx,
            revision.as_deref(),
        )
        .await?,
        tokenizer_path: ensure_model_file_with_revision(
            &config.repo,
            &config.tokenizer_file,
            LocalModelAssetKind::Other,
            revision.as_deref(),
        )
        .await?,
    })
}

pub(super) fn verify_local_embedding_assets(
    config: &LocalEmbeddingModelConfig,
) -> Result<LocalEmbeddingAssetPaths> {
    let paths = config.cached_asset_paths()?;
    require_valid_file(
        &paths.onnx_path,
        "embedding ONNX model",
        LocalModelAssetKind::Onnx,
    )?;
    if let Some(path) = paths.onnx_data_path.as_ref() {
        require_valid_file(
            path,
            "embedding ONNX external data",
            LocalModelAssetKind::Other,
        )?;
        for shard in existing_external_data_shards(
            path.parent().unwrap_or_else(|| Path::new("")),
            path.file_name()
                .and_then(|name| name.to_str())
                .unwrap_or_default(),
        ) {
            require_valid_file(
                &shard,
                "embedding ONNX external data shard",
                LocalModelAssetKind::Other,
            )?;
        }
    }
    require_valid_file(
        &paths.tokenizer_path,
        "embedding tokenizer",
        LocalModelAssetKind::Other,
    )?;
    Ok(paths)
}

#[cfg(test)]
mod shard_tests {
    use super::*;

    #[test]
    fn external_data_shards_stop_at_first_missing_number() {
        let temp_dir = tempfile::tempdir().unwrap();
        let base = temp_dir.path().join("model.onnx_data");
        std::fs::write(&base, b"primary").unwrap();
        std::fs::write(temp_dir.path().join("model.onnx_data_1"), b"shard one").unwrap();
        std::fs::write(temp_dir.path().join("model.onnx_data_3"), b"shard three").unwrap();

        assert_eq!(
            existing_external_data_shards(temp_dir.path(), "model.onnx_data"),
            vec![temp_dir.path().join("model.onnx_data_1")]
        );
    }
}

pub(super) fn require_valid_file(
    path: &Path,
    label: &str,
    asset_kind: LocalModelAssetKind,
) -> Result<()> {
    if !path.exists() {
        anyhow::bail!(
            "{label} not found at {}.\nHint: place the file there, or point `vera setup` at a Hugging Face repo instead.",
            path.display()
        );
    }
    validate_file(path, asset_kind)
        .with_context(|| format!("{label} integrity check failed at {}", path.display()))
}

/// Download or validate the local embedding model, the curated local reranker, and the ORT library.
pub async fn prepare_local_models_for_ep(
    ep: OnnxExecutionProvider,
    embedding_model: &LocalEmbeddingModelConfig,
) -> Result<Vec<PathBuf>> {
    let mut model = embedding_model.clone();
    model.adjust_for_gpu(ep);
    let ep = embedding_execution_provider(ep, &model);
    let mut paths = Vec::new();
    let ort_path = if ep == OnnxExecutionProvider::Cuda {
        refresh_ort_library_for_ep(ep).await?
    } else {
        ensure_ort_library_for_ep(ep).await?
    };
    paths.push(ort_path);
    let embedding_paths = ensure_local_embedding_assets(&model).await?;
    paths.push(embedding_paths.onnx_path);
    if let Some(path) = embedding_paths.onnx_data_path {
        paths.push(path);
    }
    paths.push(embedding_paths.tokenizer_path);
    let reranker = LocalRerankerConfig::from_env()?;
    let reranker_paths = ensure_local_reranker_assets(&reranker).await?;
    paths.push(reranker_paths.onnx_path);
    paths.push(reranker_paths.tokenizer_path);
    Ok(paths)
}

pub fn inspect_local_model_files_for_ep(
    ep: OnnxExecutionProvider,
    embedding_model: &LocalEmbeddingModelConfig,
) -> Result<Vec<LocalModelAssetStatus>> {
    let mut model = embedding_model.clone();
    model.adjust_for_gpu(ep);
    let ep = embedding_execution_provider(ep, &model);
    let embedding_paths = model.cached_asset_paths()?;
    let ort_path = ort_library_path_for_ep(ep)?;
    let reranker_paths = LocalRerankerConfig::from_env()?.cached_asset_paths()?;
    let mut assets = vec![
        inspect_asset("onnx-runtime", ort_path, LocalModelAssetKind::Other),
        inspect_asset(
            "embedding-onnx",
            embedding_paths.onnx_path,
            LocalModelAssetKind::Onnx,
        ),
        inspect_asset(
            "embedding-tokenizer",
            embedding_paths.tokenizer_path,
            LocalModelAssetKind::Other,
        ),
        inspect_asset(
            "reranker-onnx",
            reranker_paths.onnx_path,
            LocalModelAssetKind::Onnx,
        ),
        inspect_asset(
            "reranker-tokenizer",
            reranker_paths.tokenizer_path,
            LocalModelAssetKind::Other,
        ),
    ];

    if let Some(path) = embedding_paths.onnx_data_path {
        assets.insert(
            2,
            inspect_asset("embedding-onnx-data", path, LocalModelAssetKind::Other),
        );
    }

    Ok(assets)
}

pub(super) fn inspect_asset(
    name: &'static str,
    path: PathBuf,
    asset_kind: LocalModelAssetKind,
) -> LocalModelAssetStatus {
    let exists = path.exists();
    let (state, detail) = if !exists {
        (
            LocalModelAssetState::Missing,
            Some("file not found".to_string()),
        )
    } else {
        match validate_file(&path, asset_kind) {
            Ok(()) => (LocalModelAssetState::Valid, None),
            Err(error) => (LocalModelAssetState::Invalid, Some(error.to_string())),
        }
    };
    LocalModelAssetStatus {
        name,
        path,
        exists,
        state,
        detail,
    }
}

pub(super) fn validate_file(path: &Path, asset_kind: LocalModelAssetKind) -> Result<()> {
    let metadata = std::fs::metadata(path)
        .with_context(|| format!("failed to inspect file {}", path.display()))?;
    if !metadata.is_file() {
        anyhow::bail!("path is not a regular file");
    }
    if metadata.len() == 0 {
        anyhow::bail!("file is empty");
    }
    if asset_kind == LocalModelAssetKind::Onnx {
        validate_onnx_header(path)?;
    }
    Ok(())
}

pub(super) fn validate_onnx_header(path: &Path) -> Result<()> {
    let file = std::fs::File::open(path)
        .with_context(|| format!("failed to open ONNX file {}", path.display()))?;
    let mut header = Vec::with_capacity(ONNX_HEADER_MAX_BYTES);
    file.take(ONNX_HEADER_MAX_BYTES as u64)
        .read_to_end(&mut header)?;

    let mut offset = 0;
    for _ in 0..ONNX_HEADER_MAX_FIELDS {
        if offset == header.len() {
            break;
        }
        let (key, next_offset) = read_protobuf_varint(&header, offset)
            .context("file does not contain a complete protobuf field header")?;
        offset = next_offset;
        let field_number = key >> 3;
        let wire_type = key & 0x07;
        if field_number == 0 {
            anyhow::bail!("ONNX ModelProto contains an invalid field number");
        }

        match wire_type {
            0 => {
                let (value, next_offset) = read_protobuf_varint(&header, offset)
                    .context("ONNX ModelProto field is truncated")?;
                offset = next_offset;
                if field_number == 1 {
                    if value == 0 {
                        anyhow::bail!("ONNX ModelProto ir_version is zero");
                    }
                    return Ok(());
                }
            }
            1 => offset = skip_protobuf_bytes(&header, offset, 8)?,
            2 => {
                let (length, next_offset) = read_protobuf_varint(&header, offset)
                    .context("ONNX ModelProto length-delimited field is truncated")?;
                let length =
                    usize::try_from(length).context("ONNX ModelProto field length is too large")?;
                offset = skip_protobuf_bytes(&header, next_offset, length)?;
            }
            5 => offset = skip_protobuf_bytes(&header, offset, 4)?,
            3 | 4 => anyhow::bail!("ONNX ModelProto uses unsupported protobuf groups"),
            _ => anyhow::bail!("ONNX ModelProto contains an unknown protobuf wire type"),
        }
    }

    anyhow::bail!(
        "ONNX ModelProto ir_version field was not found in the first {} bytes",
        ONNX_HEADER_MAX_BYTES
    )
}

pub(super) fn skip_protobuf_bytes(bytes: &[u8], offset: usize, length: usize) -> Result<usize> {
    let end = offset
        .checked_add(length)
        .context("ONNX ModelProto field length overflows")?;
    if end > bytes.len() {
        anyhow::bail!("ONNX ModelProto field is truncated");
    }
    Ok(end)
}

pub(super) fn read_protobuf_varint(bytes: &[u8], offset: usize) -> Option<(u64, usize)> {
    let mut value = 0u64;
    for (index, byte) in bytes.iter().copied().enumerate().skip(offset) {
        let shift = (index - offset) * 7;
        if shift >= 64 {
            return None;
        }
        value |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Some((value, index + 1));
        }
    }
    None
}

pub(super) fn asset_kind_for_file(file_path: &str) -> LocalModelAssetKind {
    if Path::new(file_path)
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("onnx"))
    {
        LocalModelAssetKind::Onnx
    } else {
        LocalModelAssetKind::Other
    }
}

pub(super) async fn ensure_model_file_impl(
    repo_id: &str,
    file_path: &str,
    asset_kind: LocalModelAssetKind,
    base_url: &str,
    home_override: Option<&std::path::Path>,
) -> Result<PathBuf> {
    ensure_model_file_impl_with_revision(
        repo_id,
        file_path,
        asset_kind,
        base_url,
        home_override,
        None,
    )
    .await
}

pub(super) async fn ensure_model_file_impl_with_revision(
    repo_id: &str,
    file_path: &str,
    asset_kind: LocalModelAssetKind,
    base_url: &str,
    home_override: Option<&std::path::Path>,
    revision: Option<&str>,
) -> Result<PathBuf> {
    validate_relative_model_path(repo_id, "repository")?;
    validate_relative_model_path(file_path, "asset")?;
    let revision = normalize_optional_model_revision(revision)?;

    let home_dir = match home_override {
        Some(p) => p.to_path_buf(),
        None => vera_home_dir()?,
    };
    let models_dir = model_cache_dir(&home_dir, repo_id, revision.as_deref())?;
    let target_path = models_dir.join(file_path);
    let pinned_digest = expected_model_sha256(repo_id, revision.as_deref(), file_path);
    let sidecar_path = digest_sidecar_path(&target_path);
    let mut sidecar_corrupt = false;
    let cached_digest = match pinned_digest {
        Some(expected) => Some(expected.to_string()),
        None if sidecar_path.exists() => match fs::read_to_string(&sidecar_path).await {
            Ok(raw) => {
                let digest = raw.trim().to_string();
                if digest.len() == 64 && digest.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                    Some(digest)
                } else {
                    tracing::warn!(
                        path = %sidecar_path.display(),
                        "corrupt cached SHA-256 sidecar; re-downloading"
                    );
                    sidecar_corrupt = true;
                    None
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
            Err(error) if error.kind() == std::io::ErrorKind::InvalidData => {
                tracing::warn!(
                    path = %sidecar_path.display(),
                    error = %error,
                    "corrupt cached SHA-256 sidecar; re-downloading"
                );
                sidecar_corrupt = true;
                None
            }
            Err(error) => {
                return Err(error).with_context(|| {
                    format!(
                        "failed to read cached SHA-256 sidecar {}",
                        sidecar_path.display()
                    )
                });
            }
        },
        None => None,
    };

    if target_path.exists() && !sidecar_corrupt {
        let check_path = target_path.clone();
        let check_digest = cached_digest.clone();
        let validation = tokio::task::spawn_blocking(move || {
            validate_cached_model_file(&check_path, asset_kind, check_digest.as_deref())
        })
        .await?;
        match validation {
            Ok(()) => return Ok(target_path),
            Err(error) => {
                tracing::warn!(
                    path = %target_path.display(),
                    error = %error,
                    "cached model file failed integrity check; re-downloading"
                );
            }
        }
    }

    if let Some(parent) = target_path.parent() {
        fs::create_dir_all(parent).await?;
    }

    let revision = revision.as_deref().unwrap_or("main");
    let url = format!(
        "{}/{}/resolve/{}/{}",
        base_url, repo_id, revision, file_path
    );
    eprintln!("Downloading {}...", url);

    let client = download_client()?;
    let res = client
        .get(&url)
        .send()
        .await
        .and_then(Response::error_for_status)
        .map_err(download_failed)?;
    let mut server_digest = sha256_digest_from_response(&res)?;
    if server_digest.is_none() && base_url.trim_end_matches('/') == HUB_URL {
        let head = no_redirect_client()?.head(&url).send().await?;
        server_digest = sha256_digest_from_response(&head)?;
    }
    if let (Some(expected), Some(server)) = (cached_digest.as_deref(), server_digest.as_deref())
        && !expected.eq_ignore_ascii_case(server)
    {
        anyhow::bail!("server digest mismatch for {file_path}: expected {expected}, got {server}");
    }
    let expected_digest = cached_digest.as_deref().or(server_digest.as_deref());
    if expected_digest.is_none() {
        tracing::warn!(
            repo = repo_id,
            asset = file_path,
            "model server provided no SHA-256 digest; using structural validation only"
        );
    }
    let total_size = res.content_length();

    let attempt = MODEL_DOWNLOAD_ATTEMPT.fetch_add(1, Ordering::Relaxed);
    let temp_path = target_path.with_extension(format!("part.{}.{}", std::process::id(), attempt));
    let mut downloaded = 0;
    let mut temp_created = false;

    let download_result: Result<()> = async {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp_path)
            .await?;
        temp_created = true;
        let mut hasher = Sha256::new();
        let mut stream = res.bytes_stream();
        let show_progress = std::io::stderr().is_terminal();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(download_failed)?;
            hasher.update(&chunk);
            file.write_all(&chunk).await?;
            downloaded += chunk.len() as u64;

            if !show_progress {
                continue;
            }
            if let Some(total) = total_size {
                eprint!(
                    "\rProgress: {} MB / {} MB",
                    downloaded / 1_000_000,
                    total / 1_000_000
                );
            } else {
                eprint!("\rProgress: {} MB", downloaded / 1_000_000);
            }
        }
        file.flush().await?;
        file.sync_all().await?;
        drop(file);
        let temp_for_validate = temp_path.clone();
        let file_label = file_path.to_string();
        tokio::task::spawn_blocking(move || {
            validate_file(&temp_for_validate, asset_kind)
                .with_context(|| format!("downloaded model failed integrity check: {file_label}"))
        })
        .await??;
        let actual_digest = sha256_finalize_hex(hasher);
        if let Some(expected) = expected_digest
            && !actual_digest.eq_ignore_ascii_case(expected)
        {
            anyhow::bail!(
                "downloaded model {file_path} SHA-256 mismatch: expected {expected}, got {actual_digest}"
            );
        }
        if show_progress {
            eprintln!();
        }
        eprintln!("Download complete: {}", file_path);

        let rename_from = temp_path.clone();
        let rename_to = target_path.clone();
        tokio::task::spawn_blocking(move || rename_replace_file(&rename_from, &rename_to))
            .await?
            .with_context(|| format!("failed to replace cached model {}", target_path.display()))?;
        let stale_marker = shard_discovery_marker_path(&target_path);
        match fs::remove_file(&stale_marker).await {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                tracing::warn!(
                    path = %stale_marker.display(),
                    error = %error,
                    "failed to clear stale shard discovery marker"
                );
            }
        }
        if let Some(expected) = expected_digest
            && pinned_digest.is_none()
        {
            let sidecar = sidecar_path.clone();
            let payload = format!("{expected}\n");
            tokio::task::spawn_blocking(move || write_file_atomic(&sidecar, payload.as_bytes()))
                .await??;
        } else if sidecar_corrupt {
            match fs::remove_file(&sidecar_path).await {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => {
                    return Err(error).with_context(|| {
                        format!(
                            "failed to remove corrupt cached SHA-256 sidecar {}",
                            sidecar_path.display()
                        )
                    });
                }
            }
        }
        Ok(())
    }
    .await;

    if let Err(e) = download_result {
        if temp_created {
            let _ = fs::remove_file(&temp_path).await;
        }
        return Err(e).context(format!(
            "Expected path: {}. Hint: check network connection or manually place model at {}",
            target_path.display(),
            target_path.display()
        ));
    }

    Ok(target_path)
}

fn validate_cached_model_file(
    path: &Path,
    asset_kind: LocalModelAssetKind,
    expected_digest: Option<&str>,
) -> Result<()> {
    validate_file(path, asset_kind)?;
    if let Some(expected) = expected_digest {
        verify_sha256(
            File::open(path)?,
            expected,
            &format!("cached model {}", path.display()),
        )?;
    }
    Ok(())
}

fn digest_sidecar_path(path: &Path) -> PathBuf {
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("model");
    path.with_file_name(format!("{file_name}.sha256"))
}

fn sha256_digest_from_response(response: &Response) -> Result<Option<String>> {
    for header_name in ["sha256", "x-linked-etag"] {
        let Some(value) = response.headers().get(header_name) else {
            continue;
        };
        let value = value
            .to_str()
            .with_context(|| format!("server returned invalid {header_name} header"))?;
        let value = value.trim().trim_matches('"');
        let value = value.strip_prefix("sha256:").unwrap_or(value);
        if value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Ok(Some(value.to_ascii_lowercase()));
        }
        if header_name == "sha256" {
            anyhow::bail!("server returned an invalid SHA-256 digest");
        }
    }
    Ok(None)
}

fn external_data_shard_name(file_path: &str, index: usize) -> String {
    format!("{file_path}_{index}")
}

fn existing_external_data_shards(base_dir: &Path, file_path: &str) -> Vec<PathBuf> {
    let mut shards = Vec::new();
    for index in 1.. {
        let path = base_dir.join(external_data_shard_name(file_path, index));
        if !path.exists() {
            break;
        }
        shards.push(path);
    }
    shards
}

fn shard_discovery_marker_path(primary_path: &Path) -> PathBuf {
    let file_name = primary_path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("model");
    primary_path.with_file_name(format!("{file_name}.shards"))
}

fn cached_shard_count_is_satisfied(primary_path: &Path) -> bool {
    let marker_path = shard_discovery_marker_path(primary_path);
    let Ok(raw) = std::fs::read_to_string(&marker_path) else {
        return false;
    };
    let Some(count) = raw
        .trim()
        .strip_prefix("count=")
        .and_then(|v| v.parse::<usize>().ok())
    else {
        return false;
    };
    let Some(base_dir) = primary_path.parent() else {
        return false;
    };
    let Some(primary_name) = primary_path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    for index in 1..=count {
        let shard = base_dir.join(external_data_shard_name(primary_name, index));
        let sidecar = digest_sidecar_path(&shard);
        let expected_digest = if sidecar.exists() {
            let Ok(raw_sidecar) = std::fs::read_to_string(&sidecar) else {
                return false;
            };
            let trimmed = raw_sidecar.trim();
            if trimmed.len() == 64 && trimmed.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(trimmed.to_ascii_lowercase())
            } else {
                return false;
            }
        } else {
            None
        };
        if validate_cached_model_file(
            &shard,
            LocalModelAssetKind::Other,
            expected_digest.as_deref(),
        )
        .is_err()
        {
            return false;
        }
    }
    true
}

async fn ensure_external_data_shards(
    repo_id: &str,
    file_path: &str,
    primary_path: &Path,
    revision: Option<&str>,
) -> Result<()> {
    let check_primary = primary_path.to_path_buf();
    let satisfied =
        tokio::task::spawn_blocking(move || cached_shard_count_is_satisfied(&check_primary))
            .await?;
    if satisfied {
        return Ok(());
    }

    let revision = revision.unwrap_or("main");
    let client = download_client()?;
    let mut discovered_shards = 0usize;
    for index in 1.. {
        let shard = external_data_shard_name(file_path, index);
        let url = format!("{}/{}/resolve/{revision}/{shard}", HUB_URL, repo_id);
        let response = client.head(&url).send().await?;
        if response.status() == StatusCode::NOT_FOUND {
            break;
        }
        response.error_for_status()?;
        ensure_model_file_with_revision(
            repo_id,
            &shard,
            LocalModelAssetKind::Other,
            Some(revision),
        )
        .await?;
        discovered_shards = index;
    }

    let marker_path = shard_discovery_marker_path(primary_path);
    let payload = format!("count={discovered_shards}\n");
    if let Err(error) =
        tokio::task::spawn_blocking(move || write_file_atomic(&marker_path, payload.as_bytes()))
            .await?
    {
        tracing::warn!(
            error = %error,
            "failed to write shard discovery marker; continuing with verified cache"
        );
    }
    Ok(())
}

fn validate_relative_model_path(value: &str, label: &str) -> Result<()> {
    let path = Path::new(value);
    if value.is_empty()
        || path
            .components()
            .any(|component| !matches!(component, Component::Normal(_)))
    {
        anyhow::bail!("{label} path must contain only relative path components: {value}");
    }
    Ok(())
}

#[cfg(test)]
mod finding_tests {
    use super::*;

    #[test]
    fn model_paths_reject_parent_and_absolute_components() {
        assert!(validate_relative_model_path("org/model", "repository").is_ok());
        assert!(validate_relative_model_path("onnx/model.onnx", "asset").is_ok());
        assert!(validate_relative_model_path("../outside", "asset").is_err());
        assert!(validate_relative_model_path("/outside", "asset").is_err());
        assert!(validate_relative_model_path("", "asset").is_err());
    }

    #[test]
    fn pinned_jina_presets_skip_external_shard_network_probing() {
        assert!(is_pinned_preset_external_data(
            EMBEDDING_REPO,
            Some(EMBEDDING_REVISION),
            EMBEDDING_ONNX_DATA_FILE,
        ));
        assert!(is_pinned_preset_external_data(
            EMBEDDING_REPO,
            Some(EMBEDDING_REVISION),
            EMBEDDING_ONNX_GPU_DATA_FILE,
        ));
        assert!(!is_pinned_preset_external_data(
            "custom/repo",
            Some("main"),
            "onnx/model.onnx_data",
        ));
    }

    #[test]
    fn cached_shard_marker_satisfies_offline_checks() {
        let temp_dir = tempfile::tempdir().unwrap();
        let primary = temp_dir.path().join("model.onnx_data");
        std::fs::write(&primary, b"primary").unwrap();
        assert!(!cached_shard_count_is_satisfied(&primary));

        write_file_atomic(&shard_discovery_marker_path(&primary), b"count=0\n").unwrap();
        assert!(cached_shard_count_is_satisfied(&primary));

        write_file_atomic(&shard_discovery_marker_path(&primary), b"count=1\n").unwrap();
        assert!(!cached_shard_count_is_satisfied(&primary));

        std::fs::write(temp_dir.path().join("model.onnx_data_1"), b"shard").unwrap();
        assert!(cached_shard_count_is_satisfied(&primary));
    }
}
