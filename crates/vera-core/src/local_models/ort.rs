//! ONNX Runtime library acquisition, provider dependency inspection,
//! and archive extraction.

use crate::config::OnnxExecutionProvider;
use anyhow::{Context, Result};
use futures::StreamExt;
use std::fs::File;
use std::io::{BufReader, Read, Seek, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::OnceLock;
use tokio::fs;
use tokio::io::AsyncWriteExt;

use super::cuda::*;
use super::*;

/// Ensure the ONNX Runtime shared library is loaded and initialized.
///
/// Accepts an optional pre-resolved library path (from `ensure_ort_library`).
/// Falls back to system library search if no path is provided.
///
/// Safe to call multiple times with the same path. A different path after
/// initialization is rejected because `ort` can load only one global runtime.
/// Failed initialization attempts are not permanently cached, so callers can
/// fall back (for example, from a GPU runtime to CPU) within the same process.
pub fn ensure_ort_runtime(lib_path: Option<&std::path::Path>) -> Result<()> {
    let requested = lib_path
        .map(|path| path.display().to_string())
        .unwrap_or_else(ort_lib_filename);
    if let Some(initialized) = ORT_INIT_LIBRARY_PATH.get() {
        validate_ort_library_path(Some(initialized), &requested)?;
        if ORT_ENV.get().is_some() {
            return Ok(());
        }
    }

    let _guard = ORT_INIT_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    if let Some(initialized) = ORT_INIT_LIBRARY_PATH.get() {
        validate_ort_library_path(Some(initialized), &requested)?;
        if ORT_ENV.get().is_some() {
            return Ok(());
        }
    }

    let builder = ::ort::init_from(&requested).map_err(|e| {
        anyhow::anyhow!(
            "ONNX Runtime shared library not found.\n\
             Run `vera setup` to auto-download it, or use API mode instead.\n\
             Original error: {e}"
        )
    })?;
    let environment = builder.build().map_err(|e| anyhow::anyhow!("{e}"))?;
    let _ = ORT_ENV.set(environment);
    let _ = ORT_INIT_LIBRARY_PATH.set(requested);
    Ok(())
}

/// Return the shared environment created by `ensure_ort_runtime`.
pub(crate) fn ort_environment() -> Result<&'static ::ort::environment::Environment> {
    ORT_ENV
        .get()
        .context("ONNX Runtime has not been initialized")
}

fn validate_ort_library_path(initialized: Option<&str>, requested: &str) -> Result<()> {
    if let Some(initialized) = initialized.filter(|path| *path != requested) {
        anyhow::bail!(
            "ONNX Runtime is already initialized with `{initialized}`, but `{requested}` was requested; one process cannot load both libraries"
        );
    }
    Ok(())
}

static ORT_INIT_LIBRARY_PATH: OnceLock<String> = OnceLock::new();

/// Return whether ONNX Runtime has already been initialized successfully.
pub(crate) fn ort_runtime_initialized() -> bool {
    ORT_ENV.get().is_some()
}

#[cfg(test)]
mod tests {
    use super::validate_ort_library_path;

    #[test]
    fn rejects_cpu_after_gpu_runtime_initialization() {
        let error = validate_ort_library_path(
            Some("/vera/lib/libonnxruntime-cuda.so"),
            "/vera/lib/libonnxruntime-cpu.so",
        )
        .expect_err("different runtime paths must be rejected");
        let message = error.to_string();
        assert!(message.contains("libonnxruntime-cuda.so"));
        assert!(message.contains("libonnxruntime-cpu.so"));
    }

    #[test]
    fn rejects_gpu_after_cpu_runtime_initialization() {
        let error = validate_ort_library_path(
            Some("/vera/lib/libonnxruntime-cpu.so"),
            "/vera/lib/libonnxruntime-cuda.so",
        )
        .expect_err("different runtime paths must be rejected");
        let message = error.to_string();
        assert!(message.contains("libonnxruntime-cpu.so"));
        assert!(message.contains("libonnxruntime-cuda.so"));
    }

    #[test]
    fn extracts_only_wheel_shared_libraries() {
        use std::io::Write;

        let mut writer = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        for (name, body) in [
            ("onnxruntime/capi/libonnxruntime.so.1.22.0", "lib"),
            ("onnxruntime/capi/__init__.py", "py"),
            ("other/libskip.so", "skip"),
        ] {
            writer
                .start_file(name, zip::write::SimpleFileOptions::default())
                .unwrap();
            writer.write_all(body.as_bytes()).unwrap();
        }
        let wheel = writer.finish().unwrap().into_inner();
        let dir = tempfile::tempdir().unwrap();

        super::extract_wheel_libs(&wheel, dir.path()).unwrap();

        let lib = dir.path().join("libonnxruntime.so");
        assert_eq!(std::fs::read_to_string(lib).unwrap(), "lib");
        assert!(!dir.path().join("__init__.py").exists());
        assert!(!dir.path().join("libskip.so").exists());
    }

    #[test]
    fn accepts_repeated_initialization_with_same_path() {
        validate_ort_library_path(
            Some("/vera/lib/libonnxruntime.so"),
            "/vera/lib/libonnxruntime.so",
        )
        .expect("same runtime path should be accepted");
    }
}

/// Returns the pip package name for EPs that require pip-based installation, or None
/// for EPs that have pre-built GitHub release archives.
#[cfg(target_os = "linux")]
pub(super) fn pip_package_for_ep(ep: OnnxExecutionProvider) -> Option<&'static str> {
    match ep {
        OnnxExecutionProvider::OpenVino => Some("onnxruntime-openvino"),
        OnnxExecutionProvider::Rocm => Some("onnxruntime-rocm"),
        _ => None,
    }
}

/// File inside a virtual environment that Vera created, so uninstall can tell
/// it from one that was already there.
pub const MANAGED_VENV_MARKER: &str = ".created-by-vera";

/// Try installing ORT via pip into a managed venv under `~/.vera/venv/`.
/// Returns the lib directory where .so files were copied on success.
#[cfg(target_os = "linux")]
pub(super) async fn try_pip_install_ort(
    ep: OnnxExecutionProvider,
    lib_dir: &std::path::Path,
) -> Result<()> {
    let pkg = pip_package_for_ep(ep).context("not a pip-based EP")?;
    let vera_home = vera_home_dir()?;
    fs::create_dir_all(&vera_home).await?;
    let _venv_lock = acquire_lock_file(&vera_home.join(".venv.install.lock")).await?;
    let venv_dir = vera_home.join("venv");

    // Find python3
    let python = find_python3()
        .context("python3 not found. Install Python 3.11+ to enable automatic ORT installation.")?;

    eprintln!("Installing {pkg} via pip (this may take a minute)...");

    // Create venv if it doesn't exist
    if !venv_dir.join("bin").join("python3").exists() {
        eprintln!(
            "  Creating virtual environment at {}...",
            venv_dir.display()
        );
        let status = tokio::process::Command::new(&python)
            .args(["-m", "venv", &venv_dir.to_string_lossy()])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped())
            .status()
            .await
            .context("failed to create venv")?;
        if !status.success() {
            anyhow::bail!(
                "failed to create virtual environment at {}",
                venv_dir.display()
            );
        }
        fs::write(venv_dir.join(MANAGED_VENV_MARKER), "").await?;
    }

    let venv_pip = venv_dir.join("bin").join("pip");
    let venv_python = venv_dir.join("bin").join("python3");

    // Upgrade pip quietly, then install the package
    let _ = tokio::process::Command::new(&venv_python)
        .args(["-m", "pip", "install", "--upgrade", "pip"])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .await;

    eprintln!("  Running: pip install {pkg}");
    let output = tokio::process::Command::new(&venv_pip)
        .args(["install", pkg])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .output()
        .await
        .context("failed to run pip install")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        anyhow::bail!("pip install {pkg} failed:\n{stderr}");
    }

    // Find and copy .so files from the installed package
    let site_packages = find_site_packages(&venv_dir)?;
    let capi_dir = site_packages.join("onnxruntime").join("capi");
    if !capi_dir.exists() {
        anyhow::bail!(
            "pip install succeeded but onnxruntime/capi/ not found in {}",
            site_packages.display()
        );
    }

    copy_so_files_from_dir(&capi_dir, lib_dir).await?;
    Ok(())
}

/// Try downloading a wheel directly from PyPI and extracting .so files.
#[cfg(target_os = "linux")]
pub(super) async fn try_wheel_download_ort(
    ep: OnnxExecutionProvider,
    lib_dir: &std::path::Path,
) -> Result<String> {
    let pkg = pip_package_for_ep(ep).context("not a pip-based EP")?;
    if !cfg!(target_arch = "x86_64") {
        anyhow::bail!(
            "direct PyPI wheel fallback for {pkg} is only supported on Linux x86_64; install it manually"
        );
    }
    let pypi_name = pkg.replace('-', "_");

    eprintln!("Trying direct wheel download from PyPI...");

    let client = download_client()?;

    // Query PyPI JSON API for the latest version's wheel URLs
    let api_url = format!("https://pypi.org/pypi/{pkg}/json");
    let resp = client
        .get(&api_url)
        .send()
        .await?
        .error_for_status()
        .context("failed to query PyPI")?;
    let body: serde_json::Value = resp.json().await?;

    // Find a manylinux x86_64 wheel with a valid SHA-256 digest
    let urls = body["urls"]
        .as_array()
        .context("unexpected PyPI response format")?;
    let (wheel_url, expected_sha256) = urls
        .iter()
        .filter_map(|entry| {
            let filename = entry["filename"].as_str()?;
            if !(filename.contains("linux") && filename.contains("x86_64")) {
                return None;
            }
            let url = entry["url"].as_str()?;
            let digest = entry["digests"]["sha256"].as_str()?;
            if digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit()) {
                Some((url.to_string(), digest.to_ascii_lowercase()))
            } else {
                None
            }
        })
        .next()
        .context("no compatible Linux x86_64 wheel with SHA-256 digest found on PyPI")?;

    let version = body["info"]["version"].as_str().unwrap_or("unknown");
    eprintln!("  Downloading {pypi_name} v{version} wheel...");
    eprintln!("  {wheel_url}");

    let (temp_file, actual_sha256) =
        download_to_temp_file_with_sha256(client, &wheel_url, lib_dir, "PyPI wheel").await?;
    if !actual_sha256.eq_ignore_ascii_case(&expected_sha256) {
        let _ = fs::remove_file(&temp_file).await;
        anyhow::bail!(
            "PyPI wheel SHA-256 mismatch for {pkg}: expected {expected_sha256}, got {actual_sha256}"
        );
    }

    // Wheels are zip files; extract .so files from onnxruntime/capi/
    let lib_dir_owned = lib_dir.to_path_buf();
    let temp_for_extract = temp_file.clone();
    let extract_result = tokio::task::spawn_blocking(move || {
        let file = File::open(&temp_for_extract)?;
        extract_wheel_libs_reader(file, &lib_dir_owned)
    })
    .await?;
    let _ = fs::remove_file(&temp_file).await;
    extract_result?;

    Ok(actual_sha256)
}

/// Validate a zip entry's enclosed path and extract its single normal filename component.
fn safe_zip_entry_path(entry: &zip::read::ZipFile<'_, impl Read>) -> Option<(PathBuf, String)> {
    if !entry.is_file() || entry.is_symlink() {
        return None;
    }
    let enclosed = entry.enclosed_name()?;
    let file_name = enclosed.file_name()?.to_str()?.to_string();
    let mut components = Path::new(&file_name).components();
    match (components.next(), components.next()) {
        (Some(Component::Normal(_)), None) if !file_name.contains('\\') => {
            Some((enclosed, file_name))
        }
        _ => None,
    }
}

/// Extract all shared libraries from `onnxruntime/capi/` inside a wheel (zip).
#[cfg(any(target_os = "linux", test))]
pub(super) fn extract_wheel_libs_reader<R: Read + Seek>(
    reader: R,
    dest_dir: &std::path::Path,
) -> Result<()> {
    let mut archive = zip::ZipArchive::new(reader)?;
    let mut extracted = 0usize;

    for i in 0..archive.len() {
        let mut entry = archive.by_index(i)?;
        let Some((enclosed, filename)) = safe_zip_entry_path(&entry) else {
            continue;
        };
        let normalized = enclosed.to_string_lossy().replace('\\', "/");
        if !normalized.starts_with("onnxruntime/capi/") || !filename.contains(".so") {
            continue;
        }
        let local_name = strip_so_version(&filename);
        let dest = dest_dir.join(&local_name);
        write_lib_file(&mut entry, &dest)?;
        create_versioned_symlink(dest_dir, &filename, &local_name);
        extracted += 1;
    }

    if extracted == 0 {
        anyhow::bail!("no shared libraries found in wheel");
    }
    eprintln!("  Extracted {extracted} libraries from wheel");
    Ok(())
}

#[cfg(test)]
pub(super) fn extract_wheel_libs(data: &[u8], dest_dir: &std::path::Path) -> Result<()> {
    extract_wheel_libs_reader(std::io::Cursor::new(data), dest_dir)
}

/// Find a working python3 binary.
#[cfg(target_os = "linux")]
pub(super) fn find_python3() -> Option<String> {
    for name in ["python3", "python"] {
        if std::process::Command::new(name)
            .arg("--version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
        {
            return Some(name.to_string());
        }
    }
    None
}

/// Find the site-packages directory inside a venv.
#[cfg(target_os = "linux")]
pub(super) fn find_site_packages(venv_dir: &std::path::Path) -> Result<PathBuf> {
    let lib_dir = venv_dir.join("lib");
    if !lib_dir.exists() {
        anyhow::bail!("venv lib directory not found");
    }
    for entry in std::fs::read_dir(&lib_dir)? {
        let entry = entry?;
        let sp = entry.path().join("site-packages");
        if sp.exists() {
            return Ok(sp);
        }
    }
    anyhow::bail!("site-packages not found in venv")
}

/// Copy all regular .so files from a directory to the target lib directory atomically.
#[cfg(target_os = "linux")]
pub(super) async fn copy_so_files_from_dir(
    src_dir: &std::path::Path,
    dest_dir: &std::path::Path,
) -> Result<()> {
    let src = src_dir.to_path_buf();
    let dst = dest_dir.to_path_buf();
    tokio::task::spawn_blocking(move || -> Result<()> {
        let mut extracted = 0usize;
        for entry in std::fs::read_dir(&src)? {
            let entry = entry?;
            let file_type = entry.file_type()?;
            if !file_type.is_file() {
                continue;
            }
            let path = entry.path();
            let filename = path.file_name().and_then(|f| f.to_str()).unwrap_or("");
            if !filename.contains(".so") {
                continue;
            }
            let local_name = strip_so_version(filename);
            let dest = dst.join(&local_name);
            let mut input = File::open(&path)?;
            write_lib_file(&mut input, &dest)?;
            create_versioned_symlink(&dst, filename, &local_name);
            extracted += 1;
        }
        if extracted == 0 {
            anyhow::bail!("no .so files found in {}", src.display());
        }
        eprintln!("  Copied {extracted} libraries from pip package");
        Ok(())
    })
    .await?
}

async fn download_to_temp_file_with_sha256(
    client: &reqwest::Client,
    url: &str,
    dir: &Path,
    label: &str,
) -> Result<(PathBuf, String)> {
    let res = client
        .get(url)
        .send()
        .await
        .and_then(reqwest::Response::error_for_status)
        .with_context(|| {
            format!(
                "Could not download {label}. To use a trusted local ONNX Runtime, set ORT_DYLIB_PATH to the library file (see docs/manual-install.md)."
            )
        })?;
    let attempt = MODEL_DOWNLOAD_ATTEMPT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let temp_path = dir.join(format!(
        ".ort-download.{}.{}.tmp",
        std::process::id(),
        attempt
    ));
    let mut temp_created = false;
    let stream_result: Result<String> = async {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp_path)
            .await?;
        temp_created = true;
        let mut hasher = Sha256::new();
        let mut stream = res.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.with_context(|| format!("failed while streaming {label}"))?;
            hasher.update(&chunk);
            file.write_all(&chunk).await?;
        }
        file.flush().await?;
        file.sync_all().await?;
        Ok(sha256_finalize_hex(hasher))
    }
    .await;
    match stream_result {
        Ok(digest) => Ok((temp_path, digest)),
        Err(error) => {
            if temp_created {
                let _ = fs::remove_file(&temp_path).await;
            }
            Err(error)
        }
    }
}

async fn acquire_lock_file(lock_path: &Path) -> Result<File> {
    let lock_path = lock_path.to_path_buf();
    if let Some(parent) = lock_path.parent() {
        fs::create_dir_all(parent).await?;
    }
    tokio::task::spawn_blocking(move || -> Result<File> {
        let file = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)
            .with_context(|| format!("failed to open ORT install lock {}", lock_path.display()))?;
        file.lock()
            .with_context(|| format!("failed to lock {}", lock_path.display()))?;
        Ok(file)
    })
    .await?
}

fn ort_install_lock_path(lib_dir: &Path) -> PathBuf {
    let dir_name = lib_dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("ort");
    match lib_dir.parent() {
        Some(parent) => parent.join(format!(".{dir_name}.install.lock")),
        None => lib_dir.join(".ort-install.lock"),
    }
}

async fn acquire_ort_install_lock(lib_dir: &Path) -> Result<File> {
    acquire_lock_file(&ort_install_lock_path(lib_dir)).await
}

async fn write_ort_marker(
    marker_path: &Path,
    target_path: &Path,
    archive_digest: Option<&str>,
) -> Result<()> {
    let marker = marker_path.to_path_buf();
    let target = target_path.to_path_buf();
    let archive = archive_digest.map(str::to_string);
    tokio::task::spawn_blocking(move || -> Result<()> {
        let library_digest = sha256_hex(File::open(&target)?)?;
        let payload = match archive {
            Some(expected) => format!("archive={expected}\nlibrary={library_digest}\n"),
            None => format!("library={library_digest}\n"),
        };
        write_file_atomic(&marker, payload.as_bytes())
    })
    .await?
}

/// Ensure the ONNX Runtime shared library is available locally.
///
/// Returns the path to the library. Downloads it automatically if needed.
/// Respects `ORT_DYLIB_PATH` — if set, skips auto-download.
/// GPU execution providers download a different (larger) ORT build.
///
/// For OpenVINO and ROCm (no pre-built GitHub archives), tries in order:
/// 1. `pip install` into a managed venv at `~/.vera/venv/`
/// 2. Direct wheel download from PyPI
/// 3. Bail with manual instructions
pub async fn ensure_ort_library_for_ep(ep: OnnxExecutionProvider) -> Result<PathBuf> {
    if ort_dylib_path_from_env().is_some() {
        return ensure_ort_library_for_ep_with_cuda_major(ep, None).await;
    }

    let detected_cuda_major = match ep {
        OnnxExecutionProvider::Cuda => {
            tokio::task::spawn_blocking(move || detected_cuda_major_for_ep(ep)).await?
        }
        _ => None,
    };

    ensure_ort_library_for_ep_with_cuda_major(ep, detected_cuda_major).await
}

struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

pub(super) async fn ensure_ort_library_for_ep_with_cuda_major(
    ep: OnnxExecutionProvider,
    detected_cuda_major: Option<u32>,
) -> Result<PathBuf> {
    ensure_ort_library_for_ep_inner(ep, detected_cuda_major, None, None).await
}

async fn ensure_ort_library_for_ep_inner(
    ep: OnnxExecutionProvider,
    detected_cuda_major: Option<u32>,
    preferred_target_path: Option<PathBuf>,
    held_lock: Option<std::sync::Arc<File>>,
) -> Result<PathBuf> {
    let target_path = match preferred_target_path {
        Some(path) => path,
        None => ort_library_path_for_ep_with_cuda_major(ep, detected_cuda_major)?,
    };
    if ort_dylib_path_from_env().is_some() {
        return Ok(target_path);
    }

    let lib_dir = target_path
        .parent()
        .context("failed to determine ONNX Runtime directory")?
        .to_path_buf();
    fs::create_dir_all(&lib_dir).await?;
    let marker_path = ort_digest_marker_path(&target_path);

    // OpenVINO and ROCm: pip-based install with fallback chain
    #[cfg(target_os = "linux")]
    if pip_package_for_ep(ep).is_some() {
        if target_path.exists() && marker_library_matches(&marker_path, &target_path).await {
            return Ok(target_path);
        }
        let _lock = match held_lock {
            Some(lock) => lock,
            None => std::sync::Arc::new(acquire_ort_install_lock(&lib_dir).await?),
        };
        if target_path.exists() && marker_library_matches(&marker_path, &target_path).await {
            return Ok(target_path);
        }
        return ensure_ort_via_pip_chain(ep, &lib_dir, &target_path).await;
    }

    // DirectML: distributed via NuGet, not GitHub release archives.
    #[cfg(target_os = "windows")]
    if matches!(ep, OnnxExecutionProvider::DirectMl) {
        let package_name = format!("microsoft.ml.onnxruntime.directml.{ORT_VERSION}.nupkg");
        let expected = expected_ort_archive_sha256(&package_name).with_context(|| {
            format!("no pinned checksum for DirectML NuGet package {package_name}")
        })?;
        if target_path.exists() && marker_matches(&marker_path, &target_path, expected).await {
            return Ok(target_path);
        }
        let _lock = match held_lock {
            Some(lock) => lock,
            None => std::sync::Arc::new(acquire_ort_install_lock(&lib_dir).await?),
        };
        if target_path.exists() && marker_matches(&marker_path, &target_path, expected).await {
            return Ok(target_path);
        }
        return ensure_ort_via_nuget_directml(&lib_dir, &target_path, expected).await;
    }

    // Standard path: download from GitHub releases
    let (ext, archive_name, lib_path_in_archive, local_lib_name, ort_version) =
        ort_platform_info_with_cuda_major(ep, detected_cuda_major)?;
    let is_gpu = ep != OnnxExecutionProvider::Cpu;
    let archive_filename = format!("{archive_name}.{ext}");
    let expected = expected_ort_archive_sha256(&archive_filename).with_context(|| {
        format!("no pinned checksum for ONNX Runtime archive {archive_filename}")
    })?;
    if target_path.exists() && marker_matches(&marker_path, &target_path, expected).await {
        return Ok(target_path);
    }

    let lock = match held_lock {
        Some(lock) => lock,
        None => std::sync::Arc::new(acquire_ort_install_lock(&lib_dir).await?),
    };
    if target_path.exists() && marker_matches(&marker_path, &target_path, expected).await {
        return Ok(target_path);
    }

    let url = format!(
        "https://github.com/microsoft/onnxruntime/releases/download/v{ort_version}/{archive_filename}"
    );

    eprintln!("Downloading ONNX Runtime v{ort_version} ({ep})...");
    eprintln!("  {url}");

    let client = download_client()?;
    let (temp_archive, actual_sha256) =
        download_to_temp_file_with_sha256(client, &url, &lib_dir, &archive_filename).await?;
    let mut temp_guard = TempFileGuard::new(temp_archive.clone());
    if !actual_sha256.eq_ignore_ascii_case(expected) {
        anyhow::bail!(
            "ONNX Runtime archive {archive_name} SHA-256 mismatch: expected {expected}, got {actual_sha256}"
        );
    }

    let lib_dir_clone = lib_dir.clone();
    let lib_path_in_archive_clone = lib_path_in_archive.clone();
    let archive_for_extract = temp_archive.clone();
    let lock_for_extract = std::sync::Arc::clone(&lock);

    let primary_name = target_path
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::to_string);
    let extract_result = tokio::task::spawn_blocking(move || -> Result<()> {
        let _held_lock = lock_for_extract;
        if ext == "tgz" {
            if is_gpu {
                extract_tgz_all_libs_file(&archive_for_extract, &lib_dir_clone)
            } else {
                extract_tgz_single_file(
                    &archive_for_extract,
                    &lib_path_in_archive_clone,
                    &lib_dir_clone.join(local_lib_name),
                )
            }
        } else if is_gpu {
            let file = File::open(&archive_for_extract)?;
            extract_zip_all_libs_reader(file, &lib_dir_clone)
        } else {
            let file = File::open(&archive_for_extract)?;
            extract_zip_reader(
                file,
                &lib_path_in_archive_clone,
                &lib_dir_clone.join(local_lib_name),
            )
        }?;
        if let Some(name) = primary_name
            && !lib_dir_clone.join(&name).is_file()
        {
            anyhow::bail!("ONNX Runtime archive did not extract expected library {name}");
        }
        Ok(())
    })
    .await?;
    let _ = fs::remove_file(&temp_archive).await;
    temp_guard.disarm();

    if let Err(e) = extract_result {
        return Err(e).context("Failed to extract ONNX Runtime from archive");
    }

    write_ort_marker(&marker_path, &target_path, Some(expected)).await?;

    eprintln!(
        "ONNX Runtime v{ort_version} installed to {}",
        lib_dir.display()
    );
    Ok(target_path)
}

fn ort_digest_marker_path(path: &Path) -> PathBuf {
    path.with_file_name(format!(
        "{}.sha256",
        path.file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("ort")
    ))
}

async fn marker_matches(path: &Path, target: &Path, expected: &str) -> bool {
    let marker_path = path.to_path_buf();
    let target_path = target.to_path_buf();
    let expected = expected.to_string();
    tokio::task::spawn_blocking(move || {
        let Ok(marker) = std::fs::read_to_string(&marker_path) else {
            return false;
        };
        let mut archive = None;
        let mut library = None;
        for line in marker.lines() {
            if let Some(value) = line.strip_prefix("archive=") {
                archive = Some(value);
            } else if let Some(value) = line.strip_prefix("library=") {
                library = Some(value);
            }
        }
        let Some(library) = library else {
            return false;
        };
        let library_matches = File::open(&target_path)
            .ok()
            .and_then(|file| sha256_hex(file).ok())
            .is_some_and(|actual| actual.eq_ignore_ascii_case(library));
        archive.is_some_and(|value| value.eq_ignore_ascii_case(&expected)) && library_matches
    })
    .await
    .unwrap_or(false)
}

#[cfg(target_os = "linux")]
async fn marker_library_matches(path: &Path, target: &Path) -> bool {
    let marker_path = path.to_path_buf();
    let target_path = target.to_path_buf();
    tokio::task::spawn_blocking(move || {
        let Ok(marker) = std::fs::read_to_string(&marker_path) else {
            return false;
        };
        let Some(library) = marker
            .lines()
            .find_map(|line| line.strip_prefix("library="))
        else {
            return false;
        };
        File::open(&target_path)
            .ok()
            .and_then(|file| sha256_hex(file).ok())
            .is_some_and(|actual| actual.eq_ignore_ascii_case(library))
    })
    .await
    .unwrap_or(false)
}

/// Re-fetch the ONNX Runtime library for the selected execution provider.
///
/// `vera setup` and `vera repair` call this for CUDA so switching between CUDA
/// toolkits refreshes the downloaded ORT build instead of reusing a stale one.
pub async fn refresh_ort_library_for_ep(ep: OnnxExecutionProvider) -> Result<PathBuf> {
    if let Some(path) = ort_dylib_path_from_env() {
        return Ok(path);
    }

    let detected_cuda_major = match ep {
        OnnxExecutionProvider::Cuda => {
            tokio::task::spawn_blocking(move || detected_cuda_major_for_ep(ep)).await?
        }
        _ => None,
    };
    let target_path = preferred_ort_library_path_for_ep_with_cuda_major(ep, detected_cuda_major)?;
    let lib_dir = target_path
        .parent()
        .context("failed to determine ONNX Runtime directory")?
        .to_path_buf();
    let lock = std::sync::Arc::new(acquire_ort_install_lock(&lib_dir).await?);
    if ep == OnnxExecutionProvider::Cpu {
        if target_path.exists() {
            fs::remove_file(&target_path).await.with_context(|| {
                format!(
                    "failed to remove stale ONNX Runtime at {}",
                    target_path.display()
                )
            })?;
        }
    } else if lib_dir.exists() {
        fs::remove_dir_all(&lib_dir).await.with_context(|| {
            format!(
                "failed to remove stale ONNX Runtime directory {}",
                lib_dir.display()
            )
        })?;
    }

    ensure_ort_library_for_ep_inner(ep, detected_cuda_major, Some(target_path), Some(lock)).await
}

/// Download ONNX Runtime DirectML from NuGet.
///
/// DirectML builds are not published as GitHub release archives; they are only
/// distributed via NuGet. The `.nupkg` is a zip containing DLLs at
/// `runtimes/win-x64/native/`.
#[cfg(target_os = "windows")]
pub(super) async fn ensure_ort_via_nuget_directml(
    lib_dir: &std::path::Path,
    target_path: &std::path::Path,
    expected_sha256: &str,
) -> Result<PathBuf> {
    let nuget_url = format!(
        "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/{ORT_VERSION}/microsoft.ml.onnxruntime.directml.{ORT_VERSION}.nupkg"
    );

    eprintln!("Downloading ONNX Runtime v{ORT_VERSION} (directml) from NuGet...");
    eprintln!("  {nuget_url}");

    let client = download_client()?;
    let (temp_nupkg, actual_sha256) =
        download_to_temp_file_with_sha256(client, &nuget_url, lib_dir, "DirectML NuGet package")
            .await?;
    if !actual_sha256.eq_ignore_ascii_case(expected_sha256) {
        let _ = fs::remove_file(&temp_nupkg).await;
        anyhow::bail!(
            "DirectML NuGet package SHA-256 mismatch: expected {expected_sha256}, got {actual_sha256}"
        );
    }

    let primary_name = target_path
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::to_string);
    let lib_dir_owned = lib_dir.to_path_buf();
    let temp_for_extract = temp_nupkg.clone();
    let extract_result = tokio::task::spawn_blocking(move || -> Result<()> {
        let file = File::open(&temp_for_extract)?;
        extract_nuget_native_dlls_reader(file, "runtimes/win-x64/native/", &lib_dir_owned)?;
        if let Some(name) = primary_name
            && !lib_dir_owned.join(&name).is_file()
        {
            anyhow::bail!("DirectML NuGet package did not extract expected library {name}");
        }
        Ok(())
    })
    .await?;
    let _ = fs::remove_file(&temp_nupkg).await;
    extract_result?;

    let marker_path = ort_digest_marker_path(target_path);
    write_ort_marker(&marker_path, target_path, Some(expected_sha256)).await?;

    eprintln!(
        "ONNX Runtime v{ORT_VERSION} (directml) installed to {}",
        lib_dir.display()
    );
    Ok(target_path.to_path_buf())
}

/// Extract native DLLs from a NuGet package (zip) at the given prefix.
#[cfg(any(target_os = "windows", test))]
pub(super) fn extract_nuget_native_dlls_reader<R: Read + Seek>(
    reader: R,
    prefix: &str,
    dest_dir: &std::path::Path,
) -> Result<()> {
    let mut archive = zip::ZipArchive::new(reader)?;
    let mut extracted = 0usize;

    for i in 0..archive.len() {
        let mut entry = archive.by_index(i)?;
        let Some((enclosed, filename)) = safe_zip_entry_path(&entry) else {
            continue;
        };
        let normalized = enclosed.to_string_lossy().replace('\\', "/");
        if !normalized.starts_with(prefix) {
            continue;
        }
        let Some(relative) = normalized.strip_prefix(prefix) else {
            continue;
        };
        // Only direct children of `prefix` ending in .dll (no nested paths or traversal).
        if relative != filename
            || !Path::new(&filename)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("dll"))
        {
            continue;
        }
        let dest = dest_dir.join(&filename);
        write_lib_file(&mut entry, &dest)?;
        extracted += 1;
    }

    if extracted == 0 {
        anyhow::bail!("no DLLs found in NuGet package at {prefix}");
    }
    eprintln!("  Extracted {extracted} libraries from NuGet package");
    Ok(())
}

#[cfg(test)]
pub(super) fn extract_nuget_native_dlls(
    data: &[u8],
    prefix: &str,
    dest_dir: &std::path::Path,
) -> Result<()> {
    extract_nuget_native_dlls_reader(std::io::Cursor::new(data), prefix, dest_dir)
}

/// Pip-based fallback chain for OpenVINO and ROCm.
#[cfg(target_os = "linux")]
pub(super) async fn ensure_ort_via_pip_chain(
    ep: OnnxExecutionProvider,
    lib_dir: &std::path::Path,
    target_path: &std::path::Path,
) -> Result<PathBuf> {
    let pkg = pip_package_for_ep(ep).unwrap();
    let marker_path = ort_digest_marker_path(target_path);

    // Option 1: pip install into managed venv
    match try_pip_install_ort(ep, lib_dir).await {
        Ok(()) => {
            write_ort_marker(&marker_path, target_path, None).await?;
            eprintln!(
                "ONNX Runtime ({ep}) installed via pip to {}",
                lib_dir.display()
            );
            return Ok(target_path.to_path_buf());
        }
        Err(e) => {
            tracing::warn!("pip install failed, trying direct wheel download: {e:#}");
            eprintln!("  pip install failed, trying direct wheel download...");
        }
    }

    // Option 2: download wheel directly from PyPI
    match try_wheel_download_ort(ep, lib_dir).await {
        Ok(wheel_sha256) => {
            write_ort_marker(&marker_path, target_path, Some(&wheel_sha256)).await?;
            eprintln!(
                "ONNX Runtime ({ep}) installed via wheel to {}",
                lib_dir.display()
            );
            return Ok(target_path.to_path_buf());
        }
        Err(e) => {
            tracing::warn!("wheel download failed: {e:#}");
            eprintln!("  Wheel download also failed.");
        }
    }

    // Option 3: bail with manual instructions
    anyhow::bail!(
        "Could not automatically install ONNX Runtime with {ep} support.\n\
         Install manually:\n\
         \n\
         1. pip install {pkg}\n\
         2. Locate libonnxruntime.so inside the installed package:\n\
            python3 -c \"import onnxruntime; import os; print(os.path.join(os.path.dirname(onnxruntime.__file__), 'capi'))\"\n\
         3. Set ORT_DYLIB_PATH to the full path of libonnxruntime.so\n\
         4. Run `vera setup` again"
    )
}

pub fn ort_library_path_for_ep(ep: OnnxExecutionProvider) -> Result<PathBuf> {
    if let Some(path) = ort_dylib_path_from_env() {
        return Ok(path);
    }

    let detected_cuda_major = match ep {
        OnnxExecutionProvider::Cuda => detected_cuda_major_for_ep(ep),
        _ => None,
    };

    ort_library_path_for_ep_with_cuda_major(ep, detected_cuda_major)
}

pub(super) fn preferred_ort_library_path_for_ep_in_home(
    vera_home: &Path,
    ep: OnnxExecutionProvider,
    detected_cuda_major: Option<u32>,
) -> PathBuf {
    let lib_dir = match ep {
        OnnxExecutionProvider::Cpu => vera_home.join("lib"),
        OnnxExecutionProvider::Cuda => vera_home
            .join("lib")
            .join(cuda_ort_cache_dir_name(detected_cuda_major)),
        _ => vera_home.join("lib").join(ep.to_string()),
    };

    lib_dir.join(platform_ort_lib_name())
}

pub(super) fn cached_ort_library_path_for_ep_in_home(
    vera_home: &Path,
    ep: OnnxExecutionProvider,
    detected_cuda_major: Option<u32>,
) -> PathBuf {
    let preferred_path =
        preferred_ort_library_path_for_ep_in_home(vera_home, ep, detected_cuda_major);
    if matches!(ep, OnnxExecutionProvider::Cuda)
        && detected_cuda_major.is_none()
        && !preferred_path.exists()
    {
        let cuda13_path =
            preferred_ort_library_path_for_ep_in_home(vera_home, ep, Some(CUDA_13_ORT_MIN_MAJOR));
        if cuda13_path.exists() {
            return cuda13_path;
        }
    }
    preferred_path
}

pub(super) fn preferred_ort_library_path_for_ep_with_cuda_major(
    ep: OnnxExecutionProvider,
    detected_cuda_major: Option<u32>,
) -> Result<PathBuf> {
    if let Some(path) = ort_dylib_path_from_env() {
        return Ok(path);
    }

    let vera_home = vera_home_dir()?;
    Ok(preferred_ort_library_path_for_ep_in_home(
        &vera_home,
        ep,
        detected_cuda_major,
    ))
}

pub(super) fn ort_library_path_for_ep_with_cuda_major(
    ep: OnnxExecutionProvider,
    detected_cuda_major: Option<u32>,
) -> Result<PathBuf> {
    if let Some(path) = ort_dylib_path_from_env() {
        return Ok(path);
    }

    let vera_home = vera_home_dir()?;
    Ok(cached_ort_library_path_for_ep_in_home(
        &vera_home,
        ep,
        detected_cuda_major,
    ))
}

pub fn ensure_provider_dependencies(
    ep: OnnxExecutionProvider,
    runtime_path: &std::path::Path,
) -> Result<()> {
    // CPU mode only needs the core runtime library; skip provider dependency checks.
    if matches!(ep, OnnxExecutionProvider::Cpu) {
        return Ok(());
    }

    let Some(status) = inspect_provider_dependencies(ep, runtime_path)? else {
        return Ok(());
    };

    let mut missing_libraries = status.missing_libraries;
    missing_libraries.sort();
    missing_libraries.dedup();

    if missing_libraries.is_empty() {
        return Ok(());
    }

    let backend_name = match ep {
        OnnxExecutionProvider::Cpu => "CPU",
        OnnxExecutionProvider::Cuda => "CUDA",
        OnnxExecutionProvider::Rocm => "ROCm",
        OnnxExecutionProvider::DirectMl => "DirectML",
        OnnxExecutionProvider::CoreMl => "CoreML",
        OnnxExecutionProvider::OpenVino => "OpenVINO",
    };

    let mut message =
        format!("{backend_name} backend selected, but required libraries are missing:\n");
    for library in &missing_libraries {
        message.push_str(&format!("  {library}\n"));
    }
    if let Some(hint) = dependency_hint(ep) {
        message.push_str(&hint);
        message.push('\n');
    }
    message.push_str("Run `vera doctor --probe` for details.");
    anyhow::bail!("{}", message.trim_end());
}

pub fn inspect_provider_dependencies(
    ep: OnnxExecutionProvider,
    runtime_path: &std::path::Path,
) -> Result<Option<SharedLibraryDependencyStatus>> {
    Ok(inspect_shared_library_deps_impl(runtime_path, Some(ep))?
        .map(|status| required_dependency_status(ep, status)))
}

pub(super) fn required_dependency_status(
    ep: OnnxExecutionProvider,
    mut status: SharedLibraryDependencyStatus,
) -> SharedLibraryDependencyStatus {
    if matches!(ep, OnnxExecutionProvider::Cuda) {
        // CUDA ORT archives also ship a TensorRT provider. TensorRT is optional
        // for Vera's CUDA path, so missing TensorRT libraries must not make the
        // CUDA backend look broken.
        status
            .missing_details
            .retain(|detail| !detail.starts_with("libonnxruntime_providers_tensorrt"));
        status.missing_libraries = status
            .missing_details
            .iter()
            .filter_map(|detail| detail.split(": ").nth(1))
            .map(str::to_string)
            .collect();
        status.missing_libraries.sort();
        status.missing_libraries.dedup();
    }
    status
}

#[cfg(target_os = "linux")]
pub(super) fn inspect_shared_library_deps_impl(
    runtime_path: &std::path::Path,
    _ep: Option<OnnxExecutionProvider>,
) -> Result<Option<SharedLibraryDependencyStatus>> {
    if !runtime_path.exists() {
        return Ok(None);
    }

    if !command_exists("ldd", &["--version"]) {
        return Ok(None);
    }

    let inspected_files = collect_runtime_libraries(runtime_path, ".so");

    let mut missing_details = Vec::new();
    let mut missing_libraries = Vec::new();

    for inspected in &inspected_files {
        let output = std::process::Command::new("ldd")
            .arg(inspected)
            .output()
            .with_context(|| format!("failed to run `ldd` on {}", inspected.display()))?;
        let text = format!(
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let file_name = inspected
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("unknown");
        for line in text.lines().filter(|line| line.contains("not found")) {
            let library = line.split("=>").next().unwrap_or(line).trim().to_string();
            missing_details.push(format!("{file_name}: {library}"));
            missing_libraries.push(library);
        }
    }

    missing_details.sort();
    missing_details.dedup();
    missing_libraries.sort();
    missing_libraries.dedup();

    Ok(Some(SharedLibraryDependencyStatus {
        inspected_files,
        missing_details,
        missing_libraries,
    }))
}

#[cfg(target_os = "macos")]
pub(super) fn inspect_shared_library_deps_impl(
    runtime_path: &std::path::Path,
    _ep: Option<OnnxExecutionProvider>,
) -> Result<Option<SharedLibraryDependencyStatus>> {
    if !runtime_path.exists() {
        return Ok(None);
    }

    if !command_exists("otool", &["-L", runtime_path.to_string_lossy().as_ref()]) {
        return Ok(None);
    }

    let inspected_files = collect_runtime_libraries(runtime_path, ".dylib");
    let mut missing_details = Vec::new();
    let mut missing_libraries = Vec::new();

    for inspected in &inspected_files {
        let dependencies = macos_dependencies(inspected)?;
        let rpaths = macos_rpaths(inspected)?;
        let file_name = inspected
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("unknown");
        for dependency in dependencies {
            if macos_dependency_exists(&dependency, inspected, &rpaths) {
                continue;
            }
            missing_details.push(format!("{file_name}: {dependency}"));
            missing_libraries.push(dependency);
        }
    }

    missing_details.sort();
    missing_details.dedup();
    missing_libraries.sort();
    missing_libraries.dedup();

    Ok(Some(SharedLibraryDependencyStatus {
        inspected_files,
        missing_details,
        missing_libraries,
    }))
}

#[cfg(target_os = "windows")]
pub(super) fn inspect_shared_library_deps_impl(
    runtime_path: &std::path::Path,
    ep: Option<OnnxExecutionProvider>,
) -> Result<Option<SharedLibraryDependencyStatus>> {
    if !runtime_path.exists() {
        return Ok(None);
    }

    let inspected_files = collect_runtime_libraries(runtime_path, ".dll");

    // Use dumpbin if available (Visual Studio), otherwise fall back to a
    // known-list check for provider DLLs alongside onnxruntime.dll.
    let mut missing_details = Vec::new();
    let mut missing_libraries = Vec::new();

    if command_exists("dumpbin", &["/?"]) {
        for inspected in &inspected_files {
            let output = std::process::Command::new("dumpbin")
                .args(["/dependents", inspected.to_string_lossy().as_ref()])
                .output();
            let Ok(output) = output else { continue };
            let text = String::from_utf8_lossy(&output.stdout);
            let file_name = inspected
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("unknown");
            for line in text.lines() {
                let dep = line.trim();
                let is_dll = Path::new(dep)
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("dll"));
                if is_dll && !dep.contains(' ') {
                    // Check if the DLL can be found by the loader: same dir or system PATH.
                    let in_same_dir = inspected
                        .parent()
                        .map(|dir| dir.join(dep).exists())
                        .unwrap_or(false);
                    if !in_same_dir && which_dll(dep).is_none() {
                        missing_details.push(format!("{file_name}: {dep}"));
                        missing_libraries.push(dep.to_string());
                    }
                }
            }
        }
    } else {
        // No dumpbin: check that the selected provider DLLs exist alongside the runtime.
        if let Some(dir) = runtime_path.parent() {
            let expected_provider_libs = if matches!(ep, Some(OnnxExecutionProvider::DirectMl)) {
                [
                    "onnxruntime_providers_shared.dll",
                    "onnxruntime_providers_dml.dll",
                ]
            } else {
                [
                    "onnxruntime_providers_shared.dll",
                    "onnxruntime_providers_cuda.dll",
                ]
            };
            for lib in &expected_provider_libs {
                if !dir.join(lib).exists() {
                    missing_details.push(format!("onnxruntime.dll: {lib}"));
                    missing_libraries.push(lib.to_string());
                }
            }
        }
    }

    missing_details.sort();
    missing_details.dedup();
    missing_libraries.sort();
    missing_libraries.dedup();

    Ok(Some(SharedLibraryDependencyStatus {
        inspected_files,
        missing_details,
        missing_libraries,
    }))
}

#[cfg(target_os = "windows")]
pub(super) fn which_dll(name: &str) -> Option<std::path::PathBuf> {
    let path_var = std::env::var("PATH").unwrap_or_default();
    for raw_dir in path_var.split(';') {
        let dir = raw_dir.trim().trim_matches('"');
        if dir.is_empty() {
            continue;
        }
        let candidate = std::path::Path::new(dir).join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
pub(super) fn inspect_shared_library_deps_impl(
    _: &std::path::Path,
    _ep: Option<OnnxExecutionProvider>,
) -> Result<Option<SharedLibraryDependencyStatus>> {
    Ok(None)
}

pub(super) fn collect_runtime_libraries(
    runtime_path: &std::path::Path,
    suffix: &str,
) -> Vec<PathBuf> {
    let mut inspected_files = vec![runtime_path.to_path_buf()];
    if let Some(dir) = runtime_path.parent()
        && let Ok(entries) = std::fs::read_dir(dir)
    {
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
                continue;
            };
            if (name.starts_with("libonnxruntime") || name.starts_with("onnxruntime"))
                && name.contains(suffix)
                && path != runtime_path
            {
                inspected_files.push(path);
            }
        }
    }
    inspected_files.sort();
    inspected_files.dedup();
    inspected_files
}

pub(super) fn command_exists(program: &str, args: &[&str]) -> bool {
    std::process::Command::new(program)
        .args(args)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok()
}

#[cfg(target_os = "macos")]
pub(super) fn macos_dependencies(inspected: &std::path::Path) -> Result<Vec<String>> {
    let output = std::process::Command::new("otool")
        .args(["-L", inspected.to_string_lossy().as_ref()])
        .output()
        .with_context(|| format!("failed to run `otool -L` on {}", inspected.display()))?;
    let text = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(text
        .lines()
        .skip(1)
        .filter_map(|line| line.split_whitespace().next())
        .map(|line| line.trim().to_string())
        .filter(|line| !line.is_empty())
        .collect())
}

#[cfg(target_os = "macos")]
pub(super) fn macos_rpaths(inspected: &std::path::Path) -> Result<Vec<String>> {
    let output = std::process::Command::new("otool")
        .args(["-l", inspected.to_string_lossy().as_ref()])
        .output()
        .with_context(|| format!("failed to run `otool -l` on {}", inspected.display()))?;
    let text = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let mut rpaths = Vec::new();
    let mut in_rpath = false;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed == "cmd LC_RPATH" {
            in_rpath = true;
            continue;
        }
        if in_rpath && trimmed.starts_with("path ") {
            if let Some(path) = trimmed
                .strip_prefix("path ")
                .and_then(|rest| rest.split(" (offset").next())
            {
                rpaths.push(path.trim().to_string());
            }
            in_rpath = false;
        }
    }
    Ok(rpaths)
}

#[cfg(target_os = "macos")]
pub(super) fn macos_dependency_exists(
    dependency: &str,
    inspected: &std::path::Path,
    rpaths: &[String],
) -> bool {
    if dependency.starts_with("/System/Library/") || dependency.starts_with("/usr/lib/") {
        return true;
    }

    if let Some(rest) = dependency.strip_prefix("@loader_path/") {
        return inspected
            .parent()
            .map(|parent| parent.join(rest).exists())
            .unwrap_or(false);
    }

    if let Some(rest) = dependency.strip_prefix("@executable_path/") {
        let exe_path = std::env::current_exe().ok();
        let exe_exists = exe_path
            .as_deref()
            .and_then(|exe| exe.parent())
            .map(|parent| parent.join(rest).exists())
            .unwrap_or(false);
        return exe_exists
            || inspected
                .parent()
                .map(|parent| parent.join(rest).exists())
                .unwrap_or(false);
    }

    if let Some(rest) = dependency.strip_prefix("@rpath/") {
        return rpaths
            .iter()
            .map(|rpath| resolve_macos_rpath(rpath, inspected))
            .any(|candidate| candidate.join(rest).exists());
    }

    if dependency.starts_with('@') {
        return false;
    }

    std::path::Path::new(dependency).exists()
}

#[cfg(target_os = "macos")]
pub(super) fn resolve_macos_rpath(rpath: &str, inspected: &std::path::Path) -> PathBuf {
    if rpath == "@loader_path" || rpath.starts_with("@loader_path/") {
        let rest = rpath.strip_prefix("@loader_path/").unwrap_or("");
        return inspected
            .parent()
            .unwrap_or_else(|| std::path::Path::new(""))
            .join(rest);
    }

    if rpath == "@executable_path" || rpath.starts_with("@executable_path/") {
        let rest = rpath.strip_prefix("@executable_path/").unwrap_or("");
        if let Ok(exe) = std::env::current_exe()
            && let Some(parent) = exe.parent()
        {
            return parent.join(rest);
        }
    }

    PathBuf::from(rpath)
}

pub(super) fn dependency_hint(ep: OnnxExecutionProvider) -> Option<String> {
    match ep {
        OnnxExecutionProvider::Cpu => None,
        OnnxExecutionProvider::Cuda => Some(match detect_cuda_major_version() {
            Some(cuda_major) => format!(
                "Install the CUDA {cuda_major} toolkit and cuDNN 9, then ensure they're on the linker path."
            ),
            None => {
                "Install the CUDA toolkit and cuDNN 9, then ensure they're on the linker path."
                    .to_string()
            }
        }),
        OnnxExecutionProvider::Rocm => {
            Some("Install the ROCm userspace libraries, then ensure they're on the linker path.".to_string())
        }
        OnnxExecutionProvider::DirectMl => {
            Some("Install the DirectML runtime and required GPU drivers.".to_string())
        }
        OnnxExecutionProvider::CoreMl => {
            Some("Verify you are running on Apple Silicon with a supported macOS version.".to_string())
        }
        OnnxExecutionProvider::OpenVino => {
            Some("Install the Intel OpenVINO runtime or compute libraries, then ensure they're on the linker path.".to_string())
        }
    }
}

pub(super) fn platform_ort_lib_name() -> &'static str {
    if cfg!(target_os = "windows") {
        "onnxruntime.dll"
    } else if cfg!(target_os = "macos") {
        "libonnxruntime.dylib"
    } else {
        "libonnxruntime.so"
    }
}

/// Extract a single shared library from a tgz archive file (CPU builds).
pub(super) fn extract_tgz_single_file(
    archive_path: &Path,
    entry_path: &str,
    dest: &std::path::Path,
) -> Result<()> {
    let open = || -> Result<BufReader<File>> { Ok(BufReader::new(File::open(archive_path)?)) };
    extract_tgz_single_with_opener(open, entry_path, dest)
}

#[cfg(test)]
pub(super) fn extract_tgz_single(
    data: &[u8],
    entry_path: &str,
    dest: &std::path::Path,
) -> Result<()> {
    extract_tgz_single_with_opener(|| Ok(std::io::Cursor::new(data)), entry_path, dest)
}

fn extract_tgz_single_with_opener<R: Read>(
    open: impl Fn() -> Result<R>,
    entry_path: &str,
    dest: &std::path::Path,
) -> Result<()> {
    use flate2::read::GzDecoder;

    let decoder = GzDecoder::new(open()?);
    let mut archive = tar::Archive::new(decoder);

    for entry in archive.entries()? {
        let mut entry = entry?;
        if entry.header().entry_type() != tar::EntryType::Regular {
            continue;
        }
        let path = entry.path()?;
        if path.to_string_lossy() == entry_path {
            write_lib_file(&mut entry, dest)?;
            return Ok(());
        }
    }

    // Suffix fallback (archive structure may vary)
    let decoder2 = GzDecoder::new(open()?);
    let mut archive2 = tar::Archive::new(decoder2);
    let suffix = entry_path.rsplit('/').next().unwrap_or(entry_path);

    for entry in archive2.entries()? {
        let mut entry = entry?;
        if entry.header().entry_type() != tar::EntryType::Regular {
            continue;
        }
        let path = entry.path()?;
        let path_str = path.to_string_lossy();
        if path_str.ends_with(suffix) && path_str.contains("/lib/") {
            write_lib_file(&mut entry, dest)?;
            return Ok(());
        }
    }

    anyhow::bail!("Could not find {entry_path} in ORT archive")
}

/// Extract all shared libraries from a tgz archive file (GPU builds need provider libs).
pub(super) fn extract_tgz_all_libs_file(
    archive_path: &Path,
    dest_dir: &std::path::Path,
) -> Result<()> {
    extract_tgz_all_libs_reader(BufReader::new(File::open(archive_path)?), dest_dir)
}

fn extract_tgz_all_libs_reader<R: Read>(reader: R, dest_dir: &std::path::Path) -> Result<()> {
    use flate2::read::GzDecoder;

    let decoder = GzDecoder::new(reader);
    let mut archive = tar::Archive::new(decoder);
    let mut extracted = 0usize;

    for entry in archive.entries()? {
        let mut entry = entry?;
        // Skip symlinks — we want the real files
        if entry.header().entry_type() != tar::EntryType::Regular {
            continue;
        }
        let path = entry.path()?;
        let path_str = path.to_string_lossy();
        if !path_str.contains("/lib/") {
            continue;
        }
        let filename = path
            .file_name()
            .and_then(|f| f.to_str())
            .unwrap_or("")
            .to_string();
        // Extract .so, .dylib, .dll files (skip .pc and other non-library files)
        let is_lib =
            filename.contains(".so") || filename.ends_with(".dylib") || filename.ends_with(".dll");
        if !is_lib {
            continue;
        }
        // Normalize versioned names: libonnxruntime.so.1.23.2 → libonnxruntime.so
        let local_name = strip_so_version(&filename);
        let dest = dest_dir.join(&local_name);
        write_lib_file(&mut entry, &dest)?;
        create_versioned_symlink(dest_dir, &filename, &local_name);
        extracted += 1;
    }

    if extracted == 0 {
        anyhow::bail!("No shared libraries found in ORT archive");
    }
    Ok(())
}

/// Strip .so version suffix: "libonnxruntime.so.1.23.2" → "libonnxruntime.so"
pub(super) fn strip_so_version(name: &str) -> String {
    if let Some(pos) = name.find(".so.") {
        name[..pos + 3].to_string()
    } else {
        name.to_string()
    }
}

/// Create a versioned symlink if the original filename differs from the
/// stripped name. For example, if `original` is "libopenvino.so.2541" and
/// `stripped` is "libopenvino.so", creates a symlink
/// `dest_dir/libopenvino.so.2541 -> libopenvino.so`.
#[cfg(unix)]
pub(super) fn create_versioned_symlink(dest_dir: &std::path::Path, original: &str, stripped: &str) {
    if original == stripped {
        return;
    }
    let link = dest_dir.join(original);
    if link.exists() || link.symlink_metadata().is_ok() {
        return;
    }
    if let Err(e) = std::os::unix::fs::symlink(stripped, &link) {
        tracing::debug!(link = %link.display(), target = stripped, error = %e, "failed to create versioned symlink");
    }
}

#[cfg(not(unix))]
pub(super) fn create_versioned_symlink(
    _dest_dir: &std::path::Path,
    _original: &str,
    _stripped: &str,
) {
}

pub(super) fn write_lib_file(
    reader: &mut impl std::io::Read,
    dest: &std::path::Path,
) -> Result<()> {
    let attempt = MODEL_DOWNLOAD_ATTEMPT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let temp_path = dest.with_extension(format!("part.{}.{}", std::process::id(), attempt));

    let mut temp_created = false;
    let result: Result<()> = (|| {
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        let mut out = options.open(&temp_path)?;
        temp_created = true;
        std::io::copy(reader, &mut out)?;
        out.flush()?;
        out.sync_all()?;
        drop(out);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&temp_path, std::fs::Permissions::from_mode(0o755))?;
        }

        rename_replace_file(&temp_path, dest)?;
        Ok(())
    })();

    if let Err(error) = result {
        if temp_created {
            let _ = std::fs::remove_file(&temp_path);
        }
        return Err(error);
    }
    Ok(())
}

/// Extract a single library entry from a ZIP archive using `zip::ZipArchive`
/// with path-containment validation and atomic writes.
pub(super) fn extract_zip_reader<R: Read + Seek>(
    reader: R,
    entry_path: &str,
    dest: &std::path::Path,
) -> Result<()> {
    let mut archive = zip::ZipArchive::new(reader)?;
    let expected = entry_path.replace('\\', "/");
    let suffix = expected.rsplit('/').next().unwrap_or(&expected);

    let mut fallback_index = None;
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i)?;
        let Some((enclosed, filename)) = safe_zip_entry_path(&entry) else {
            continue;
        };
        let normalized = enclosed.to_string_lossy().replace('\\', "/");
        if normalized == expected {
            write_lib_file(&mut entry, dest)?;
            return Ok(());
        }
        if fallback_index.is_none()
            && filename == suffix
            && normalized.contains("/lib/")
            && entry.size() > 0
        {
            fallback_index = Some(i);
        }
    }

    if let Some(i) = fallback_index {
        let mut entry = archive.by_index(i)?;
        write_lib_file(&mut entry, dest)?;
        return Ok(());
    }

    anyhow::bail!("Could not find {entry_path} in ORT zip archive")
}

/// Extract all DLL files from any `lib/` subdirectory inside a ZIP archive using
/// `zip::ZipArchive` with path-containment validation and atomic writes.
pub(super) fn extract_zip_all_libs_reader<R: Read + Seek>(
    reader: R,
    dest_dir: &std::path::Path,
) -> Result<()> {
    let mut archive = zip::ZipArchive::new(reader)?;
    let mut extracted = 0usize;

    for i in 0..archive.len() {
        let mut entry = archive.by_index(i)?;
        if entry.size() == 0 {
            continue;
        }
        let Some((enclosed, filename)) = safe_zip_entry_path(&entry) else {
            continue;
        };
        let normalized = enclosed.to_string_lossy().replace('\\', "/");
        let in_lib_dir = normalized
            .rsplit_once('/')
            .is_some_and(|(parent, _)| parent.ends_with("/lib") || parent == "lib");
        let is_dll = Path::new(&filename)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("dll"));
        if !in_lib_dir || !is_dll {
            continue;
        }
        let dest = dest_dir.join(&filename);
        write_lib_file(&mut entry, &dest)?;
        extracted += 1;
    }

    if extracted == 0 {
        anyhow::bail!("No DLLs found in ORT zip archive");
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn extract_zip(data: &[u8], entry_path: &str, dest: &std::path::Path) -> Result<()> {
    extract_zip_reader(std::io::Cursor::new(data), entry_path, dest)
}

#[cfg(test)]
pub(super) fn extract_zip_all_libs(
    data: &[u8],
    _archive_name: &str,
    dest_dir: &std::path::Path,
) -> Result<()> {
    extract_zip_all_libs_reader(std::io::Cursor::new(data), dest_dir)
}

/// Wrap an ort error with a user-friendly message suggesting alternatives.
pub fn wrap_ort_error(e: impl std::fmt::Display) -> String {
    let err_msg = e.to_string();
    let lower = err_msg.to_ascii_lowercase();
    if lower.contains("required libraries are missing") {
        return err_msg;
    }
    if lower.contains("libonnxruntime")
        || lower.contains("onnxruntime.dll")
        || lower.contains("libonnxruntime.so")
        || lower.contains("libonnxruntime.dylib")
        || lower.contains("loadlibrary")
        || lower.contains("shared library")
        || lower.contains("specified module could not be found")
        || lower.contains(".dll")
        || lower.contains(".dylib")
        || lower.contains(".so")
    {
        format!(
            "ONNX Runtime shared library not found.\n\
             Run `vera setup` to auto-download it, or use API mode instead.\n\
             Original error: {err_msg}"
        )
    } else {
        format!(
            "Failed to initialize ONNX session: {err_msg}\nRun `vera doctor --probe` for details."
        )
    }
}

#[cfg(test)]
mod finding_tests {
    use super::*;
    use std::io::{self, Read};

    struct FailingReader {
        yielded_data: bool,
    }

    impl Read for FailingReader {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            if self.yielded_data {
                return Err(io::Error::other("synthetic extraction failure"));
            }
            self.yielded_data = true;
            buffer[..4].copy_from_slice(b"part");
            Ok(4)
        }
    }

    #[test]
    fn failed_library_write_leaves_destination_unchanged() {
        let temp_dir = tempfile::tempdir().unwrap();
        let destination = temp_dir.path().join("libonnxruntime.so");
        std::fs::write(&destination, b"existing").unwrap();

        let result = write_lib_file(
            &mut FailingReader {
                yielded_data: false,
            },
            &destination,
        );

        assert!(result.is_err());
        assert_eq!(std::fs::read(&destination).unwrap(), b"existing");
        assert_eq!(std::fs::read_dir(temp_dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn zip_extractors_handle_quotes_and_reject_zip_slip_and_symlinks() {
        let mut writer = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        writer
            .start_file(
                "onnxruntime-win-x64-1.24.4/lib/onnxruntime.dll",
                zip::write::SimpleFileOptions::default(),
            )
            .unwrap();
        writer.write_all(b"real-dll").unwrap();
        writer
            .start_file(
                "onnxruntime-win-x64-1.24.4/lib/onnxruntime_providers_cuda.DLL",
                zip::write::SimpleFileOptions::default(),
            )
            .unwrap();
        writer.write_all(b"cuda-dll").unwrap();
        writer
            .start_file(
                "onnxruntime-win-x64-1.24.4/lib/../../escaped.dll",
                zip::write::SimpleFileOptions::default(),
            )
            .unwrap();
        writer.write_all(b"evil").unwrap();
        writer
            .add_symlink(
                "onnxruntime-win-x64-1.24.4/lib/link.dll",
                "/etc/passwd",
                zip::write::SimpleFileOptions::default(),
            )
            .unwrap();
        let bytes = writer.finish().unwrap().into_inner();

        // Include single quote in destination path (previously broke PowerShell extraction).
        let temp_dir = tempfile::tempdir().unwrap();
        let dest_dir = temp_dir.path().join("O'Connor").join("lib");
        std::fs::create_dir_all(&dest_dir).unwrap();

        extract_zip(
            &bytes,
            "onnxruntime-win-x64-1.24.4/lib/onnxruntime.dll",
            &dest_dir.join("onnxruntime.dll"),
        )
        .unwrap();
        assert_eq!(
            std::fs::read(dest_dir.join("onnxruntime.dll")).unwrap(),
            b"real-dll"
        );

        let all_dir = temp_dir.path().join("O'Connor").join("all");
        std::fs::create_dir_all(&all_dir).unwrap();
        extract_zip_all_libs(&bytes, "onnxruntime-win-x64-1.24.4", &all_dir).unwrap();
        assert_eq!(
            std::fs::read(all_dir.join("onnxruntime.dll")).unwrap(),
            b"real-dll"
        );
        assert_eq!(
            std::fs::read(all_dir.join("onnxruntime_providers_cuda.DLL")).unwrap(),
            b"cuda-dll"
        );
        assert!(!all_dir.join("link.dll").exists());
        assert!(!temp_dir.path().join("escaped.dll").exists());
    }

    #[test]
    fn nuget_extractor_rejects_windows_backslash_zip_slip_and_symlinks() {
        let mut writer = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        writer
            .start_file(
                "runtimes/win-x64/native/onnxruntime.dll",
                zip::write::SimpleFileOptions::default(),
            )
            .unwrap();
        writer.write_all(b"dml-dll").unwrap();
        writer
            .start_file(
                "runtimes/win-x64/native/..\\..\\evil.dll",
                zip::write::SimpleFileOptions::default(),
            )
            .unwrap();
        writer.write_all(b"evil").unwrap();
        writer
            .add_symlink(
                "runtimes/win-x64/native/sym.dll",
                "target.dll",
                zip::write::SimpleFileOptions::default(),
            )
            .unwrap();
        let bytes = writer.finish().unwrap().into_inner();

        let temp_dir = tempfile::tempdir().unwrap();
        let nested = temp_dir.path().join("a").join("b");
        std::fs::create_dir_all(&nested).unwrap();

        extract_nuget_native_dlls(&bytes, "runtimes/win-x64/native/", &nested).unwrap();
        assert_eq!(
            std::fs::read(nested.join("onnxruntime.dll")).unwrap(),
            b"dml-dll"
        );
        assert!(!nested.join("sym.dll").exists());
        assert!(!temp_dir.path().join("evil.dll").exists());
    }

    #[test]
    fn wheel_extractor_ignores_symlink_entries_overwriting_real_so() {
        let mut writer = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        writer
            .start_file(
                "onnxruntime/capi/libonnxruntime.so.1.24.4",
                zip::write::SimpleFileOptions::default(),
            )
            .unwrap();
        writer.write_all(b"real-so-bytes").unwrap();
        writer
            .add_symlink(
                "onnxruntime/capi/libonnxruntime.so",
                "libonnxruntime.so.1.24.4",
                zip::write::SimpleFileOptions::default(),
            )
            .unwrap();
        let bytes = writer.finish().unwrap().into_inner();

        let temp_dir = tempfile::tempdir().unwrap();
        extract_wheel_libs(&bytes, temp_dir.path()).unwrap();
        assert_eq!(
            std::fs::read(temp_dir.path().join("libonnxruntime.so")).unwrap(),
            b"real-so-bytes"
        );
    }

    #[test]
    fn tgz_single_ignores_symlink_entries() {
        let gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        let mut builder = tar::Builder::new(gz);

        let mut sym = tar::Header::new_gnu();
        sym.set_entry_type(tar::EntryType::Symlink);
        sym.set_size(0);
        sym.set_cksum();
        builder
            .append_link(&mut sym, "ort/lib/libonnxruntime.so", "libonnxruntime.so.1")
            .unwrap();

        let payload = b"real-elf";
        let mut reg = tar::Header::new_gnu();
        reg.set_entry_type(tar::EntryType::Regular);
        reg.set_size(payload.len() as u64);
        reg.set_mode(0o755);
        reg.set_cksum();
        builder
            .append_data(&mut reg, "ort/lib/libonnxruntime.so.1", &payload[..])
            .unwrap();

        let gz = builder.into_inner().unwrap();
        let bytes = gz.finish().unwrap();

        let temp_dir = tempfile::tempdir().unwrap();
        let dest = temp_dir.path().join("libonnxruntime.so");
        extract_tgz_single(&bytes, "ort/lib/libonnxruntime.so.1", &dest).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), payload);

        // Requesting only the symlink path must fail instead of writing a 0-byte file.
        let dest_sym = temp_dir.path().join("sym.so");
        assert!(extract_tgz_single(&bytes, "ort/lib/libonnxruntime.so", &dest_sym).is_err());
    }
}
