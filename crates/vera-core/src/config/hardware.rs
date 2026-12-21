//! Platform memory detection and stable host/device fingerprints.

use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::OnnxExecutionProvider;

const LIVE_GPU_INFO_TTL: Duration = Duration::from_secs(30);

/// GPU information collected from a single detection pass.
#[derive(Debug, Clone)]
pub struct GpuInfo {
    /// Free VRAM in MB, if detectable.
    pub vram_free_mb: Option<u64>,
    /// Device fingerprint string for profile keying.
    pub fingerprint: String,
}

fn cached_live_gpu_info(
    cache: &Mutex<Option<(Instant, GpuInfo)>>,
    probe: impl FnOnce() -> GpuInfo,
) -> GpuInfo {
    let mut guard = match cache.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    if let Some((captured_at, info)) = guard.as_ref()
        && captured_at.elapsed() < LIVE_GPU_INFO_TTL
    {
        return info.clone();
    }
    let fresh = probe();
    *guard = Some((Instant::now(), fresh.clone()));
    fresh
}

/// Detect GPU information (VRAM and device fingerprint) for the given
/// execution provider. Live VRAM probes (CUDA/ROCm) are cached with a short
/// TTL so long-running processes avoid spawning vendor CLIs on every call
/// without pinning stale free-VRAM readings forever.
pub fn detect_gpu_info(ep: OnnxExecutionProvider) -> GpuInfo {
    match ep {
        OnnxExecutionProvider::Cuda => {
            static CACHE: Mutex<Option<(Instant, GpuInfo)>> = Mutex::new(None);
            cached_live_gpu_info(&CACHE, detect_nvidia_gpu_info)
        }
        OnnxExecutionProvider::Rocm => {
            static CACHE: Mutex<Option<(Instant, GpuInfo)>> = Mutex::new(None);
            cached_live_gpu_info(&CACHE, detect_rocm_gpu_info)
        }
        OnnxExecutionProvider::CoreMl => {
            static CACHE: OnceLock<GpuInfo> = OnceLock::new();
            CACHE.get_or_init(detect_apple_silicon_mem_info).clone()
        }
        OnnxExecutionProvider::Cpu => {
            static CACHE: OnceLock<GpuInfo> = OnceLock::new();
            CACHE
                .get_or_init(|| GpuInfo {
                    vram_free_mb: None,
                    fingerprint: host_fingerprint(ep),
                })
                .clone()
        }
        OnnxExecutionProvider::DirectMl => {
            static CACHE: OnceLock<GpuInfo> = OnceLock::new();
            CACHE
                .get_or_init(|| GpuInfo {
                    vram_free_mb: None,
                    fingerprint: host_fingerprint(ep),
                })
                .clone()
        }
        OnnxExecutionProvider::OpenVino => {
            static CACHE: OnceLock<GpuInfo> = OnceLock::new();
            CACHE
                .get_or_init(|| GpuInfo {
                    vram_free_mb: None,
                    fingerprint: host_fingerprint(ep),
                })
                .clone()
        }
    }
}

/// Apple Silicon uses unified memory: the GPU shares system RAM. Report half
/// of total RAM (via `sysctl hw.memsize`) as the available pool so batch
/// auto-scaling works; returns None for VRAM on Intel Macs, off-macOS, or on parse failure.
fn detect_apple_silicon_mem_info() -> GpuInfo {
    if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return GpuInfo {
            vram_free_mb: None,
            fingerprint: host_fingerprint(OnnxExecutionProvider::CoreMl),
        };
    }
    let output = std::process::Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok();
    let total_mb = output
        .filter(|o| o.status.success())
        .and_then(|o| {
            String::from_utf8_lossy(&o.stdout)
                .trim()
                .parse::<u64>()
                .ok()
        })
        .map(|bytes| bytes / (1024 * 1024));
    let brand = std::process::Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty());
    // Double-check against Intel branding (e.g., Rosetta/cross-emulation edge cases).
    if brand
        .as_deref()
        .is_some_and(|b| b.to_ascii_lowercase().contains("intel"))
    {
        return GpuInfo {
            vram_free_mb: None,
            fingerprint: host_fingerprint(OnnxExecutionProvider::CoreMl),
        };
    }
    // Half of system RAM is a conservative proxy for what the GPU can use
    // while macOS and other apps stay responsive.
    let vram_free_mb = total_mb.map(|mb| mb / 2);
    let fingerprint = match (brand, total_mb) {
        (Some(brand), Some(mb)) => format!("{brand}|{mb}MB-unified"),
        _ => host_fingerprint(OnnxExecutionProvider::CoreMl),
    };
    GpuInfo {
        vram_free_mb,
        fingerprint,
    }
}

/// Resolve the first visible device selector from `CUDA_VISIBLE_DEVICES` or
/// `ROCR_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES`.
/// Returns `Some(None)` when the env var explicitly masks all GPUs (empty, `-1`, `NoDevFiles`),
/// `Some(Some(dev))` when a specific device is selected, or `None` when unset.
fn parse_visible_device_selector(raw: Option<&str>) -> Option<Option<String>> {
    let raw = raw?;
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed == "-1"
        || trimmed.eq_ignore_ascii_case("nodevfiles")
        || trimmed.eq_ignore_ascii_case("none")
    {
        return Some(None);
    }
    let Some(first) = trimmed
        .split(',')
        .map(str::trim)
        .find(|part| !part.is_empty())
    else {
        return Some(None);
    };
    if first == "-1" || first.eq_ignore_ascii_case("nodevfiles") {
        return Some(None);
    }
    Some(Some(first.to_string()))
}

fn detect_nvidia_gpu_info() -> GpuInfo {
    let visible = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    let selector = match parse_visible_device_selector(visible.as_deref()) {
        Some(None) => {
            return GpuInfo {
                vram_free_mb: None,
                fingerprint: host_fingerprint(OnnxExecutionProvider::Cuda),
            };
        }
        Some(Some(dev)) => Some(dev),
        None => None,
    };

    // Single nvidia-smi call that returns free VRAM, device name, total VRAM, and driver.
    let mut cmd = std::process::Command::new("nvidia-smi");
    if let Some(ref dev) = selector {
        cmd.args(["-i", dev]);
    }
    let output = cmd
        .args([
            "--query-gpu=memory.free,name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok();
    let Some(output) = output.filter(|o| o.status.success()) else {
        return GpuInfo {
            vram_free_mb: None,
            fingerprint: host_fingerprint(OnnxExecutionProvider::Cuda),
        };
    };
    let stdout = String::from_utf8_lossy(&output.stdout);
    let first_line = stdout.lines().find_map(|line| {
        let trimmed = line.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_string())
    });
    let Some(line) = first_line else {
        return GpuInfo {
            vram_free_mb: None,
            fingerprint: host_fingerprint(OnnxExecutionProvider::Cuda),
        };
    };
    // CSV columns: memory.free, name, memory.total, driver_version
    let parts: Vec<&str> = line.split(',').map(str::trim).collect();
    let vram_free_mb = parts.first().and_then(|s| s.parse::<u64>().ok());
    // Fingerprint from name, total VRAM, driver (columns 1-3).
    let fingerprint = if parts.len() >= 4 {
        format!("{}|{}|{}", parts[1], parts[2], parts[3])
    } else {
        line.replace(", ", "|").replace(',', "|")
    };
    GpuInfo {
        vram_free_mb,
        fingerprint,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum RocmDeviceSelector {
    Index(usize),
    UniqueId(String),
}

fn parse_rocm_selector(dev: &str) -> RocmDeviceSelector {
    let trimmed = dev.trim();
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        && let Ok(idx) = usize::from_str_radix(hex, 16)
    {
        return RocmDeviceSelector::Index(idx);
    }
    if trimmed.len() > 1
        && trimmed.starts_with('0')
        && trimmed.bytes().all(|b| b.is_ascii_digit())
        && let Ok(idx) = usize::from_str_radix(&trimmed[1..], 8)
    {
        return RocmDeviceSelector::Index(idx);
    }
    if let Ok(idx) = trimmed.parse::<usize>() {
        return RocmDeviceSelector::Index(idx);
    }
    RocmDeviceSelector::UniqueId(trimmed.to_string())
}

fn detect_rocm_gpu_info() -> GpuInfo {
    let visible = std::env::var("ROCR_VISIBLE_DEVICES")
        .ok()
        .or_else(|| std::env::var("HIP_VISIBLE_DEVICES").ok());
    let selector = match parse_visible_device_selector(visible.as_deref()) {
        Some(None) => {
            return GpuInfo {
                vram_free_mb: None,
                fingerprint: host_fingerprint(OnnxExecutionProvider::Rocm),
            };
        }
        Some(Some(dev)) => Some(parse_rocm_selector(&dev)),
        None => None,
    };

    // rocm-smi: get VRAM info and product name in one call (plus unique ID when matching a UUID).
    let mut args = vec!["--showproductname", "--showmeminfo", "vram"];
    if matches!(selector, Some(RocmDeviceSelector::UniqueId(_))) {
        args.push("--showuniqueid");
    }
    args.push("--csv");
    let output = std::process::Command::new("rocm-smi")
        .args(&args)
        .output()
        .ok();
    let Some(output) = output.filter(|o| o.status.success()) else {
        return GpuInfo {
            vram_free_mb: None,
            fingerprint: host_fingerprint(OnnxExecutionProvider::Rocm),
        };
    };
    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_rocm_gpu_csv_for_device(&stdout, selector.as_ref())
}

#[cfg(test)]
fn parse_rocm_gpu_csv(stdout: &str) -> GpuInfo {
    parse_rocm_gpu_csv_for_device(stdout, None)
}

fn rocm_unique_id_matches(cell: &str, wanted: &str) -> bool {
    let norm = |s: &str| {
        let lower = s.trim().to_ascii_lowercase();
        lower
            .strip_prefix("gpu-")
            .or_else(|| lower.strip_prefix("0x"))
            .unwrap_or(&lower)
            .to_string()
    };
    cell.eq_ignore_ascii_case(wanted) || norm(cell) == norm(wanted)
}

fn parse_rocm_gpu_csv_for_device(stdout: &str, selector: Option<&RocmDeviceSelector>) -> GpuInfo {
    let mut vram_free_mb = None;
    let mut fingerprint_fields: Vec<&str> = Vec::new();
    let mut free_column = None;
    let mut total_column = None;
    let mut used_column = None;
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split(',').map(str::trim).collect();
        let is_data_row = parts.first().is_some_and(|first| {
            let first = first.to_ascii_lowercase();
            first.starts_with("gpu[") || first.starts_with("card")
        });
        if !is_data_row {
            // Header row: remember which columns hold the memory figures.
            for (index, part) in parts.iter().enumerate() {
                let label = part.to_ascii_lowercase();
                if label.contains("free memory") {
                    free_column.get_or_insert(index);
                } else if label.contains("used memory") {
                    used_column.get_or_insert(index);
                } else if label.contains("total memory") {
                    total_column.get_or_insert(index);
                }
            }
            continue;
        }
        if let Some(sel) = selector {
            let matched = match sel {
                RocmDeviceSelector::Index(wanted) => {
                    let first_lower = parts
                        .first()
                        .map(|s| s.to_ascii_lowercase())
                        .unwrap_or_default();
                    first_lower == format!("gpu[{wanted}]")
                        || first_lower == format!("card{wanted}")
                }
                RocmDeviceSelector::UniqueId(wanted) => parts
                    .iter()
                    .skip(1)
                    .any(|cell| rocm_unique_id_matches(cell, wanted)),
            };
            if !matched {
                continue;
            }
        }
        if vram_free_mb.is_none() {
            vram_free_mb = rocm_free_memory_mb(&parts, free_column, total_column, used_column);
        }
        if fingerprint_fields.is_empty() {
            // Keep only stable fields. VRAM totals and live usage numbers
            // change between runs, and a fingerprint that drifts defeats the
            // batch-scaler profile keying it feeds.
            fingerprint_fields = parts
                .iter()
                .copied()
                .filter(|part| is_stable_fingerprint_field(part))
                .collect();
        }
    }
    GpuInfo {
        vram_free_mb,
        fingerprint: if fingerprint_fields.is_empty() {
            host_fingerprint(OnnxExecutionProvider::Rocm)
        } else {
            fingerprint_fields.join("|")
        },
    }
}

fn is_stable_fingerprint_field(part: &str) -> bool {
    let lower = part.to_ascii_lowercase();
    !part.is_empty()
        && part.parse::<u64>().is_err()
        && !lower.contains("memory")
        && !lower.contains("vram")
}

/// Free VRAM in MB from one `rocm-smi` data row. Some versions repeat the
/// labels inside each row, others put them only in the header, and some
/// report no free column at all; derive free = total - used then.
fn rocm_free_memory_mb(
    parts: &[&str],
    free_column: Option<usize>,
    total_column: Option<usize>,
    used_column: Option<usize>,
) -> Option<u64> {
    let row_label_value = |needle: &str| {
        parts
            .iter()
            .position(|part| part.to_ascii_lowercase().contains(needle))
            .and_then(|label_index| parts.get(label_index + 1))
            .and_then(|value| value.parse::<u64>().ok())
    };
    let column_value = |column: Option<usize>| {
        column
            .and_then(|index| parts.get(index))
            .and_then(|value| value.parse::<u64>().ok())
    };

    let free_bytes = row_label_value("free memory")
        .or_else(|| column_value(free_column))
        .or_else(|| {
            // u64 parsing rejects negatives; saturating_sub keeps a used >
            // total reading from wrapping.
            let total = row_label_value("total memory").or_else(|| column_value(total_column))?;
            let used = row_label_value("used memory").or_else(|| column_value(used_column))?;
            Some(total.saturating_sub(used))
        })?;
    Some(free_bytes / (1024 * 1024))
}

fn host_fingerprint(ep: OnnxExecutionProvider) -> String {
    let host = std::env::var("HOSTNAME")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .or_else(|| {
            std::process::Command::new("hostname")
                .output()
                .ok()
                .filter(|o| o.status.success())
                .and_then(|o| {
                    let s = String::from_utf8_lossy(&o.stdout).trim().to_string();
                    (!s.is_empty()).then_some(s)
                })
        })
        .unwrap_or_else(|| "unknown-host".to_string());
    format!(
        "{host}|os={}|arch={}|backend={ep}",
        std::env::consts::OS,
        std::env::consts::ARCH
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rocm_csv_parses_gpu_rows_and_free_memory_column() {
        let csv = "GPU, vram total used memory (bytes), vram total free memory (bytes)\n\
GPU[0], vram total used memory (bytes), 4294967296, vram total free memory (bytes), 12884901888\n\
GPU[1], vram total used memory (bytes), 1073741824, vram total free memory (bytes), 3221225472\n";

        let info = parse_rocm_gpu_csv(csv);

        assert_eq!(info.vram_free_mb, Some(12_288));
        assert!(info.fingerprint.contains("GPU[0]"));
    }

    #[test]
    fn rocm_csv_uses_free_memory_header_for_numeric_rows() {
        let csv = "GPU, vram total used memory (bytes), vram total free memory (bytes)\n\
GPU[0], 4294967296, 12884901888\n\
GPU[1], 1073741824, 3221225472\n";

        let info = parse_rocm_gpu_csv(csv);

        assert_eq!(info.vram_free_mb, Some(12_288));
        assert!(info.fingerprint.contains("GPU[0]"));
    }

    #[test]
    fn rocm_csv_derives_free_from_total_minus_used_for_card_rows() {
        // Newer rocm-smi CSV layout: card-prefixed rows, no free column, and
        // product-name columns from --showproductname in the same table.
        let csv = "device, VRAM Total Memory (B), VRAM Total Used Memory (B), Card series\n\
card0, 17179869184, 4294967296, AMD Radeon RX 7900 XTX\n";

        let info = parse_rocm_gpu_csv(csv);

        assert_eq!(info.vram_free_mb, Some(12_288));
        assert!(info.fingerprint.contains("card0"));
        assert!(info.fingerprint.contains("AMD Radeon RX 7900 XTX"));
    }

    #[test]
    fn rocm_fingerprint_ignores_live_memory_values() {
        let header = "device, VRAM Total Memory (B), VRAM Total Used Memory (B), Card series\n";
        let idle = format!("{header}card0, 17179869184, 1073741824, AMD Radeon\n");
        let busy = format!("{header}card0, 17179869184, 16106127360, AMD Radeon\n");

        assert_eq!(
            parse_rocm_gpu_csv(&idle).fingerprint,
            parse_rocm_gpu_csv(&busy).fingerprint,
            "live VRAM usage must not leak into the device fingerprint"
        );
        assert_eq!(parse_rocm_gpu_csv(&idle).vram_free_mb, Some(15_360));
        assert_eq!(parse_rocm_gpu_csv(&busy).vram_free_mb, Some(1_024));
    }

    #[test]
    fn rocm_csv_saturates_when_used_exceeds_total() {
        let csv = "device, VRAM Total Memory (B), VRAM Total Used Memory (B)\n\
card0, 1073741824, 4294967296\n";

        assert_eq!(parse_rocm_gpu_csv(csv).vram_free_mb, Some(0));
    }

    #[test]
    fn rocm_csv_without_memory_data_reports_no_vram() {
        let csv = "device, Card series\ncard0, AMD Radeon\n";

        assert_eq!(parse_rocm_gpu_csv(csv).vram_free_mb, None);
    }

    #[test]
    fn visible_device_selector_handles_masking_lists_and_uuids() {
        assert_eq!(parse_visible_device_selector(None), None);
        assert_eq!(parse_visible_device_selector(Some("")), Some(None));
        assert_eq!(parse_visible_device_selector(Some(" , , ")), Some(None));
        assert_eq!(parse_visible_device_selector(Some("-1")), Some(None));
        assert_eq!(
            parse_visible_device_selector(Some("NoDevFiles")),
            Some(None)
        );
        assert_eq!(
            parse_visible_device_selector(Some("1,0")),
            Some(Some("1".to_string()))
        );
        assert_eq!(
            parse_visible_device_selector(Some("GPU-abcdef0123456789")),
            Some(Some("GPU-abcdef0123456789".to_string()))
        );
    }

    #[test]
    fn rocm_csv_selects_target_index_and_uuid_without_positional_fallback() {
        let csv = "device, VRAM Total Memory (B), VRAM Total Used Memory (B), Card series, Unique ID\n\
card2, 17179869184, 4294967296, AMD Card Two, 0xaaaa1111\n\
card1, 8589934592, 2147483648, AMD Card One, 0xbbbb2222\n";

        let by_idx = parse_rocm_gpu_csv_for_device(csv, Some(&parse_rocm_selector("1")));
        assert_eq!(by_idx.vram_free_mb, Some(6_144));
        assert!(by_idx.fingerprint.contains("card1"));

        let missing_idx = parse_rocm_gpu_csv_for_device(csv, Some(&parse_rocm_selector("0")));
        assert_eq!(missing_idx.vram_free_mb, None);

        let by_uuid =
            parse_rocm_gpu_csv_for_device(csv, Some(&parse_rocm_selector("GPU-bbbb2222")));
        assert_eq!(by_uuid.vram_free_mb, Some(6_144));
        assert!(by_uuid.fingerprint.contains("card1"));
    }
}
