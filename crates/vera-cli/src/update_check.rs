//! Post-command update hints printed to stderr after command execution
//! (with 24h cache and 1h failure backoff so lookups stay fast in steady state).
//!
//! Two checks:
//! 1. **Skill staleness** — compares binary version against `.version` files
//!    written by `vera agent install` into each agent client's skill directory.
//! 2. **Binary staleness** — fetches the latest release tag from GitHub (cached
//!    for 24 hours in `update-check.json` in the Vera data directory) and compares
//!    against the running binary version.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, SystemTime};

use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};

const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");
const CHECK_INTERVAL: Duration = Duration::from_secs(24 * 60 * 60);
/// Backoff window after a failed GitHub release lookup so offline runs do not
/// stall for 5 seconds on every CLI invocation.
const FAILURE_BACKOFF: Duration = Duration::from_secs(60 * 60);
const GITHUB_API_TIMEOUT: Duration = Duration::from_secs(5);
const REPO: &str = "VeraTools/Vera";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VersionCheckSource {
    Live,
    Cache,
    Unavailable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstallMethodSource {
    Provenance,
    Heuristic,
    Ambiguous,
    Unknown,
}

#[derive(Debug, Clone)]
pub struct InstallMethodResolution {
    pub install_method: Option<String>,
    pub detected_install_methods: Vec<String>,
    pub source: InstallMethodSource,
}

#[derive(Debug, Clone)]
pub struct BinaryVersionStatus {
    pub current_version: &'static str,
    pub latest_version: Option<String>,
    pub install_method: Option<String>,
    pub install_method_source: InstallMethodSource,
    pub detected_install_methods: Vec<String>,
    pub source: VersionCheckSource,
}

impl BinaryVersionStatus {
    pub fn update_available(&self) -> bool {
        self.latest_version
            .as_deref()
            .is_some_and(|latest| is_newer(latest, self.current_version))
    }

    pub fn update_command(&self) -> String {
        if self.install_method.is_some() && self.can_apply_update() {
            suggested_update_command(
                self.install_method.as_deref(),
                self.latest_version.as_deref(),
            )
        } else {
            "vera upgrade".to_string()
        }
    }

    pub fn can_apply_update(&self) -> bool {
        matches!(
            self.install_method_source,
            InstallMethodSource::Provenance | InstallMethodSource::Heuristic
        ) && self.install_method.is_some()
    }
}

pub fn current_version() -> &'static str {
    CURRENT_VERSION
}

/// Whether `CI` environment variable indicates a non-interactive CI run.
fn is_ci_env() -> bool {
    std::env::var("CI").is_ok_and(|value| {
        let v = value.trim();
        !v.is_empty() && !v.eq_ignore_ascii_case("0") && !v.eq_ignore_ascii_case("false")
    })
}

/// Run all update checks and print hints to stderr. Never fails — errors are
/// silently swallowed so the user's actual command output is never disrupted.
///
/// Passive nudges only run on interactive terminals outside CI and never mutate
/// installed skill files on disk.
pub fn print_nudges() {
    use std::io::IsTerminal;
    if std::env::var("VERA_NO_UPDATE_CHECK").is_ok()
        || is_ci_env()
        || !should_print_binary_hint(std::io::stderr().is_terminal())
    {
        return;
    }
    check_skill_staleness();
    check_binary_staleness();
}

// ---------------------------------------------------------------------------
// Skill version check
// ---------------------------------------------------------------------------

fn check_skill_staleness() {
    let home = match dirs::home_dir() {
        Some(h) => h,
        None => return,
    };

    let cwd = std::env::current_dir().ok();
    let skill_dirs = match crate::commands::agent::all_skill_paths(cwd.as_deref(), &home) {
        Ok(dirs) => dirs,
        Err(_) => return,
    };
    let stale_installs = stale_skill_installs(&skill_dirs);
    if stale_installs.is_empty() {
        return;
    }

    // Never silently mutate or overwrite skill files during passive commands;
    // advise the user to run `vera agent sync` explicitly.
    if let Some(hint) = format_skill_staleness_hint(&stale_installs, cwd.as_deref(), &home) {
        eprintln!("{hint}");
    }
}

fn read_skill_version(skill_dir: &Path) -> Option<String> {
    let version_file = skill_dir.join(".version");
    fs::read_to_string(version_file)
        .ok()
        .map(|s| s.trim().to_string())
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct StaleSkillInstall {
    path: PathBuf,
    version: String,
}

fn stale_skill_installs(skill_dirs: &[PathBuf]) -> Vec<StaleSkillInstall> {
    skill_dirs
        .iter()
        .filter_map(|dir| {
            let version = read_skill_version(dir)?;
            (version != CURRENT_VERSION).then(|| StaleSkillInstall {
                path: dir.clone(),
                version,
            })
        })
        .collect()
}

fn format_skill_staleness_hint(
    stale_installs: &[StaleSkillInstall],
    cwd: Option<&Path>,
    home: &Path,
) -> Option<String> {
    let first = stale_installs.first()?;
    let description = describe_skill_install(&first.path, cwd, home);
    let remaining = stale_installs.len().saturating_sub(1);
    let suffix = if remaining > 0 {
        format!(" (+{remaining} more)")
    } else {
        String::new()
    };

    Some(format!(
        "hint: stale {}: `{}` is v{}, binary is v{}{}. Refresh with `{}`.",
        description.label(),
        description.path,
        first.version,
        CURRENT_VERSION,
        suffix,
        description.refresh_command(),
    ))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SkillInstallScope {
    Global,
    Project,
    Unknown,
}

struct SkillInstallDescription {
    scope: SkillInstallScope,
    path: String,
}

impl SkillInstallDescription {
    fn label(&self) -> &'static str {
        match self.scope {
            SkillInstallScope::Global => "global Vera skill",
            SkillInstallScope::Project => "project Vera skill",
            SkillInstallScope::Unknown => "Vera skill",
        }
    }

    fn refresh_command(&self) -> &'static str {
        "vera agent sync"
    }
}

fn describe_skill_install(path: &Path, cwd: Option<&Path>, home: &Path) -> SkillInstallDescription {
    if let Some(cwd) = cwd
        && let Ok(relative) = path.strip_prefix(cwd)
    {
        return SkillInstallDescription {
            scope: SkillInstallScope::Project,
            path: format!("./{}", relative.display()),
        };
    }

    if let Ok(relative) = path.strip_prefix(home) {
        return SkillInstallDescription {
            scope: SkillInstallScope::Global,
            path: format!("~/{}", relative.display()),
        };
    }

    SkillInstallDescription {
        scope: SkillInstallScope::Unknown,
        path: path.display().to_string(),
    }
}

// ---------------------------------------------------------------------------
// Binary version check (cached GitHub API)
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize, Deserialize)]
struct UpdateCache {
    #[serde(default)]
    latest_version: Option<String>,
    checked_at_secs: u64,
    #[serde(default)]
    install_method: Option<String>,
    /// Distinguishes a cached "unknown"/"ambiguous" outcome from an older cache
    /// file that never stored install-method resolution.
    #[serde(default)]
    install_method_status: Option<String>,
    /// Timestamp of the last failed remote lookup so offline invocations back
    /// off instead of timing out synchronously on every command.
    #[serde(default)]
    last_failed_at_secs: Option<u64>,
}

fn cache_path() -> Option<PathBuf> {
    crate::state::vera_dir()
        .ok()
        .map(|dir| dir.join("update-check.json"))
}

/// Whether the "vera vX is available" hint should print: only on an
/// interactive terminal, so agent sessions with piped stderr do not get a hint
/// appended to every result.
fn should_print_binary_hint(stderr_is_terminal: bool) -> bool {
    stderr_is_terminal
}

fn check_binary_staleness() {
    use std::io::IsTerminal;
    if !should_print_binary_hint(std::io::stderr().is_terminal()) || is_ci_env() {
        return;
    }
    let now = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    // Passive nudges never spawn npm/bun/pip/uv subprocesses.
    let status =
        binary_version_status_inner(cache_path(), false, now, &resolve_install_method_passive);
    if let Some(latest) = status.latest_version.as_deref()
        && status.update_available()
    {
        print_binary_nudge(latest, &status);
    }
}

fn print_binary_nudge(latest: &str, status: &BinaryVersionStatus) {
    let update_cmd = status.update_command();
    if status.install_method_source == InstallMethodSource::Ambiguous {
        eprintln!(
            "hint: vera v{} is available (current: v{}). Multiple install methods were detected; run `vera upgrade` to choose the right update command.",
            latest, CURRENT_VERSION,
        );
    } else {
        eprintln!(
            "hint: vera v{} is available (current: v{}). Update: `{}`",
            latest, CURRENT_VERSION, update_cmd,
        );
    }
}

pub fn binary_version_status(force_refresh: bool) -> BinaryVersionStatus {
    let now = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let resolver: &dyn Fn() -> InstallMethodResolution = if force_refresh {
        &resolve_install_method
    } else {
        &resolve_install_method_passive
    };
    binary_version_status_inner(cache_path(), force_refresh, now, resolver)
}

/// `binary_version_status` with the cache location, the clock and the install
/// method fallback injected, so tests can drive it without touching `~/.vera`
/// or spawning package managers.
fn binary_version_status_inner(
    cache_file: Option<PathBuf>,
    force_refresh: bool,
    now: u64,
    resolve: &dyn Fn() -> InstallMethodResolution,
) -> BinaryVersionStatus {
    let Some(cache_file) = cache_file else {
        return status_from(None, resolve(), VersionCheckSource::Unavailable);
    };

    let cached = load_cache(&cache_file);

    if !force_refresh && let Some(cached) = cached.as_ref() {
        let fresh_version = cached.latest_version.is_some()
            && now.saturating_sub(cached.checked_at_secs) < CHECK_INTERVAL.as_secs();
        if fresh_version {
            let resolution = cached_install_method(cached).unwrap_or_else(resolve);
            return status_from(
                cached.latest_version.clone(),
                resolution,
                VersionCheckSource::Cache,
            );
        }
        let in_failure_backoff = cached
            .last_failed_at_secs
            .is_some_and(|failed_at| now.saturating_sub(failed_at) < FAILURE_BACKOFF.as_secs());
        if in_failure_backoff {
            let resolution = cached_install_method(cached).unwrap_or_else(resolve);
            let source = if cached.latest_version.is_some() {
                VersionCheckSource::Cache
            } else {
                VersionCheckSource::Unavailable
            };
            return status_from(cached.latest_version.clone(), resolution, source);
        }
    }

    let resolution = resolve();

    if let Some(latest) = fetch_latest_version() {
        let cache = UpdateCache {
            latest_version: Some(latest.clone()),
            checked_at_secs: now,
            install_method: resolution.install_method.clone(),
            install_method_status: Some(install_method_status_tag(resolution.source).to_string()),
            last_failed_at_secs: None,
        };
        let _ = save_cache(&cache_file, &cache);
        return status_from(Some(latest), resolution, VersionCheckSource::Live);
    }

    // Record failure backoff so offline commands do not stall for 5 seconds on
    // every subsequent invocation. Keep any previously cached install method
    // when passive resolution found none.
    let preserved_latest = cached.as_ref().and_then(|c| c.latest_version.clone());
    let preserved_checked_at = cached.as_ref().map_or(0, |c| c.checked_at_secs);
    let effective_resolution = if resolution.install_method.is_some() {
        resolution
    } else if let Some(cached_resolution) = cached.as_ref().and_then(cached_install_method) {
        cached_resolution
    } else {
        resolution
    };
    let backoff_cache = UpdateCache {
        latest_version: preserved_latest.clone(),
        checked_at_secs: preserved_checked_at,
        install_method: effective_resolution.install_method.clone(),
        install_method_status: Some(
            install_method_status_tag(effective_resolution.source).to_string(),
        ),
        last_failed_at_secs: Some(now),
    };
    let _ = save_cache(&cache_file, &backoff_cache);

    if let Some(latest) = preserved_latest {
        return status_from(
            Some(latest),
            effective_resolution,
            VersionCheckSource::Cache,
        );
    }

    status_from(None, effective_resolution, VersionCheckSource::Unavailable)
}

fn install_method_status_tag(source: InstallMethodSource) -> &'static str {
    match source {
        InstallMethodSource::Provenance => "provenance",
        InstallMethodSource::Heuristic => "heuristic",
        InstallMethodSource::Ambiguous => "ambiguous",
        InstallMethodSource::Unknown => "unknown",
    }
}

fn status_from(
    latest_version: Option<String>,
    resolution: InstallMethodResolution,
    source: VersionCheckSource,
) -> BinaryVersionStatus {
    BinaryVersionStatus {
        current_version: CURRENT_VERSION,
        latest_version,
        install_method: resolution.install_method,
        install_method_source: resolution.source,
        detected_install_methods: resolution.detected_install_methods,
        source,
    }
}

/// Rebuild an install method resolution from a cache entry, so a fresh cache
/// answers without re-running detection — including cached `"unknown"` and
/// `"ambiguous"` outcomes.
fn cached_install_method(cached: &UpdateCache) -> Option<InstallMethodResolution> {
    if let Some(method) = cached.install_method.clone() {
        let source = match cached.install_method_status.as_deref() {
            Some("provenance") => InstallMethodSource::Provenance,
            _ => InstallMethodSource::Heuristic,
        };
        return Some(InstallMethodResolution {
            detected_install_methods: vec![method.clone()],
            install_method: Some(method),
            source,
        });
    }
    match cached.install_method_status.as_deref() {
        Some("unknown") => Some(InstallMethodResolution {
            install_method: None,
            detected_install_methods: Vec::new(),
            source: InstallMethodSource::Unknown,
        }),
        Some("ambiguous") => Some(InstallMethodResolution {
            install_method: None,
            detected_install_methods: Vec::new(),
            source: InstallMethodSource::Ambiguous,
        }),
        _ => None,
    }
}

pub fn suggested_update_command(install_method: Option<&str>, version: Option<&str>) -> String {
    match install_method.and_then(|method| update_steps(method, version)) {
        Some(steps) => steps
            .iter()
            .map(|(program, args)| format_command(program, args))
            .collect::<Vec<_>>()
            .join(" && "),
        None => "vera upgrade".to_string(),
    }
}

/// The commands that move a wrapper-managed install to `version`, or to the
/// newest published package when the version is unknown. Pinning the version
/// makes a lagging package registry fail loudly instead of reinstalling the
/// running release, and the ephemeral runners leave any global package alone.
fn update_steps(method: &str, version: Option<&str>) -> Option<Vec<(&'static str, Vec<String>)>> {
    let tag = version.unwrap_or("latest");
    let install = || "install".to_string();
    Some(match method {
        "npm" => vec![(
            "npx",
            vec!["-y".into(), format!("@vera-ai/cli@{tag}"), install()],
        )],
        "bun" => vec![("bunx", vec![format!("@vera-ai/cli@{tag}"), install()])],
        "pip" => vec![
            (
                "pip",
                vec![
                    install(),
                    "--upgrade".into(),
                    version.map_or_else(|| "vera-ai".into(), |v| format!("vera-ai=={v}")),
                ],
            ),
            ("vera-ai", vec![install()]),
        ],
        "uv" => vec![("uvx", vec![format!("vera-ai@{tag}"), install()])],
        _ => return None,
    })
}

/// Compare two release tags. Returns true if `latest` > `current`.
///
/// Tags are semver (`major.minor.patch[-pre][+build]`), compared with full
/// precedence so pre-release identifiers order correctly (`0.6.0-rc.2` above
/// `0.6.0-rc.1`, `1.2.0` above all of its own pre-releases) instead of the old
/// behavior that parsed non-numeric segments as 0. A pre-release never counts
/// as newer than a stable version: GitHub's "latest release" endpoint only
/// serves stable tags, and a stable install must not be nudged onto an RC. A
/// tag that does not parse is never reported as newer.
fn is_newer(latest: &str, current: &str) -> bool {
    let parse = |tag: &str| -> Option<semver::Version> {
        let tag = tag.trim();
        let tag = tag.strip_prefix('v').unwrap_or(tag);
        semver::Version::parse(tag).ok()
    };
    let (Some(latest), Some(current)) = (parse(latest), parse(current)) else {
        return false;
    };
    let latest_is_prerelease = !latest.pre.is_empty();
    !(latest_is_prerelease && current.pre.is_empty()) && latest > current
}

fn fetch_latest_version() -> Option<String> {
    // Use a small blocking runtime since we're called from sync main().
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .ok()?;

    rt.block_on(async {
        let url = format!("https://api.github.com/repos/{}/releases/latest", REPO);
        let client = reqwest::Client::builder()
            .timeout(GITHUB_API_TIMEOUT)
            .build()
            .ok()?;
        let resp = client
            .get(&url)
            .header("User-Agent", format!("vera/{}", CURRENT_VERSION))
            .header("Accept", "application/vnd.github+json")
            .send()
            .await
            .ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let body: serde_json::Value = resp.json().await.ok()?;
        let tag = body.get("tag_name")?.as_str()?;
        Some(tag.strip_prefix('v').unwrap_or(tag).to_string())
    })
}

/// Passive install-method lookup that reads only local Vera state files
/// (`install.json` and `config.json`) without spawning external package
/// managers (`npm`, `bun`, `pip`, `uv`).
fn resolve_install_method_passive() -> InstallMethodResolution {
    if let Ok(provenance) = crate::state::load_install_provenance()
        && let Some(method) = provenance.install_method
    {
        return InstallMethodResolution {
            detected_install_methods: vec![method.clone()],
            install_method: Some(method),
            source: InstallMethodSource::Provenance,
        };
    }

    if let Ok(config) = crate::state::load_saved_config()
        && let Some(method) = config.install_method
    {
        return InstallMethodResolution {
            detected_install_methods: vec![method.clone()],
            install_method: Some(method),
            source: InstallMethodSource::Heuristic,
        };
    }

    InstallMethodResolution {
        install_method: None,
        detected_install_methods: Vec::new(),
        source: InstallMethodSource::Unknown,
    }
}

pub fn resolve_install_method() -> InstallMethodResolution {
    let passive = resolve_install_method_passive();
    if passive.install_method.is_some() {
        return passive;
    }

    let detected_install_methods = detect_install_methods();
    match detected_install_methods.as_slice() {
        [] => InstallMethodResolution {
            install_method: None,
            detected_install_methods,
            source: InstallMethodSource::Unknown,
        },
        [method] => InstallMethodResolution {
            install_method: Some(method.clone()),
            detected_install_methods,
            source: InstallMethodSource::Heuristic,
        },
        _ => InstallMethodResolution {
            install_method: None,
            detected_install_methods,
            source: InstallMethodSource::Ambiguous,
        },
    }
}

pub fn detect_install_methods() -> Vec<String> {
    let mut methods = Vec::new();

    if command_succeeds("npm", &["list", "-g", "--depth=0", "@vera-ai/cli"]) {
        methods.push("npm".to_string());
    }

    if let Ok(output) = Command::new(shell_command("bun"))
        .args(["pm", "ls", "-g"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        && String::from_utf8_lossy(&output.stdout).contains("@vera-ai/cli")
    {
        methods.push("bun".to_string());
    }

    if command_succeeds("pip", &["show", "vera-ai"]) {
        methods.push("pip".to_string());
    }

    if command_succeeds("uv", &["pip", "show", "vera-ai"]) {
        methods.push("uv".to_string());
    }

    methods
}

pub fn supported_update_methods() -> &'static [&'static str] {
    &["npm", "bun", "pip", "uv"]
}

pub fn apply_update_with_output(
    method: &str,
    version: &str,
    redirect_stdout_to_stderr: bool,
) -> Result<()> {
    let steps = update_steps(method, Some(version))
        .ok_or_else(|| anyhow!("unsupported install method: {method}"))?;
    for (program, args) in &steps {
        run_update_step(program, args, redirect_stdout_to_stderr)?;
    }
    Ok(())
}

fn command_succeeds(program: &str, args: &[&str]) -> bool {
    Command::new(shell_command(program))
        .args(args)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn run_update_step(program: &str, args: &[String], redirect_stdout_to_stderr: bool) -> Result<()> {
    // No stdin: the wrapper's `install` then skips the interactive agent
    // selector, and the upgraded binary refreshes installed skills itself.
    let status = if redirect_stdout_to_stderr {
        let mut child = Command::new(shell_command(program))
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .with_context(|| format!("failed to start `{program}`"))?;
        if let Some(mut stdout) = child.stdout.take() {
            let mut stderr = std::io::stderr();
            let _ = std::io::copy(&mut stdout, &mut stderr);
        }
        child
            .wait()
            .with_context(|| format!("failed waiting on `{program}`"))?
    } else {
        Command::new(shell_command(program))
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .status()
            .with_context(|| format!("failed to start `{program}`"))?
    };
    if status.success() {
        Ok(())
    } else {
        Err(anyhow!(
            "`{}` exited with status {}",
            format_command(program, args),
            status
                .code()
                .map(|code| code.to_string())
                .unwrap_or_else(|| "unknown".to_string())
        ))
    }
}

fn format_command<S: AsRef<str>>(program: &str, args: &[S]) -> String {
    std::iter::once(program)
        .chain(args.iter().map(AsRef::as_ref))
        .collect::<Vec<_>>()
        .join(" ")
}

/// npm's launchers are batch files on Windows; pip, uv and bun ship `.exe`s,
/// which `Command` finds without an extension.
fn shell_command(program: &str) -> String {
    if cfg!(windows) && matches!(program, "npm" | "npx") {
        format!("{program}.cmd")
    } else {
        program.to_string()
    }
}

fn load_cache(path: &Path) -> Option<UpdateCache> {
    let data = fs::read_to_string(path).ok()?;
    serde_json::from_str(&data).ok()
}

fn save_cache(path: &Path, cache: &UpdateCache) -> Option<()> {
    let data = serde_json::to_string(cache).ok()?;
    crate::helpers::write_file_atomic(path, data.as_bytes()).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn is_newer_works() {
        assert!(is_newer("0.4.0", "0.3.1"));
        assert!(is_newer("1.0.0", "0.99.99"));
        assert!(is_newer("0.3.2", "0.3.1"));
        assert!(!is_newer("0.3.1", "0.3.1"));
        assert!(!is_newer("0.3.0", "0.3.1"));
        assert!(is_newer("v0.4.0", "0.3.1"));
    }

    #[test]
    fn read_skill_version_missing_dir() {
        assert_eq!(read_skill_version(Path::new("/nonexistent/path")), None);
    }

    #[test]
    fn format_skill_staleness_hint_includes_path_and_count() {
        let hint = format_skill_staleness_hint(
            &[
                StaleSkillInstall {
                    path: PathBuf::from("/tmp/home/.codex/skills/vera"),
                    version: "0.9.18".to_string(),
                },
                StaleSkillInstall {
                    path: PathBuf::from("/tmp/project/.agents/skills/vera"),
                    version: "0.9.16".to_string(),
                },
            ],
            Some(Path::new("/tmp/project")),
            Path::new("/tmp/home"),
        )
        .unwrap();

        assert!(hint.contains("global Vera skill"));
        assert!(hint.contains("~/.codex/skills/vera"));
        assert!(hint.contains("0.9.18"));
        assert!(hint.contains("(+1 more)"));
        assert!(hint.contains("vera agent sync"));
    }

    #[test]
    fn suggested_update_command_known_methods() {
        assert_eq!(
            suggested_update_command(Some("npm"), Some("2.1.0")),
            "npx -y @vera-ai/cli@2.1.0 install"
        );
        assert_eq!(
            suggested_update_command(Some("bun"), None),
            "bunx @vera-ai/cli@latest install"
        );
        assert_eq!(
            suggested_update_command(Some("pip"), Some("2.1.0")),
            "pip install --upgrade vera-ai==2.1.0 && vera-ai install"
        );
        assert_eq!(
            suggested_update_command(Some("pip"), None),
            "pip install --upgrade vera-ai && vera-ai install"
        );
        assert_eq!(
            suggested_update_command(Some("uv"), Some("2.1.0")),
            "uvx vera-ai@2.1.0 install"
        );
        assert_eq!(suggested_update_command(None, None), "vera upgrade");
        assert_eq!(
            suggested_update_command(Some("unknown"), None),
            "vera upgrade"
        );
    }

    #[test]
    fn supported_update_methods_contains_all() {
        let methods = supported_update_methods();
        assert!(methods.contains(&"npm"));
        assert!(methods.contains(&"bun"));
        assert!(methods.contains(&"pip"));
        assert!(methods.contains(&"uv"));
    }

    #[test]
    fn binary_version_status_no_update_when_equal() {
        let status = BinaryVersionStatus {
            current_version: CURRENT_VERSION,
            latest_version: Some(CURRENT_VERSION.to_string()),
            install_method: Some("npm".to_string()),
            install_method_source: InstallMethodSource::Provenance,
            detected_install_methods: vec!["npm".to_string()],
            source: VersionCheckSource::Cache,
        };
        assert!(!status.update_available());
        assert!(status.can_apply_update());
    }

    #[test]
    fn binary_version_status_update_available() {
        let status = BinaryVersionStatus {
            current_version: "0.0.1",
            latest_version: Some("99.0.0".to_string()),
            install_method: Some("pip".to_string()),
            install_method_source: InstallMethodSource::Heuristic,
            detected_install_methods: vec!["pip".to_string()],
            source: VersionCheckSource::Live,
        };
        assert!(status.update_available());
        assert!(status.can_apply_update());
        assert!(status.update_command().contains("pip"));
    }

    #[test]
    fn binary_version_status_cannot_apply_when_ambiguous() {
        let status = BinaryVersionStatus {
            current_version: "0.0.1",
            latest_version: Some("99.0.0".to_string()),
            install_method: None,
            install_method_source: InstallMethodSource::Ambiguous,
            detected_install_methods: vec!["npm".to_string(), "pip".to_string()],
            source: VersionCheckSource::Live,
        };
        assert!(!status.can_apply_update());
        assert_eq!(status.update_command(), "vera upgrade");
    }

    #[test]
    fn binary_version_status_cannot_apply_when_unknown() {
        let status = BinaryVersionStatus {
            current_version: "0.0.1",
            latest_version: Some("99.0.0".to_string()),
            install_method: None,
            install_method_source: InstallMethodSource::Unknown,
            detected_install_methods: vec![],
            source: VersionCheckSource::Live,
        };
        assert!(!status.can_apply_update());
    }

    /// A resolver that records how often it ran and reports nothing, standing in
    /// for `resolve_install_method` without spawning any package manager.
    fn counting_resolver(calls: &Cell<usize>) -> impl Fn() -> InstallMethodResolution + '_ {
        || {
            calls.set(calls.get() + 1);
            InstallMethodResolution {
                install_method: None,
                detected_install_methods: Vec::new(),
                source: InstallMethodSource::Unknown,
            }
        }
    }

    fn write_cache(dir: &Path, install_method: Option<&str>, checked_at_secs: u64) -> PathBuf {
        let path = dir.join("update-check.json");
        save_cache(
            &path,
            &UpdateCache {
                latest_version: Some("99.0.0".to_string()),
                checked_at_secs,
                install_method: install_method.map(str::to_string),
                install_method_status: None,
                last_failed_at_secs: None,
            },
        )
        .expect("cache written");
        path
    }

    #[test]
    fn cached_unknown_status_skips_re_detection() {
        let dir = tempfile::tempdir().unwrap();
        let checked_at = 1_700_000_000;
        let path = dir.path().join("update-check.json");
        save_cache(
            &path,
            &UpdateCache {
                latest_version: Some("99.0.0".to_string()),
                checked_at_secs: checked_at,
                install_method: None,
                install_method_status: Some("unknown".to_string()),
                last_failed_at_secs: None,
            },
        )
        .unwrap();

        let calls = Cell::new(0);
        let status = binary_version_status_inner(
            Some(path),
            false,
            checked_at + 60,
            &counting_resolver(&calls),
        );
        assert_eq!(calls.get(), 0);
        assert_eq!(status.install_method_source, InstallMethodSource::Unknown);
    }

    #[test]
    fn failure_backoff_prevents_repeated_network_stalls() {
        let dir = tempfile::tempdir().unwrap();
        let failed_at = 1_700_000_000;
        let path = dir.path().join("update-check.json");
        save_cache(
            &path,
            &UpdateCache {
                latest_version: None,
                checked_at_secs: 0,
                install_method: None,
                install_method_status: Some("unknown".to_string()),
                last_failed_at_secs: Some(failed_at),
            },
        )
        .unwrap();

        let calls = Cell::new(0);
        let status = binary_version_status_inner(
            Some(path),
            false,
            failed_at + 60,
            &counting_resolver(&calls),
        );
        assert_eq!(calls.get(), 0);
        assert_eq!(status.source, VersionCheckSource::Unavailable);
        assert_eq!(status.latest_version, None);
    }

    #[test]
    fn binary_hint_only_prints_on_a_terminal() {
        assert!(should_print_binary_hint(true));
        assert!(!should_print_binary_hint(false));
    }

    #[test]
    fn fresh_cache_with_install_method_skips_detection() {
        let dir = tempfile::tempdir().unwrap();
        let checked_at = 1_700_000_000;
        let cache_file = write_cache(dir.path(), Some("npm"), checked_at);

        let calls = Cell::new(0);
        let status = binary_version_status_inner(
            Some(cache_file),
            false,
            checked_at + 60,
            &counting_resolver(&calls),
        );

        assert_eq!(
            calls.get(),
            0,
            "install method detection ran even though a fresh cache carried the method"
        );
        assert_eq!(status.source, VersionCheckSource::Cache);
        assert_eq!(status.latest_version.as_deref(), Some("99.0.0"));
        assert_eq!(status.install_method.as_deref(), Some("npm"));
        assert_eq!(status.install_method_source, InstallMethodSource::Heuristic);
        assert_eq!(status.detected_install_methods, vec!["npm".to_string()]);
        assert!(status.can_apply_update());
    }

    #[test]
    fn fresh_cache_without_install_method_falls_back_to_detection() {
        let dir = tempfile::tempdir().unwrap();
        let checked_at = 1_700_000_000;
        let cache_file = write_cache(dir.path(), None, checked_at);

        let calls = Cell::new(0);
        let status = binary_version_status_inner(
            Some(cache_file),
            false,
            checked_at + 60,
            &counting_resolver(&calls),
        );

        assert_eq!(calls.get(), 1);
        assert_eq!(status.source, VersionCheckSource::Cache);
        assert_eq!(status.install_method, None);
        assert_eq!(status.install_method_source, InstallMethodSource::Unknown);
    }

    #[test]
    fn missing_cache_path_still_resolves_the_install_method() {
        let calls = Cell::new(0);
        let status =
            binary_version_status_inner(None, false, 1_700_000_000, &counting_resolver(&calls));

        assert_eq!(calls.get(), 1);
        assert_eq!(status.source, VersionCheckSource::Unavailable);
        assert_eq!(status.latest_version, None);
    }

    #[test]
    fn format_command_joins_args() {
        assert_eq!(format_command("npm", &["update", "-g"]), "npm update -g");
        assert_eq!(format_command::<&str>("vera", &[]), "vera");
    }

    /// #183 regression: pre-release segments used to parse as 0, so tags like
    /// `1.2.0-beta` collapsed to `1.2.0` and pre-release ordering was lost.
    #[test]
    fn is_newer_orders_pre_release_tags_by_semver_precedence() {
        // A later RC outranks an earlier one; the old parser saw both as
        // `0.5.0` and missed the update.
        assert!(is_newer("0.6.0-rc.2", "0.6.0-rc.1"));
        assert!(is_newer("0.6.0-beta", "0.6.0-alpha"));

        // Stable beats its own pre-releases: a user on an RC gets the update.
        assert!(is_newer("0.6.0", "0.6.0-rc.1"));
        assert!(is_newer("v1.2.0", "v1.2.0-beta.11"));

        // Ordinary triples still compare numerically.
        assert!(is_newer("1.10.0", "1.9.9"));
        assert!(!is_newer("1.2.0", "1.2.1"));
    }

    #[test]
    fn is_newer_never_pushes_a_stable_install_onto_a_pre_release() {
        // Same triple with a pre-release suffix on latest: not an upgrade.
        assert!(!is_newer("1.2.1-rc.1", "1.2.1"));
        // Even a higher-triple RC is skipped for a stable current version.
        assert!(!is_newer("2.0.0-rc.1", "1.9.9"));
    }

    #[test]
    fn is_newer_treats_unparsable_tags_as_not_newer() {
        assert!(!is_newer("", "1.0.0"));
        assert!(!is_newer("not-a-version", "1.0.0"));
        assert!(!is_newer("1.2", "1.0.0"), "two-segment tag is not semver");
        // A broken current version must not trigger an update either.
        assert!(!is_newer("2.0.0", ""));
    }

    #[test]
    fn shell_command_returns_program() {
        // On non-Windows, shell_command returns the program as-is.
        if !cfg!(windows) {
            assert_eq!(shell_command("npm"), "npm");
        }
    }
}
