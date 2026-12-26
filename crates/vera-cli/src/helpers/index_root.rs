//! Index-root discovery, preparation, and freshness warnings.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

pub use vera_core::indexing::{find_index_root, missing_index_message};

static DIRECTORY_OVERRIDE: AtomicBool = AtomicBool::new(false);
static WORKTREE_OPTIONS: OnceLock<(vera_core::config::InferenceBackend, bool)> = OnceLock::new();

pub fn set_worktree_options(backend: vera_core::config::InferenceBackend, json: bool) {
    let _ = WORKTREE_OPTIONS.set((backend, json));
}

pub fn seed_worktree_index(cwd: &Path) -> anyhow::Result<Option<PathBuf>> {
    seed_worktree_index_with(cwd, None)
}

/// `config` overrides the saved configuration, so a command's own exclusions
/// apply to the seed's update too.
fn seed_worktree_index_with(
    cwd: &Path,
    config: Option<(
        &vera_core::config::VeraConfig,
        vera_core::config::InferenceBackend,
    )>,
) -> anyhow::Result<Option<PathBuf>> {
    let Some(seed) = vera_core::indexing::worktree::WorktreeSeed::prepare(cwd)? else {
        return Ok(None);
    };
    let (backend, json) = WORKTREE_OPTIONS
        .get()
        .copied()
        .unwrap_or_else(|| (vera_core::config::resolve_backend(None), false));
    let saved;
    let (config, backend) = match config {
        Some(config) => config,
        None => {
            let mut config = crate::state::load_runtime_config()?;
            config.adjust_for_backend(backend);
            saved = config;
            (&saved, backend)
        }
    };
    let runtime = tokio::runtime::Runtime::new()?;
    let seeded = runtime.block_on(seed.update_configured(config, backend))?;
    if !json {
        eprintln!("{}", seeded.note());
    }
    Ok(Some(seeded.root))
}

pub fn set_directory_override(enabled: bool) {
    DIRECTORY_OVERRIDE.store(enabled, Ordering::Relaxed);
}

/// Command prefix for hints that ask the user to run Vera on `repo_path`.
pub fn vera_command_hint(repo_path: &Path) -> String {
    vera_command(repo_path, DIRECTORY_OVERRIDE.load(Ordering::Relaxed))
}

fn vera_command(repo_path: &Path, explicit_root: bool) -> String {
    if explicit_root {
        vera_core::indexing::freshness::vera_command_for_repo(repo_path)
    } else {
        "vera".to_string()
    }
}

pub fn warn_if_index_stale(repo_path: &Path, indexing_config: &vera_core::config::IndexingConfig) {
    warn_if_index_stale_at(
        repo_path,
        indexing_config,
        DIRECTORY_OVERRIDE.load(Ordering::Relaxed),
    );
}

pub fn warn_if_index_stale_at(
    repo_path: &Path,
    indexing_config: &vera_core::config::IndexingConfig,
    explicit_root: bool,
) {
    match vera_core::indexing::detect_staleness(repo_path, indexing_config) {
        Ok(freshness) => {
            let command = vera_command(repo_path, explicit_root);
            if let Some(warning) = freshness.stale_warning(&command) {
                print_stale_warning(
                    &vera_core::indexing::index_dir(repo_path),
                    &freshness.summary(),
                    &warning,
                );
            }
        }
        Err(err) => {
            tracing::debug!(error = %err, "failed to check index freshness");
        }
    }
}

/// Name of the dedupe record persisted inside the index directory.
const STALE_WARNING_FILE: &str = "stale-warning.json";
/// Window in which an identical stale warning is printed at most once.
const STALE_WARNING_DEDUP_SECS: u64 = 600;

#[derive(serde::Deserialize)]
struct StaleWarningRecord {
    summary: String,
    warned_at_unix_secs: u64,
}

/// Whether the stale-index warning should print again: only when the stored
/// summary differs from the current one or the last print is older than the
/// dedupe window.
fn stale_warning_should_print(
    stored: Option<(&str, u64)>,
    current_summary: &str,
    now_unix_secs: u64,
) -> bool {
    match stored {
        Some((summary, warned_at)) => {
            summary != current_summary
                || now_unix_secs.saturating_sub(warned_at) >= STALE_WARNING_DEDUP_SECS
        }
        None => true,
    }
}

/// Print the stale-index warning, deduplicated per index: an identical warning
/// that was printed within [`STALE_WARNING_DEDUP_SECS`] is suppressed, and the
/// `{summary, warned_at_unix_secs}` record is rewritten on each print.
/// `VERA_STALE_WARNING_ALWAYS=1` bypasses the dedupe; any IO failure falls
/// back to printing.
fn print_stale_warning(index_dir: &Path, summary: &str, warning: &str) {
    let always = std::env::var("VERA_STALE_WARNING_ALWAYS").is_ok_and(|v| v == "1");
    if !always {
        let record_path = index_dir.join(STALE_WARNING_FILE);
        let stored = std::fs::read_to_string(&record_path)
            .ok()
            .and_then(|data| serde_json::from_str::<StaleWarningRecord>(&data).ok());
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        if !stale_warning_should_print(
            stored
                .as_ref()
                .map(|r| (r.summary.as_str(), r.warned_at_unix_secs)),
            summary,
            now,
        ) {
            return;
        }
        let stderr = std::io::stderr();
        let mut err = stderr.lock();
        let _ = writeln!(err, "{warning}");
        let record = serde_json::json!({"summary": summary, "warned_at_unix_secs": now});
        let _ = write_file_atomic(&record_path, record.to_string().as_bytes());
    } else {
        let stderr = std::io::stderr();
        let mut err = stderr.lock();
        let _ = writeln!(err, "{warning}");
    }
}

pub(crate) fn write_file_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::sync::atomic::AtomicU64;
    static COUNTER: AtomicU64 = AtomicU64::new(0);

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("tmp");
    let pid = std::process::id();
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = path.with_file_name(format!("{file_name}.tmp.{pid}.{seq}"));
    let write_res = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp_path)
        .and_then(|mut file| {
            file.write_all(bytes)?;
            file.sync_all()
        });
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

/// Resolve the index root for `cwd` via [`find_index_root`], printing the
/// `note: using index at <root>` line once when the root is an ancestor.
pub fn resolve_index_root(cwd: &Path) -> anyhow::Result<PathBuf> {
    resolve_index_root_with(cwd, None)
}

/// [`resolve_index_root`] that seeds a linked worktree with the caller's config.
pub fn resolve_index_root_with(
    cwd: &Path,
    config: Option<(
        &vera_core::config::VeraConfig,
        vera_core::config::InferenceBackend,
    )>,
) -> anyhow::Result<PathBuf> {
    let root = match find_index_root(cwd) {
        Some(root) => root,
        None => seed_worktree_index_with(cwd, config)?
            .or_else(|| find_index_root(cwd))
            .ok_or_else(|| anyhow::anyhow!(missing_index_message(cwd)))?,
    };
    if root != cwd {
        eprintln!("note: using index at {}", root.display());
    }
    Ok(root)
}

pub fn prepare_indexed_repo(
    indexing_config: &vera_core::config::IndexingConfig,
) -> anyhow::Result<(PathBuf, PathBuf)> {
    let cwd = std::env::current_dir()
        .map_err(|e| anyhow::anyhow!("failed to get current directory: {e}"))?;
    let (repo_root, index_dir) = super::timing::timed("index lookup", || check_index_format(&cwd))?;
    super::timing::timed("freshness", || {
        warn_if_index_stale(&repo_root, indexing_config);
    });
    Ok((repo_root, index_dir))
}

/// Resolve the index for `cwd` and require the current index format: legacy
/// suffixed rows would be silently wrong.
pub fn check_index_format(cwd: &Path) -> anyhow::Result<(PathBuf, PathBuf)> {
    let repo_root = resolve_index_root(cwd)?;
    let index_dir = vera_core::indexing::index_dir(&repo_root);
    let metadata_path = index_dir.join("metadata.db");
    if metadata_path.is_file()
        && let Ok(store) =
            vera_core::storage::metadata::MetadataStore::open_existing(&metadata_path)
        && !vera_core::indexing::freshness::index_format_is_current(&store)
    {
        anyhow::bail!(
            "Index format version mismatch (expected {}, found {:?}). Run `vera index {}` to rebuild the index.",
            vera_core::indexing::freshness::INDEX_FORMAT_VERSION,
            store
                .get_index_meta(vera_core::indexing::freshness::INDEX_FORMAT_VERSION_KEY)
                .unwrap_or(None),
            repo_root.display()
        );
    }
    Ok((repo_root, index_dir))
}

/// Additional repositories must already be indexed; unlike the primary they
/// never offer auto-indexing. Resolve ancestors before deduplicating roots.
pub fn resolve_additional_roots(
    primary: &Path,
    extras: &[PathBuf],
) -> anyhow::Result<Vec<PathBuf>> {
    let extras = extras
        .iter()
        .map(|path| {
            use anyhow::Context;
            let requested = path
                .canonicalize()
                .with_context(|| format!("Cannot resolve repository {}", path.display()))?;
            if !requested.is_dir() {
                anyhow::bail!("Repository is not a directory: {}", requested.display());
            }
            find_index_root(&requested).ok_or_else(|| {
                anyhow::anyhow!(
                    "No index found at {} or any parent directory. Run `vera index {}` first.",
                    requested.display(),
                    requested.display()
                )
            })
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    vera_core::retrieval::cross_index::search_roots(&primary.canonicalize()?, extras)
}

pub fn should_offer_auto_index(json_output: bool, is_terminal: bool) -> bool {
    !json_output && is_terminal
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn additional_roots_require_indexes_and_deduplicate_ancestors() {
        let scratch = PathBuf::from(std::env::var_os("HOME").unwrap()).join(".local/tmp");
        std::fs::create_dir_all(&scratch).unwrap();
        let primary = tempfile::tempdir_in(&scratch).unwrap();
        let extra = tempfile::tempdir_in(&scratch).unwrap();
        let err =
            resolve_additional_roots(primary.path(), &[extra.path().to_path_buf()]).unwrap_err();
        assert!(err.to_string().contains("No index found at"));
        assert!(!extra.path().join(".vera").exists());
        for root in [primary.path(), extra.path()] {
            std::fs::create_dir(root.join(".vera")).unwrap();
            std::fs::write(root.join(".vera/metadata.db"), []).unwrap();
            std::fs::create_dir(root.join("src")).unwrap();
        }
        assert_eq!(
            resolve_additional_roots(
                primary.path(),
                &[
                    primary.path().join("src"),
                    extra.path().to_path_buf(),
                    extra.path().join("src"),
                ]
            )
            .unwrap(),
            [
                primary.path().canonicalize().unwrap(),
                extra.path().canonicalize().unwrap()
            ]
        );
    }

    #[test]
    fn index_freshness_summary_formats_nonzero_counts() {
        let freshness = vera_core::indexing::IndexFreshness {
            files_added: 2,
            files_modified: 1,
            files_deleted: 3,
        };
        assert_eq!(freshness.summary(), "2 added, 1 modified, 3 deleted");
    }

    #[test]
    fn auto_index_offer_requires_human_output_and_a_terminal() {
        assert!(should_offer_auto_index(false, true));
        assert!(!should_offer_auto_index(true, true));
        assert!(!should_offer_auto_index(false, false));
        assert!(!should_offer_auto_index(true, false));
    }

    #[test]
    fn missing_index_message_preserves_the_cli_contract() {
        let message = missing_index_message(Path::new("/repo/sub/dir"));
        assert_eq!(
            message,
            "no index found in /repo/sub/dir or any parent directory. Run `vera index .` from the repository root (a first index can take minutes), or search with rg until it exists."
        );
    }

    #[test]
    fn missing_index_message_explains_saved_embeddings_from_an_ancestor() {
        let root = tempfile::tempdir().unwrap();
        let resume = root.path().join(".vera.resume");
        std::fs::create_dir(&resume).unwrap();
        std::fs::write(resume.join("embeddings.db"), []).unwrap();
        let message = missing_index_message(&root.path().join("src/nested"));
        assert!(message.contains("previous indexing run stopped early"));
        assert!(message.contains("`vera index` will resume from its saved embeddings"));
    }

    #[test]
    fn stale_warning_dedupe_suppresses_a_repeat_inside_the_window() {
        // No record: print.
        assert!(stale_warning_should_print(None, "1 added", 1_000));
        // Same summary inside the window: suppress.
        assert!(!stale_warning_should_print(
            Some(("1 added", 900)),
            "1 added",
            1_000
        ));
        // Same summary past the window: print again.
        assert!(stale_warning_should_print(
            Some(("1 added", 100)),
            "1 added",
            1_000
        ));
        // Changed summary inside the window: print.
        assert!(stale_warning_should_print(
            Some(("1 added", 900)),
            "2 added",
            1_000
        ));
    }
}
