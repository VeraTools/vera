//! Index construction and maintenance.
//!
//! This module is responsible for:
//! - Orchestrating the indexing pipeline (discover → parse → chunk → embed → store)
//! - Building BM25 full-text indexes via Tantivy
//! - Building flat SIMD vector indexes with SQLite rowid mappings
//! - Incremental update logic (detect changed files, re-index only those)

pub(crate) mod checkpoint;
pub mod estimate;
pub(crate) mod file_stamp;
pub mod freshness;
mod git_exclude;
pub(crate) mod ingest;
pub mod lock;
pub mod pipeline;
pub mod progress;
mod telemetry;
pub mod update;
pub mod worktree;

pub use telemetry::PhaseSecs;

pub use estimate::{IndexEstimate, estimate_index};
pub use freshness::{IndexFreshness, detect_staleness};
pub use pipeline::{
    FULL_TEXT_ONLY_MODE, FileError, INDEX_MODE_KEY, IndexProgress, IndexSummary, index_dir,
    index_repository, index_repository_with_progress,
    index_repository_with_progress_and_cancellation_with_replace, is_full_text_only,
};
pub use update::{
    UpdateOptions, UpdateProgress, UpdateSummary, content_hash, update_repository,
    update_repository_with_options_and_progress,
    update_repository_with_options_and_progress_and_cancellation, update_repository_with_progress,
};

/// Whether a repository has index metadata, rather than just a stray `.vera/`.
pub fn index_exists(root: &std::path::Path) -> bool {
    index_dir(root).join("metadata.db").is_file()
}

/// Whether `repo_root` already has a complete, current-format index (or a
/// recoverable `.vera.old` directory awaiting startup recovery).
///
/// Stray `.vera/` directories, missing tables, format mismatches, retired
/// character-cap chunking, and unlocked interrupted updates return `false` so
/// `vera index` can rebuild them without `--replace`.
pub fn usable_index_exists(repo_root: &std::path::Path) -> bool {
    usable_index_exists_inner(repo_root, false)
}

pub(crate) fn usable_index_exists_under_lock(repo_root: &std::path::Path) -> bool {
    usable_index_exists_inner(repo_root, true)
}

/// Fail, naming the command that fixes it, when the index at `repo_root` is
/// damaged, too old, or left incomplete by an interrupted update. Reads both databases in full.
pub fn check_index_health(repo_root: &std::path::Path) -> anyhow::Result<()> {
    use crate::storage::{damaged_index_error, sqlite_file_is_intact};

    let dir = index_dir(repo_root);
    let metadata = dir.join("metadata.db");
    let store = crate::storage::metadata::MetadataStore::open_existing(&metadata)?;
    if !sqlite_file_is_intact(&metadata)
        || crate::storage::bm25::Bm25Index::open_existing(&dir.join("bm25")).is_err()
    {
        return Err(damaged_index_error(&metadata));
    }
    if !freshness::index_format_is_current(&store) {
        anyhow::bail!(
            "the index at {} was made by another Vera version. Run `{} index .` to rebuild it.",
            dir.display(),
            freshness::vera_command_for_repo(repo_root)
        );
    }
    freshness::ensure_index_chunking_compatible(&store, repo_root)?;
    freshness::ensure_index_complete_with_store(&dir, &store)?;
    if pipeline::store_is_full_text_only(&store)? {
        return Ok(());
    }
    let vectors = dir.join("vectors.db");
    let dim = store
        .get_index_meta("embedding_dim")?
        .and_then(|dim| dim.parse().ok());
    if let Some(dim) = dim
        && (!sqlite_file_is_intact(&vectors)
            || crate::storage::vector::VectorStore::open_existing_readonly(&vectors, dim).is_err())
    {
        return Err(damaged_index_error(&vectors));
    }
    Ok(())
}

fn usable_index_exists_inner(repo_root: &std::path::Path, lock_held: bool) -> bool {
    let idx_dir = index_dir(repo_root);
    let old_dir = pipeline::sibling_index_dir(&idx_dir, "old");
    let store_dir = if idx_dir.exists() {
        idx_dir.clone()
    } else if old_dir.exists() {
        old_dir
    } else {
        return false;
    };
    if !crate::storage::bm25::Bm25Index::is_valid_dir(&store_dir.join("bm25")) {
        return false;
    }
    let Ok(store) =
        crate::storage::metadata::MetadataStore::open_existing(&store_dir.join("metadata.db"))
    else {
        return false;
    };
    let complete = if lock_held {
        store
            .get_index_meta(freshness::INDEX_COMPLETE_KEY)
            .is_ok_and(|value| value.as_deref() != Some("0"))
    } else {
        freshness::ensure_index_complete_with_store(&idx_dir, &store).is_ok()
    };
    freshness::index_format_is_current(&store)
        && complete
        && freshness::ensure_index_chunking_compatible(&store, repo_root).is_ok()
}

/// Refuse to create or replace an index that overlaps `VERA_HOME`, the legacy
/// `~/.vera` home directory, or a directory containing Vera home payloads
/// (such as `config.json`, `credentials.json`, or `models/`).
pub(crate) fn ensure_not_vera_home(idx_dir: &std::path::Path) -> anyhow::Result<()> {
    let canonical_idx = canonicalize_allowing_missing(idx_dir);

    if let Ok(vera_home) = crate::local_models::vera_home_dir() {
        let canonical_home = canonicalize_allowing_missing(&vera_home);
        if paths_overlap(&canonical_idx, &canonical_home) {
            anyhow::bail!(
                "refusing to index into {} because it overlaps VERA_HOME ({}); choose a project directory instead",
                idx_dir.display(),
                vera_home.display()
            );
        }
    }

    if let Some(user_home) = dirs::home_dir() {
        let legacy_home = canonicalize_allowing_missing(&user_home.join(".vera"));
        if paths_overlap(&canonical_idx, &legacy_home) {
            anyhow::bail!(
                "refusing to index into {} because it overlaps the legacy Vera home directory ({}); choose a project directory instead",
                idx_dir.display(),
                legacy_home.display()
            );
        }
    }

    // Also guard any directory that already contains Vera home payloads
    // without an index `metadata.db` (e.g., if `VERA_HOME` changed).
    if idx_dir.is_dir() && !idx_dir.join("metadata.db").is_file() {
        const HOME_SENTINELS: [&str; 5] =
            ["config.json", "credentials.json", "models", "lib", "venv"];
        if HOME_SENTINELS
            .iter()
            .any(|name| idx_dir.join(name).exists())
        {
            anyhow::bail!(
                "refusing to overwrite {} because it contains Vera home files (config/credentials/models) rather than a repository index",
                idx_dir.display()
            );
        }
    }

    // When indexing a relocated/former Vera home directory itself, `idx_dir` is
    // `<old_home>/.vera` while Vera payloads live in `<old_home>`. Require
    // Vera-specific home markers on the parent so ordinary project repos with a
    // `lib/` or `models/` directory are never rejected.
    if let Some(repo_root) = idx_dir.parent()
        && repo_root.is_dir()
        && !repo_root.join("metadata.db").is_file()
    {
        let has_vera_home_markers = (repo_root.join("config.json").is_file()
            && (repo_root.join("install.json").is_file()
                || repo_root.join("update-check.json").is_file()))
            || (repo_root.join("credentials.json").is_file()
                && repo_root.join("config.json").is_file()
                && repo_root.join("models").is_dir());
        if has_vera_home_markers {
            anyhow::bail!(
                "refusing to index {} because it appears to be a Vera home directory rather than a repository",
                repo_root.display()
            );
        }
    }
    Ok(())
}

fn canonicalize_allowing_missing(path: &std::path::Path) -> std::path::PathBuf {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(path)
    } else {
        path.to_path_buf()
    };
    if let Ok(canon) = abs.canonicalize() {
        return canon;
    }
    // Walk up to the nearest existing ancestor, canonicalize it, then re-append
    // the non-existent tail components so relative and missing paths compare cleanly.
    let mut existing = abs.as_path();
    let mut tail = Vec::new();
    while !existing.exists() {
        let Some(name) = existing.file_name() else {
            break;
        };
        tail.push(name.to_os_string());
        let Some(parent) = existing.parent() else {
            break;
        };
        if parent.as_os_str().is_empty() {
            break;
        }
        existing = parent;
    }
    let mut resolved = existing
        .canonicalize()
        .unwrap_or_else(|_| existing.to_path_buf());
    for component in tail.into_iter().rev() {
        resolved.push(component);
    }
    resolved
}

fn paths_overlap(a: &std::path::Path, b: &std::path::Path) -> bool {
    a == b || a.starts_with(b) || b.starts_with(a)
}

/// Refuse to overwrite a usable index unless `replace_existing` is set.
pub fn ensure_replaceable(
    repo_root: &std::path::Path,
    replace_existing: bool,
) -> anyhow::Result<()> {
    ensure_replaceable_inner(repo_root, replace_existing, false)
}

pub(crate) fn ensure_replaceable_under_lock(
    repo_root: &std::path::Path,
    replace_existing: bool,
) -> anyhow::Result<()> {
    ensure_replaceable_inner(repo_root, replace_existing, true)
}

fn ensure_replaceable_inner(
    repo_root: &std::path::Path,
    replace_existing: bool,
    lock_held: bool,
) -> anyhow::Result<()> {
    let idx_dir = index_dir(repo_root);
    ensure_not_vera_home(&idx_dir)?;
    if !replace_existing && !lock_held {
        let old_dir = pipeline::sibling_index_dir(&idx_dir, "old");
        if !idx_dir.exists()
            && old_dir.exists()
            && let Ok(Some(_guard)) = lock::IndexLock::try_acquire_for_index_dir(&idx_dir)
        {
            let _ = pipeline::recover_index_directories(&idx_dir);
        }
    }
    if !replace_existing && usable_index_exists_inner(repo_root, lock_held) {
        anyhow::bail!(
            "index already exists at {}. Run `vera update` to refresh changed files, or pass `--replace` to rebuild from scratch.",
            index_dir(repo_root).display()
        );
    }
    Ok(())
}

/// Walk up from `start` and return the nearest directory containing an index,
/// stopping at a linked git worktree's root (an index above it belongs to
/// another checkout).
///
/// Indexed paths are stored relative to that root, so a CLI command or MCP
/// server started in a subdirectory must use the ancestor's index rather than
/// look for (or create) one of its own. A bare `.vera/` is not an index: the
/// legacy Vera home (`~/.vera`) and stray directories must not match.
pub fn find_index_root(start: &std::path::Path) -> Option<std::path::PathBuf> {
    for candidate in start.ancestors() {
        if index_exists(candidate) {
            return Some(candidate.to_path_buf());
        }
        // An index above a linked worktree describes another checkout's files.
        if worktree::is_linked_worktree_root(candidate) {
            return None;
        }
    }
    None
}

/// Why `root` is too broad to index without an explicit request, if it is:
/// a filesystem root or the user's home directory. Automatic indexing (the
/// MCP server's first search) refuses these; `vera index <dir>` still works.
pub fn broad_root_reason(root: &std::path::Path) -> Option<&'static str> {
    let resolved = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    if resolved.parent().is_none() {
        return Some("it is a filesystem root");
    }
    let home = dirs::home_dir().map(|home| home.canonicalize().unwrap_or(home));
    (home.as_deref() == Some(resolved.as_path())).then_some("it is the home directory")
}

/// Indexing succeeds without creating an index when there is nothing to index.
pub fn no_indexable_files_message(root: &std::path::Path) -> String {
    format!(
        "no indexable files were found in {}, so there is no index to search. Run Vera from a directory with source files, or check .gitignore and .veraignore.",
        root.display()
    )
}

/// Guidance for commands that require an index but could not find one.
pub fn missing_index_message(root: &std::path::Path) -> String {
    // The lock file shows that indexing already ran here, so repeating
    // "run `vera index .`" may lead nowhere. Only then is a file walk worth it.
    if lock::lock_path_for_repo(root).is_file()
        && crate::discovery::discover_files(root, &crate::config::IndexingConfig::default())
            .is_ok_and(|found| found.files.is_empty() && found.error_skipped == 0)
    {
        return no_indexable_files_message(root);
    }
    let mut message = format!(
        "no index found in {} or any parent directory. Run `vera index .` from the repository root (a first index can take minutes), or search with rg until it exists.",
        root.display()
    );
    if root
        .ancestors()
        .any(|root| root.join(".vera.resume/embeddings.db").is_file())
    {
        message.push_str("\nA previous indexing run stopped early; `vera index` will resume from its saved embeddings.");
    }
    if let Some(worktree) = worktree::linked_worktree(root) {
        message.push_str(&format!(
            "\nThis is a linked git worktree. No usable main-checkout index could be seeded from {}. Run `vera index .` from {} to create this worktree's own index.",
            index_dir(&worktree.main).display(),
            worktree.root.display()
        ));
    }
    message
}

/// Truncate embedding vectors to at most `max_dim` dimensions.
///
/// This supports Matryoshka-style dimension reduction: Qwen3 embeddings
/// retain good retrieval quality at lower dimensions, and truncation
/// dramatically reduces index storage size.
///
/// Returns the actual stored dimensionality.
pub(crate) fn truncate_embeddings(embeddings: &mut [(String, Vec<f32>)], max_dim: usize) -> usize {
    if max_dim == 0 || embeddings.is_empty() {
        return embeddings.first().map(|(_, v)| v.len()).unwrap_or(0);
    }

    let original_dim = embeddings.first().map(|(_, v)| v.len()).unwrap_or(0);
    if original_dim <= max_dim {
        return original_dim;
    }

    tracing::debug!(
        original_dim,
        truncated_dim = max_dim,
        "truncating embedding vectors"
    );

    for (_, vec) in embeddings.iter_mut() {
        vec.truncate(max_dim);
        vec.shrink_to_fit();
    }

    max_dim
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_index_root_walks_up_to_the_nearest_index() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("repo");
        let nested = root.join("crates/foo/src");
        std::fs::create_dir_all(root.join(".vera")).unwrap();
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(root.join(".vera").join("metadata.db"), []).unwrap();
        let other = temp.path().join("noindex/sub");
        std::fs::create_dir_all(&other).unwrap();

        assert_eq!(find_index_root(&root), Some(root.clone()));
        assert_eq!(find_index_root(&nested), Some(root));
        assert_eq!(find_index_root(&other), None);
    }

    #[test]
    fn find_index_root_ignores_a_bare_vera_directory_without_an_index() {
        // The legacy Vera home (`~/.vera`) and stray directories hold models
        // and config, never a searchable index.
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home");
        let project = home.join("src/project");
        std::fs::create_dir_all(home.join(".vera")).unwrap();
        std::fs::create_dir_all(&project).unwrap();
        assert_eq!(find_index_root(&project), None);

        std::fs::write(home.join(".vera").join("metadata.db"), []).unwrap();
        assert_eq!(find_index_root(&project), Some(home.clone()));
        assert_eq!(find_index_root(&home), Some(home));
    }

    #[test]
    fn broad_roots_are_the_filesystem_root_and_home() {
        assert!(broad_root_reason(std::path::Path::new("/")).is_some());
        if let Some(home) = dirs::home_dir() {
            assert!(broad_root_reason(&home).is_some());
        }
        let project = tempfile::tempdir().unwrap();
        assert_eq!(broad_root_reason(project.path()), None);
    }

    #[test]
    fn ensure_not_vera_home_rejects_vera_home_payload_dir() {
        let temp = tempfile::tempdir().unwrap();
        let fake_home = temp.path().join(".vera");
        std::fs::create_dir_all(&fake_home).unwrap();
        std::fs::write(fake_home.join("config.json"), "{}").unwrap();
        let err = ensure_not_vera_home(&fake_home).unwrap_err();
        assert!(err.to_string().contains("Vera home files"));
    }
}
