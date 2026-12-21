//! Containment helpers for paths resolved against a project root.
//!
//! File reads inside a repository use `cap_std::fs::Dir` rather than
//! check-then-open path canonicalization; this module resolves the canonical
//! project root once per query so callers can open a capability directory.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

/// Canonicalize the project root that `index_dir` lives in.
///
/// Resolve this once per query and reuse it: containment compares against a
/// canonicalized root, so the root itself has to be canonical for files under a
/// symlinked root to match.
pub(crate) fn canonical_project_root(index_dir: &Path) -> Result<PathBuf> {
    let parent = index_dir
        .parent()
        .ok_or_else(|| anyhow::anyhow!("Cannot determine project root from index dir"))?;
    // A relative index dir such as `.vera` has an empty parent, which names the
    // current directory rather than nothing.
    let root = if parent.as_os_str().is_empty() {
        Path::new(".")
    } else {
        parent
    };
    root.canonicalize()
        .with_context(|| format!("failed to canonicalize project root: {}", root.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_project_root_is_the_index_dir_parent() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("repo");
        std::fs::create_dir_all(&root).unwrap();
        let expected = root.canonicalize().unwrap();
        let resolved = canonical_project_root(&root.join(".vera")).unwrap();
        assert_eq!(resolved, expected);
    }

    #[test]
    fn relative_index_dir_takes_the_current_directory_as_the_root() {
        // `Path::new(".vera").parent()` is `""`, not `None`, and a trailing
        // slash is normalized away before the parent is taken, so both spellings
        // have to land on the current directory.
        let cwd = std::env::current_dir().unwrap().canonicalize().unwrap();
        assert_eq!(canonical_project_root(Path::new(".vera")).unwrap(), cwd);
        assert_eq!(canonical_project_root(Path::new(".vera/")).unwrap(), cwd);
    }
}
