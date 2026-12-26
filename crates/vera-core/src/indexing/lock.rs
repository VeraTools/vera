//! Filesystem lock for concurrent index builds.
//!
//! Prevents two `vera index` or eval harness processes from writing the same
//! repository's `.vera` directory at once. The lock is advisory and held for
//! the duration of a full index or update. Readers that would reuse an index
//! check the lock non-blockingly and treat a held lock as "not current" so
//! they never observe a half-written live index.

use std::collections::HashSet;
use std::fs::{File, OpenOptions, TryLockError};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use anyhow::{Context, Result};

use crate::CancellationToken;

/// Path of the lock file for a repository.
///
/// Sibling to `.vera` (e.g. `<repo>/.vera.lock`) so it is not inside the
/// directory that gets atomically swapped during publication.
pub fn lock_path_for_index_dir(index_dir: &Path) -> PathBuf {
    // Canonicalize the parent when possible so that a lock acquired on
    // `index_repository("/abs/repo")` is visible to
    // `is_locked_for_index_dir(index_dir("relative/repo"))` and vice versa.
    let parent = match index_dir.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    };
    let canonical_parent = if parent.exists() {
        parent.canonicalize().unwrap_or(parent)
    } else {
        parent
    };
    canonical_parent.join(format!(
        "{}.lock",
        index_dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(".vera")
    ))
}

/// Convenience wrapper when the caller has the repo root.
pub fn lock_path_for_repo(repo_path: &Path) -> PathBuf {
    // Use the canonical index_dir helper to stay in sync with layout.
    // Canonicalize repo_path when possible so that lock paths match the
    // pipeline's canonical `repo_root`.
    let canonical_repo = if repo_path.exists() {
        repo_path
            .canonicalize()
            .unwrap_or_else(|_| repo_path.to_path_buf())
    } else {
        repo_path.to_path_buf()
    };
    let idx_dir = super::pipeline::index_dir(&canonical_repo);
    lock_path_for_index_dir(&idx_dir)
}

fn process_locks() -> &'static Mutex<HashSet<PathBuf>> {
    static LOCKS: OnceLock<Mutex<HashSet<PathBuf>>> = OnceLock::new();
    LOCKS.get_or_init(|| Mutex::new(HashSet::new()))
}

fn acquire_in_process_try(lock_path: &Path) -> bool {
    let mut set = process_locks().lock().unwrap();
    if set.contains(lock_path) {
        false
    } else {
        set.insert(lock_path.to_path_buf());
        true
    }
}

fn release_in_process(lock_path: &Path) {
    let mut set = process_locks().lock().unwrap();
    set.remove(lock_path);
}

fn is_in_process_locked(lock_path: &Path) -> bool {
    let set = process_locks().lock().unwrap();
    set.contains(lock_path)
}

/// Exclusive lock guard. Held until dropped.
pub struct IndexLock {
    file: File,
    path: PathBuf,
}

impl IndexLock {
    /// Try to acquire the lock without blocking. Returns `Ok(None)` if another
    /// process or thread holds it.
    pub fn try_acquire_for_index_dir(index_dir: &Path) -> Result<Option<Self>> {
        Self::try_acquire(&lock_path_for_index_dir(index_dir))
    }

    pub fn try_acquire_for_repo(repo_path: &Path) -> Result<Option<Self>> {
        Self::try_acquire(&lock_path_for_repo(repo_path))
    }

    fn try_acquire(lock_path: &Path) -> Result<Option<Self>> {
        // Fast-path in-process check.
        if is_in_process_locked(lock_path) {
            return Ok(None);
        }
        let file = open_lock_file(lock_path)?;
        if !try_lock_exclusive(&file)? {
            return Ok(None);
        }
        // Now claim in-process slot. If another thread raced in between the
        // flock check and this claim, release flock and report contention.
        if !acquire_in_process_try(lock_path) {
            let _ = unlock(&file);
            return Ok(None);
        }
        Ok(Some(Self {
            file,
            path: lock_path.to_path_buf(),
        }))
    }

    /// Block until the lock is acquired.
    pub fn acquire_blocking_for_index_dir(index_dir: &Path) -> Result<Self> {
        let guard = Self::acquire_blocking(&lock_path_for_index_dir(index_dir))?;
        let parent = match index_dir.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        super::git_exclude::ensure(parent);
        Ok(guard)
    }

    /// Block until the lock is acquired or `cancellation` fires.
    pub fn acquire_blocking_for_index_dir_cancellable(
        index_dir: &Path,
        cancellation: &CancellationToken,
    ) -> Result<Self> {
        let lock_path = lock_path_for_index_dir(index_dir);
        let guard = Self::acquire_blocking_cancellable(&lock_path, cancellation)?;
        let parent = match index_dir.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        super::git_exclude::ensure(parent);
        Ok(guard)
    }

    pub fn acquire_blocking_for_repo(repo_path: &Path) -> Result<Self> {
        Self::acquire_blocking_for_index_dir(&super::pipeline::index_dir(repo_path))
    }

    fn acquire_blocking_cancellable(
        lock_path: &Path,
        cancellation: &CancellationToken,
    ) -> Result<Self> {
        loop {
            cancellation.check()?;
            if let Some(guard) = Self::try_acquire(lock_path)? {
                cancellation.check()?;
                return Ok(guard);
            }
            std::thread::sleep(Duration::from_millis(25));
        }
    }

    fn acquire_blocking(lock_path: &Path) -> Result<Self> {
        // Block on in-process contention first.
        loop {
            if acquire_in_process_try(lock_path) {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let file = open_lock_file(lock_path);
        let file = match file {
            Ok(file) => file,
            Err(err) => {
                release_in_process(lock_path);
                return Err(err);
            }
        };
        // The platform lock blocks on inter-process contention.
        let result = lock_exclusive_blocking(&file)
            .with_context(|| format!("failed to lock {}", lock_path.display()));
        if result.is_err() {
            // Ensure in-process slot is released on failure.
            release_in_process(lock_path);
        }
        result.map(|_| Self {
            file,
            path: lock_path.to_path_buf(),
        })
    }

    /// Non-blocking check: true if the index is currently locked for writing.
    ///
    /// Never creates `.vera.lock` when it does not exist, and opens read-only
    /// on Unix so read-only callers can inspect locks without write permissions.
    pub fn is_locked_for_index_dir(index_dir: &Path) -> bool {
        let lock_path = lock_path_for_index_dir(index_dir);
        Self::is_locked(&lock_path)
    }

    pub fn is_locked_for_repo(repo_path: &Path) -> bool {
        Self::is_locked(&lock_path_for_repo(repo_path))
    }

    fn is_locked(lock_path: &Path) -> bool {
        if is_in_process_locked(lock_path) {
            return true;
        }
        let mut opts = OpenOptions::new();
        #[cfg(unix)]
        opts.read(true);
        #[cfg(not(unix))]
        opts.read(true).write(true);
        let file = match opts.open(lock_path) {
            Ok(f) => f,
            Err(_) => return false,
        };
        match try_lock_exclusive(&file) {
            Ok(true) => {
                // We acquired it, so it was not locked. Release immediately.
                let _ = unlock(&file);
                false
            }
            Ok(false) => true,
            Err(_) => false,
        }
    }
}

impl Drop for IndexLock {
    fn drop(&mut self) {
        let _ = unlock(&self.file);
        release_in_process(&self.path);
    }
}

fn try_lock_exclusive(file: &File) -> Result<bool> {
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(true),
            Err(TryLockError::WouldBlock) => return Ok(false),
            Err(TryLockError::Error(err)) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(TryLockError::Error(err)) => return Err(err).context("file try_lock failed"),
        }
    }
}

pub(super) fn lock_exclusive_blocking(file: &File) -> Result<()> {
    loop {
        match file.lock() {
            Ok(()) => return Ok(()),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err).context("file lock failed"),
        }
    }
}

fn unlock(file: &File) -> Result<()> {
    loop {
        match file.unlock() {
            Ok(()) => return Ok(()),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err).context("file unlock failed"),
        }
    }
}

fn open_lock_file(lock_path: &Path) -> Result<File> {
    OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(lock_path)
        .map_err(|err| {
            let mut message = format!("failed to open lock file {}", lock_path.display());
            if matches!(
                err.kind(),
                io::ErrorKind::PermissionDenied | io::ErrorKind::ReadOnlyFilesystem
            ) {
                message.push_str(
                    ". Vera keeps its index in the project directory, so make that directory writable or index a writable copy",
                );
            }
            anyhow::Error::new(err).context(message)
        })
}

#[cfg(all(test, any(unix, windows)))]
mod tests {
    use super::*;
    use std::process::{Child, Command, Stdio};
    use std::time::{Duration, Instant};

    #[cfg(unix)]
    #[test]
    fn a_read_only_project_directory_gets_a_next_step() {
        use std::os::unix::fs::PermissionsExt;
        let repo = tempfile::tempdir().unwrap();
        let read_only = std::fs::Permissions::from_mode(0o555);
        std::fs::set_permissions(repo.path(), read_only).unwrap();
        if File::create(repo.path().join("probe")).is_ok() {
            return; // root ignores directory permissions
        }
        let err = IndexLock::acquire_blocking_for_repo(repo.path())
            .err()
            .unwrap();
        assert!(
            format!("{err:#}").contains("make that directory writable"),
            "{err:#}"
        );
    }

    #[test]
    fn index_lock_excludes_other_processes_and_releases() {
        let repo = tempfile::tempdir().unwrap();
        let index_dir = super::super::pipeline::index_dir(repo.path());
        let guard = IndexLock::acquire_blocking_for_index_dir(&index_dir).unwrap();
        let probe = "indexing::lock::tests::index_lock_contention_probe";
        crate::test_env::run_env_test(
            probe,
            &[
                ("VERA_LOCK_TEST_REPO", Some(repo.path().to_str().unwrap())),
                ("VERA_LOCK_TEST_EXPECTED", Some("locked")),
            ],
        );
        drop(guard);
        crate::test_env::run_env_test(
            probe,
            &[
                ("VERA_LOCK_TEST_REPO", Some(repo.path().to_str().unwrap())),
                ("VERA_LOCK_TEST_EXPECTED", Some("unlocked")),
            ],
        );
    }

    #[test]
    #[ignore = "driven by index_lock_excludes_other_processes_and_releases"]
    fn index_lock_contention_probe() {
        let repo = PathBuf::from(std::env::var_os("VERA_LOCK_TEST_REPO").unwrap());
        let expected_locked = std::env::var("VERA_LOCK_TEST_EXPECTED").unwrap() == "locked";
        assert_eq!(IndexLock::is_locked_for_repo(&repo), expected_locked);
        assert_eq!(
            IndexLock::try_acquire_for_repo(&repo).unwrap().is_none(),
            expected_locked,
        );
    }

    struct ChildGuard(Child);

    impl Drop for ChildGuard {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    #[test]
    fn blocking_acquisition_waits_for_other_process_to_release() {
        let repo = tempfile::tempdir().unwrap();
        let guard = IndexLock::acquire_blocking_for_repo(repo.path()).unwrap();
        let ready = repo.path().join("ready");
        let acquired = repo.path().join("acquired");
        let mut child = ChildGuard(
            Command::new(std::env::current_exe().unwrap())
                .args([
                    "indexing::lock::tests::index_lock_blocking_probe",
                    "--exact",
                    "--ignored",
                    "--nocapture",
                ])
                .env("VERA_LOCK_TEST_REPO", repo.path())
                .stdout(Stdio::null())
                .spawn()
                .unwrap(),
        );
        let deadline = Instant::now() + Duration::from_secs(10);
        while !ready.exists() {
            assert!(child.0.try_wait().unwrap().is_none(), "child exited early");
            assert!(Instant::now() < deadline, "child did not reach the lock");
            std::thread::sleep(Duration::from_millis(10));
        }
        std::thread::sleep(Duration::from_millis(100));
        assert!(
            !acquired.exists(),
            "child acquired a lock held by its parent"
        );
        assert!(child.0.try_wait().unwrap().is_none(), "child did not block");
        drop(guard);
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(status) = child.0.try_wait().unwrap() {
                assert!(
                    status.success(),
                    "child failed after lock release: {status}"
                );
                break;
            }
            assert!(
                Instant::now() < deadline,
                "child stayed blocked after release"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(acquired.exists());
        assert!(
            IndexLock::try_acquire_for_repo(repo.path())
                .unwrap()
                .is_some()
        );
    }

    #[test]
    #[ignore = "driven by blocking_acquisition_waits_for_other_process_to_release"]
    fn index_lock_blocking_probe() {
        let repo = PathBuf::from(std::env::var_os("VERA_LOCK_TEST_REPO").unwrap());
        std::fs::write(repo.join("ready"), "ready").unwrap();
        let _guard = IndexLock::acquire_blocking_for_repo(&repo).unwrap();
        std::fs::write(repo.join("acquired"), "acquired").unwrap();
    }

    #[test]
    fn blocking_open_error_releases_in_process_slot() {
        let repo = tempfile::tempdir().unwrap();
        let lock_path = lock_path_for_repo(repo.path());
        std::fs::create_dir(&lock_path).unwrap();
        assert!(IndexLock::acquire_blocking(&lock_path).is_err());
        assert!(!is_in_process_locked(&lock_path));
        std::fs::remove_dir(&lock_path).unwrap();
        let guard = IndexLock::acquire_blocking(&lock_path).unwrap();
        assert!(is_in_process_locked(&lock_path));
        drop(guard);
        assert!(!is_in_process_locked(&lock_path));
    }

    #[test]
    fn is_locked_does_not_create_lock_file_and_normalizes_bare_relative_dir() {
        let repo = tempfile::tempdir().unwrap();
        let idx_dir = repo.path().join(".vera");
        let lock_path = lock_path_for_index_dir(&idx_dir);
        assert!(!lock_path.exists());
        assert!(!IndexLock::is_locked_for_index_dir(&idx_dir));
        assert!(
            !lock_path.exists(),
            "read-only lock inspection must not create .vera.lock"
        );
        assert_eq!(
            lock_path_for_index_dir(Path::new(".vera")),
            lock_path_for_repo(Path::new("."))
        );
    }
}
