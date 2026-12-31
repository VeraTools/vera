//! File discovery: walk directory tree, respect .gitignore, exclude defaults.
//!
//! This module discovers source files for indexing by:
//! - Walking the directory tree using the `ignore` crate (respects .gitignore)
//! - Applying default exclusion patterns (.git, node_modules, target, etc.)
//! - Detecting and skipping binary files (content heuristics + extension checks)
//! - Handling large files (skip above configurable threshold)
//!
//! # Architecture
//!
//! Uses the `ignore` crate which natively supports:
//! - `.gitignore` patterns (hierarchical, all levels)
//! - Global gitignore
//! - `.ignore` files
//! - Custom override patterns

mod explain;

pub use explain::explain_path;

use std::collections::HashMap;
use std::fmt;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use cap_std::ambient_authority;
use cap_std::fs::{Dir, File as CapFile, OpenOptions as CapOpenOptions};
use ignore::overrides::{Override, OverrideBuilder};
use ignore::{WalkBuilder, WalkState};
use rayon::prelude::*;
use tracing::{debug, warn};

use crate::CancellationToken;
use crate::config::IndexingConfig;

/// A discovered source file ready for indexing.
#[derive(Debug, Clone)]
pub struct DiscoveredFile {
    /// Absolute path to the file.
    pub absolute_path: PathBuf,
    /// Repository-relative path (for chunk metadata).
    pub relative_path: String,
    /// File size in bytes.
    pub size: u64,
    /// True when discovery already verified the file's metadata stamp matches
    /// the stored fingerprint, so freshness classification can skip re-stating.
    pub(crate) stamp_matched: bool,
}

/// Result of the file discovery process.
#[derive(Clone)]
pub struct DiscoveryResult {
    /// Files that passed all filters and are ready to index.
    pub files: Vec<DiscoveredFile>,
    /// Number of files skipped because they were binary.
    pub binary_skipped: usize,
    /// Number of files skipped because they exceeded the size threshold.
    pub large_skipped: usize,
    /// Relative paths and sizes (bytes) of files skipped because they exceeded the size threshold.
    pub large_skipped_paths: Vec<(String, u64)>,
    /// Number of files skipped due to read errors (permissions, etc.).
    pub error_skipped: usize,
    /// Relative path prefixes (or `""` for root/unlocalized errors) where
    /// traversal or read errors occurred, so incremental updates do not treat
    /// unreadable subtrees as deletions.
    pub(crate) error_prefixes: Vec<String>,
    /// Capability for descriptor-relative reads below the discovered root.
    pub(crate) root_dir: Arc<Dir>,
}

impl fmt::Debug for DiscoveryResult {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DiscoveryResult")
            .field("files", &self.files)
            .field("binary_skipped", &self.binary_skipped)
            .field("large_skipped", &self.large_skipped)
            .field("large_skipped_paths", &self.large_skipped_paths)
            .field("error_skipped", &self.error_skipped)
            .finish()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PathDecision {
    Indexed,
    Excluded,
    Missing,
    Directory,
    OutsideRoot,
}

impl std::fmt::Display for PathDecision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let value = match self {
            Self::Indexed => "indexed",
            Self::Excluded => "excluded",
            Self::Missing => "missing",
            Self::Directory => "directory",
            Self::OutsideRoot => "outside_root",
        };
        write!(f, "{value}")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PathReason {
    Indexed,
    Missing,
    Directory,
    NonRegularFile,
    OutsideRoot,
    DefaultExclude,
    SecretFile,
    CliExclude,
    Veraignore,
    DotIgnore,
    Gitignore,
    GitExclude,
    GitGlobal,
    TooLarge,
    EmptyFile,
    BinaryExtension,
    BinaryContent,
}

impl std::fmt::Display for PathReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let value = match self {
            Self::Indexed => "indexed",
            Self::Missing => "missing",
            Self::Directory => "directory",
            Self::NonRegularFile => "non_regular_file",
            Self::OutsideRoot => "outside_root",
            Self::DefaultExclude => "default_exclude",
            Self::SecretFile => "secret_file",
            Self::CliExclude => "cli_exclude",
            Self::Veraignore => "veraignore",
            Self::DotIgnore => "dot_ignore",
            Self::Gitignore => "gitignore",
            Self::GitExclude => "git_exclude",
            Self::GitGlobal => "git_global",
            Self::TooLarge => "too_large",
            Self::EmptyFile => "empty_file",
            Self::BinaryExtension => "binary_extension",
            Self::BinaryContent => "binary_content",
        };
        write!(f, "{value}")
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct PathExplanation {
    pub input_path: String,
    pub absolute_path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub relative_path: Option<String>,
    pub decision: PathDecision,
    pub reason: PathReason,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pattern: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub details: Option<String>,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct IgnoreStrategy {
    pub(super) use_gitignore: bool,
    pub(super) use_veraignore: bool,
}

#[derive(Debug, Clone)]
pub(super) struct IgnoreMatchExplanation {
    pub(super) reason: PathReason,
    pub(super) source: Option<String>,
    pub(super) pattern: Option<String>,
    pub(super) details: Option<String>,
}

#[derive(Debug, Clone)]
pub(super) enum IgnoreDecision {
    None,
    Whitelist(IgnoreMatchExplanation),
    Ignore(IgnoreMatchExplanation),
}

/// Known binary file extensions (skip without content inspection).
///
/// Categories: compiled objects, archives, images, audio/video, fonts,
/// documents, databases, JVM bytecode, .NET, lock files, compiled Python, WASM.
#[rustfmt::skip]
const BINARY_EXTENSIONS: &[&str] = &[
    "o", "obj", "a", "lib", "so", "dylib", "dll", "exe", "com",
    "zip", "tar", "gz", "bz2", "xz", "7z", "rar", "zst",
    "png", "jpg", "jpeg", "gif", "bmp", "ico", "webp", "tiff", "tif",
    "mp3", "mp4", "avi", "mov", "wav", "flac", "ogg", "webm", "mkv",
    "ttf", "otf", "woff", "woff2", "eot",
    "pdf", "doc", "docx", "xls", "xlsx", "ppt", "pptx",
    "db", "sqlite", "sqlite3",
    "class", "jar", "war", "ear",
    "pdb", "nupkg",
    "lockb",
    "pyc", "pyo",
    "wasm",
    "bin", "dat", "pak",
];

/// Files that normally hold private keys, passwords or tokens (gitignore syntax).
///
/// Indexed text is returned to coding agents and, in API mode, sent to the
/// embedding provider. A saved `indexing.default_excludes` list replaces the
/// built-in one, so these are kept apart from it to reach existing installs.
/// Templates such as `.env.example` match no pattern and stay searchable.
const SECRET_FILE_PATTERNS: &[&str] = &[
    ".env",
    ".env.local",
    ".env.*.local",
    ".env.{dev,development,prod,production,staging,stage,test,testing,qa,uat,preview}",
    "*.pem",
    "*.key",
    "*.p8",
    "*.ppk",
    "*.{p12,pfx,jks,keystore}",
    "id_{rsa,dsa,ecdsa,ed25519}",
    "id_{ecdsa,ed25519}_sk",
    "{.,_}netrc",
    ".pypirc",
    ".pgpass",
    ".dockercfg",
    "**/.aws/credentials",
    "**/.cargo/credentials",
    "**/.cargo/credentials.toml",
    "**/.docker/config.json",
    "**/.kube/config",
    ".vault-token",
    ".git-credentials",
    ".htpasswd",
    "credentials.json",
    "secrets.json",
    "*.tfstate",
    "*.tfstate.backup",
    "*.tfstate.*.backup",
];

/// Read a source file as UTF-8, replacing invalid sequences lossily.
///
/// Discovery already excludes binary files, so a file that reaches this
/// helper is considered text; strict `read_to_string` would skip text files
/// with stray invalid bytes (mixed encodings, latin-1 notes). Lossy decoding
/// indexes them instead of silently dropping them from the index.
///
/// This compatibility wrapper is for callers that cannot provide a containing
/// directory capability. Indexed reads use [`read_source_lossy_at`] instead.
pub fn read_source_lossy(path: &Path) -> std::io::Result<String> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name = path.file_name().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "source path does not name a file",
        )
    })?;
    let dir = Dir::open_ambient_dir(parent, ambient_authority())?;
    read_source_lossy_at(&dir, Path::new(file_name))
}

/// Open a regular file through an already-open directory capability.
///
/// On Unix, passes `O_NONBLOCK` so a FIFO cannot hang the thread waiting for a
/// writer, and optionally passes `O_NOFOLLOW` so discovery refuses symlinks
/// atomically. Verifies `metadata().is_file()` through the open handle.
fn open_regular_file_at(
    root_dir: &Dir,
    relative_path: &Path,
    nofollow: bool,
) -> std::io::Result<CapFile> {
    let mut opts = CapOpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use cap_std::fs::OpenOptionsExt;
        let flags = libc::O_NONBLOCK | if nofollow { libc::O_NOFOLLOW } else { 0 };
        opts.custom_flags(flags);
    }
    #[cfg(windows)]
    if nofollow {
        use cap_std::fs::OpenOptionsExt;
        // FILE_FLAG_OPEN_REPARSE_POINT opens a symlink/reparse point itself so
        // `file.metadata()` exposes it instead of following it.
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        opts.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    #[cfg(not(any(unix, windows)))]
    let _ = nofollow;

    #[cfg(windows)]
    let file = {
        use cap_std::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        let file = root_dir.open_with(relative_path, &opts)?;
        let meta = file.metadata()?;
        if nofollow
            && (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
            && !meta.file_type().is_symlink()
        {
            // Non-symlink reparse points (e.g. OneDrive cloud placeholders or
            // NTFS Dedup files) should be opened normally so we read real content.
            let mut plain = CapOpenOptions::new();
            plain.read(true);
            root_dir.open_with(relative_path, &plain)?
        } else {
            file
        }
    };
    #[cfg(not(windows))]
    let file = root_dir.open_with(relative_path, &opts)?;
    let meta = file.metadata()?;
    if (nofollow && meta.file_type().is_symlink()) || !meta.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "path is not a regular file",
        ));
    }
    Ok(file)
}

/// Read a source file through an already-open directory capability.
///
/// `relative_path` is resolved relative to `root_dir`. The capability follows
/// symlinks that resolve within the directory tree and rejects paths that would
/// escape it. The file descriptor used for the read is closed when this call
/// returns. The whole file is read; callers that need the true file content
/// (hashing, parsing) use this variant.
pub fn read_source_lossy_at(root_dir: &Dir, relative_path: &Path) -> std::io::Result<String> {
    let mut file = open_regular_file_at(root_dir, relative_path, false)?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    Ok(lossy_utf8(bytes))
}

/// Read a source file through an already-open directory capability, reading at
/// most `limit` bytes.
///
/// The first `limit + 1` bytes are read so truncation is detected without a
/// separate stat; a file larger than `limit` fails with
/// [`std::io::ErrorKind::FileTooLarge`] instead of returning partial content,
/// so the existing too-large policy applies rather than a silent truncate
/// (#208). Query-time readers call this so a file that grew after indexing is
/// skipped instead of being read into memory whole.
pub fn read_source_lossy_capped(
    root_dir: &Dir,
    relative_path: &Path,
    limit: u64,
) -> std::io::Result<String> {
    let mut file = open_regular_file_at(root_dir, relative_path, false)?;
    let mut bytes = Vec::new();
    (&mut file)
        .take(limit.saturating_add(1))
        .read_to_end(&mut bytes)?;

    if bytes.len() as u64 > limit {
        return Err(std::io::Error::new(
            std::io::ErrorKind::FileTooLarge,
            format!("file exceeds the {limit}-byte read limit"),
        ));
    }

    Ok(lossy_utf8(bytes))
}

/// Decode source bytes to UTF-8, replacing invalid sequences lossily.
///
/// Discovery already excludes binary files, so this helper handles text files
/// with stray invalid bytes (mixed encodings, latin-1 notes) by indexing them
/// instead of dropping them from the index.
fn lossy_utf8(bytes: Vec<u8>) -> String {
    match String::from_utf8(bytes) {
        Ok(text) => text,
        Err(err) => String::from_utf8_lossy(err.as_bytes()).into_owned(),
    }
}

/// Open a directory capability for descriptor-relative source reads.
pub(crate) fn open_root_dir(root: &Path) -> Result<Arc<Dir>> {
    Dir::open_ambient_dir(root, ambient_authority())
        .map(Arc::new)
        .with_context(|| format!("failed to open source root: {}", root.display()))
}

/// Strip Windows `\\?\` / `\\?\UNC\` verbatim prefixes for path prefix matching.
#[cfg(windows)]
fn strip_verbatim_prefix(path: &Path) -> PathBuf {
    let raw = path.to_string_lossy();
    if let Some(unc) = raw.strip_prefix(r"\\?\UNC\") {
        PathBuf::from(format!(r"\\{unc}"))
    } else if let Some(rest) = raw.strip_prefix(r"\\?\") {
        PathBuf::from(rest)
    } else {
        path.to_path_buf()
    }
}

#[cfg(not(windows))]
fn strip_verbatim_prefix(path: &Path) -> PathBuf {
    path.to_path_buf()
}

/// Strip `canonical_root` (or optional un-canonicalized `raw_root`, plus
/// Windows verbatim-stripped equivalents) from an absolute `path`.
pub(super) fn strip_root_prefix(
    canonical_root: &Path,
    raw_root: Option<&Path>,
    path: &Path,
) -> Option<PathBuf> {
    if let Ok(rel) = path.strip_prefix(canonical_root) {
        return Some(rel.to_path_buf());
    }
    if let Some(raw) = raw_root
        && let Ok(rel) = path.strip_prefix(raw)
    {
        return Some(rel.to_path_buf());
    }
    #[cfg(windows)]
    {
        let stripped_path = strip_verbatim_prefix(path);
        let stripped_canonical = strip_verbatim_prefix(canonical_root);
        if let Ok(rel) = stripped_path.strip_prefix(&stripped_canonical) {
            return Some(rel.to_path_buf());
        }
        if let Some(raw) = raw_root {
            let stripped_raw = strip_verbatim_prefix(raw);
            if let Ok(rel) = stripped_path.strip_prefix(&stripped_raw) {
                return Some(rel.to_path_buf());
            }
        }
    }
    #[cfg(not(windows))]
    let _ = strip_verbatim_prefix;
    None
}

/// The directory exclusions discovery applies, reusable without walking a tree.
///
/// Built from the same `build_overrides` patterns `discover_files` installs on
/// its walker, so a caller that has to classify a single path (the MCP file
/// watcher deciding whether an event is worth an update cycle) cannot drift from
/// what indexing actually skips.
pub struct ExclusionMatcher {
    canonical_root: PathBuf,
    raw_root: Option<PathBuf>,
    overrides: Override,
}

impl ExclusionMatcher {
    /// Build a matcher rooted at `root` for the given indexing configuration.
    pub fn new(root: &Path, config: &IndexingConfig) -> Result<Self> {
        let abs_raw = if root.is_absolute() {
            root.to_path_buf()
        } else {
            std::env::current_dir()
                .unwrap_or_else(|_| PathBuf::from("."))
                .join(root)
        };
        let canonical_root = root
            .canonicalize()
            .with_context(|| format!("failed to resolve path: {}", root.display()))?;
        let raw_root = (abs_raw != canonical_root).then_some(abs_raw);
        let overrides = build_overrides(&canonical_root, config)?;
        Ok(Self {
            canonical_root,
            raw_root,
            overrides,
        })
    }

    /// True if `path` lies in, or is, a directory discovery excludes.
    ///
    /// Paths outside the root are reported as not excluded: the caller cannot
    /// classify them against these patterns, and treating them as excluded would
    /// silently drop work.
    pub fn is_excluded(&self, path: &Path) -> bool {
        let Some(relative) =
            strip_root_prefix(&self.canonical_root, self.raw_root.as_deref(), path)
        else {
            return false;
        };
        if path.is_dir() && !self.overrides.matched(&relative, true).is_none() {
            return true;
        }
        override_matches_path_or_any_parents(&self.overrides, &relative)
    }
}

/// Discover source files in a directory tree.
///
/// Walks the directory respecting .gitignore patterns and default exclusions.
/// Skips binary files and files exceeding the size threshold.
pub fn discover_files(root: &Path, config: &IndexingConfig) -> Result<DiscoveryResult> {
    discover_files_with_cancellation(root, config, &CancellationToken::new())
}

/// Discover source files while cooperatively observing cancellation.
pub fn discover_files_with_cancellation(
    root: &Path,
    config: &IndexingConfig,
    cancellation: &CancellationToken,
) -> Result<DiscoveryResult> {
    discover_files_with_fingerprints(root, config, cancellation, None)
}

/// Known text files with matching fingerprints need no binary-content read.
#[cfg(test)]
pub(crate) fn discover_files_with_stamps(
    root: &Path,
    config: &IndexingConfig,
    cancellation: &CancellationToken,
    known_stamps: Option<&HashMap<String, String>>,
) -> Result<DiscoveryResult> {
    discover_files_with_stamp_lookup(root, config, cancellation, |rel_path| {
        known_stamps.and_then(|stamps| stamps.get(rel_path).map(String::as_str))
    })
}

/// Discover source files using stored metadata fingerprints directly, without
/// cloning a separate `HashMap<String, String>`.
pub(crate) fn discover_files_with_fingerprints(
    root: &Path,
    config: &IndexingConfig,
    cancellation: &CancellationToken,
    stored: Option<&HashMap<String, crate::storage::metadata::FileFingerprint>>,
) -> Result<DiscoveryResult> {
    discover_files_with_stamp_lookup(root, config, cancellation, |rel_path| {
        stored
            .and_then(|map| map.get(rel_path))
            .and_then(|fp| fp.file_stamp.as_deref())
    })
}

fn ignore_error_path(err: &ignore::Error) -> Option<&Path> {
    match err {
        ignore::Error::WithPath { path, .. } => Some(path.as_path()),
        ignore::Error::WithDepth { err, .. } | ignore::Error::WithLineNumber { err, .. } => {
            ignore_error_path(err)
        }
        ignore::Error::Loop { child, .. } => Some(child.as_path()),
        _ => None,
    }
}

fn relative_error_prefix(path: Option<&Path>, root: &Path) -> String {
    let Some(path) = path else {
        return String::new();
    };
    let rel = path.strip_prefix(root).unwrap_or(path);
    let raw = rel.to_string_lossy();
    #[cfg(windows)]
    let text = raw.replace('\\', "/");
    #[cfg(not(windows))]
    let text = raw;
    text.trim_matches('/').to_string()
}

fn discover_files_with_stamp_lookup<'a, F>(
    root: &Path,
    config: &IndexingConfig,
    cancellation: &CancellationToken,
    known_stamp: F,
) -> Result<DiscoveryResult>
where
    F: Fn(&str) -> Option<&'a str> + Sync,
{
    cancellation.check()?;
    let root = root
        .canonicalize()
        .with_context(|| format!("failed to resolve path: {}", root.display()))?;
    let root_dir = open_root_dir(&root)?;

    let strategy = determine_ignore_strategy(&root, config)?;

    let mut walker = WalkBuilder::new(&root);
    walker
        .hidden(false)
        .git_ignore(strategy.use_gitignore)
        .git_global(strategy.use_gitignore)
        .git_exclude(strategy.use_gitignore)
        .require_git(false)
        .ignore(!config.no_ignore);

    if strategy.use_veraignore {
        walker.add_custom_ignore_filename(".veraignore");
    }

    // Add default directory exclusions and CLI --exclude patterns as overrides.
    let overrides = build_overrides(&root, config)?;
    walker.overrides(overrides);

    // Buffer discovered paths and error prefixes per worker thread and flush
    // once on thread drop instead of locking a shared Mutex for every entry.
    struct WorkerCollector<'a> {
        shared: &'a Mutex<(Vec<PathBuf>, usize, Vec<String>)>,
        files: Vec<PathBuf>,
        errors: usize,
        error_prefixes: Vec<String>,
    }

    impl Drop for WorkerCollector<'_> {
        fn drop(&mut self) {
            if self.files.is_empty() && self.errors == 0 && self.error_prefixes.is_empty() {
                return;
            }
            let mut guard = self
                .shared
                .lock()
                .expect("discovery collector mutex poisoned");
            guard.0.append(&mut self.files);
            guard.1 += self.errors;
            guard.2.append(&mut self.error_prefixes);
        }
    }

    let collected = Mutex::new((Vec::new(), 0usize, Vec::<String>::new()));
    walker.build_parallel().run(|| {
        let root_for_worker = root.clone();
        let mut local = WorkerCollector {
            shared: &collected,
            files: Vec::new(),
            errors: 0,
            error_prefixes: Vec::new(),
        };
        Box::new(move |entry| {
            if cancellation.is_cancelled() {
                return WalkState::Quit;
            }
            match entry {
                Ok(entry) => {
                    // Keep only regular files. `file_type()` reports the entry's own type,
                    // so a symlink is skipped rather than indexed through its target: the
                    // walker does not follow links, and resolving one here would pull
                    // content from outside the repository under an in-repository path.
                    if entry.file_type().is_some_and(|ft| ft.is_file()) {
                        local.files.push(entry.into_path());
                    }
                }
                Err(err) => {
                    warn!("file discovery error: {err}");
                    local.errors += 1;
                    local.error_prefixes.push(relative_error_prefix(
                        ignore_error_path(&err),
                        &root_for_worker,
                    ));
                }
            }
            WalkState::Continue
        })
    });
    cancellation.check()?;
    let (mut candidates, mut error_skipped, mut error_prefixes) = collected
        .into_inner()
        .expect("discovery collector mutex poisoned");
    candidates.sort();

    // Preserve the calling thread's test-only sniff counter while the work
    // moves to Rayon workers. Each worker contributes only this call's reads.
    #[cfg(test)]
    let sniffs_before = BINARY_SNIFFS.with(|count| count.get());
    #[cfg(test)]
    let sniffs = std::sync::atomic::AtomicUsize::new(0);
    let outcomes: Vec<_> = candidates
        .par_iter()
        .map(|path| {
            cancellation.check()?;
            #[cfg(test)]
            let before = BINARY_SNIFFS.with(|count| count.get());
            let outcome = discover_file(path, &root, &root_dir, config, &known_stamp);
            #[cfg(test)]
            sniffs.fetch_add(
                BINARY_SNIFFS.with(|count| count.get()) - before,
                std::sync::atomic::Ordering::Relaxed,
            );
            Ok(outcome)
        })
        .collect::<Result<_>>()?;
    cancellation.check()?;
    #[cfg(test)]
    BINARY_SNIFFS
        .with(|count| count.set(sniffs_before + sniffs.load(std::sync::atomic::Ordering::Relaxed)));

    let mut files = Vec::new();
    let mut binary_skipped = 0usize;
    let mut large_skipped_paths = Vec::new();
    // Indexed parallel collection keeps candidate order, so counters and path
    // lists are folded deterministically even when workers finish out of order.
    for outcome in outcomes {
        match outcome {
            DiscoveryOutcome::File(file) => files.push(file),
            DiscoveryOutcome::Binary => binary_skipped += 1,
            DiscoveryOutcome::Large(path, size) => large_skipped_paths.push((path, size)),
            DiscoveryOutcome::Error(rel_path) => {
                error_skipped += 1;
                #[cfg(windows)]
                let rel_path = rel_path.replace('\\', "/");
                error_prefixes.push(rel_path);
            }
            DiscoveryOutcome::Skipped => {}
        }
    }
    // Sort for deterministic output (including lossily decoded path names).
    files.sort_by(|a, b| a.relative_path.cmp(&b.relative_path));
    error_prefixes.sort();
    error_prefixes.dedup();
    Ok(DiscoveryResult {
        files,
        binary_skipped,
        large_skipped: large_skipped_paths.len(),
        large_skipped_paths,
        error_skipped,
        error_prefixes,
        root_dir,
    })
}

enum DiscoveryOutcome {
    File(DiscoveredFile),
    Binary,
    Large(String, u64),
    Error(String),
    Skipped,
}

fn discover_file<'a, F>(
    path: &Path,
    root: &Path,
    root_dir: &Dir,
    config: &IndexingConfig,
    known_stamp: &F,
) -> DiscoveryOutcome
where
    F: Fn(&str) -> Option<&'a str>,
{
    let relative_path = match path.strip_prefix(root) {
        Ok(rel) => rel.to_string_lossy().to_string(),
        Err(_) => path.to_string_lossy().to_string(),
    };

    #[cfg(unix)]
    if let Some(known) = known_stamp(&relative_path)
        && let Ok(metadata) = root_dir.symlink_metadata(Path::new(&relative_path))
        && metadata.is_file()
        && let Some(stamp) = crate::indexing::file_stamp::from_metadata(&metadata)
        && stamp.value() == known
        && metadata.len() > 0
        && metadata.len() <= config.max_file_size_bytes
        && !is_binary_extension(path)
    {
        return DiscoveryOutcome::File(DiscoveredFile {
            absolute_path: path.to_path_buf(),
            relative_path,
            size: metadata.len(),
            stamp_matched: true,
        });
    }

    // Open once with O_NONBLOCK | O_NOFOLLOW (Unix) and stat through the handle,
    // so symlinks, FIFOs, and size/binary checks all observe the same regular file.
    let mut file = match open_regular_file_at(root_dir, Path::new(&relative_path), true) {
        Ok(file) => file,
        Err(err) if is_non_regular_or_symlink_error(&err) => {
            debug!(
                "skipping non-regular or symlinked path {}: {err}",
                path.display()
            );
            return DiscoveryOutcome::Skipped;
        }
        Err(err) => {
            warn!("cannot open {}: {err}", path.display());
            return DiscoveryOutcome::Error(relative_path);
        }
    };
    let size = match file.metadata() {
        Ok(metadata) => metadata.len(),
        Err(err) => {
            warn!("cannot read metadata for {}: {err}", path.display());
            return DiscoveryOutcome::Error(relative_path);
        }
    };

    // Skip large files.
    if size > config.max_file_size_bytes {
        debug!(
            "skipping large file: {} ({} bytes > {} max)",
            path.display(),
            size,
            config.max_file_size_bytes
        );
        return DiscoveryOutcome::Large(relative_path, size);
    }

    // Skip empty files.
    if size == 0 {
        return DiscoveryOutcome::Skipped;
    }

    // Skip binary files by extension.
    if is_binary_extension(path) {
        debug!("skipping binary (extension): {}", path.display());
        return DiscoveryOutcome::Binary;
    }

    // Skip binary files by content detection (read first 8KB).
    #[cfg(windows)]
    let known_text = known_stamp(&relative_path).is_some_and(|known| {
        crate::indexing::file_stamp::from_handle(&file)
            .ok()
            .flatten()
            .is_some_and(|stamp| stamp.value() == known)
    });
    #[cfg(not(windows))]
    let known_text = false;
    #[cfg(not(any(unix, windows)))]
    let _ = known_stamp;
    if !known_text {
        match is_binary_file(&mut file) {
            Ok(true) => {
                debug!("skipping binary (content): {}", path.display());
                return DiscoveryOutcome::Binary;
            }
            Ok(false) => {}
            Err(err) => {
                warn!(
                    "cannot read file for binary check: {} — {err}",
                    path.display()
                );
                return DiscoveryOutcome::Error(relative_path);
            }
        }
    }

    DiscoveryOutcome::File(DiscoveredFile {
        absolute_path: path.to_path_buf(),
        relative_path,
        size,
        stamp_matched: known_text,
    })
}

fn is_non_regular_or_symlink_error(err: &std::io::Error) -> bool {
    #[cfg(unix)]
    if err.raw_os_error() == Some(libc::ELOOP) {
        return true;
    }
    err.kind() == std::io::ErrorKind::InvalidInput
}

pub(super) struct OverrideSpec {
    pub reason: PathReason,
    pub source: &'static str,
    pub pattern: String,
    pub override_glob: String,
    pub details: &'static str,
}

impl OverrideSpec {
    /// `server.PEM` holds the same key as `server.pem`. Other patterns name
    /// real directories or come from the user, so they match exactly.
    pub(super) fn ignores_case(&self) -> bool {
        self.reason == PathReason::SecretFile
    }
}

/// Single source of truth for discovery override patterns shared by
/// `build_overrides` and `explain_path`.
pub(super) fn override_specs(config: &IndexingConfig) -> Vec<OverrideSpec> {
    let mut specs = Vec::new();
    if !config.no_default_excludes {
        for pattern in &config.default_excludes {
            specs.push(OverrideSpec {
                reason: PathReason::DefaultExclude,
                source: "default excludes",
                pattern: pattern.clone(),
                override_glob: default_exclude_pattern(pattern),
                details: "matched Vera's built-in indexing exclusions",
            });
        }
        specs.push(OverrideSpec {
            reason: PathReason::DefaultExclude,
            source: "default excludes",
            pattern: ".veraignore".to_string(),
            override_glob: "!.veraignore".to_string(),
            details: "the .veraignore file itself is never indexed",
        });
        for pattern in SECRET_FILE_PATTERNS {
            specs.push(OverrideSpec {
                reason: PathReason::SecretFile,
                source: "default excludes",
                pattern: (*pattern).to_string(),
                override_glob: format!("!{pattern}"),
                details: "files that normally hold keys or credentials are not indexed",
            });
        }
    }

    // Index build staging dirs are internal artifacts, not configuration:
    // they must stay excluded even when default excludes are switched off,
    // or a crashed/concurrent build's leftovers would be indexed as source.
    let index_name = crate::indexing::pipeline::INDEX_DIR_NAME;
    for suffix in crate::indexing::pipeline::INDEX_STAGING_SUFFIXES {
        let pattern = format!("{index_name}.{suffix}");
        specs.push(OverrideSpec {
            reason: PathReason::DefaultExclude,
            source: "index staging",
            override_glob: format!("!{pattern}/"),
            pattern,
            details: "index build staging directories are never indexed",
        });
    }

    for pattern in &config.extra_excludes {
        specs.push(OverrideSpec {
            reason: PathReason::CliExclude,
            source: "--exclude",
            pattern: pattern.clone(),
            override_glob: format!("!{pattern}"),
            details: "matched a CLI exclusion pattern",
        });
    }

    specs
}

pub(super) fn determine_ignore_strategy(
    root: &Path,
    config: &IndexingConfig,
) -> Result<IgnoreStrategy> {
    let veraignore_path = root.join(".veraignore");
    if config.no_ignore {
        return Ok(IgnoreStrategy {
            use_gitignore: false,
            use_veraignore: false,
        });
    }
    if veraignore_path.exists() {
        let content = std::fs::read_to_string(&veraignore_path)
            .with_context(|| format!("failed to read {}", veraignore_path.display()))?;
        let has_include = content.lines().any(|l| l.trim() == "#include .gitignore");
        return Ok(IgnoreStrategy {
            use_gitignore: has_include,
            use_veraignore: true,
        });
    }
    Ok(IgnoreStrategy {
        use_gitignore: true,
        use_veraignore: false,
    })
}

fn default_exclude_pattern(pattern: &str) -> String {
    // Linked worktrees use a .git pointer file, not a directory.
    if pattern == ".git" {
        "!.git".to_string()
    } else {
        format!("!{pattern}/")
    }
}

fn build_overrides(root: &Path, config: &IndexingConfig) -> Result<Override> {
    let mut overrides = OverrideBuilder::new(root);
    for spec in override_specs(config) {
        overrides
            .case_insensitive(spec.ignores_case())?
            .add(&spec.override_glob)
            .with_context(|| format!("invalid exclusion pattern: {}", spec.pattern))?;
    }
    overrides
        .build()
        .context("failed to build override patterns")
}

pub(super) fn override_matches_path_or_any_parents(matcher: &Override, relative: &Path) -> bool {
    if !matcher.matched(relative, false).is_none() {
        return true;
    }

    let mut current = relative.parent();
    while let Some(parent) = current {
        if !matcher.matched(parent, true).is_none() {
            return true;
        }
        current = parent.parent();
    }
    false
}

/// Check if a file has a known binary extension (zero allocation).
pub(super) fn is_binary_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| {
            BINARY_EXTENSIONS
                .iter()
                .any(|candidate| ext.eq_ignore_ascii_case(candidate))
        })
}

/// Fill `buf` from `reader`, looping past short reads until it is full or EOF,
/// and return how many bytes were filled.
///
/// A network or FUSE filesystem may return fewer bytes than requested even when
/// more follow, so a single `read` cannot distinguish EOF from a short read;
/// trusting one would classify the unread tail of a binary file as absent.
fn read_prefix(reader: &mut impl std::io::Read, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut filled = 0;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(count) => filled += count,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
    Ok(filled)
}

#[cfg(test)]
thread_local! {
    static BINARY_SNIFFS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Check whether an already-open file contains binary content in its first 8KB.
///
/// Uses the null-byte heuristic: if any null bytes are found in the sample, the
/// file is considered binary. Takes the open handle so callers that already hold
/// the file do not reopen it by path and risk inspecting a different file.
fn is_binary_file(file: &mut impl std::io::Read) -> Result<bool> {
    #[cfg(test)]
    BINARY_SNIFFS.with(|count| count.set(count.get() + 1));
    let mut buf = [0u8; 8192];
    let filled = read_prefix(file, &mut buf)?;

    // Null byte detection: any \0 in the sample means binary.
    Ok(buf[..filled].contains(&0))
}

/// Check if a file contains binary content by reading its first 8KB through a
/// fresh open at `path`; see [`is_binary_file`] for the heuristic.
pub(super) fn is_binary_content(path: &Path) -> Result<bool> {
    let mut file = std::fs::File::open(path)
        .with_context(|| format!("cannot open for binary check: {}", path.display()))?;
    is_binary_file(&mut file)
}

#[cfg(test)]
mod tests {
    #[cfg(any(unix, windows))]
    #[test]
    fn matching_stamps_skip_sniff_but_changed_and_new_binary_files_do_not() {
        use super::*;
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("lib.rs"), "fn before() {}\n").unwrap();
        let root = open_root_dir(dir.path()).unwrap();
        let stamp = crate::indexing::file_stamp::at(&root, Path::new("lib.rs"))
            .unwrap()
            .unwrap();
        let known = HashMap::from([("lib.rs".into(), stamp.value().to_string())]);
        let config = IndexingConfig::default();
        let cancellation = CancellationToken::new();
        let before = BINARY_SNIFFS.with(|count| count.get());
        let result =
            discover_files_with_stamps(dir.path(), &config, &cancellation, Some(&known)).unwrap();
        assert_eq!(result.files.len(), 1);
        assert_eq!(before, BINARY_SNIFFS.with(|count| count.get()));
        std::fs::write(dir.path().join("lib.rs"), [0; 20]).unwrap();
        std::fs::write(dir.path().join("new.rs"), [0; 20]).unwrap();
        let result =
            discover_files_with_stamps(dir.path(), &config, &cancellation, Some(&known)).unwrap();
        assert!(result.files.is_empty());
        assert_eq!(result.binary_skipped, 2);
        assert_eq!(before + 2, BINARY_SNIFFS.with(|count| count.get()));
        // Matching metadata never bypasses the size/empty/exclusion policies.
        std::fs::write(dir.path().join("lib.rs"), "fn accepted_text() {}\n").unwrap();
        let stamp = crate::indexing::file_stamp::at(&root, Path::new("lib.rs"))
            .unwrap()
            .unwrap();
        let known = HashMap::from([("lib.rs".into(), stamp.value().to_string())]);
        let limited = IndexingConfig {
            max_file_size_bytes: 1,
            ..Default::default()
        };
        let result =
            discover_files_with_stamps(dir.path(), &limited, &cancellation, Some(&known)).unwrap();
        assert!(result.files.is_empty());
        assert_eq!(result.large_skipped, 2);
        let excluded = IndexingConfig {
            extra_excludes: vec!["lib.rs".into(), "new.rs".into()],
            ..Default::default()
        };
        assert!(
            discover_files_with_stamps(dir.path(), &excluded, &cancellation, Some(&known))
                .unwrap()
                .files
                .is_empty()
        );
    }
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    fn default_config() -> IndexingConfig {
        IndexingConfig::default()
    }

    #[test]
    fn nested_gitignores_and_overrides_preserve_sorted_files_and_skip_counts() {
        let dir = TempDir::new().unwrap();
        for (relative, content) in [
            (".gitignore", "*.log\nblocked/\n"),
            ("main.rs", "fn main() {}\n"),
            ("ignored.log", "ignored\n"),
            ("blocked/lib.rs", "ignored\n"),
            ("src/.gitignore", "*.tmp\n!keep.tmp\nnested/ignored.rs\n"),
            ("src/keep.tmp", "kept\n"),
            ("src/ignored.tmp", "ignored\n"),
            ("src/lib.rs", "fn library() {}\n"),
            ("src/notes.txt", "kept\n"),
            ("src/overridden.rs", "excluded\n"),
            ("src/ignored.cache", "excluded\n"),
            ("src/nested/.gitignore", "*.txt\n!keep.txt\n"),
            ("src/nested/keep.txt", "kept\n"),
            ("src/nested/ignored.txt", "ignored\n"),
            ("src/nested/ignored.rs", "ignored\n"),
            ("src/nested/live.rs", "fn nested() {}\n"),
            ("src/nested/include.rst.inc", "fragment\n"),
            ("src/nested/binary.rs", "\0binary\n"),
            ("image.png", "binary extension\n"),
            ("empty.rs", ""),
        ] {
            let path = dir.path().join(relative);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, content).unwrap();
        }
        for relative in ["a-big.rs", "src/z-big.rs", "src/nested/a-big.rs"] {
            fs::write(dir.path().join(relative), [b'a'; 80]).unwrap();
        }
        let config = IndexingConfig {
            extra_excludes: vec!["src/overridden.rs".into(), "*.cache".into()],
            max_file_size_bytes: 64,
            ..Default::default()
        };
        let result = discover_files(dir.path(), &config).unwrap();
        let paths: Vec<_> = result
            .files
            .iter()
            .map(|file| file.relative_path.replace('\\', "/"))
            .collect();
        assert_eq!(
            paths,
            [
                ".gitignore",
                "main.rs",
                "src/.gitignore",
                "src/keep.tmp",
                "src/lib.rs",
                "src/nested/.gitignore",
                "src/nested/include.rst.inc",
                "src/nested/keep.txt",
                "src/nested/live.rs",
                "src/notes.txt",
            ]
        );
        assert_eq!(result.binary_skipped, 2);
        assert_eq!(result.large_skipped, 3);
        assert_eq!(result.large_skipped_paths.len(), 3);
        assert_eq!(result.error_skipped, 0);
    }

    /// The matcher exists so the MCP watcher classifies a path the same way
    /// `discover_files` does. The failing direction is a *file* whose name
    /// equals an excluded *directory*: `build`, `target`, `dist` and friends are
    /// ordinary extensionless script names, and discovery indexes them because
    /// its patterns are directory-only.
    #[test]
    fn matcher_agrees_with_discovery_on_a_file_named_like_an_excluded_dir() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("build"), "#!/bin/sh\ncargo build\n").unwrap();
        fs::create_dir_all(dir.path().join("target/debug")).unwrap();
        fs::write(dir.path().join("target/debug/app.o"), "object").unwrap();

        let config = default_config();
        let discovered: Vec<String> = discover_files(dir.path(), &config)
            .unwrap()
            .files
            .into_iter()
            .map(|f| f.relative_path)
            .collect();
        // Presence first: the assertion below is meaningless if discovery
        // skipped the file for some unrelated reason.
        assert!(
            discovered.contains(&"build".to_string()),
            "discovery indexes an extensionless file named `build`: {discovered:?}"
        );
        assert!(
            !discovered.contains(&"target/debug/app.o".to_string()),
            "discovery skips the target/ directory: {discovered:?}"
        );

        let root = dir.path().canonicalize().unwrap();
        let matcher = ExclusionMatcher::new(&root, &config).unwrap();
        assert!(
            !matcher.is_excluded(&root.join("build")),
            "a regular file named `build` is indexed, so it must not be classified as excluded"
        );
        assert!(
            matcher.is_excluded(&root.join("target/debug/app.o")),
            "a file under target/ is not indexed, so it must be classified as excluded"
        );
        assert!(
            matcher.is_excluded(&root.join("target")),
            "the target directory itself must be classified as excluded"
        );
    }

    #[test]
    fn matcher_excludes_index_and_vendor_dirs_but_not_sources() {
        let dir = TempDir::new().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let matcher = ExclusionMatcher::new(&root, &default_config()).unwrap();

        for excluded in [".vera/metadata.db", ".git/HEAD", "node_modules/x/i.js"] {
            assert!(
                matcher.is_excluded(&root.join(excluded)),
                "{excluded} must be excluded"
            );
        }
        assert!(!matcher.is_excluded(&root.join("src/main.rs")));
        assert!(
            !matcher.is_excluded(Path::new("/somewhere/else/main.rs")),
            "a path outside the root cannot be classified, so it is not excluded"
        );
    }

    #[test]
    fn matcher_applies_extra_excludes() {
        let dir = TempDir::new().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let mut config = default_config();
        config.extra_excludes = vec!["vendor/**".to_string()];
        let matcher = ExclusionMatcher::new(&root, &config).unwrap();

        assert!(matcher.is_excluded(&root.join("vendor/lib/x.rs")));
        assert!(!matcher.is_excluded(&root.join("src/x.rs")));
    }

    #[test]
    fn read_source_lossy_decodes_invalid_utf8() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("notes.txt");
        // Latin-1 "café" with an invalid UTF-8 byte sequence.
        fs::write(&path, b"caf\xe9\nplain text\n").unwrap();

        let content = read_source_lossy(&path).unwrap();
        assert!(content.contains("caf\u{FFFD}"));
        assert!(content.contains("plain text"));

        let good = dir.path().join("ok.rs");
        fs::write(&good, "fn main() {}\n").unwrap();
        assert_eq!(read_source_lossy(&good).unwrap(), "fn main() {}\n");
    }

    #[test]
    fn capped_read_returns_full_content_within_limit() {
        let dir = TempDir::new().unwrap();
        let root_dir = open_root_dir(dir.path()).unwrap();

        fs::write(dir.path().join("src.rs"), b"small content\n").unwrap();
        let content = read_source_lossy_capped(
            &root_dir,
            Path::new("src.rs"),
            crate::config::DEFAULT_MAX_FILE_SIZE_BYTES,
        )
        .unwrap();
        assert_eq!(content, "small content\n");

        // Exactly at the limit is still a full read, not a truncation.
        let exact = vec![b'x'; 32];
        fs::write(dir.path().join("exact.txt"), &exact).unwrap();
        let content = read_source_lossy_capped(&root_dir, Path::new("exact.txt"), 32).unwrap();
        assert_eq!(content.len(), 32);
    }

    #[test]
    fn capped_read_rejects_oversized_file_instead_of_truncating() {
        let dir = TempDir::new().unwrap();
        let root_dir = open_root_dir(dir.path()).unwrap();

        let oversized = vec![b'a'; 33];
        fs::write(dir.path().join("big.txt"), &oversized).unwrap();
        let result = read_source_lossy_capped(&root_dir, Path::new("big.txt"), 32);

        let err = result.unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::FileTooLarge);
        assert!(
            err.to_string().contains("read limit"),
            "error should be observable: {err}"
        );
    }

    #[test]
    fn capped_read_decodes_invalid_utf8_lossily() {
        let dir = TempDir::new().unwrap();
        let root_dir = open_root_dir(dir.path()).unwrap();

        fs::write(dir.path().join("notes.txt"), b"caf\xe9 text\n").unwrap();
        let content = read_source_lossy_capped(
            &root_dir,
            Path::new("notes.txt"),
            crate::config::DEFAULT_MAX_FILE_SIZE_BYTES,
        )
        .unwrap();
        assert!(content.contains("caf\u{FFFD}"));
    }

    #[cfg(unix)]
    #[test]
    fn descriptor_read_follows_an_in_tree_symlink() {
        let dir = TempDir::new().unwrap();
        fs::create_dir(dir.path().join("src")).unwrap();
        fs::write(dir.path().join("src/real.rs"), "fn inside() {}\n").unwrap();
        std::os::unix::fs::symlink("real.rs", dir.path().join("src/alias.rs")).unwrap();

        let root_dir = open_root_dir(dir.path()).unwrap();
        let content = read_source_lossy_at(&root_dir, Path::new("src/alias.rs")).unwrap();

        assert_eq!(content, "fn inside() {}\n");
    }

    #[cfg(unix)]
    #[test]
    fn descriptor_read_rejects_an_escape_planted_after_discovery() {
        let outside = TempDir::new().unwrap();
        let canary = outside.path().join("canary.rs");
        fs::write(&canary, "CANARY_OUTSIDE_ROOT\n").unwrap();

        let dir = TempDir::new().unwrap();
        fs::create_dir(dir.path().join("src")).unwrap();
        let source = dir.path().join("src/source.rs");
        fs::write(&source, "fn inside() {}\n").unwrap();

        let discovery = discover_files(dir.path(), &default_config()).unwrap();
        assert!(
            discovery
                .files
                .iter()
                .any(|file| file.relative_path == "src/source.rs")
        );

        fs::remove_file(&source).unwrap();
        std::os::unix::fs::symlink(&canary, &source).unwrap();

        let result = read_source_lossy_at(&discovery.root_dir, Path::new("src/source.rs"));
        assert!(
            result.is_err(),
            "an escape planted after discovery was read"
        );
        assert_ne!(
            result.as_deref().unwrap_or_default(),
            "CANARY_OUTSIDE_ROOT\n"
        );
    }

    #[test]
    fn discovers_source_files() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("main.rs"), "fn main() {}").unwrap();
        fs::write(dir.path().join("lib.py"), "def hello(): pass").unwrap();

        let result = discover_files(dir.path(), &default_config()).unwrap();
        assert_eq!(result.files.len(), 2);

        let names: Vec<&str> = result
            .files
            .iter()
            .map(|f| f.relative_path.as_str())
            .collect();
        assert!(names.contains(&"lib.py"));
        assert!(names.contains(&"main.rs"));
    }

    #[test]
    fn respects_gitignore() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("main.rs"), "fn main() {}").unwrap();
        fs::write(dir.path().join("secret.txt"), "sensitive data").unwrap();
        fs::write(dir.path().join(".gitignore"), "secret.txt\n").unwrap();

        let result = discover_files(dir.path(), &default_config()).unwrap();
        let names: Vec<&str> = result
            .files
            .iter()
            .map(|f| f.relative_path.as_str())
            .collect();
        assert!(names.contains(&"main.rs"));
        assert!(
            !names.contains(&"secret.txt"),
            "gitignored file should be excluded"
        );
    }

    #[test]
    fn default_exclusions_active() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("main.rs"), "fn main() {}").unwrap();

        // Create excluded directories with files.
        let nm = dir.path().join("node_modules");
        fs::create_dir_all(&nm).unwrap();
        fs::write(nm.join("dep.js"), "module.exports = {}").unwrap();

        let git = dir.path().join(".git");
        fs::create_dir_all(&git).unwrap();
        fs::write(git.join("config"), "[core]").unwrap();

        let target = dir.path().join("target");
        fs::create_dir_all(&target).unwrap();
        fs::write(target.join("out.rs"), "compiled").unwrap();

        let pycache = dir.path().join("__pycache__");
        fs::create_dir_all(&pycache).unwrap();
        fs::write(pycache.join("mod.pyc"), "bytecode").unwrap();

        let result = discover_files(dir.path(), &default_config()).unwrap();
        let names: Vec<&str> = result
            .files
            .iter()
            .map(|f| f.relative_path.as_str())
            .collect();

        assert!(names.contains(&"main.rs"), "main.rs should be included");
        assert!(
            !names.iter().any(|n| n.starts_with("node_modules")),
            "node_modules should be excluded"
        );
        assert!(
            !names.iter().any(|n| n.starts_with(".git")),
            ".git should be excluded"
        );
        assert!(
            !names.iter().any(|n| n.starts_with("target")),
            "target should be excluded"
        );
        assert!(
            !names.iter().any(|n| n.starts_with("__pycache__")),
            "__pycache__ should be excluded"
        );
    }

    #[test]
    fn skips_binary_by_extension() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("main.rs"), "fn main() {}").unwrap();
        fs::write(dir.path().join("image.png"), "not really png").unwrap();
        fs::write(dir.path().join("program.exe"), "not really exe").unwrap();
        fs::write(dir.path().join("archive.zip"), "not really zip").unwrap();

        let result = discover_files(dir.path(), &default_config()).unwrap();
        assert_eq!(result.files.len(), 1);
        assert_eq!(result.files[0].relative_path, "main.rs");
        assert_eq!(result.binary_skipped, 3);
    }

    #[test]
    fn skips_binary_by_content() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("main.rs"), "fn main() {}").unwrap();
        // Write a file with null bytes (binary content).
        let binary_content = b"some text\x00more text";
        fs::write(dir.path().join("data.txt"), binary_content).unwrap();

        let result = discover_files(dir.path(), &default_config()).unwrap();
        assert_eq!(result.files.len(), 1);
        assert_eq!(result.files[0].relative_path, "main.rs");
        assert_eq!(result.binary_skipped, 1);
    }

    #[test]
    fn skips_large_files() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("small.rs"), "fn main() {}").unwrap();

        // Create a file larger than the default threshold (1MB).
        let large_content = "x".repeat(1_100_000);
        fs::write(dir.path().join("huge.rs"), large_content).unwrap();

        let result = discover_files(dir.path(), &default_config()).unwrap();
        assert_eq!(result.files.len(), 1);
        assert_eq!(result.files[0].relative_path, "small.rs");
        assert_eq!(result.large_skipped, 1);
    }

    #[test]
    fn configurable_size_threshold() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("small.rs"), "fn a() {}").unwrap();
        fs::write(dir.path().join("medium.rs"), "x".repeat(500)).unwrap();

        let config = IndexingConfig {
            max_file_size_bytes: 100,
            ..Default::default()
        };

        let result = discover_files(dir.path(), &config).unwrap();
        assert_eq!(result.files.len(), 1);
        assert_eq!(result.files[0].relative_path, "small.rs");
        assert_eq!(result.large_skipped, 1);
    }

    #[test]
    fn skips_empty_files() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("main.rs"), "fn main() {}").unwrap();
        fs::write(dir.path().join("empty.rs"), "").unwrap();

        let result = discover_files(dir.path(), &default_config()).unwrap();
        assert_eq!(result.files.len(), 1);
        assert_eq!(result.files[0].relative_path, "main.rs");
    }

    #[test]
    fn discovers_nested_files() {
        let dir = TempDir::new().unwrap();
        let sub = dir.path().join("src").join("utils");
        fs::create_dir_all(&sub).unwrap();
        fs::write(sub.join("helper.rs"), "fn help() {}").unwrap();
        fs::write(dir.path().join("main.rs"), "fn main() {}").unwrap();

        let result = discover_files(dir.path(), &default_config()).unwrap();
        assert_eq!(result.files.len(), 2);

        let paths: Vec<&str> = result
            .files
            .iter()
            .map(|f| f.relative_path.as_str())
            .collect();
        assert!(paths.contains(&"main.rs"));
        assert!(paths.contains(&"src/utils/helper.rs"));
    }

    #[test]
    fn binary_extension_detection() {
        assert!(is_binary_extension(Path::new("file.png")));
        assert!(is_binary_extension(Path::new("file.PNG")));
        assert!(is_binary_extension(Path::new("file.exe")));
        assert!(is_binary_extension(Path::new("file.zip")));
        assert!(is_binary_extension(Path::new("file.wasm")));
        assert!(!is_binary_extension(Path::new("file.rs")));
        assert!(!is_binary_extension(Path::new("file.py")));
        assert!(!is_binary_extension(Path::new("file.ts")));
        assert!(!is_binary_extension(Path::new("no_extension")));
    }

    #[test]
    fn result_is_deterministically_sorted() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("z.rs"), "fn z() {}").unwrap();
        fs::write(dir.path().join("a.rs"), "fn a() {}").unwrap();
        fs::write(dir.path().join("m.rs"), "fn m() {}").unwrap();

        let result = discover_files(dir.path(), &default_config()).unwrap();
        let paths: Vec<&str> = result
            .files
            .iter()
            .map(|f| f.relative_path.as_str())
            .collect();
        assert_eq!(paths, vec!["a.rs", "m.rs", "z.rs"]);
    }

    #[test]
    fn venv_and_dist_excluded() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("app.py"), "def main(): pass").unwrap();

        let venv = dir.path().join(".venv");
        fs::create_dir_all(&venv).unwrap();
        fs::write(venv.join("activate"), "#!/bin/bash").unwrap();

        let dist = dir.path().join("dist");
        fs::create_dir_all(&dist).unwrap();
        fs::write(dist.join("bundle.js"), "var x=1").unwrap();

        let build = dir.path().join("build");
        fs::create_dir_all(&build).unwrap();
        fs::write(build.join("output.js"), "compiled").unwrap();

        let result = discover_files(dir.path(), &default_config()).unwrap();
        let paths: Vec<&str> = result
            .files
            .iter()
            .map(|f| f.relative_path.as_str())
            .collect();

        assert!(paths.contains(&"app.py"));
        assert!(
            !paths.iter().any(|p| p.starts_with(".venv")),
            ".venv should be excluded"
        );
        assert!(
            !paths.iter().any(|p| p.starts_with("dist")),
            "dist should be excluded"
        );
        assert!(
            !paths.iter().any(|p| p.starts_with("build")),
            "build should be excluded"
        );
    }

    #[test]
    fn gitignore_patterns_with_wildcards() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("main.rs"), "fn main() {}").unwrap();
        fs::write(dir.path().join("test.log"), "log data").unwrap();
        fs::write(dir.path().join("app.log"), "more logs").unwrap();
        fs::write(dir.path().join(".gitignore"), "*.log\n").unwrap();

        let result = discover_files(dir.path(), &default_config()).unwrap();
        let names: Vec<&str> = result
            .files
            .iter()
            .map(|f| f.relative_path.as_str())
            .collect();
        assert!(names.contains(&"main.rs"));
        assert!(!names.contains(&"test.log"));
        assert!(!names.contains(&"app.log"));
    }

    #[test]
    fn handles_invalid_path() {
        let result = discover_files(Path::new("/nonexistent/path"), &default_config());
        assert!(result.is_err());
    }

    #[test]
    fn veraignore_overrides_gitignore() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("main.rs"), "fn main() {}").unwrap();
        fs::write(dir.path().join("secret.txt"), "sensitive").unwrap();
        fs::write(dir.path().join("notes.md"), "local notes").unwrap();
        // .gitignore excludes secret.txt and notes.md
        fs::write(dir.path().join(".gitignore"), "secret.txt\nnotes.md\n").unwrap();
        // .veraignore only excludes secret.txt (notes.md should now be indexed)
        fs::write(dir.path().join(".veraignore"), "secret.txt\n").unwrap();

        let result = discover_files(dir.path(), &default_config()).unwrap();
        let names: Vec<&str> = result
            .files
            .iter()
            .map(|f| f.relative_path.as_str())
            .collect();
        assert!(names.contains(&"main.rs"));
        assert!(
            names.contains(&"notes.md"),
            "notes.md should be indexed when .veraignore overrides .gitignore"
        );
        assert!(
            !names.contains(&"secret.txt"),
            "secret.txt should still be excluded by .veraignore"
        );
    }

    #[test]
    fn veraignore_include_gitignore_directive() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("main.rs"), "fn main() {}").unwrap();
        fs::write(dir.path().join("secret.txt"), "sensitive").unwrap();
        fs::write(dir.path().join("draft.md"), "draft notes").unwrap();
        fs::write(dir.path().join(".gitignore"), "secret.txt\n").unwrap();
        // .veraignore includes gitignore rules AND adds draft.md exclusion
        fs::write(
            dir.path().join(".veraignore"),
            "#include .gitignore\ndraft.md\n",
        )
        .unwrap();

        let result = discover_files(dir.path(), &default_config()).unwrap();
        let names: Vec<&str> = result
            .files
            .iter()
            .map(|f| f.relative_path.as_str())
            .collect();
        assert!(names.contains(&"main.rs"));
        assert!(
            !names.contains(&"secret.txt"),
            "gitignore rules should apply via #include"
        );
        assert!(
            !names.contains(&"draft.md"),
            ".veraignore extra pattern should apply"
        );
    }

    #[test]
    fn no_veraignore_uses_gitignore() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("main.rs"), "fn main() {}").unwrap();
        fs::write(dir.path().join("secret.txt"), "sensitive").unwrap();
        fs::write(dir.path().join(".gitignore"), "secret.txt\n").unwrap();

        let result = discover_files(dir.path(), &default_config()).unwrap();
        let names: Vec<&str> = result
            .files
            .iter()
            .map(|f| f.relative_path.as_str())
            .collect();
        assert!(names.contains(&"main.rs"));
        assert!(
            !names.contains(&"secret.txt"),
            "gitignore should apply when no .veraignore"
        );
    }

    #[test]
    fn extra_excludes_from_cli() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("main.rs"), "fn main() {}").unwrap();
        let vendor = dir.path().join("vendor");
        fs::create_dir_all(&vendor).unwrap();
        fs::write(vendor.join("dep.rs"), "fn dep() {}").unwrap();

        let mut config = default_config();
        config.extra_excludes = vec!["vendor/**".to_string()];

        let result = discover_files(dir.path(), &config).unwrap();
        let names: Vec<&str> = result
            .files
            .iter()
            .map(|f| f.relative_path.as_str())
            .collect();
        assert!(names.contains(&"main.rs"));
        assert!(
            !names.iter().any(|n| n.starts_with("vendor")),
            "--exclude should exclude vendor"
        );
    }

    #[test]
    fn no_ignore_disables_gitignore_and_veraignore() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("main.rs"), "fn main() {}").unwrap();
        fs::write(dir.path().join("secret.txt"), "sensitive").unwrap();
        fs::write(dir.path().join(".gitignore"), "secret.txt\n").unwrap();

        let mut config = default_config();
        config.no_ignore = true;

        let result = discover_files(dir.path(), &config).unwrap();
        let names: Vec<&str> = result
            .files
            .iter()
            .map(|f| f.relative_path.as_str())
            .collect();
        assert!(names.contains(&"main.rs"));
        assert!(
            names.contains(&"secret.txt"),
            "no_ignore should disable gitignore"
        );
    }

    #[test]
    fn no_default_excludes_disables_smart_defaults() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("main.rs"), "fn main() {}").unwrap();
        let nm = dir.path().join("node_modules");
        fs::create_dir_all(&nm).unwrap();
        fs::write(nm.join("dep.js"), "module.exports = {}").unwrap();

        let mut config = default_config();
        config.no_default_excludes = true;

        let result = discover_files(dir.path(), &config).unwrap();
        let names: Vec<&str> = result
            .files
            .iter()
            .map(|f| f.relative_path.as_str())
            .collect();
        assert!(names.contains(&"main.rs"));
        assert!(
            names.iter().any(|n| n.starts_with("node_modules")),
            "no_default_excludes should allow node_modules"
        );
    }

    #[test]
    fn secret_files_are_skipped_unless_default_excludes_are_off() {
        let secret = [
            ".env",
            ".env.local",
            ".env.production",
            ".env.staging.local",
            ".env.testing",
            "deploy/.netrc",
            "deploy/credentials.json",
            "deploy/id_ed25519",
            "deploy/server.key",
            "deploy/server.pem",
            "deploy/upper.PEM",
            "infra/main.tfstate",
            "infra/main.tfstate.1700000000.backup",
            "home/.aws/credentials",
            ".env.qa",
            ".cargo/credentials.toml",
            ".docker/config.json",
            "home/.cargo/credentials",
            "home/.kube/config",
            "home/id_ed25519_sk",
        ];
        let searchable = [
            ".cargo/config.toml",
            ".env.example",
            "docs/credentials.json.md",
            "src/credentials",
            "src/env.rs",
            "src/id_rsa.rs",
            "src/key.rs",
            "src/pem.py",
        ];
        let dir = TempDir::new().unwrap();
        for name in secret.iter().chain(&searchable) {
            let path = dir.path().join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, "text").unwrap();
        }
        let discovered = |config: &IndexingConfig| -> Vec<String> {
            let files = discover_files(dir.path(), config).unwrap().files;
            let paths = files.iter().map(|file| &file.relative_path);
            paths.map(|path| path.replace('\\', "/")).collect()
        };

        // Ignore files are off, so a global gitignore cannot affect the result.
        let built_in = IndexingConfig {
            no_ignore: true,
            ..default_config()
        };
        // A saved list replaces the built-in directories, not this rule.
        let saved_list = IndexingConfig {
            default_excludes: vec!["node_modules".to_string()],
            ..built_in.clone()
        };
        let everything = IndexingConfig {
            no_default_excludes: true,
            ..built_in.clone()
        };
        for config in [built_in, saved_list] {
            assert_eq!(discovered(&config), searchable);
            let matcher = ExclusionMatcher::new(dir.path(), &config).unwrap();
            for name in secret {
                let explanation = explain_path(dir.path(), Path::new(name), &config).unwrap();
                assert_eq!(explanation.reason, PathReason::SecretFile, "{name}");
                assert!(matcher.is_excluded(&dir.path().join(name)), "{name}");
            }
        }

        assert_eq!(
            discovered(&everything).len(),
            secret.len() + searchable.len()
        );
    }

    #[test]
    fn index_staging_dirs_stay_excluded_even_without_default_excludes() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("main.rs"), "fn main() {}").unwrap();
        for staging in [".vera.build", ".vera.old", ".vera.resume"] {
            let staging_dir = dir.path().join(staging);
            fs::create_dir_all(&staging_dir).unwrap();
            fs::write(staging_dir.join("meta.json"), "{}").unwrap();
        }

        let mut config = default_config();
        config.no_default_excludes = true;

        let result = discover_files(dir.path(), &config).unwrap();
        let names: Vec<&str> = result
            .files
            .iter()
            .map(|f| f.relative_path.as_str())
            .collect();
        assert!(names.contains(&"main.rs"));
        assert!(
            !names.iter().any(|n| n.starts_with(".vera")),
            "index staging directories are internal artifacts: {names:?}"
        );

        let root = dir.path().canonicalize().unwrap();
        let matcher = ExclusionMatcher::new(&root, &config).unwrap();
        assert!(matcher.is_excluded(&root.join(".vera.build/meta.json")));
        assert!(matcher.is_excluded(&root.join(".vera.old/meta.json")));
        assert!(matcher.is_excluded(&root.join(".vera.resume/meta.json")));
    }

    #[test]
    fn veraignore_itself_excluded_from_indexing() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("main.rs"), "fn main() {}").unwrap();
        fs::write(dir.path().join(".veraignore"), "*.log\n").unwrap();

        let result = discover_files(dir.path(), &default_config()).unwrap();
        let names: Vec<&str> = result
            .files
            .iter()
            .map(|f| f.relative_path.as_str())
            .collect();
        assert!(names.contains(&"main.rs"));
        assert!(
            !names.contains(&".veraignore"),
            ".veraignore should not be indexed"
        );
    }

    #[test]
    fn explain_path_reports_gitignore_match() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("main.rs"), "fn main() {}").unwrap();
        fs::write(dir.path().join("secret.txt"), "sensitive data").unwrap();
        fs::write(dir.path().join(".gitignore"), "secret.txt\n").unwrap();

        let explanation =
            explain_path(dir.path(), Path::new("secret.txt"), &default_config()).unwrap();
        assert_eq!(explanation.decision, PathDecision::Excluded);
        assert_eq!(explanation.reason, PathReason::Gitignore);
        assert_eq!(explanation.pattern.as_deref(), Some("secret.txt"));
    }

    #[test]
    fn explain_path_reports_default_exclude() {
        let dir = TempDir::new().unwrap();
        fs::create_dir_all(dir.path().join("dist")).unwrap();
        fs::write(dir.path().join("dist").join("bundle.js"), "var x = 1;").unwrap();

        let explanation =
            explain_path(dir.path(), Path::new("dist/bundle.js"), &default_config()).unwrap();
        assert_eq!(explanation.decision, PathDecision::Excluded);
        assert_eq!(explanation.reason, PathReason::DefaultExclude);
        assert_eq!(explanation.pattern.as_deref(), Some("dist"));
    }

    #[test]
    fn linked_worktree_git_pointer_file_is_a_default_exclude() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("main.rs"), "fn main() {}").unwrap();
        fs::write(
            dir.path().join(".git"),
            "gitdir: /repo/.git/worktrees/lane\n",
        )
        .unwrap();

        let result = discover_files(dir.path(), &default_config()).unwrap();
        let names: Vec<&str> = result
            .files
            .iter()
            .map(|f| f.relative_path.as_str())
            .collect();
        assert_eq!(names, ["main.rs"]);
        let explanation = explain_path(dir.path(), Path::new(".git"), &default_config()).unwrap();
        assert_eq!(explanation.decision, PathDecision::Excluded);
        assert_eq!(explanation.reason, PathReason::DefaultExclude);
        assert_eq!(explanation.pattern.as_deref(), Some(".git"));
    }

    #[test]
    fn explain_path_reports_veraignore_override() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("secret.txt"), "sensitive data").unwrap();
        fs::write(dir.path().join("notes.md"), "draft").unwrap();
        fs::write(dir.path().join(".gitignore"), "secret.txt\n").unwrap();
        fs::write(dir.path().join(".veraignore"), "notes.md\n").unwrap();

        let secret = explain_path(dir.path(), Path::new("secret.txt"), &default_config()).unwrap();
        assert_eq!(secret.decision, PathDecision::Indexed);

        let notes = explain_path(dir.path(), Path::new("notes.md"), &default_config()).unwrap();
        assert_eq!(notes.decision, PathDecision::Excluded);
        assert_eq!(notes.reason, PathReason::Veraignore);
        assert_eq!(notes.pattern.as_deref(), Some("notes.md"));
    }

    #[test]
    fn explain_path_reports_whitelist_match() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("main.rs"), "fn main() {}").unwrap();
        fs::write(dir.path().join(".gitignore"), "*.rs\n!main.rs\n").unwrap();

        let explanation =
            explain_path(dir.path(), Path::new("main.rs"), &default_config()).unwrap();
        assert_eq!(explanation.decision, PathDecision::Indexed);
        assert_eq!(explanation.pattern.as_deref(), Some("!main.rs"));
        assert!(
            explanation
                .source
                .as_deref()
                .is_some_and(|source| source.ends_with(".gitignore"))
        );
    }

    #[test]
    fn explain_path_rejects_paths_that_escape_root() {
        let dir = TempDir::new().unwrap();
        let outside = dir.path().parent().unwrap().join("vera-outside-root.rs");
        fs::write(&outside, "fn outside() {}\n").unwrap();

        let explanation = explain_path(
            dir.path(),
            Path::new("../vera-outside-root.rs"),
            &default_config(),
        )
        .unwrap();
        assert_eq!(explanation.decision, PathDecision::OutsideRoot);
        assert_eq!(explanation.reason, PathReason::OutsideRoot);

        fs::remove_file(outside).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn symlink_to_file_outside_root_is_not_discovered() {
        let outside = TempDir::new().unwrap();
        let canary = outside.path().join("canary.rs");
        fs::write(&canary, "fn canary_outside_root() {}\n").unwrap();

        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("main.rs"), "fn main() {}").unwrap();
        std::os::unix::fs::symlink(&canary, dir.path().join("linked.rs")).unwrap();

        let result = discover_files(dir.path(), &default_config()).unwrap();
        let names: Vec<&str> = result
            .files
            .iter()
            .map(|f| f.relative_path.as_str())
            .collect();
        assert_eq!(
            names,
            vec!["main.rs"],
            "a symlink to a file outside the root must not be discovered"
        );
    }

    #[cfg(unix)]
    #[test]
    fn symlink_to_file_inside_root_is_not_indexed_twice() {
        let dir = TempDir::new().unwrap();
        let real = dir.path().join("main.rs");
        fs::write(&real, "fn main() {}").unwrap();
        std::os::unix::fs::symlink(&real, dir.path().join("alias.rs")).unwrap();

        let result = discover_files(dir.path(), &default_config()).unwrap();
        let names: Vec<&str> = result
            .files
            .iter()
            .map(|f| f.relative_path.as_str())
            .collect();
        assert_eq!(
            names,
            vec!["main.rs"],
            "a symlink to an in-repository file must not be indexed a second time"
        );
    }

    #[cfg(unix)]
    #[test]
    fn explain_path_rejects_symlinks_to_regular_files() {
        let dir = TempDir::new().unwrap();
        let real = dir.path().join("main.rs");
        fs::write(&real, "fn main() {}").unwrap();
        std::os::unix::fs::symlink(&real, dir.path().join("alias.rs")).unwrap();

        let explanation =
            explain_path(dir.path(), Path::new("alias.rs"), &default_config()).unwrap();
        assert_eq!(explanation.decision, PathDecision::Excluded);
        assert_eq!(explanation.reason, PathReason::NonRegularFile);
    }

    #[cfg(unix)]
    #[test]
    fn explain_path_rejects_files_below_a_symlinked_directory() {
        let outside = TempDir::new().unwrap();
        let outside_dir = outside.path().join("secrets");
        fs::create_dir_all(outside_dir.join("nested")).unwrap();
        fs::write(
            outside_dir.join("nested/secret.rs"),
            "fn outside_secret() {}\n",
        )
        .unwrap();

        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("main.rs"), "fn main() {}").unwrap();
        std::os::unix::fs::symlink(&outside_dir, dir.path().join("linkdir")).unwrap();

        let result = discover_files(dir.path(), &default_config()).unwrap();
        let discovered: Vec<&str> = result
            .files
            .iter()
            .map(|f| f.relative_path.as_str())
            .collect();
        assert_eq!(discovered, vec!["main.rs"]);

        // The symlink is an intermediate component, not the final one, so
        // `symlink_metadata` on the candidate would follow it.
        let explanation = explain_path(
            dir.path(),
            Path::new("linkdir/nested/secret.rs"),
            &default_config(),
        )
        .unwrap();
        assert_eq!(
            explanation.decision,
            PathDecision::Excluded,
            "explain_path must agree with discovery, which never enumerated this path"
        );
        assert_eq!(explanation.reason, PathReason::NonRegularFile);
    }

    #[cfg(unix)]
    #[test]
    fn explain_path_rejects_a_symlinked_ancestor_erased_by_a_parent_segment() {
        let outside = TempDir::new().unwrap();
        fs::create_dir(outside.path().join("vault")).unwrap();
        fs::write(
            outside.path().join("secret.rs"),
            "fn outside_the_repository() {}\n",
        )
        .unwrap();

        let dir = TempDir::new().unwrap();
        fs::write(
            dir.path().join("secret.rs"),
            "fn inside_the_repository() {}\n",
        )
        .unwrap();
        std::os::unix::fs::symlink(outside.path().join("vault"), dir.path().join("link")).unwrap();

        // The kernel resolves left to right, so `link/../secret.rs` traverses
        // `link` and names `<outside>/secret.rs`. Collapsing `..` lexically
        // first rewrites it to the unrelated in-repository `secret.rs` and
        // leaves no ancestor for the symlink check to see.
        let explanation = explain_path(
            dir.path(),
            Path::new("link/../secret.rs"),
            &default_config(),
        )
        .unwrap();
        assert_eq!(
            explanation.decision,
            PathDecision::Excluded,
            "a parent segment must not erase the symlinked ancestor it traverses"
        );
        assert_eq!(explanation.reason, PathReason::NonRegularFile);
    }

    #[cfg(unix)]
    #[test]
    fn explain_path_reports_a_missing_ancestor_as_missing() {
        let outside = TempDir::new().unwrap();
        let secrets = outside.path().join("secrets");
        fs::create_dir_all(secrets.join("nested")).unwrap();
        fs::write(secrets.join("nested/secret.rs"), "fn outside_secret() {}\n").unwrap();

        let dir = TempDir::new().unwrap();
        std::os::unix::fs::symlink(&secrets, dir.path().join("link")).unwrap();

        // The kernel cannot resolve through `absent`, so the path is missing.
        // Collapsing `absent/..` away instead would leave the checks below
        // inspecting a candidate that reaches through `link`.
        let explanation = explain_path(
            dir.path(),
            Path::new("absent/../link/nested/secret.rs"),
            &default_config(),
        )
        .unwrap();
        assert_eq!(explanation.decision, PathDecision::Missing);
        assert_eq!(explanation.reason, PathReason::Missing);
    }

    // Windows collapses `..` lexically before the filesystem sees the path, so
    // the `ENOTDIR` this pins is POSIX resolution order, which is what
    // `ancestor_scan_path` selects for.
    #[cfg(unix)]
    #[test]
    fn explain_path_reports_a_non_directory_ancestor_as_missing() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("regular"), "not a directory\n").unwrap();
        fs::write(dir.path().join("target.rs"), "fn target() {}\n").unwrap();

        // The kernel stops at `regular` with `ENOTDIR` and never reaches
        // `target.rs`, so the path as written cannot resolve. Collapsing
        // `regular/..` away instead would report on the unrelated `target.rs`.
        assert_eq!(
            std::fs::symlink_metadata(dir.path().join("regular/../target.rs"))
                .unwrap_err()
                .kind(),
            std::io::ErrorKind::NotADirectory
        );

        let explanation = explain_path(
            dir.path(),
            Path::new("regular/../target.rs"),
            &default_config(),
        )
        .unwrap();
        assert_eq!(explanation.decision, PathDecision::Missing);
        assert_eq!(explanation.reason, PathReason::Missing);
    }

    #[test]
    fn explain_path_reports_a_path_that_does_not_exist_as_missing() {
        let dir = TempDir::new().unwrap();
        fs::create_dir(dir.path().join("src")).unwrap();

        let explanation =
            explain_path(dir.path(), Path::new("src/absent.rs"), &default_config()).unwrap();
        assert_eq!(explanation.decision, PathDecision::Missing);
        assert_eq!(explanation.reason, PathReason::Missing);
    }

    #[cfg(unix)]
    #[test]
    fn explain_path_rejects_non_regular_files() {
        let dir = TempDir::new().unwrap();
        let device = dir.path().join("null-device");
        std::os::unix::fs::symlink("/dev/null", &device).unwrap();

        let explanation =
            explain_path(dir.path(), Path::new("null-device"), &default_config()).unwrap();
        assert_eq!(explanation.decision, PathDecision::Excluded);
        assert_eq!(explanation.reason, PathReason::NonRegularFile);
    }

    /// Emulates network and FUSE filesystems: every `read` returns at most two
    /// bytes even though more data follows until the content runs out.
    struct ShortReader<'a> {
        remaining: &'a [u8],
    }

    impl std::io::Read for ShortReader<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let count = buf.len().min(self.remaining.len()).min(2);
            buf[..count].copy_from_slice(&self.remaining[..count]);
            self.remaining = &self.remaining[count..];
            Ok(count)
        }
    }

    /// Regression test: a single `read` stops at the first short read, before
    /// the null byte, and would classify this content as text.
    #[test]
    fn binary_sniff_reads_past_short_reads_to_the_null_byte() {
        let content = b"ok\x00rest of a binary file";
        let mut reader = ShortReader { remaining: content };
        let mut buf = [0u8; 8192];

        let filled = read_prefix(&mut reader, &mut buf).unwrap();

        assert_eq!(filled, content.len());
        assert!(buf[..filled].contains(&0));
    }

    #[test]
    fn binary_sniff_stops_filling_at_end_of_input() {
        let content = b"plain text, no null bytes";
        let mut reader = ShortReader { remaining: content };
        let mut buf = [0u8; 8192]; // Larger than the content.

        let filled = read_prefix(&mut reader, &mut buf).unwrap();

        assert_eq!(filled, content.len());
        assert!(!buf[..filled].contains(&0));
    }

    #[cfg(unix)]
    #[test]
    fn explain_path_and_exclusion_matcher_accept_absolute_paths_under_symlinked_root() {
        let temp = TempDir::new().unwrap();
        let real = temp.path().join("real");
        fs::create_dir_all(real.join("src")).unwrap();
        fs::create_dir_all(real.join("target")).unwrap();
        fs::write(real.join("src/lib.rs"), "pub fn ok() {}\n").unwrap();
        fs::write(real.join("target/out.rs"), "pub fn skipped() {}\n").unwrap();

        let link_root = temp.path().join("link");
        std::os::unix::fs::symlink(&real, &link_root).unwrap();

        let explanation =
            explain_path(&link_root, &link_root.join("src/lib.rs"), &default_config()).unwrap();
        assert_eq!(explanation.decision, PathDecision::Indexed);

        let matcher = ExclusionMatcher::new(&link_root, &default_config()).unwrap();
        assert!(matcher.is_excluded(&link_root.join("target/out.rs")));
        assert!(!matcher.is_excluded(&link_root.join("src/lib.rs")));
    }

    #[test]
    fn explain_path_respects_whitelist_precedence_and_ignored_parent_dirs() {
        let dir = TempDir::new().unwrap();
        fs::create_dir_all(dir.path().join("out")).unwrap();
        fs::write(dir.path().join("out/keep.rs"), "fn kept() {}\n").unwrap();
        fs::write(dir.path().join("important.log"), "hello\n").unwrap();
        fs::write(dir.path().join(".gitignore"), "out/\n!out/keep.rs\n*.log\n").unwrap();
        fs::write(
            dir.path().join(".veraignore"),
            "#include .gitignore\n!important.log\n",
        )
        .unwrap();

        // Whitelist in .veraignore overrides .gitignore.
        let log_exp =
            explain_path(dir.path(), Path::new("important.log"), &default_config()).unwrap();
        assert_eq!(log_exp.decision, PathDecision::Indexed);

        // Ignored parent directory `out/` prevents descending into `out/keep.rs`.
        let child_exp =
            explain_path(dir.path(), Path::new("out/keep.rs"), &default_config()).unwrap();
        assert_eq!(child_exp.decision, PathDecision::Excluded);
        assert_eq!(child_exp.reason, PathReason::Gitignore);

        // Parity check with discover_files.
        let discovered = discover_files(dir.path(), &default_config()).unwrap();
        let rels: Vec<String> = discovered
            .files
            .iter()
            .map(|f| f.relative_path.replace('\\', "/"))
            .collect();
        assert!(rels.iter().any(|r| r == "important.log"), "{rels:?}");
        assert!(!rels.iter().any(|r| r == "out/keep.rs"), "{rels:?}");
    }

    #[cfg(unix)]
    #[test]
    fn read_source_lossy_capped_rejects_fifo_without_blocking() {
        use std::ffi::CString;
        let dir = TempDir::new().unwrap();
        let fifo_path = dir.path().join("pipe.txt");
        let c_path = CString::new(fifo_path.as_os_str().as_encoded_bytes()).unwrap();
        // SAFETY: `c_path` is a valid NUL-terminated path string in our temp dir.
        let rc = unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) };
        assert_eq!(rc, 0, "mkfifo should succeed");

        let root_dir = open_root_dir(dir.path()).unwrap();
        let err = read_source_lossy_capped(&root_dir, Path::new("pipe.txt"), 1024).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    }
}
