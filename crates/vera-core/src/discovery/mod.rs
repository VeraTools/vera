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

use std::collections::HashMap;
use std::fmt;
use std::io::Read;
use std::path::Component;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use cap_std::ambient_authority;
use cap_std::fs::Dir;
use ignore::Match;
use ignore::gitignore::{Gitignore, GitignoreBuilder, Glob as GitignoreGlob};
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
    CliExclude,
    Veraignore,
    DotIgnore,
    Gitignore,
    GitExclude,
    GitGlobal,
    RstIncludeFragment,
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
            Self::CliExclude => "cli_exclude",
            Self::Veraignore => "veraignore",
            Self::DotIgnore => "dot_ignore",
            Self::Gitignore => "gitignore",
            Self::GitExclude => "git_exclude",
            Self::GitGlobal => "git_global",
            Self::RstIncludeFragment => "rst_include_fragment",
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
struct IgnoreStrategy {
    use_gitignore: bool,
    use_veraignore: bool,
}

#[derive(Debug, Clone)]
struct IgnoreMatchExplanation {
    reason: PathReason,
    source: Option<String>,
    pattern: Option<String>,
    details: Option<String>,
}

#[derive(Debug, Clone)]
enum IgnoreDecision {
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

/// Read a source file through an already-open directory capability.
///
/// `relative_path` is resolved relative to `root_dir`. The capability follows
/// symlinks that resolve within the directory tree and rejects paths that would
/// escape it. The file descriptor used for the read is closed when this call
/// returns. The whole file is read; callers that need the true file content
/// (hashing, parsing) use this variant.
pub fn read_source_lossy_at(root_dir: &Dir, relative_path: &Path) -> std::io::Result<String> {
    let bytes = root_dir.read(relative_path)?;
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
    let mut file = root_dir.open(relative_path)?;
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

/// The directory exclusions discovery applies, reusable without walking a tree.
///
/// Built from the same `build_overrides` patterns `discover_files` installs on
/// its walker, so a caller that has to classify a single path (the MCP file
/// watcher deciding whether an event is worth an update cycle) cannot drift from
/// what indexing actually skips.
pub struct ExclusionMatcher {
    root: PathBuf,
    overrides: Override,
}

impl ExclusionMatcher {
    /// Build a matcher rooted at `root` for the given indexing configuration.
    pub fn new(root: &Path, config: &IndexingConfig) -> Result<Self> {
        let root = root
            .canonicalize()
            .with_context(|| format!("failed to resolve path: {}", root.display()))?;
        let overrides = build_overrides(&root, config)?;
        Ok(Self { root, overrides })
    }

    /// True if `path` lies in, or is, a directory discovery excludes.
    ///
    /// Paths outside the root are reported as not excluded: the caller cannot
    /// classify them against these patterns, and treating them as excluded would
    /// silently drop work.
    ///
    /// The default patterns are directory-only (`!target/`), so `path` is probed
    /// rather than assumed to be a directory: `discover_files` indexes a regular
    /// file named `build` or `target`, and classifying it as excluded here would
    /// make the watcher ignore edits to a file that is in the index. A path that
    /// no longer exists is treated as a file for the same reason, so deleting
    /// such a file still triggers an update; its parents are matched as
    /// directories either way, which keeps deletions under `target/` excluded.
    pub fn is_excluded(&self, path: &Path) -> bool {
        let Ok(relative) = path.strip_prefix(&self.root) else {
            return false;
        };
        if path.is_dir() && !self.overrides.matched(relative, true).is_none() {
            return true;
        }
        override_matches_path_or_any_parents(&self.overrides, relative)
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
        // RST hashes include dependencies, so its own stat can never certify it.
        if crate::indexing::ingest::detect_language_for_path(rel_path)
            == crate::types::Language::Rst
        {
            return None;
        }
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

    let collected = Mutex::new((Vec::new(), 0usize, Vec::<String>::new()));
    walker.build_parallel().run(|| {
        Box::new(|entry| {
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
                        collected
                            .lock()
                            .expect("discovery collector mutex poisoned")
                            .0
                            .push(entry.into_path());
                    }
                }
                Err(err) => {
                    warn!("file discovery error: {err}");
                    let prefix = relative_error_prefix(ignore_error_path(&err), &root);
                    let mut guard = collected
                        .lock()
                        .expect("discovery collector mutex poisoned");
                    guard.1 += 1;
                    guard.2.push(prefix);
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
    // Sphinx include fragments are inlined into parent RST documents,
    // so indexing them separately duplicates content by default.
    if !config.no_default_excludes && is_rst_include_fragment(path) {
        debug!("skipping rst include fragment: {}", path.display());
        return DiscoveryOutcome::Skipped;
    }

    let relative_path = match path.strip_prefix(root) {
        Ok(rel) => rel.to_string_lossy().to_string(),
        Err(_) => path.to_string_lossy().to_string(),
    };

    #[cfg(unix)]
    if let Some(known) = known_stamp(&relative_path)
        && let Ok(metadata) = root_dir.symlink_metadata(Path::new(&relative_path))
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

    // Open once and stat through the handle, so the size gate and the
    // binary sniff below observe the same file even if the path is swapped
    // between opens; a fresh path stat here could bless another inode.
    let mut file = match root_dir.open(Path::new(&relative_path)) {
        Ok(file) => file,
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

/// Explain why a path would or would not be indexed.
pub fn explain_path(root: &Path, path: &Path, config: &IndexingConfig) -> Result<PathExplanation> {
    let root = root
        .canonicalize()
        .with_context(|| format!("failed to resolve path: {}", root.display()))?;
    let display_input = path.display().to_string();
    let Some((root_relative, relative)) = normalized_relative_path(&root, path) else {
        return Ok(PathExplanation {
            input_path: display_input,
            absolute_path: if path.is_absolute() {
                path.display().to_string()
            } else {
                root.join(path).display().to_string()
            },
            relative_path: None,
            decision: PathDecision::OutsideRoot,
            reason: PathReason::OutsideRoot,
            source: None,
            pattern: None,
            details: Some(format!(
                "path is outside the repository root {}",
                root.display()
            )),
        });
    };
    let candidate = root.join(&relative);
    let absolute_display = candidate.display().to_string();
    let relative_path = relative.to_string_lossy().to_string();

    // `symlink_metadata` refuses to follow only the final component, so an
    // intermediate symlinked directory would still be traversed by every check
    // below. The walker never descends through one, so nothing beneath it is
    // enumerated; reject the whole path before reading metadata, ignore rules
    // or content through the link. Which form of the path the scan walks is
    // platform-dependent, since only POSIX resolves a `..` against the directory
    // it has already reached.
    match scan_ancestors(&root, ancestor_scan_path(root_relative, &relative))? {
        AncestorScan::Symlink(link) => {
            return Ok(path_excluded(
                display_input,
                absolute_display,
                relative_path,
                IgnoreMatchExplanation {
                    reason: PathReason::NonRegularFile,
                    source: Some("discovery".to_string()),
                    pattern: None,
                    details: Some(format!(
                        "the ancestor {} is a symbolic link, and symbolic links are not followed during indexing",
                        link.display()
                    )),
                },
            ));
        }
        AncestorScan::UnresolvableAncestor => {
            return Ok(path_missing(display_input, absolute_display, relative_path));
        }
        AncestorScan::Clear => {}
    }

    // Inspect the link itself, not its target, so this diagnostic reports the
    // same decision the walker makes.
    let metadata = match std::fs::symlink_metadata(&candidate) {
        Ok(metadata) => metadata,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Ok(path_missing(display_input, absolute_display, relative_path));
        }
        Err(err) => {
            return Err(err)
                .with_context(|| format!("failed to read metadata for {}", candidate.display()));
        }
    };

    if metadata.is_dir() {
        return Ok(PathExplanation {
            input_path: display_input,
            absolute_path: absolute_display,
            relative_path: Some(relative_path),
            decision: PathDecision::Directory,
            reason: PathReason::Directory,
            source: None,
            pattern: None,
            details: Some("directories are not indexed directly".to_string()),
        });
    }

    if !metadata.is_file() {
        return Ok(path_excluded(
            display_input,
            absolute_display,
            relative_path,
            IgnoreMatchExplanation {
                reason: PathReason::NonRegularFile,
                source: Some("discovery".to_string()),
                pattern: None,
                details: Some(if metadata.is_symlink() {
                    "symbolic links are not followed during indexing".to_string()
                } else {
                    "only regular files are indexed".to_string()
                }),
            },
        ));
    }

    if let Some(explanation) = explain_override_match(&root, &relative, config)? {
        return Ok(path_excluded(
            display_input,
            absolute_display,
            relative_path,
            explanation,
        ));
    }

    let mut whitelist = IgnoreDecision::None;
    if !config.no_ignore {
        let strategy = determine_ignore_strategy(&root, config)?;

        for decision in [
            explain_custom_ignore_match(&root, &relative, strategy.use_veraignore)?,
            explain_named_ignore_match(&root, &relative, ".ignore", PathReason::DotIgnore)?,
            if strategy.use_gitignore {
                explain_named_ignore_match(&root, &relative, ".gitignore", PathReason::Gitignore)?
            } else {
                IgnoreDecision::None
            },
            if strategy.use_gitignore {
                explain_git_exclude_match(&root, &candidate)?
            } else {
                IgnoreDecision::None
            },
            if strategy.use_gitignore {
                explain_git_global_match(&candidate)?
            } else {
                IgnoreDecision::None
            },
        ] {
            match decision {
                IgnoreDecision::Ignore(explanation) => {
                    return Ok(path_excluded(
                        display_input,
                        absolute_display,
                        relative_path,
                        explanation,
                    ));
                }
                IgnoreDecision::Whitelist(explanation) => {
                    whitelist = IgnoreDecision::Whitelist(explanation)
                }
                IgnoreDecision::None => {}
            }
        }
    }

    if !config.no_default_excludes && is_rst_include_fragment(&candidate) {
        return Ok(path_excluded(
            display_input,
            absolute_display,
            relative_path,
            IgnoreMatchExplanation {
                reason: PathReason::RstIncludeFragment,
                source: Some("default excludes".to_string()),
                pattern: Some("*.rst.inc".to_string()),
                details: Some(
                    "reStructuredText include fragments are skipped because their content is indexed through the parent document"
                        .to_string(),
                ),
            },
        ));
    }

    if metadata.len() > config.max_file_size_bytes {
        return Ok(path_excluded(
            display_input,
            absolute_display,
            relative_path,
            IgnoreMatchExplanation {
                reason: PathReason::TooLarge,
                source: Some("indexing config".to_string()),
                pattern: None,
                details: Some(format!(
                    "file size {} exceeds the configured limit {}",
                    metadata.len(),
                    config.max_file_size_bytes
                )),
            },
        ));
    }

    if metadata.len() == 0 {
        return Ok(path_excluded(
            display_input,
            absolute_display,
            relative_path,
            IgnoreMatchExplanation {
                reason: PathReason::EmptyFile,
                source: Some("discovery".to_string()),
                pattern: None,
                details: Some("empty files are skipped during indexing".to_string()),
            },
        ));
    }

    if is_binary_extension(&candidate) {
        return Ok(path_excluded(
            display_input,
            absolute_display,
            relative_path,
            IgnoreMatchExplanation {
                reason: PathReason::BinaryExtension,
                source: Some("binary extension list".to_string()),
                pattern: candidate
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .map(|ext| format!("*.{ext}")),
                details: Some(
                    "known binary file extensions are skipped before content inspection"
                        .to_string(),
                ),
            },
        ));
    }

    if is_binary_content(&candidate)? {
        return Ok(path_excluded(
            display_input,
            absolute_display,
            relative_path,
            IgnoreMatchExplanation {
                reason: PathReason::BinaryContent,
                source: Some("binary content heuristic".to_string()),
                pattern: None,
                details: Some(
                    "the first 8KB contains a null byte, so the file is treated as binary"
                        .to_string(),
                ),
            },
        ));
    }

    let (source, pattern, details) = match whitelist {
        IgnoreDecision::Whitelist(explanation) => {
            (explanation.source, explanation.pattern, explanation.details)
        }
        IgnoreDecision::Ignore(_) | IgnoreDecision::None => (None, None, None),
    };

    Ok(PathExplanation {
        input_path: display_input,
        absolute_path: absolute_display,
        relative_path: Some(relative_path),
        decision: PathDecision::Indexed,
        reason: PathReason::Indexed,
        source,
        pattern,
        details: details.or_else(|| Some("path would be indexed".to_string())),
    })
}

/// What a walk of `relative`'s ancestors found, ignoring the final component.
enum AncestorScan {
    /// Every ancestor exists and none of them is a symbolic link.
    Clear,
    /// The first ancestor that is a symbolic link, repository-relative.
    Symlink(PathBuf),
    /// An ancestor is absent or is not a directory, so the path cannot resolve
    /// at all.
    UnresolvableAncestor,
}

/// Which form of the path the ancestor scan should walk: the one whose
/// ancestors the operating system would actually visit.
///
/// POSIX resolves a path left to right and applies each `..` to the directory it
/// has already reached, so the ancestors are the ones written down:
/// `link/../file` traverses `link`, and `regular/../file` stops at `regular`
/// with `ENOTDIR`. Win32 canonicalizes `..` out of an ordinary path before the
/// file system sees it, so `link\..\file` opens `file` and `regular\..\file`
/// succeeds; scanning the written form there would report on ancestors Windows
/// never visits.
///
/// Only the placement of `..` differs, which is why this selects an input rather
/// than gating the scan. The scan's other two outcomes hold on both platforms:
/// Windows will not open `regular\nested\file` either, and the walker declines a
/// reparse point exactly as it declines a symbolic link. The Windows branch is
/// reasoned from Win32's documented path canonicalization and is not exercised
/// by the tests below, which run only on Unix.
fn ancestor_scan_path<'a>(as_written: &'a Path, collapsed: &'a Path) -> &'a Path {
    if cfg!(unix) { as_written } else { collapsed }
}

/// Walk the ancestors of `relative` under `root`, stopping at the first that is
/// a symbolic link or that the operating system could not resolve through.
///
/// `relative` comes from `ancestor_scan_path`, which decides whether this
/// platform has already collapsed its `..` segments. The walk keeps its own
/// lexical prefix so that a `..` still present counts as one more component
/// following whatever precedes it.
///
/// An unresolvable ancestor is reported separately rather than skipped, because
/// the kernel cannot resolve through it either: `absent/../link/file` is missing,
/// not a link, and normalizing `absent/..` away would otherwise leave the caller
/// inspecting a path the operating system would never reach. An ancestor that
/// exists but is not a directory is the same outcome by a different errno, since
/// `regular/../file` stops at `regular` with `ENOTDIR`.
fn scan_ancestors(root: &Path, relative: &Path) -> Result<AncestorScan> {
    let mut prefix = PathBuf::new();
    let mut components = relative.components().peekable();
    while let Some(component) = components.next() {
        match component {
            Component::CurDir => continue,
            Component::ParentDir => {
                if !prefix.pop() {
                    return Ok(AncestorScan::Clear);
                }
                continue;
            }
            Component::Normal(part) => prefix.push(part),
            Component::RootDir | Component::Prefix(_) => return Ok(AncestorScan::Clear),
        }
        if components.peek().is_none() {
            break;
        }
        let ancestor = root.join(&prefix);
        match std::fs::symlink_metadata(&ancestor) {
            Ok(metadata) if metadata.is_symlink() => return Ok(AncestorScan::Symlink(prefix)),
            Ok(metadata) if !metadata.is_dir() => {
                return Ok(AncestorScan::UnresolvableAncestor);
            }
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Ok(AncestorScan::UnresolvableAncestor);
            }
            Err(err) => {
                return Err(err).with_context(|| {
                    format!("failed to read metadata for {}", ancestor.display())
                });
            }
        }
    }
    Ok(AncestorScan::Clear)
}

/// Resolve `path` against `root`, returning both the root-relative path as it
/// was written and its lexically normalized form.
///
/// Callers that inspect the filesystem need the former, because normalization
/// discards the `..` segments the kernel would resolve through; callers that
/// match ignore rules or report the path need the latter.
fn normalized_relative_path<'a>(root: &Path, path: &'a Path) -> Option<(&'a Path, PathBuf)> {
    let relative = if path.is_absolute() {
        path.strip_prefix(root).ok()?
    } else {
        path
    };
    Some((relative, normalize_relative_path(relative)?))
}

fn normalize_relative_path(path: &Path) -> Option<PathBuf> {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::Normal(part) => normalized.push(part),
            Component::ParentDir => {
                if !normalized.pop() {
                    return None;
                }
            }
            Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    Some(normalized)
}

fn determine_ignore_strategy(root: &Path, config: &IndexingConfig) -> Result<IgnoreStrategy> {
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
    if !config.no_default_excludes {
        for pattern in &config.default_excludes {
            overrides
                .add(&default_exclude_pattern(pattern))
                .with_context(|| format!("invalid exclusion pattern: {pattern}"))?;
        }
        overrides.add("!.veraignore")?;
    }
    // Index build staging dirs are internal artifacts, not configuration:
    // they must stay excluded even when default excludes are switched off,
    // or a crashed/concurrent build's leftovers would be indexed as source.
    let index_name = crate::indexing::pipeline::INDEX_DIR_NAME;
    for suffix in crate::indexing::pipeline::INDEX_STAGING_SUFFIXES {
        overrides
            .add(&format!("!{index_name}.{suffix}/"))
            .context("failed to exclude index staging directory")?;
    }
    for pattern in &config.extra_excludes {
        overrides
            .add(&format!("!{pattern}"))
            .with_context(|| format!("invalid --exclude pattern: {pattern}"))?;
    }
    overrides
        .build()
        .context("failed to build override patterns")
}

fn simple_explanation(
    reason: PathReason,
    source: &str,
    pattern: &str,
    details: &str,
) -> IgnoreMatchExplanation {
    IgnoreMatchExplanation {
        reason,
        source: Some(source.to_string()),
        pattern: Some(pattern.to_string()),
        details: Some(details.to_string()),
    }
}

fn explain_override_match(
    root: &Path,
    relative: &Path,
    config: &IndexingConfig,
) -> Result<Option<IgnoreMatchExplanation>> {
    if !config.no_default_excludes {
        for pattern in &config.default_excludes {
            let mut builder = OverrideBuilder::new(root);
            builder
                .add(&default_exclude_pattern(pattern))
                .with_context(|| format!("invalid exclusion pattern: {pattern}"))?;
            let matcher = builder
                .build()
                .context("failed to build override matcher")?;
            if override_matches_path_or_any_parents(&matcher, relative) {
                return Ok(Some(simple_explanation(
                    PathReason::DefaultExclude,
                    "default excludes",
                    pattern,
                    "matched Vera's built-in indexing exclusions",
                )));
            }
        }

        let mut builder = OverrideBuilder::new(root);
        builder.add("!.veraignore")?;
        let matcher = builder
            .build()
            .context("failed to build .veraignore override")?;
        if override_matches_path_or_any_parents(&matcher, relative) {
            return Ok(Some(simple_explanation(
                PathReason::DefaultExclude,
                "default excludes",
                ".veraignore",
                "the .veraignore file itself is never indexed",
            )));
        }
    }

    // Internal build artifacts, excluded in `build_overrides` regardless of
    // `no_default_excludes`; mirror that here so explain-path agrees.
    let index_name = crate::indexing::pipeline::INDEX_DIR_NAME;
    for suffix in crate::indexing::pipeline::INDEX_STAGING_SUFFIXES {
        let pattern = format!("{index_name}.{suffix}");
        let mut builder = OverrideBuilder::new(root);
        builder
            .add(&format!("!{pattern}/"))
            .context("failed to build staging override")?;
        let matcher = builder
            .build()
            .context("failed to build staging override matcher")?;
        if override_matches_path_or_any_parents(&matcher, relative) {
            return Ok(Some(simple_explanation(
                PathReason::DefaultExclude,
                "index staging",
                &pattern,
                "index build staging directories are never indexed",
            )));
        }
    }

    for pattern in &config.extra_excludes {
        let mut builder = OverrideBuilder::new(root);
        builder
            .add(&format!("!{pattern}"))
            .with_context(|| format!("invalid --exclude pattern: {pattern}"))?;
        let matcher = builder
            .build()
            .context("failed to build CLI override matcher")?;
        if override_matches_path_or_any_parents(&matcher, relative) {
            return Ok(Some(simple_explanation(
                PathReason::CliExclude,
                "--exclude",
                pattern,
                "matched a CLI exclusion pattern",
            )));
        }
    }

    Ok(None)
}

fn override_matches_path_or_any_parents(matcher: &Override, relative: &Path) -> bool {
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

fn explain_custom_ignore_match(
    root: &Path,
    relative: &Path,
    use_veraignore: bool,
) -> Result<IgnoreDecision> {
    if !use_veraignore {
        return Ok(IgnoreDecision::None);
    }
    explain_named_ignore_match(root, relative, ".veraignore", PathReason::Veraignore)
}

fn explain_named_ignore_match(
    root: &Path,
    relative: &Path,
    filename: &str,
    reason: PathReason,
) -> Result<IgnoreDecision> {
    for dir in path_ancestors_from_child(relative) {
        let ignore_file = root.join(&dir).join(filename);
        if !ignore_file.exists() {
            continue;
        }
        let (matcher, err) = Gitignore::new(&ignore_file);
        if let Some(err) = err {
            warn!(file = %ignore_file.display(), error = %err, "ignore file parse warning");
        }
        let candidate = relative.strip_prefix(&dir).unwrap_or(relative);
        let matched = gitignore_matches_path_or_any_parents(&matcher, candidate, false);
        match matched {
            Match::Ignore(glob) => {
                return Ok(IgnoreDecision::Ignore(glob_explanation(reason, glob)));
            }
            Match::Whitelist(glob) => {
                return Ok(IgnoreDecision::Whitelist(glob_explanation(reason, glob)));
            }
            Match::None => {}
        }
    }
    Ok(IgnoreDecision::None)
}

fn explain_git_exclude_match(root: &Path, absolute: &Path) -> Result<IgnoreDecision> {
    let exclude = root.join(".git").join("info").join("exclude");
    if !exclude.exists() {
        return Ok(IgnoreDecision::None);
    }
    let mut builder = GitignoreBuilder::new(root);
    if let Some(err) = builder.add(&exclude) {
        warn!(file = %exclude.display(), error = %err, "git exclude parse warning");
    }
    let matcher = builder
        .build()
        .context("failed to build git exclude matcher")?;
    let candidate = absolute.strip_prefix(root).unwrap_or(absolute);
    Ok(
        match gitignore_matches_path_or_any_parents(&matcher, candidate, false) {
            Match::Ignore(glob) => {
                IgnoreDecision::Ignore(glob_explanation(PathReason::GitExclude, glob))
            }
            Match::Whitelist(glob) => {
                IgnoreDecision::Whitelist(glob_explanation(PathReason::GitExclude, glob))
            }
            Match::None => IgnoreDecision::None,
        },
    )
}

fn explain_git_global_match(absolute: &Path) -> Result<IgnoreDecision> {
    let (matcher, err) = Gitignore::global();
    if let Some(err) = err {
        warn!(error = %err, "global gitignore parse warning");
    }
    Ok(
        match gitignore_matches_path_or_any_parents(&matcher, absolute, false) {
            Match::Ignore(glob) => {
                IgnoreDecision::Ignore(glob_explanation(PathReason::GitGlobal, glob))
            }
            Match::Whitelist(glob) => {
                IgnoreDecision::Whitelist(glob_explanation(PathReason::GitGlobal, glob))
            }
            Match::None => IgnoreDecision::None,
        },
    )
}

fn glob_explanation(reason: PathReason, glob: &GitignoreGlob) -> IgnoreMatchExplanation {
    IgnoreMatchExplanation {
        reason,
        source: glob.from().map(|path| path.display().to_string()),
        pattern: Some(glob.original().to_string()),
        details: Some(if glob.is_whitelist() {
            "matched a whitelist pattern".to_string()
        } else {
            "matched an ignore pattern".to_string()
        }),
    }
}

fn path_excluded(
    input_path: String,
    absolute_path: String,
    relative_path: String,
    explanation: IgnoreMatchExplanation,
) -> PathExplanation {
    PathExplanation {
        input_path,
        absolute_path,
        relative_path: Some(relative_path),
        decision: PathDecision::Excluded,
        reason: explanation.reason,
        source: explanation.source,
        pattern: explanation.pattern,
        details: explanation.details,
    }
}

fn path_missing(
    input_path: String,
    absolute_path: String,
    relative_path: String,
) -> PathExplanation {
    PathExplanation {
        input_path,
        absolute_path,
        relative_path: Some(relative_path),
        decision: PathDecision::Missing,
        reason: PathReason::Missing,
        source: None,
        pattern: None,
        details: Some("path does not exist".to_string()),
    }
}

fn path_ancestors_from_child(path: &Path) -> Vec<PathBuf> {
    let mut ancestors = Vec::new();
    let mut current = path.parent();
    while let Some(parent) = current {
        ancestors.push(parent.to_path_buf());
        current = parent.parent();
    }
    // The loop already produces an empty PathBuf for the root when
    // `parent()` returns "" on a relative path. Only push if missing.
    if ancestors
        .last()
        .is_none_or(|last| !last.as_os_str().is_empty())
    {
        ancestors.push(PathBuf::new());
    }
    ancestors
}

fn gitignore_matches_path_or_any_parents<'a>(
    matcher: &'a Gitignore,
    path: &Path,
    is_dir: bool,
) -> Match<&'a GitignoreGlob> {
    match matcher.matched(path, is_dir) {
        Match::None => {}
        decision => return decision,
    }

    let mut current = path.parent();
    while let Some(parent) = current {
        match matcher.matched(parent, true) {
            Match::None => current = parent.parent(),
            decision => return decision,
        }
    }

    Match::None
}

/// Check if a file has a known binary extension.
fn is_binary_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| {
            let lower = ext.to_lowercase();
            BINARY_EXTENSIONS.contains(&lower.as_str())
        })
}

fn is_rst_include_fragment(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.to_ascii_lowercase().ends_with(".rst.inc"))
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
fn is_binary_content(path: &Path) -> Result<bool> {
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
    fn rst_include_fragments_excluded_by_default() {
        let dir = TempDir::new().unwrap();
        let docs = dir.path().join("docs");
        let includes = docs.join("includes");
        fs::create_dir_all(&includes).unwrap();

        fs::write(
            docs.join("index.rst"),
            ".. include:: includes/common.rst.inc\n",
        )
        .unwrap();
        fs::write(includes.join("common.rst.inc"), "Shared include fragment\n").unwrap();

        let result = discover_files(dir.path(), &default_config()).unwrap();
        let names: Vec<&str> = result
            .files
            .iter()
            .map(|f| f.relative_path.as_str())
            .collect();

        assert!(names.contains(&"docs/index.rst"));
        assert!(
            !names.contains(&"docs/includes/common.rst.inc"),
            "rst include fragment should be excluded by default"
        );
    }

    #[test]
    fn rst_include_fragments_included_when_default_excludes_disabled() {
        let dir = TempDir::new().unwrap();
        let docs = dir.path().join("docs");
        let includes = docs.join("includes");
        fs::create_dir_all(&includes).unwrap();

        fs::write(
            docs.join("index.rst"),
            ".. include:: includes/common.rst.inc\n",
        )
        .unwrap();
        fs::write(includes.join("common.rst.inc"), "Shared include fragment\n").unwrap();

        let mut config = default_config();
        config.no_default_excludes = true;

        let result = discover_files(dir.path(), &config).unwrap();
        let names: Vec<&str> = result
            .files
            .iter()
            .map(|f| f.relative_path.as_str())
            .collect();

        assert!(names.contains(&"docs/index.rst"));
        assert!(
            names.contains(&"docs/includes/common.rst.inc"),
            "rst include fragment should be included with no_default_excludes"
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
}
