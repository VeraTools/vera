//! `vera uninstall` — remove Vera binary, models, config, and agent skills.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use super::agent;
use crate::state;

/// Candidate directories where the shim may have been placed.
///
/// `cargo_bin` is the directory `cargo install` writes to (`$CARGO_HOME/bin`
/// or `~/.cargo/bin`). It is passed in rather than derived here so the
/// candidate set tracks a non-default `CARGO_HOME` — a hard-coded
/// `home.join(".cargo").join("bin")` silently missed a custom cargo home.
fn shim_candidates(home: &Path, user_bin_dir: Option<&Path>, cargo_bin: &Path) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = user_bin_dir.map(Path::to_path_buf).into_iter().collect();
    dirs.extend(platform_shim_dirs(home, cargo_bin));
    dirs
}

#[cfg(windows)]
fn platform_shim_dirs(home: &Path, cargo_bin: &Path) -> [PathBuf; 3] {
    [
        home.join("AppData").join("Roaming").join("npm"),
        cargo_bin.to_path_buf(),
        home.join("AppData")
            .join("Local")
            .join("Programs")
            .join("Vera")
            .join("bin"),
    ]
}

#[cfg(not(windows))]
fn platform_shim_dirs(home: &Path, cargo_bin: &Path) -> [PathBuf; 3] {
    [
        home.join(".local").join("bin"),
        cargo_bin.to_path_buf(),
        home.join("bin"),
    ]
}

/// File names Vera may occupy in the candidate directories: the script shim
/// the npm/pip/bun installers write, plus the binary `cargo install` places
/// next to them (#212). Only exact matches are treated as Vera's.
fn entry_names() -> &'static [&'static str] {
    if cfg!(windows) {
        &["vera.cmd", "vera.exe"]
    } else {
        &["vera"]
    }
}

/// The possible shapes of a PATH entry named `vera`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LaunchEntry {
    /// Script shim written by the installers; remove directly.
    Shim,
    /// Real ELF/Mach-O/PE binary left by `cargo install` (#212); also ours.
    CargoBinary,
    /// A Vera-looking launcher whose ownership cannot be proven. Report it,
    /// but never remove it: a false positive here would delete another tool.
    Ambiguous(&'static str),
    /// An unreadable executable named `vera` outside cargo's bin directory.
    /// It may be foreign, but it cannot be safely identified as such by bytes.
    ForeignBinary,
}

impl LaunchEntry {
    fn removed_label(&self) -> &'static str {
        match self {
            Self::Shim => "PATH shim",
            Self::CargoBinary => "cargo-installed binary",
            Self::Ambiguous(_) => "unproven launcher",
            Self::ForeignBinary => "foreign binary",
        }
    }

    fn left_in_place_reason(&self) -> Option<&'static str> {
        match self {
            Self::Ambiguous(reason) => Some(reason),
            Self::ForeignBinary => Some("unreadable executable outside cargo's bin dir"),
            Self::Shim | Self::CargoBinary => None,
        }
    }
}

/// Decode only the anchored launcher forms shipped by the wrappers.
/// Canonical output is specified in `packages/shim-contract.json`; older
/// releases used verbatim double quotes or Python's safe bare shell words.
fn shim_target(text: &str) -> Option<String> {
    if let Some(word) = text
        .strip_prefix("#!/bin/sh\nexec ")
        .and_then(|rest| rest.strip_suffix(" \"$@\"\n"))
    {
        let target = if let Some(quoted) = word
            .strip_prefix('\'')
            .and_then(|rest| rest.strip_suffix('\''))
        {
            let parts: Vec<_> = quoted.split("'\"'\"'").collect();
            if parts.iter().any(|part| part.contains('\'')) {
                return None;
            }
            parts.join("'")
        } else if let Some(quoted) = word
            .strip_prefix('"')
            .and_then(|rest| rest.strip_suffix('"'))
        {
            // Legacy shims wrote paths verbatim; reject anything sh would
            // expand or that would end the quoted word early.
            if quoted.contains(['$', '`', '\\', '"']) {
                return None;
            }
            quoted.to_owned()
        } else if word
            .bytes()
            .all(|ch| ch.is_ascii_alphanumeric() || b"@%+=:,./_-".contains(&ch))
        {
            word.to_owned()
        } else {
            return None;
        };
        return (!target.is_empty()).then_some(target);
    }
    let rest = text.strip_prefix("@echo off\r\n")?;
    let (rest, escaped) = match rest.strip_prefix("setlocal DisableDelayedExpansion\r\n") {
        Some(rest) => (rest, true),
        None => (rest, false),
    };
    let target = rest.strip_prefix('"')?.strip_suffix("\" %*\r\n")?;
    // cmd expands a lone `%`; only the escaped form may carry a literal one.
    let decoded = if escaped {
        target.replace("%%", "")
    } else {
        target.to_owned()
    };
    (!target.is_empty() && !target.contains('"') && !decoded.contains('%')).then(|| {
        if escaped {
            target.replace("%%", "%")
        } else {
            target.to_owned()
        }
    })
}

/// Whether a launcher path is one this installation put there.
///
/// Two ways to qualify, and either is enough. The recorded path is
/// authoritative: `install.json` carries `binary_path`, which is what `upgrade`
/// already uses to find the installed executable. Containment in the guarded
/// binary cache qualifies as well, even without a recorded path.
///
/// That second arm carries weight: containment in the guarded binary cache
/// recognizes intermediate symlinks inside `~/.vera/bin` (such as
/// `PATH/vera -> ~/.vera/bin/current -> <recorded binary>`) even when no exact
/// match to `install.json` is available. A rejected data directory grants no
/// ownership through containment.
fn is_our_binary(target: &Path, recorded: Option<&Path>, bin_root: Option<&Path>) -> bool {
    recorded.is_some_and(|recorded| lexically_normalize(target) == lexically_normalize(recorded))
        || bin_root.is_some_and(|root| is_inside(target, root))
}

/// Maximum size of a text launcher shim we read into memory for inspection.
/// Real shims are ~100 bytes; capping full reads at 64 KiB avoids loading large
/// ELF/Mach-O/PE binaries via `read_to_string`.
const MAX_SHIM_INSPECT_BYTES: u64 = 64 * 1024;

/// Return `true` when the file prefix looks like binary data (contains a NUL
/// byte or invalid UTF-8 outside a boundary-split trailing scalar).
fn file_prefix_is_binary(path: &Path) -> bool {
    use std::io::Read;
    let Ok(mut file) = fs::File::open(path) else {
        return false;
    };
    let mut buf = [0u8; 8192];
    let Ok(n) = file.read(&mut buf) else {
        return false;
    };
    let slice = &buf[..n];
    if slice.contains(&0) {
        return true;
    }
    match std::str::from_utf8(slice) {
        Ok(_) => false,
        Err(err) => err.error_len().is_some(),
    }
}

/// Recognizes a candidate path as a removable Vera launcher or a launcher that
/// must be reported and left in place so unrelated files stay untouched.
///
/// A shim is one of the two files the installers write, naming this
/// installation's binary, or a symlink resolving to that binary. The
/// cargo-installed binary is neither: it fails UTF-8 decoding by construction
/// (#212), so only "unreadable as text plus a regular executable file with an
/// exact Vera entry name" attributes it to cargo without grabbing anything
/// else named `vera`.
fn classify_launch_entry(
    entry: &Path,
    cargo_bin: &Path,
    bin_root: Option<&Path>,
    recorded: Option<&Path>,
) -> Option<LaunchEntry> {
    let meta = fs::symlink_metadata(entry).ok()?;

    // A symlink is classified by its complete target chain, never by calling
    // `read_to_string` through it.
    if meta.file_type().is_symlink() {
        if symlink_points_at_vera(entry, bin_root, recorded) {
            return Some(LaunchEntry::Shim);
        }
        if let Some(resolved) = resolve_symlink_chain(entry) {
            if symlink_chain_mentions_vera(entry) || mentions_vera(&resolved.to_string_lossy()) {
                return Some(LaunchEntry::Ambiguous(
                    "symlink mentions Vera but resolves outside its data dir",
                ));
            }
            return None;
        }
        return None;
    }

    if !meta.is_file() {
        return None;
    }

    let read_as_text = if meta.len() <= MAX_SHIM_INSPECT_BYTES {
        fs::read_to_string(entry).ok()
    } else if !file_prefix_is_binary(entry) {
        // Large UTF-8 text script (>64 KiB): not a small Vera shim and not a
        // compiled cargo binary — treat as unproven and flag if executable.
        return is_executable(entry).then_some(LaunchEntry::Ambiguous(
            "large text executable could not be verified as a Vera launcher",
        ));
    } else {
        None
    };

    if let Some(contents) = read_as_text.as_deref() {
        let launches_vera = shim_target(contents)
            .is_some_and(|target| is_our_binary(Path::new(&target), recorded, bin_root));
        if launches_vera {
            return Some(LaunchEntry::Shim);
        }
        if mentions_vera(contents) {
            return Some(LaunchEntry::Ambiguous(
                "mentions Vera but is not a recognized launcher",
            ));
        }
        return None;
    }

    // The cargo arm needs evidence of its own, and the only evidence available
    // is where the file sits: `cargo install` writes to `~/.cargo/bin`, so an
    // unreadable executable named `vera` there is a cargo artifact by
    // construction. In the other candidate directories it is just somebody
    // else's program with the same name.
    let is_executable_binary = is_executable(entry);
    let is_cargo_binary = entry
        .parent()
        .is_some_and(|parent| is_cargo_bin_dir(parent, cargo_bin))
        && is_executable_binary;
    if is_cargo_binary {
        return Some(LaunchEntry::CargoBinary);
    }

    // Outside cargo's own bin directory, the same unreadable executable is
    // indistinguishable from a foreign binary with Vera's entry name. Keep it
    // in place, but surface it so it cannot disappear from the uninstall report.
    is_executable_binary.then_some(LaunchEntry::ForeignBinary)
}

/// Whether a value names Vera, without treating case as an ownership signal.
fn mentions_vera(value: &str) -> bool {
    value.to_ascii_lowercase().contains("vera")
}

/// Resolves `.` and `..` textually. Used instead of `canonicalize` because the
/// directories being compared may already have been deleted.
fn lexically_normalize(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if !normalized.pop() {
                    normalized.push(component.as_os_str());
                }
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
}

/// Whether `path` sits inside `root`, compared component-wise so that
/// `/opt/vera-extra` is not read as being inside `/opt/vera`.
fn is_inside(path: &Path, root: &Path) -> bool {
    let root = lexically_normalize(root);
    root.components().next().is_some() && lexically_normalize(path).starts_with(root)
}

/// How many links to follow before giving up, so a cycle cannot hang the run.
const MAX_SYMLINK_HOPS: usize = 40;

/// Where a symlink chain lands, resolved one hop at a time.
///
/// Each relative target is resolved against its own link's directory, so
/// `vera -> ../lib/vera/bin/vera` is judged on where it actually lands rather
/// than on how it is spelled. Resolution stops at the first path that is not a
/// link, which includes a dangling one: that path is still the answer, and
/// comparing it lexically is what lets a broken alias into Vera's own files be
/// recognized and removed.
fn resolve_symlink_chain(entry: &Path) -> Option<PathBuf> {
    let mut current = fs::read_link(entry).ok()?;
    if current.is_relative() {
        current = entry.parent().unwrap_or(Path::new("")).join(current);
    }
    for _ in 0..MAX_SYMLINK_HOPS {
        let Ok(next) = fs::read_link(&current) else {
            return Some(current);
        };
        current = if next.is_absolute() {
            next
        } else {
            current.parent().unwrap_or(Path::new("")).join(next)
        };
    }
    Some(current)
}

/// Whether a symlink at `entry` resolves to this installation's binary.
///
/// The whole chain is followed, so an alias that reaches Vera through another
/// link is still ours. Stopping at the first hop left such an alias on PATH
/// while the run reported a complete uninstall.
fn symlink_points_at_vera(entry: &Path, bin_root: Option<&Path>, recorded: Option<&Path>) -> bool {
    resolve_symlink_chain(entry)
        .is_some_and(|resolved| is_our_binary(&resolved, recorded, bin_root))
}

/// Whether any target in a symlink chain mentions Vera.
///
/// `resolve_symlink_chain` intentionally returns only the landing path. The
/// classification also needs to retain the safety signal from an intermediate
/// target such as `PATH/vera -> /opt/vera-alias -> /opt/other/tool`: it lands
/// outside this installation, but silently ignoring the Vera-looking chain
/// would make an unproven PATH entry disappear from the report.
fn symlink_chain_mentions_vera(entry: &Path) -> bool {
    let mut current = entry.to_path_buf();
    for _ in 0..MAX_SYMLINK_HOPS {
        let Ok(target) = fs::read_link(&current) else {
            return false;
        };
        if mentions_vera(&target.to_string_lossy()) {
            return true;
        }
        current = if target.is_absolute() {
            target
        } else {
            current.parent().unwrap_or(Path::new("")).join(target)
        };
    }
    false
}

/// Where `cargo install` places binaries: `$CARGO_HOME/bin`, falling back to
/// `~/.cargo/bin`.
///
/// Derived rather than pattern-matched. A configured `VERA_USER_BIN_DIR` that
/// merely *ends* in `.cargo/bin` is not cargo's directory, and treating it as
/// one would hand every unreadable executable there to the cargo arm.
///
/// The environment is read here, at the edge, and the answer is passed down.
/// Reading it inside the classifier made the result depend on the machine: a
/// host with `CARGO_HOME` set resolved somewhere other than the tree under
/// test, which passed locally and failed on CI.
fn cargo_bin_dir(home: &Path, cwd: &Path) -> PathBuf {
    let cargo_home = std::env::var_os("CARGO_HOME").filter(|value| !value.is_empty());
    cargo_bin_dir_with(home, cwd, cargo_home.as_deref())
}

fn cargo_bin_dir_with(home: &Path, cwd: &Path, cargo_home: Option<&std::ffi::OsStr>) -> PathBuf {
    cargo_home
        .map(|value| absolutize(cwd, PathBuf::from(value)))
        .unwrap_or_else(|| home.join(".cargo"))
        .join("bin")
}

/// Whether a directory is cargo's own bin directory.
fn is_cargo_bin_dir(dir: &Path, cargo_bin: &Path) -> bool {
    lexically_normalize(dir) == lexically_normalize(cargo_bin)
}

/// Makes a configured directory absolute against the working directory.
///
/// Every path this command compares is absolute, so a relative value from the
/// environment has to be resolved before it reaches a comparison. Both
/// `VERA_USER_BIN_DIR` and `CARGO_HOME` come through here.
fn absolutize(cwd: &Path, dir: PathBuf) -> PathBuf {
    if dir.is_absolute() {
        dir
    } else {
        cwd.join(dir)
    }
}

/// Executability where the platform tracks it. Windows has no file mode bit;
/// membership among the exact entry names above is what restricts candidates.
#[cfg(unix)]
fn is_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    fs::metadata(path)
        .map(|meta| meta.permissions().mode() & 0o111 != 0)
        .unwrap_or(false)
}

#[cfg(not(unix))]
fn is_executable(_path: &Path) -> bool {
    true
}

fn configured_user_bin_dir() -> Option<PathBuf> {
    std::env::var_os("VERA_USER_BIN_DIR")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

pub fn run(json_output: bool) -> Result<()> {
    let home = state::user_home_dir()?;
    let vera_home = state::vera_dir()?;
    // Read before step 2 removes the Vera home: this is the record of which
    // binary the installer placed, and it lives inside the directory that is
    // about to go.
    let recorded_binary = state::load_install_provenance()
        .ok()
        .and_then(|provenance| provenance.binary_path)
        .map(PathBuf::from);
    let cwd = std::env::current_dir().context("failed to resolve current directory")?;
    let vera_home = absolutize(&cwd, vera_home);
    // A relative override would otherwise be compared against absolute paths
    // when a symlink chain is resolved, so an owned relative link survives.
    let user_bin_dir = configured_user_bin_dir().map(|dir| absolutize(&cwd, dir));

    run_at(
        InstallLayout {
            home: &home,
            vera_home: &vera_home,
            is_default_vera_home: std::env::var_os("VERA_HOME").is_none_or(|v| v.is_empty()),
            cwd: &cwd,
            user_bin_dir: user_bin_dir.as_deref(),
            recorded_binary: recorded_binary.as_deref(),
            cargo_bin: &cargo_bin_dir(&home, &cwd),
        },
        json_output,
        &mut std::io::stdout().lock(),
        &mut std::io::stderr().lock(),
    )
}

/// Where this installation put its files, resolved once by the caller so the
/// body never consults the environment.
struct InstallLayout<'a> {
    home: &'a Path,
    vera_home: &'a Path,
    /// Whether `vera_home` is Vera's own default directory, not an override.
    is_default_vera_home: bool,
    cwd: &'a Path,
    user_bin_dir: Option<&'a Path>,
    /// The binary the installer recorded in `install.json`, read before the
    /// Vera home is removed.
    recorded_binary: Option<&'a Path>,
    /// Cargo's own bin directory, resolved by the caller so classification
    /// never consults the environment.
    cargo_bin: &'a Path,
}

// Lock files outlive the command that took them, so a normal setup leaves
// `.state.lock` behind. They prove nothing about ownership: Vera also takes
// them in a shared directory, and around a virtual environment it reuses.
const LOCK_FILES: &[&str] = &[
    ".state.lock",
    ".lib.install.lock",
    ".venv.install.lock",
    "adaptive-batch-scaler.json.lock",
];

fn is_vera_data_file(name: &str) -> bool {
    const FILES: &[&str] = &[
        "config.json",
        "credentials.json",
        "install.json",
        "update-check.json",
        "adaptive-batch-scaler.json",
    ];
    if name == ".DS_Store" || FILES.contains(&name) || LOCK_FILES.contains(&name) {
        return true;
    }
    // Interrupted atomic writes: `<file>.tmp.<pid>[.<counter>]`, which some
    // writers prefix with a dot.
    let Some((base, suffix)) = name.rsplit_once(".tmp.") else {
        return false;
    };
    let base = base.strip_prefix('.').unwrap_or(base);
    suffix
        .split('.')
        .all(|part| !part.is_empty() && part.bytes().all(|ch| ch.is_ascii_digit()))
        && (FILES.contains(&base)
            || FILES
                .iter()
                .any(|file| file.strip_suffix(".json") == Some(base)))
}

/// The installers keep each release in `bin/<version>/<target>/`, so any other
/// entry there belongs to something else, such as a shared `~/bin`.
fn holds_only_versioned_releases(bin: &Path) -> Result<bool> {
    for entry in fs::read_dir(bin)? {
        let entry = entry?;
        let name = entry.file_name();
        if !entry.file_type()?.is_dir() || semver::Version::parse(&name.to_string_lossy()).is_err()
        {
            return Ok(false);
        }
    }
    Ok(true)
}

/// An override may name a shared directory. Delete it only when every entry
/// has a name and file type Vera creates, and whenever
/// generic subdirectories (`bin`, `models`, `lib`, `venv`) are present, at
/// least one Vera metadata/receipt file (`config.json`, `credentials.json`,
/// `install.json`, `update-check.json`, `adaptive-batch-scaler.json`) proves
/// the directory actually belongs to Vera.
///
/// Symlinks are refused, except the ones Vera's own installs create: versioned
/// library names in `lib`, and any link in a `venv` that Vera created. Removal
/// never follows links. Installs before 3.1 did not mark the `venv`, so there
/// the lock file vouches for it, but only in the default directory.
///
/// Returns the first entry that rules out deletion, or `None` when the
/// directory is Vera's.
fn first_foreign_entry(dir: &Path, is_default_dir: bool) -> Result<Option<PathBuf>> {
    let mut generic_dir = None;
    let mut saw_vera_marker = false;
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        if kind.is_symlink() {
            return Ok(Some(entry.path()));
        }
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let ours = if kind.is_dir() && name == "bin" {
            generic_dir = Some(entry.path());
            holds_only_versioned_releases(&entry.path())?
        } else if kind.is_dir() {
            generic_dir = Some(entry.path());
            match name.as_ref() {
                "venv"
                    if entry
                        .path()
                        .join(vera_core::local_models::MANAGED_VENV_MARKER)
                        .is_file()
                        || is_default_dir && dir.join(".venv.install.lock").is_file() =>
                {
                    true
                }
                "models" | "lib" | "venv" => {
                    contains_symlinks_recursive(&entry.path(), name == "lib", 64)
                        .is_ok_and(|has_symlinks| !has_symlinks)
                }
                _ => false,
            }
        } else if kind.is_file() {
            if name != ".DS_Store"
                && !LOCK_FILES.contains(&name.as_ref())
                && is_vera_data_file(&name)
            {
                saw_vera_marker = true;
            }
            is_vera_data_file(&name)
        } else {
            false
        };
        if !ours {
            return Ok(Some(entry.path()));
        }
    }
    Ok(generic_dir.filter(|_| !saw_vera_marker))
}

/// Whether a link has the shape the ONNX Runtime installer gives it:
/// `libfoo.so.1.2 -> libfoo.so` or `libfoo.1.2.dylib -> libfoo.dylib`.
fn is_versioned_library_link(link: &Path) -> bool {
    let Ok(target) = fs::read_link(link) else {
        return false;
    };
    let (Some(name), Some(target)) = (link.file_name(), target.to_str()) else {
        return false;
    };
    let name = name.to_string_lossy();
    let version = if target.ends_with(".so") {
        name.strip_prefix(target)
    } else {
        target.strip_suffix(".dylib").and_then(|stem| {
            name.strip_prefix(stem)
                .and_then(|rest| rest.strip_suffix(".dylib"))
        })
    };
    !target.contains('/')
        && version.is_some_and(|version| {
            version.starts_with('.') && version[1..].starts_with(|ch: char| ch.is_ascii_digit())
        })
}

/// `allow_library_links` ignores the links described above.
fn contains_symlinks_recursive(
    dir: &Path,
    allow_library_links: bool,
    max_depth: usize,
) -> Result<bool> {
    if max_depth == 0 {
        return Ok(true);
    }
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let ft = entry.file_type()?;
        if ft.is_symlink() {
            if allow_library_links && is_versioned_library_link(&entry.path()) {
                continue;
            }
            return Ok(true);
        }
        if ft.is_dir()
            && contains_symlinks_recursive(&entry.path(), allow_library_links, max_depth - 1)?
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Remove a directory best-effort on Windows when the currently running
/// executable resides inside it (`ERROR_ACCESS_DENIED`), deleting all unlocked
/// files and subdirectories before returning the first locked error.
fn remove_dir_best_effort(dir: &Path) -> Result<()> {
    if let Err(err) = fs::remove_dir_all(dir) {
        if !cfg!(windows) {
            return Err(err.into());
        }
        let mut first_err: Option<std::io::Error> = None;
        fn prune_tree(path: &Path, first_err: &mut Option<std::io::Error>) {
            let Ok(entries) = fs::read_dir(path) else {
                return;
            };
            for entry in entries.flatten() {
                let p = entry.path();
                let is_dir = entry
                    .file_type()
                    .is_ok_and(|ft| ft.is_dir() && !ft.is_symlink());
                if is_dir {
                    prune_tree(&p, first_err);
                    if let Err(e) = fs::remove_dir(&p)
                        && first_err.is_none()
                    {
                        *first_err = Some(e);
                    }
                } else if let Err(e) = fs::remove_file(&p)
                    && first_err.is_none()
                {
                    *first_err = Some(e);
                }
            }
        }
        prune_tree(dir, &mut first_err);
        if let Err(e) = fs::remove_dir(dir) {
            return Err(first_err.unwrap_or(e).into());
        }
    }
    Ok(())
}

fn run_at(
    layout: InstallLayout<'_>,
    json_output: bool,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) -> Result<()> {
    let InstallLayout {
        home,
        vera_home,
        is_default_vera_home,
        cwd,
        user_bin_dir,
        recorded_binary,
        cargo_bin,
    } = layout;
    let mut removed = Vec::new();
    let mut left_in_place: Vec<(PathBuf, &'static str)> = Vec::new();
    let data_exists = vera_home.exists();
    let foreign_entry = if data_exists {
        first_foreign_entry(vera_home, is_default_vera_home)?
    } else {
        None
    };
    let owned_data = foreign_entry.is_none();
    let bin_root = owned_data.then(|| vera_home.join("bin"));

    // 1. Remove agent skill files (all clients, all scopes).
    let skill_removal = fold_skill_removal(agent::remove_all_skills(cwd, home));
    // Uninstall continues past a failure so the rest of the cleanup still runs,
    // but it must not end in success: the failures are reported on stderr here,
    // echoed into the exit code at the bottom of this function, and reflected
    // as `"complete": false` in the JSON document.
    for error in &skill_removal.failures {
        writeln!(stderr, "  {error:#}")?;
    }
    let removed_skills: Vec<&str> = skill_removal
        .reports
        .iter()
        .filter(|report| report.was_removed())
        .map(|report| report.path())
        .collect();
    if !removed_skills.is_empty() {
        removed.push("agent skills");
    }
    if !json_output {
        agent::write_removed_skill_locations(&skill_removal, stdout)?;
    }

    // Removals that failed: recorded instead of aborting early so every cleanup
    // phase still runs and the final JSON/text report names what survived.
    let mut leftover_failures: Vec<(PathBuf, anyhow::Error)> = Vec::new();

    // 2. Remove the PATH shim or cargo-installed launcher binary (#212).
    // Runs BEFORE removing `vera_home` so that on Windows—where the running
    // `vera.exe` inside `vera_home\bin` is locked—PATH shims are still cleanly
    // removed and reported.
    let mut removed_any_entry = false;
    for dir in shim_candidates(home, user_bin_dir, cargo_bin) {
        for name in entry_names() {
            let entry = dir.join(name);
            if entry.symlink_metadata().is_err() {
                continue;
            }
            let Some(kind) =
                classify_launch_entry(&entry, cargo_bin, bin_root.as_deref(), recorded_binary)
            else {
                continue;
            };
            if let Some(reason) = kind.left_in_place_reason() {
                writeln!(stderr, "  Left in place: {}: {reason}", entry.display())?;
                left_in_place.push((entry, reason));
                continue;
            }
            match fs::remove_file(&entry) {
                Ok(()) => {
                    if !removed_any_entry {
                        removed.push(kind.removed_label());
                    }
                    removed_any_entry = true;
                    if !json_output {
                        writeln!(
                            stderr,
                            "  Removed {} {}",
                            kind.removed_label(),
                            entry.display()
                        )?;
                    }
                }
                Err(error) => {
                    writeln!(stderr, "  Left in place: {}: {error}", entry.display())?;
                    leftover_failures.push((entry.clone(), error.into()));
                }
            }
        }
    }

    // 3. Remove Vera data directory (binary cache, models, libs, config, credentials).
    if data_exists {
        if let Some(foreign) = &foreign_entry {
            let reason = "contains files Vera did not create";
            writeln!(
                stderr,
                "  Left in place: {}: {reason} ({})",
                vera_home.display(),
                foreign.display()
            )?;
            left_in_place.push((vera_home.to_path_buf(), reason));
        } else {
            let remove_result = fs::canonicalize(vera_home)
                .map_err(anyhow::Error::from)
                .and_then(|target| remove_dir_best_effort(&target))
                .and_then(|()| {
                    if vera_home.symlink_metadata().is_ok() {
                        // Windows directory links are removed as directories.
                        fs::remove_file(vera_home)
                            .or_else(|_| fs::remove_dir(vera_home))
                            .map_err(anyhow::Error::from)
                    } else {
                        Ok(())
                    }
                });
            match remove_result {
                Ok(()) => {
                    removed.push("vera data dir");
                    if !json_output {
                        writeln!(stderr, "  Removed {}", vera_home.display())?;
                    }
                }
                Err(error) => {
                    writeln!(stderr, "  Left in place: {}: {error}", vera_home.display())?;
                    leftover_failures.push((vera_home.to_path_buf(), error));
                }
            }
        }
    }

    // Completion covers every phase that can strand files on disk: agent
    // skills, the data directory, and PATH entries.
    let complete = skill_removal.failures.is_empty()
        && leftover_failures.is_empty()
        && left_in_place.is_empty();

    if json_output {
        let mut document = serde_json::json!({
            "uninstalled": true,
            "complete": complete,
            "removed": removed,
            "skills": removed_skills,
        });
        if !leftover_failures.is_empty() {
            // #212: a partial removal must not masquerade as a clean one, and
            // the report has to say what was left behind.
            document["left_behind"] = serde_json::json!(
                leftover_failures
                    .iter()
                    .map(|(path, _)| path.display().to_string())
                    .collect::<Vec<_>>()
            );
        }
        if !left_in_place.is_empty() {
            document["left_in_place"] = serde_json::json!(
                left_in_place
                    .iter()
                    .map(|(path, _)| path.display().to_string())
                    .collect::<Vec<_>>()
            );
        }
        writeln!(stdout, "{}", document)?;
    } else {
        writeln!(stderr)?;
        if complete {
            writeln!(stderr, "Vera has been uninstalled.")?;
        } else {
            // The per-item stderr lines above carry the specifics.
            writeln!(stderr, "Vera was partially uninstalled.")?;
            // The two reasons can hold at once, so neither branch may hide
            // the other: the user needs every part that survived.
            if !skill_removal.failures.is_empty() {
                writeln!(stderr, "  Some skills could not be removed.")?;
            }
            if left_in_place.iter().any(|(path, _)| path != vera_home) {
                writeln!(stderr, "  A Vera binary is still on your PATH.")?;
            }
        }
        writeln!(
            stderr,
            "Per-project indexes (.vera/ in each project) were not removed."
        )?;
    }

    // Mirror `agent::do_remove`: report everything first, then let the first
    // failure fail the command so automation cannot read exit 0 while skill
    // directories or PATH launchers survive on disk.
    if let Some(first) = skill_removal.failures.into_iter().next() {
        return Err(first.context("uninstall did not complete"));
    }
    if let Some((left_behind, error)) = leftover_failures.into_iter().next() {
        return Err(error.context(format!(
            "uninstall did not complete; {} remains on PATH",
            left_behind.display()
        )));
    }
    Ok(())
}

fn fold_skill_removal(removal: Result<agent::SkillRemoval>) -> agent::SkillRemoval {
    match removal {
        Ok(removal) => removal,
        Err(e) => {
            tracing::warn!("failed to resolve agent skill locations: {e:#}");
            // A location that cannot be resolved is still an unfinished
            // uninstall: keep it as a failure instead of letting the run
            // report a complete removal.
            let mut removal = agent::SkillRemoval::default();
            removal.failures.push(e);
            removal
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    struct Roots {
        _temp: tempfile::TempDir,
        home: PathBuf,
        cwd: PathBuf,
        vera_home: PathBuf,
        user_bin_dir: PathBuf,
    }

    /// A home/project tree that exists only under a temp directory, so no test
    /// can reach a real skill install.
    fn roots() -> Roots {
        let temp = tempdir().unwrap();
        let home = temp.path().join("home");
        let cwd = temp.path().join("project");
        let vera_home = home.join(".vera");
        let user_bin_dir = temp.path().join("bin");
        fs::create_dir_all(&home).unwrap();
        fs::create_dir_all(&cwd).unwrap();
        fs::create_dir_all(&user_bin_dir).unwrap();
        Roots {
            _temp: temp,
            home,
            cwd,
            vera_home,
            user_bin_dir,
        }
    }

    /// Install a fake Claude global skill: `<home>/.claude/skills/vera/SKILL.md`.
    fn install_claude_global_skill(home: &Path) -> PathBuf {
        let path = home.join(".claude").join("skills").join("vera");
        fs::create_dir_all(&path).unwrap();
        fs::write(path.join("SKILL.md"), "test").unwrap();
        fs::write(path.join(".version"), env!("CARGO_PKG_VERSION")).unwrap();
        path
    }

    fn uninstall(roots: &Roots, json_output: bool) -> (String, String) {
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        run_at(
            InstallLayout {
                home: &roots.home,
                vera_home: &roots.vera_home,
                is_default_vera_home: true,
                cwd: &roots.cwd,
                user_bin_dir: Some(roots.user_bin_dir.as_path()),
                recorded_binary: None,
                cargo_bin: &roots.home.join(".cargo").join("bin"),
            },
            json_output,
            &mut stdout,
            &mut stderr,
        )
        .unwrap_or_else(|e| panic!("a clean uninstall must succeed, got: {e:#}"));
        (
            String::from_utf8(stdout).unwrap(),
            String::from_utf8(stderr).unwrap(),
        )
    }

    /// A run whose cleanup fails partway: captures what was printed even
    /// though the command reports failure.
    #[cfg(unix)]
    fn capture_failing_run(roots: &Roots, json_output: bool) -> (Option<String>, String, String) {
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let error = run_at(
            InstallLayout {
                home: &roots.home,
                vera_home: &roots.vera_home,
                is_default_vera_home: true,
                cwd: &roots.cwd,
                user_bin_dir: Some(roots.user_bin_dir.as_path()),
                recorded_binary: None,
                cargo_bin: &roots.home.join(".cargo").join("bin"),
            },
            json_output,
            &mut stdout,
            &mut stderr,
        )
        .err()
        .map(|e| e.to_string());
        (
            error,
            String::from_utf8(stdout).unwrap(),
            String::from_utf8(stderr).unwrap(),
        )
    }

    #[test]
    fn uninstall_json_emits_exactly_one_document() {
        let roots = roots();
        let skill = install_claude_global_skill(&roots.home);

        let (stdout, _) = uninstall(&roots, true);

        // Strict parse: this is what `json.load` and `serde_json::from_str` do,
        // and it fails with trailing input if a second document is printed.
        let document: serde_json::Value = serde_json::from_str(&stdout)
            .unwrap_or_else(|e| panic!("stdout is not a single JSON document ({e}): {stdout}"));

        assert_eq!(document["uninstalled"], serde_json::json!(true));
        assert_eq!(
            document["skills"],
            serde_json::json!([skill.display().to_string()])
        );
        assert!(!skill.exists());
    }

    #[test]
    fn uninstall_json_claims_only_categories_that_were_removed() {
        let roots = roots();

        let (stdout, _) = uninstall(&roots, true);

        let document: serde_json::Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(document["removed"], serde_json::json!([]));
        assert_eq!(document["skills"], serde_json::json!([]));
        assert!(document.get("left_in_place").is_none(), "{stdout}");
    }

    #[test]
    fn a_vera_home_with_foreign_files_is_untouched_and_reported() {
        for json_output in [true, false] {
            let mut roots = roots();
            // The dangerous override: VERA_HOME=$HOME.
            roots.vera_home = roots.home.clone();
            let foreign = roots.vera_home.join("notes.txt");
            fs::write(&foreign, "keep me").unwrap();
            fs::create_dir_all(roots.vera_home.join("models")).unwrap();
            fs::write(roots.vera_home.join("install.json.tmp.9"), "keep this too").unwrap();

            let (stdout, stderr) = uninstall(&roots, json_output);

            assert_eq!(fs::read_to_string(&foreign).unwrap(), "keep me");
            assert!(roots.vera_home.join("models").exists());
            assert!(roots.vera_home.join("install.json.tmp.9").exists());
            assert!(
                stderr.contains("contains files Vera did not create"),
                "{stderr}"
            );
            assert!(
                stderr.contains(&roots.vera_home.display().to_string()),
                "{stderr}"
            );
            if json_output {
                let document: serde_json::Value = serde_json::from_str(&stdout).unwrap();
                assert_eq!(document["complete"], false);
                assert_eq!(document["removed"], serde_json::json!([]));
                assert_eq!(
                    document["left_in_place"],
                    serde_json::json!([roots.vera_home.display().to_string()])
                );
            } else {
                assert!(
                    stderr.contains("Vera was partially uninstalled."),
                    "{stderr}"
                );
                assert!(!stderr.contains("still on your PATH"), "{stderr}");
            }
        }
    }

    #[test]
    fn a_vera_home_with_only_vera_entries_and_temp_files_is_removed() {
        let roots = roots();
        for name in ["bin/2.0.1/x", "models", "lib", "venv"] {
            fs::create_dir_all(roots.vera_home.join(name)).unwrap();
            fs::write(roots.vera_home.join(name).join("payload"), "data").unwrap();
        }
        for name in [
            "config.json",
            "credentials.json",
            "install.json",
            "update-check.json",
            "adaptive-batch-scaler.json",
            "config.tmp.123",
            "install.tmp.9",
            "install.json.tmp.9",
            ".config.json.tmp.9.1",
            ".state.lock",
            ".lib.install.lock",
            ".venv.install.lock",
            "adaptive-batch-scaler.json.lock",
            ".DS_Store",
        ] {
            fs::write(roots.vera_home.join(name), "data").unwrap();
        }

        let (stdout, _) = uninstall(&roots, true);

        assert!(!roots.vera_home.exists());
        let document: serde_json::Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(document["complete"], true);
        assert_eq!(document["removed"], serde_json::json!(["vera data dir"]));
    }

    #[test]
    fn generic_models_or_venv_dir_without_vera_marker_is_left_in_place() {
        let roots = roots();
        fs::create_dir_all(roots.vera_home.join("models")).unwrap();
        fs::create_dir_all(roots.vera_home.join("venv")).unwrap();
        fs::write(roots.vera_home.join("models/weights.bin"), "user data").unwrap();

        let (stdout, _) = uninstall(&roots, true);

        assert!(roots.vera_home.join("models/weights.bin").exists());
        let document: serde_json::Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(document["complete"], false);
    }

    #[test]
    fn the_data_dir_guard_checks_types_and_exact_names() {
        for (name, directory) in [
            ("config", true),
            ("bin", false),
            (".hidden", false),
            ("models-extra", true),
        ] {
            let temp = tempdir().unwrap();
            if directory {
                fs::create_dir(temp.path().join(name)).unwrap();
            } else {
                fs::write(temp.path().join(name), "foreign").unwrap();
            }
            assert_eq!(
                first_foreign_entry(temp.path(), true).unwrap(),
                Some(temp.path().join(name)),
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_symlinked_vera_home_is_removed_with_its_target() {
        let roots = roots();
        let target = roots.home.join("vera-data");
        fs::create_dir_all(target.join("models")).unwrap();
        fs::write(target.join("config.json"), "{}").unwrap();
        std::os::unix::fs::symlink(&target, &roots.vera_home).unwrap();

        let (stdout, _) = uninstall(&roots, true);

        assert!(!target.exists());
        assert!(roots.vera_home.symlink_metadata().is_err());
        let document: serde_json::Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(document["complete"], true);
    }

    /// ONNX Runtime installs add versioned library links, and a Python venv
    /// links its interpreter and `lib64`.
    #[cfg(unix)]
    #[test]
    fn links_in_lib_and_venv_are_removed_without_touching_their_targets() {
        let roots = roots();
        let outside = roots.home.join("python3");
        fs::write(&outside, "interpreter").unwrap();
        for (link, target) in [
            ("lib/libonnxruntime.so.1", Path::new("libonnxruntime.so")),
            ("venv/bin/python3", outside.as_path()),
        ] {
            let link = roots.vera_home.join(link);
            fs::create_dir_all(link.parent().unwrap()).unwrap();
            std::os::unix::fs::symlink(target, link).unwrap();
        }
        fs::write(roots.vera_home.join("config.json"), "{}").unwrap();

        // Vera also takes the lock around a venv it reuses, so in a shared
        // directory only the marker says who created it.
        fs::write(roots.vera_home.join(".venv.install.lock"), "").unwrap();
        assert_eq!(
            first_foreign_entry(&roots.vera_home, false).unwrap(),
            Some(roots.vera_home.join("venv"))
        );
        assert_eq!(first_foreign_entry(&roots.vera_home, true).unwrap(), None);

        let marker = vera_core::local_models::MANAGED_VENV_MARKER;
        fs::write(roots.vera_home.join("venv").join(marker), "").unwrap();
        assert_eq!(first_foreign_entry(&roots.vera_home, false).unwrap(), None);
        uninstall(&roots, true);
        assert!(!roots.vera_home.exists());
        assert_eq!(fs::read_to_string(outside).unwrap(), "interpreter");
    }

    /// Running Vera once in a shared directory leaves its lock files there.
    #[test]
    fn lock_files_do_not_make_a_shared_directory_veras() {
        let roots = roots();
        fs::create_dir_all(roots.vera_home.join("models")).unwrap();
        fs::write(roots.vera_home.join("models/weights.bin"), "user data").unwrap();
        for lock in LOCK_FILES {
            fs::write(roots.vera_home.join(lock), "").unwrap();
        }

        uninstall(&roots, true);

        assert!(roots.vera_home.join("models/weights.bin").exists());
    }

    #[cfg(unix)]
    #[test]
    fn a_link_vera_did_not_create_in_lib_keeps_the_directory() {
        for (link, target, ours) in [
            ("libonnxruntime.so.1.27.0", "libonnxruntime.so", true),
            ("libonnxruntime.1.27.0.dylib", "libonnxruntime.dylib", true),
            ("libssl.so", "libssl.so.3", false),
            ("current", "release-2", false),
            ("libonnxruntime.so.1", "/opt/libonnxruntime.so", false),
        ] {
            let roots = roots();
            fs::create_dir_all(roots.vera_home.join("lib")).unwrap();
            fs::write(roots.vera_home.join("config.json"), "{}").unwrap();
            std::os::unix::fs::symlink(target, roots.vera_home.join("lib").join(link)).unwrap();
            uninstall(&roots, true);
            assert_eq!(!roots.vera_home.exists(), ours, "{link}");
        }
    }

    #[test]
    fn a_bin_directory_holding_other_tools_is_left_in_place() {
        let roots = roots();
        let tool = roots.vera_home.join("bin").join("other-tool");
        fs::create_dir_all(roots.vera_home.join("models").join("foreign")).unwrap();
        fs::create_dir_all(tool.parent().unwrap()).unwrap();
        fs::write(&tool, "foreign tool").unwrap();

        let (stdout, _) = uninstall(&roots, true);

        assert_eq!(fs::read_to_string(tool).unwrap(), "foreign tool");
        let document: serde_json::Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(document["complete"], false);
    }

    #[test]
    fn a_shared_directory_with_bin_and_config_py_is_left_in_place() {
        let roots = roots();
        fs::create_dir_all(roots.vera_home.join("bin")).unwrap();
        let config = roots.vera_home.join("config.py");
        fs::write(&config, "foreign app config").unwrap();

        let (stdout, stderr) = uninstall(&roots, true);

        assert!(roots.vera_home.join("bin").exists());
        assert_eq!(fs::read_to_string(config).unwrap(), "foreign app config");
        let document: serde_json::Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(document["removed"], serde_json::json!([]));
        assert_eq!(document["complete"], false);
        assert_eq!(
            document["left_in_place"],
            serde_json::json!([roots.vera_home.display().to_string()])
        );
        assert!(
            stderr.contains("contains files Vera did not create"),
            "{stderr}"
        );
    }

    #[test]
    fn only_known_json_files_and_numeric_atomic_write_temps_are_owned() {
        for stem in [
            "config",
            "credentials",
            "install",
            "update-check",
            "adaptive-batch-scaler",
        ] {
            for suffix in [".json", ".tmp.123", ".json.tmp.9"] {
                assert!(is_vera_data_file(&format!("{stem}{suffix}")));
            }
            for suffix in [
                "",
                ".py",
                ".toml",
                ".json.bak",
                ".tmp.",
                ".tmp.x",
                ".tmp.1x",
                ".json.tmp.-1",
                ".py.tmp.123",
                ".json.tmp.1.tmp.2",
            ] {
                assert!(
                    !is_vera_data_file(&format!("{stem}{suffix}")),
                    "{stem}{suffix}"
                );
            }
        }
        assert!(is_vera_data_file(".DS_Store"));
        assert!(!is_vera_data_file(".DS_Store.tmp.9"));
    }

    #[cfg(unix)]
    #[test]
    fn an_empty_normalized_root_never_contains_a_target() {
        for root in ["", ".", "child/.."] {
            assert!(
                !is_inside(Path::new("/elsewhere/vera"), Path::new(root)),
                "{root}"
            );
        }
        let cwd = Path::new("/work/project");
        let absolute = absolutize(cwd, PathBuf::from("."));
        assert!(absolute.is_absolute());
        assert!(is_inside(&cwd.join("bin/vera"), &absolute));
        assert!(!is_inside(Path::new("/elsewhere/vera"), &absolute));
    }

    #[test]
    fn a_rejected_home_grants_ownership_only_to_the_recorded_binary() {
        let mut roots = roots();
        roots.vera_home = roots.home.clone();
        fs::create_dir_all(roots.home.join("tools")).unwrap();
        fs::create_dir_all(roots.home.join("bin")).unwrap();
        let foreign = roots.user_bin_dir.join(entry_names()[0]);
        fs::write(
            &foreign,
            format!(
                "#!/bin/sh\nexec '{}' \"$@\"\n",
                roots.home.join("tools/other").display()
            ),
        )
        .unwrap();
        let cargo_bin = roots.home.join(".cargo/bin");
        let dirs = platform_shim_dirs(&roots.home, &cargo_bin);
        let bin_foreign_dir = &dirs[0];
        fs::create_dir_all(bin_foreign_dir).unwrap();
        let bin_foreign = bin_foreign_dir.join(entry_names()[0]);
        fs::write(
            &bin_foreign,
            format!(
                "#!/bin/sh\nexec '{}' \"$@\"\n",
                roots.home.join("bin/unrecorded").display()
            ),
        )
        .unwrap();
        let recorded = roots.home.join("tools/recorded");
        fs::create_dir_all(&dirs[1]).unwrap();
        let ours = dirs[1].join(entry_names()[0]);
        fs::write(
            &ours,
            format!("#!/bin/sh\nexec '{}' \"$@\"\n", recorded.display()),
        )
        .unwrap();
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();

        run_at(
            InstallLayout {
                home: &roots.home,
                vera_home: &roots.vera_home,
                is_default_vera_home: true,
                cwd: &roots.cwd,
                user_bin_dir: Some(&roots.user_bin_dir),
                recorded_binary: Some(&recorded),
                cargo_bin: &cargo_bin,
            },
            true,
            &mut stdout,
            &mut stderr,
        )
        .unwrap();

        assert!(
            foreign.exists(),
            "a target outside the binary cache was claimed"
        );
        assert!(
            bin_foreign.exists(),
            "a rejected data dir granted cache ownership"
        );
        assert!(
            !ours.exists(),
            "the recorded binary did not grant ownership"
        );
        assert!(roots.home.join("tools").exists());
    }

    fn shim_contract() -> serde_json::Value {
        serde_json::from_str(include_str!("../../../../packages/shim-contract.json")).unwrap()
    }

    #[test]
    fn every_wrapper_shim_decodes_to_its_binary_path() {
        let contract = shim_contract();
        for platform in ["unix", "windows"] {
            for case in contract[platform].as_array().unwrap() {
                assert_eq!(
                    shim_target(case["shim"].as_str().unwrap()).as_deref(),
                    case["binary_path"].as_str(),
                    "{case}"
                );
            }
        }
    }

    #[test]
    fn legacy_shims_decode_without_changing_verbatim_paths() {
        for (body, path) in [
            (
                "#!/bin/sh\nexec /home/u/.vera/bin/2.0.1/x/vera \"$@\"\n",
                "/home/u/.vera/bin/2.0.1/x/vera",
            ),
            (
                "#!/bin/sh\nexec /a@%+=:,./_-09Z/vera \"$@\"\n",
                "/a@%+=:,./_-09Z/vera",
            ),
            (
                "@echo off\r\n\"C:\\Users\\u !\\vera.exe\" %*\r\n",
                "C:\\Users\\u !\\vera.exe",
            ),
        ] {
            assert_eq!(shim_target(body).as_deref(), Some(path));
        }
    }

    #[test]
    fn windows_shims_must_not_expand_a_percent_sign() {
        for body in [
            "@echo off\r\n\"C:\\bin\\%UP%\\vera.exe\" %*\r\n",
            "@echo off\r\nsetlocal DisableDelayedExpansion\r\n\"C:\\bin\\%UP%\\vera.exe\" %*\r\n",
        ] {
            assert!(shim_target(body).is_none(), "{body:?}");
        }
    }

    #[test]
    fn legacy_double_quotes_must_not_expand_the_target() {
        for path in [
            "/home/u/.vera/bin/$OTHER",
            "/home/u/.vera/bin/`other`",
            "/home/u/.vera/bin/back\\slash",
            "/home/u/.vera/bin/\"\"..\"/\"../..\"/\"other",
        ] {
            assert!(shim_target(&format!("#!/bin/sh\nexec \"{path}\" \"$@\"\n")).is_none());
            assert_eq!(
                shim_target(&format!("#!/bin/sh\nexec '{path}' \"$@\"\n")).as_deref(),
                Some(path)
            );
        }
    }

    #[test]
    fn shim_recognition_rejects_near_misses() {
        let canonical = "#!/bin/sh\nexec '/home/u/.vera/bin/vera' \"$@\"\n";
        assert_eq!(
            shim_target(canonical).as_deref(),
            Some("/home/u/.vera/bin/vera")
        );
        for body in [
            format!("# comment\n{canonical}"),
            format!("{canonical}echo extra\n"),
            canonical.replace("' \"$@\"", "' --extra \"$@\""),
            canonical.replace("'/home/u/.vera/bin/vera'", "'/home/u/'$VERA'/bin/vera'"),
            canonical.replace("'/home/u/.vera/bin/vera'", "/home/u/$VERA/bin/vera"),
            canonical.replace("'/home/u/.vera/bin/vera'", "/home/u/space here/bin/vera"),
            canonical.replace("'/home/u/.vera/bin/vera'", "''"),
            "@echo off\r\nsetlocal\r\n\"C:\\vera.exe\" %*\r\n".to_owned(),
        ] {
            assert!(shim_target(&body).is_none(), "{body:?}");
        }
    }

    #[test]
    fn uninstall_human_output_lists_only_removed_locations() {
        let roots = roots();
        let skill = install_claude_global_skill(&roots.home);
        let not_installed = roots.home.join(".gemini").join("skills").join("vera");

        let (stdout, _) = uninstall(&roots, false);

        assert!(stdout.contains("Removed Vera skill from:"), "{stdout}");
        assert!(stdout.contains(&skill.display().to_string()), "{stdout}");
        assert!(
            !stdout.contains(&not_installed.display().to_string()),
            "{stdout}"
        );
        // Heading, blank line, and exactly one row.
        assert_eq!(stdout.lines().count(), 3, "{stdout}");
    }

    /// A skill directory that cannot be deleted, ordered after Claude's so an
    /// earlier location is already gone by the time it fails.
    #[cfg(unix)]
    fn install_unremovable_gemini_global_skill(home: &Path) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let path = home.join(".gemini").join("skills").join("vera");
        fs::create_dir_all(&path).unwrap();
        fs::write(path.join("SKILL.md"), "test").unwrap();
        fs::write(path.join(".version"), env!("CARGO_PKG_VERSION")).unwrap();
        let parent = home.join(".gemini").join("skills");
        fs::set_permissions(&parent, fs::Permissions::from_mode(0o555)).unwrap();
        parent
    }

    #[cfg(unix)]
    fn allow_cleanup(parent: &Path) {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(parent, fs::Permissions::from_mode(0o755)).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn uninstall_json_reports_skills_removed_before_a_later_removal_failed() {
        let roots = roots();
        let claude = install_claude_global_skill(&roots.home);
        let locked = install_unremovable_gemini_global_skill(&roots.home);

        // #149 regression: a partial removal is a failed uninstall. The JSON
        // document still reaches stdout, but `complete` must be false and the
        // process error must be set.
        let (error, stdout, _) = capture_failing_run(&roots, true);
        let claude_was_deleted = !claude.exists();
        allow_cleanup(&locked);

        assert!(
            claude_was_deleted,
            "fixture does not discriminate: the earlier skill was never deleted"
        );
        assert!(
            error
                .as_deref()
                .is_some_and(|e| e.contains("uninstall did not complete")),
            "partial removal must fail the command: {error:?}"
        );
        let document: serde_json::Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(document["complete"], serde_json::json!(false), "{stdout}");
        assert_eq!(
            document["skills"],
            serde_json::json!([claude.display().to_string()]),
            "{stdout}"
        );
        assert_eq!(
            document["removed"],
            serde_json::json!(["agent skills"]),
            "{stdout}"
        );
    }

    #[test]
    fn uninstall_json_marks_a_clean_removal_complete() {
        let roots = roots();
        install_claude_global_skill(&roots.home);

        let (stdout, _) = uninstall(&roots, true);

        let document: serde_json::Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(document["complete"], serde_json::json!(true));
    }

    #[cfg(unix)]
    #[test]
    fn uninstall_human_output_names_skills_removed_before_a_later_removal_failed() {
        let roots = roots();
        let claude = install_claude_global_skill(&roots.home);
        let locked = install_unremovable_gemini_global_skill(&roots.home);

        let (error, stdout, stderr) = capture_failing_run(&roots, false);
        let claude_was_deleted = !claude.exists();
        allow_cleanup(&locked);

        assert!(
            claude_was_deleted,
            "fixture does not discriminate: the earlier skill was never deleted"
        );
        assert!(error.is_some(), "partial removal must fail the command");
        assert!(stdout.contains(&claude.display().to_string()), "{stdout}");
        assert!(
            !stdout.contains("No Vera skill installations found."),
            "claimed nothing was installed after deleting {}: {stdout}",
            claude.display()
        );
        assert!(
            stderr.contains("failed to remove installed skill at"),
            "the failure was never reported: {stderr}"
        );
        // #149: the success line must not contradict the reported failures.
        assert!(
            !stderr.contains("Vera has been uninstalled."),
            "claimed a complete uninstall despite the failure: {stderr}"
        );
        assert!(
            stderr.contains("Vera was partially uninstalled"),
            "the partial outcome was never stated: {stderr}"
        );
    }

    /// The only installed skill fails to delete: nothing was removed, but
    /// claiming nothing was *installed* would be a different lie.
    #[cfg(unix)]
    #[test]
    fn uninstall_human_output_does_not_claim_nothing_was_installed_when_removal_failed() {
        let roots = roots();
        let locked = install_unremovable_gemini_global_skill(&roots.home);

        let (error, stdout, stderr) = capture_failing_run(&roots, false);
        allow_cleanup(&locked);

        assert!(error.is_some(), "partial removal must fail the command");
        assert!(
            !stdout.contains("No Vera skill installations found."),
            "{stdout}"
        );
        assert!(
            stderr.contains("failed to remove installed skill at"),
            "{stderr}"
        );
    }

    /// A skill whose `SKILL.md` cannot be stat'd at all, because its own
    /// directory denies traversal. `Path::exists` reports that as absent.
    #[cfg(unix)]
    fn install_uninspectable_claude_global_skill(home: &Path) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let path = home.join(".claude").join("skills").join("vera");
        fs::create_dir_all(&path).unwrap();
        fs::write(path.join("SKILL.md"), "test").unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o000)).unwrap();
        path
    }

    /// An installed skill that cannot be inspected is not an absent one. Reporting
    /// it as absent leaves it on disk while claiming it was never there.
    #[cfg(unix)]
    #[test]
    fn uninstall_does_not_report_an_uninspectable_skill_as_absent() {
        let roots = roots();
        let locked = install_uninspectable_claude_global_skill(&roots.home);

        let (error, stdout, stderr) = capture_failing_run(&roots, false);
        allow_cleanup(&locked);
        let skill_survived = locked.join("SKILL.md").exists();

        assert!(error.is_some(), "partial removal must fail the command");
        assert!(
            skill_survived,
            "fixture does not discriminate: the skill was deleted after all"
        );
        assert!(
            !stdout.contains("No Vera skill installations found."),
            "claimed nothing was installed while {} was still on disk: {stdout}",
            locked.display()
        );
        assert!(
            stderr.contains("failed to check for an installed skill at"),
            "the inspection failure was never reported: {stderr}"
        );
    }

    /// A location that cannot even be resolved (for example an unreadable
    /// project directory) must count as an unfinished uninstall, not vanish
    /// into a default that reports `complete: true`.
    #[test]
    fn a_failed_location_resolution_is_kept_as_a_failure() {
        let removal = fold_skill_removal(Err(anyhow::anyhow!("cannot list agent locations")));

        assert_eq!(removal.failures.len(), 1);
        assert!(
            removal.failures[0]
                .to_string()
                .contains("cannot list agent locations"),
            "the resolution error lost its message: {:#}",
            removal.failures[0]
        );
    }

    #[test]
    fn uninstall_human_output_reports_nothing_when_no_skills_are_installed() {
        let roots = roots();

        let (stdout, stderr) = uninstall(&roots, false);

        assert_eq!(stdout.trim(), "No Vera skill installations found.");
        assert!(stderr.contains("Vera has been uninstalled."));
    }

    /// Stands in for the payload `cargo install vera` writes (#212): raw
    /// bytes starting with ELF magic, which fails UTF-8 decoding exactly like
    /// the real ELF/Mach-O binary does.
    #[cfg(unix)]
    fn install_cargo_binary(home: &Path) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let bin_dir = home.join(".cargo").join("bin");
        fs::create_dir_all(&bin_dir).unwrap();
        let path = bin_dir.join("vera");
        fs::write(&path, [0x7f, b'E', b'L', b'F', 0xcf]).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
        path
    }

    /// #212 regression: a cargo-installed launcher used to fail the text read,
    /// get skipped, and stay on PATH while the uninstall claimed success.
    #[cfg(unix)]
    #[test]
    fn uninstall_removes_the_cargo_installed_binary_from_the_path() {
        let roots = roots();
        let binary = install_cargo_binary(&roots.home);

        let (stdout, _) = uninstall(&roots, true);

        assert!(
            !binary.exists(),
            "the cargo-installed {} stayed on PATH",
            binary.display()
        );
        let document: serde_json::Value = serde_json::from_str(&stdout)
            .unwrap_or_else(|e| panic!("stdout is not a single JSON document ({e}): {stdout}"));
        assert_eq!(document["complete"], serde_json::json!(true), "{stdout}");
        assert!(
            document["removed"]
                .as_array()
                .unwrap()
                .iter()
                .any(|tag| tag == "cargo-installed binary"),
            "{stdout}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn uninstall_human_output_reports_the_removed_cargo_binary() {
        let roots = roots();
        install_cargo_binary(&roots.home);

        let (_, stderr) = uninstall(&roots, false);

        assert!(
            stderr.contains("Removed cargo-installed binary"),
            "{stderr}"
        );
        assert!(stderr.contains("Vera has been uninstalled."), "{stderr}");
    }

    /// Two lookalikes that are not ours: a readable script that never mentions
    /// vera, and unreadable data without an executable bit. Neither may be
    /// deleted, and skipping them silently keeps the run complete (#212).
    #[cfg(unix)]
    fn install_shim(dir: &Path, body: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        fs::create_dir_all(dir).unwrap();
        let path = dir.join("vera");
        fs::write(&path, body).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
        path
    }

    #[cfg(unix)]
    #[test]
    fn classify_launch_entry_preserves_the_anchored_template_boundary() {
        let roots = roots();
        let cargo_bin = roots.home.join(".cargo").join("bin");
        let target = roots.vera_home.join("bin").join("1.0.0").join("vera");

        let ours = install_shim(
            &roots.user_bin_dir,
            &format!("#!/bin/sh\nexec \"{}\" \"$@\"\n", target.display()),
        );
        assert!(matches!(
            classify_launch_entry(&ours, &cargo_bin, Some(&roots.vera_home.join("bin")), None),
            Some(LaunchEntry::Shim)
        ));

        let ambiguous = roots.user_bin_dir.join("ambiguous");
        fs::write(
            &ambiguous,
            format!(
                "#!/bin/sh\n# see {}/config.json\nexec /opt/other/bin/tool \"$@\"\n",
                roots.vera_home.display()
            ),
        )
        .unwrap();
        assert!(matches!(
            classify_launch_entry(
                &ambiguous,
                &cargo_bin,
                Some(&roots.vera_home.join("bin")),
                None
            ),
            Some(LaunchEntry::Ambiguous(_))
        ));

        let unrelated = roots.user_bin_dir.join("unrelated");
        fs::write(&unrelated, "#!/bin/sh\necho hello\n").unwrap();
        assert!(
            classify_launch_entry(
                &unrelated,
                &cargo_bin,
                Some(&roots.vera_home.join("bin")),
                None
            )
            .is_none()
        );
    }

    #[cfg(unix)]
    #[test]
    fn classify_launch_entry_distinguishes_cargo_and_foreign_binaries() {
        use std::os::unix::fs::PermissionsExt;

        let roots = roots();
        let cargo_bin = roots.home.join(".cargo").join("bin");
        fs::create_dir_all(&cargo_bin).unwrap();

        let cargo = cargo_bin.join("vera");
        let foreign = roots.user_bin_dir.join("vera");
        for path in [&cargo, &foreign] {
            fs::write(path, [0x7f, b'E', b'L', b'F', 0xcf]).unwrap();
            fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
        }

        assert!(matches!(
            classify_launch_entry(&cargo, &cargo_bin, Some(&roots.vera_home.join("bin")), None),
            Some(LaunchEntry::CargoBinary)
        ));
        assert!(matches!(
            classify_launch_entry(
                &foreign,
                &cargo_bin,
                Some(&roots.vera_home.join("bin")),
                None
            ),
            Some(LaunchEntry::ForeignBinary)
        ));
    }

    #[cfg(unix)]
    #[test]
    fn a_symlink_to_a_near_miss_target_is_never_deleted() {
        let temp = tempdir().unwrap();
        let vera_home = temp.path().join(".vera");
        let cargo_bin = temp.path().join(".cargo").join("bin");
        let target = temp.path().join("vera-tool");
        fs::write(&target, "#!/bin/sh\necho other tool\n").unwrap();
        let link = temp.path().join("vera");
        std::os::unix::fs::symlink(&target, &link).unwrap();

        assert!(matches!(
            classify_launch_entry(&link, &cargo_bin, Some(&vera_home.join("bin")), None),
            Some(LaunchEntry::Ambiguous(_))
        ));
    }

    #[test]
    fn an_ambiguous_shim_is_reported_and_blocks_the_complete_claim() {
        let roots = roots();
        let (shim_name, shim_contents) = if cfg!(windows) {
            (
                "vera.cmd",
                "@echo off\r\n\"C:\\Program Files\\VeraCrypt\\veracrypt.exe\" %*\r\n",
            )
        } else {
            (
                "vera",
                "#!/bin/sh\nexec /opt/veracrypt/bin/veracrypt \"$@\"\n",
            )
        };
        let shim = roots.user_bin_dir.join(shim_name);
        fs::write(&shim, shim_contents).unwrap();

        let (stdout, stderr) = uninstall(&roots, true);

        assert!(shim.exists(), "an unproven file must never be deleted");
        let document: serde_json::Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(document["complete"], serde_json::json!(false), "{stdout}");
        assert_eq!(
            document["left_in_place"],
            serde_json::json!([shim.display().to_string()]),
            "{stdout}"
        );
        assert!(document.get("left_behind").is_none(), "{stdout}");
        assert!(
            stderr.contains("Left in place") && stderr.contains(&shim.display().to_string()),
            "{stderr}"
        );
    }

    /// The exact file `packages/npm-cli/bin/vera.js` and the Python wrapper
    /// write, built from the same Vera home the uninstall resolves.
    #[cfg(unix)]
    #[test]
    fn uninstall_removes_the_shim_the_installers_write() {
        let contract = shim_contract();
        for platform in ["unix", "windows"] {
            let roots = roots();
            let binary = roots
                .vera_home
                .join("bin")
                .join("1.3.0")
                // Windows file names cannot contain a double quote.
                .join(if platform == "unix" {
                    "space ' \" $ % !"
                } else {
                    "space ' $ % !"
                })
                .join("vera");
            let case = &contract[platform][0];
            let path = binary.display().to_string();
            let encoded = if platform == "unix" {
                path.replace('\'', "'\"'\"'")
            } else {
                path.replace('%', "%%")
            };
            let body = case["shim"]
                .as_str()
                .unwrap()
                .replace(case["binary_path"].as_str().unwrap(), &encoded);
            let shim = install_shim(&roots.home.join(".local").join("bin"), &body);

            let (_, stderr) = uninstall(&roots, false);

            assert!(!shim.exists(), "our own shim survived: {body:?} / {stderr}");
            assert!(stderr.contains("Removed PATH shim"), "{stderr}");
        }
    }

    /// A symlink resolving to the installed binary is ours; one resolving
    /// anywhere else is not, however it is spelled.
    #[cfg(unix)]
    #[test]
    fn a_symlink_is_judged_by_where_it_resolves() {
        let roots = roots();
        let bin = roots.home.join(".local").join("bin");
        fs::create_dir_all(&bin).unwrap();
        let ours = bin.join("vera");
        std::os::unix::fs::symlink(roots.vera_home.join("bin").join("vera"), &ours).unwrap();
        // Dangling by construction: the target does not exist.
        assert!(!ours.exists());

        let (_, stderr) = uninstall(&roots, false);

        assert!(
            ours.symlink_metadata().is_err(),
            "a dangling Vera symlink stayed on PATH: {stderr}"
        );
    }

    /// A double quote in the home path must not hide the canonical shim. The
    /// legacy double-quoted form cannot carry one safely, so it is not decoded.
    #[cfg(unix)]
    #[test]
    fn a_quote_in_the_home_path_does_not_hide_the_shim() {
        let temp = tempdir().unwrap();
        let home = temp.path().join("ho\"me");
        let bin = home.join(".local").join("bin");
        let vera_home = home.join(".vera");
        fs::create_dir_all(&bin).unwrap();
        fs::create_dir_all(temp.path().join("project")).unwrap();
        let binary = vera_home.join("bin").join("1.3.0").join("x").join("vera");
        let shim = install_shim(
            &bin,
            &format!("#!/bin/sh\nexec '{}' \"$@\"\n", binary.display()),
        );

        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        run_at(
            InstallLayout {
                home: &home,
                vera_home: &vera_home,
                is_default_vera_home: true,
                cwd: &temp.path().join("project"),
                user_bin_dir: Some(bin.as_path()),
                recorded_binary: None,
                cargo_bin: &home.join(".cargo").join("bin"),
            },
            false,
            &mut stdout,
            &mut stderr,
        )
        .unwrap();

        assert!(!shim.exists(), "a quote in the path hid our own shim");
    }

    /// An alias that reaches Vera through another link is still ours. Comparing
    /// only the first hop left it on PATH while the run reported success.
    #[cfg(unix)]
    #[test]
    fn a_symlink_chain_reaching_vera_is_followed() {
        let roots = roots();
        let bin = roots.home.join(".local").join("bin");
        fs::create_dir_all(&bin).unwrap();
        let binary = roots.vera_home.join("bin").join("vera");
        let middle = roots.home.join("alias-vera");
        std::os::unix::fs::symlink(&binary, &middle).unwrap();
        let entry = bin.join("vera");
        std::os::unix::fs::symlink(&middle, &entry).unwrap();

        let (_, stderr) = uninstall(&roots, false);

        assert!(
            entry.symlink_metadata().is_err(),
            "an aliased Vera symlink stayed on PATH: {stderr}"
        );
    }

    /// The Vera home is removed before PATH entries are classified, so a chain
    /// through an intermediate link inside it resolves only as far as a link
    /// that no longer exists. That terminal path is still inside our own
    /// directory, and the alias must still be removed.
    #[cfg(unix)]
    #[test]
    fn a_chain_through_a_deleted_intermediate_is_still_ours() {
        let roots = roots();
        let bin = roots.home.join(".local").join("bin");
        let recorded = roots
            .vera_home
            .join("bin")
            .join("1.3.0")
            .join("x")
            .join("vera");
        fs::create_dir_all(&bin).unwrap();
        fs::create_dir_all(recorded.parent().unwrap()).unwrap();
        fs::write(&recorded, "binary").unwrap();
        // PATH/vera -> <vera_home>/bin/1.3.0/current -> <recorded binary>
        let middle = roots.vera_home.join("bin").join("1.3.0").join("current");
        std::os::unix::fs::symlink(&recorded, &middle).unwrap();
        let entry = bin.join("vera");
        std::os::unix::fs::symlink(&middle, &entry).unwrap();

        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        run_at(
            InstallLayout {
                home: &roots.home,
                vera_home: &roots.vera_home,
                is_default_vera_home: true,
                cwd: &roots.cwd,
                user_bin_dir: Some(bin.as_path()),
                recorded_binary: Some(recorded.as_path()),
                cargo_bin: &roots.home.join(".cargo").join("bin"),
            },
            false,
            &mut stdout,
            &mut stderr,
        )
        .unwrap();

        let stderr = String::from_utf8(stderr).unwrap();
        assert!(
            entry.symlink_metadata().is_err(),
            "an alias through a deleted intermediate stayed on PATH: {stderr}"
        );
    }

    /// An unreadable executable named `vera` is only evidence of a cargo
    /// install where cargo puts one. Elsewhere it is somebody else's program
    /// with the same name, and deleting it is unrecoverable.
    #[cfg(unix)]
    #[test]
    fn an_unreadable_executable_outside_the_cargo_bin_dir_is_left_alone() {
        use std::os::unix::fs::PermissionsExt;
        let roots = roots();
        // Same bytes, same permissions, two locations.
        let cargo_bin = roots.home.join(".cargo").join("bin");
        let other_bin = roots.home.join(".local").join("bin");
        fs::create_dir_all(&cargo_bin).unwrap();
        fs::create_dir_all(&other_bin).unwrap();
        let ours = cargo_bin.join("vera");
        let theirs = other_bin.join("vera");
        for path in [&ours, &theirs] {
            fs::write(path, [0x7f, b'E', b'L', b'F', 0xcf]).unwrap();
            fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
        }

        let (stdout, stderr) = uninstall(&roots, true);

        assert!(
            !ours.exists(),
            "the cargo-installed binary stayed: {stderr}"
        );
        assert!(
            theirs.exists(),
            "deleted an unreadable executable that cargo never wrote: {stderr}"
        );
        let document: serde_json::Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(document["complete"], serde_json::json!(false), "{stdout}");
        assert_eq!(
            document["left_in_place"],
            serde_json::json!([theirs.display().to_string()]),
            "the foreign binary must be reported: {stdout}"
        );
        assert!(
            stderr.contains("Left in place") && stderr.contains(&theirs.display().to_string()),
            "the foreign binary must be named on stderr: {stderr}"
        );
    }

    /// A relative `VERA_USER_BIN_DIR` must be resolved against the working
    /// directory, or a symlink chain resolved from it stays relative and never
    /// matches the absolute Vera home.
    ///
    /// Asserts the resolution itself. The previous version of this test built
    /// the absolute path in the fixture and handed that to `run_at`, so it
    /// never touched the resolution and passed with the fix removed.
    #[test]
    fn a_relative_directory_from_the_environment_is_resolved_against_cwd() {
        let cwd = Path::new("/work/project");
        assert_eq!(
            absolutize(cwd, PathBuf::from("vendor/bin")),
            Path::new("/work/project/vendor/bin")
        );
        assert_eq!(
            absolutize(cwd, PathBuf::from("../shared/bin")),
            Path::new("/work/project/../shared/bin")
        );
        // An absolute override is already an answer and must not be rebased.
        assert_eq!(
            absolutize(cwd, PathBuf::from("/opt/bin")),
            Path::new("/opt/bin")
        );
    }

    /// `CARGO_HOME` goes through the same resolution, for the same reason: the
    /// candidate paths it is compared against are absolute. The helper is
    /// pure — no process-global env mutation — so the test is safe under
    /// parallel execution.
    #[test]
    fn a_relative_cargo_home_is_resolved_before_comparison() {
        let home = Path::new("/home/u");
        let cwd = Path::new("/work/project");
        let cargo_home = std::ffi::OsString::from("vendor/cargo");
        let resolved = cargo_bin_dir_with(home, cwd, Some(cargo_home.as_os_str()));
        assert_eq!(resolved, Path::new("/work/project/vendor/cargo/bin"));
    }

    #[test]
    fn an_absolute_cargo_home_is_not_rebased() {
        let home = Path::new("/home/u");
        let cwd = Path::new("/work/project");
        let cargo_home = std::ffi::OsString::from("/opt/cargo");
        let resolved = cargo_bin_dir_with(home, cwd, Some(cargo_home.as_os_str()));
        assert_eq!(resolved, Path::new("/opt/cargo/bin"));
    }

    #[test]
    fn no_cargo_home_falls_back_to_home_dot_cargo() {
        let home = Path::new("/home/u");
        let cwd = Path::new("/work/project");
        let resolved = cargo_bin_dir_with(home, cwd, None);
        assert_eq!(resolved, Path::new("/home/u/.cargo/bin"));
    }

    /// Cargo's directory is derived from the cargo home, not matched by shape:
    /// an override that merely ends in `.cargo/bin` is somebody else's.
    #[test]
    fn only_cargos_derived_bin_directory_counts_as_cargo() {
        let home = Path::new("/home/u");
        let cargo_bin = home.join(".cargo").join("bin");
        assert!(is_cargo_bin_dir(&cargo_bin, &cargo_bin));
        assert!(is_cargo_bin_dir(
            &home.join(".cargo").join(".").join("bin"),
            &cargo_bin
        ));
        for foreign in [
            "/home/u/.local/bin",
            "/home/u/cargo/bin",
            // A configured override that ends in the same two segments.
            "/opt/sandbox/.cargo/bin",
        ] {
            assert!(
                !is_cargo_bin_dir(Path::new(foreign), &cargo_bin),
                "{foreign} is not cargo's own bin directory"
            );
        }
    }

    /// A non-default `CARGO_HOME` changes where the cargo shim lives. The
    /// candidate set must track `cargo_bin` so an unreadable executable in a
    /// custom cargo bin is still recognized, while one in the default cargo
    /// bin is not when `CARGO_HOME` points elsewhere — and vice versa.
    #[cfg(unix)]
    #[test]
    fn shim_candidates_track_non_default_cargo_home() {
        let home = Path::new("/home/u");
        let cwd = Path::new("/work/project");
        // Default cargo home
        let default_cargo_bin = cargo_bin_dir_with(home, cwd, None);
        // Custom cargo home
        let custom_home = std::ffi::OsString::from("/tmp/custom-cargo");
        let custom_cargo_bin = cargo_bin_dir_with(home, cwd, Some(custom_home.as_os_str()));
        assert_eq!(custom_cargo_bin, Path::new("/tmp/custom-cargo/bin"));

        // Candidate set with default cargo bin must contain the default, not the custom
        let cands_default = shim_candidates(home, None, &default_cargo_bin);
        assert!(
            cands_default.iter().any(|p| p == &default_cargo_bin),
            "default candidates must contain default cargo bin {default_cargo_bin:?}, got {cands_default:?}"
        );
        assert!(
            !cands_default.iter().any(|p| p == &custom_cargo_bin),
            "default candidates must not contain custom cargo bin"
        );

        // Candidate set with custom cargo bin must contain the custom, not the default
        let cands_custom = shim_candidates(home, None, &custom_cargo_bin);
        assert!(
            cands_custom.iter().any(|p| p == &custom_cargo_bin),
            "custom candidates must contain custom cargo bin"
        );
        // The default path is not in the custom set unless it equals the custom one
        assert!(
            !cands_custom
                .iter()
                .any(|p| p == &default_cargo_bin && default_cargo_bin != custom_cargo_bin),
            "custom candidates must not contain default cargo bin when distinct"
        );
    }

    /// End-to-end: a cargo-installed binary under a non-default `CARGO_HOME`
    /// is removed when `cargo_bin` points there, proving the lookup is not
    /// hard-coded to `~/.cargo/bin`.
    #[cfg(unix)]
    #[test]
    fn uninstall_removes_cargo_binary_under_non_default_cargo_home() {
        use std::os::unix::fs::PermissionsExt;
        let roots = roots();
        // Place the binary under a custom cargo bin, not the default one.
        let custom_cargo_bin = roots.home.join("custom").join("cargo").join("bin");
        fs::create_dir_all(&custom_cargo_bin).unwrap();
        let binary = custom_cargo_bin.join("vera");
        fs::write(&binary, [0x7f, b'E', b'L', b'F', 0xcf]).unwrap();
        fs::set_permissions(&binary, fs::Permissions::from_mode(0o755)).unwrap();

        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        run_at(
            InstallLayout {
                home: &roots.home,
                vera_home: &roots.vera_home,
                is_default_vera_home: true,
                cwd: &roots.cwd,
                user_bin_dir: Some(roots.user_bin_dir.as_path()),
                recorded_binary: None,
                cargo_bin: &custom_cargo_bin,
            },
            true,
            &mut stdout,
            &mut stderr,
        )
        .unwrap();

        assert!(
            !binary.exists(),
            "cargo binary under custom CARGO_HOME survived at {}",
            binary.display()
        );
        let document: serde_json::Value =
            serde_json::from_str(&String::from_utf8(stdout).unwrap()).unwrap();
        assert_eq!(document["complete"], serde_json::json!(true));
        assert!(
            document["removed"]
                .as_array()
                .unwrap()
                .iter()
                .any(|tag| tag == "cargo-installed binary"),
            "custom cargo binary should be reported as removed: {document}"
        );

        // A binary in the default cargo bin must be left alone when the
        // custom cargo_bin is authoritative — hard-coding would have deleted it.
        let default_cargo_bin = roots.home.join(".cargo").join("bin");
        fs::create_dir_all(&default_cargo_bin).unwrap();
        let other = default_cargo_bin.join("vera");
        fs::write(&other, [0x7f, b'E', b'L', b'F', 0xcf]).unwrap();
        fs::set_permissions(&other, PermissionsExt::from_mode(0o755)).unwrap();

        let mut stdout2 = Vec::new();
        let mut stderr2 = Vec::new();
        run_at(
            InstallLayout {
                home: &roots.home,
                vera_home: &roots.vera_home,
                is_default_vera_home: true,
                cwd: &roots.cwd,
                user_bin_dir: Some(roots.user_bin_dir.as_path()),
                recorded_binary: None,
                cargo_bin: &custom_cargo_bin,
            },
            true,
            &mut stdout2,
            &mut stderr2,
        )
        .unwrap();
        assert!(
            other.exists(),
            "binary in default cargo bin was deleted while CARGO_HOME pointed elsewhere — hard-coded candidate"
        );
        // Cleanup
        let _ = fs::remove_file(&other);
    }

    /// A chain that never terminates must not hang the uninstall.
    #[cfg(unix)]
    #[test]
    fn a_symlink_cycle_terminates() {
        let roots = roots();
        let bin = roots.home.join(".local").join("bin");
        fs::create_dir_all(&bin).unwrap();
        let a = bin.join("vera");
        let b = roots.home.join("loop-b");
        std::os::unix::fs::symlink(&b, &a).unwrap();
        std::os::unix::fs::symlink(&a, &b).unwrap();

        let (_, stderr) = uninstall(&roots, false);

        assert!(stderr.contains("uninstalled"), "{stderr}");
    }

    #[cfg(unix)]
    #[test]
    fn a_symlink_into_someone_elses_install_is_left_alone() {
        let roots = roots();
        let bin = roots.home.join(".local").join("bin");
        let other = roots.home.join("veracrypt-bin");
        fs::create_dir_all(&bin).unwrap();
        fs::create_dir_all(&other).unwrap();
        let target = other.join("veracrypt");
        fs::write(&target, "binary").unwrap();
        let link = bin.join("vera");
        std::os::unix::fs::symlink(&target, &link).unwrap();

        let (_, stderr) = uninstall(&roots, false);

        assert!(link.symlink_metadata().is_ok(), "deleted a foreign symlink");
        assert!(stderr.contains("Left in place"), "{stderr}");
        assert!(
            stderr.contains("Vera was partially uninstalled."),
            "{stderr}"
        );
        assert!(!stderr.contains("Vera has been uninstalled."), "{stderr}");
    }

    /// The whole corpus of foreign launchers accumulated over ten review
    /// rounds against the parser this replaces. Every one survives here by
    /// construction rather than by a rule: none of these files is one of the
    /// two templates, so none of them is ever a candidate.
    #[cfg(unix)]
    #[test]
    fn no_foreign_launcher_is_claimed() {
        for body in [
            // Mentions Vera only in a comment.
            "#!/bin/sh\n# drop-in replacement for vera\nexec /usr/bin/rg \"$@\"\n",
            "@echo off\r\nREM wrapper around vera\r\n\"%~dp0\\rg.exe\" %*\r\n",
            // Shares the letters but not the name.
            "#!/bin/sh\nexec /opt/veracrypt/bin/veracrypt \"$@\"\n",
            "#!/bin/sh\nexec /opt/vera-extra/bin/tool \"$@\"\n",
            // A directory named vera holding someone else's program.
            "#!/bin/sh\nexec /opt/vera/bin/rg \"$@\"\n",
            // Another program that merely shares the launcher name.
            "#!/bin/sh\nexec /opt/other/bin/vera \"$@\"\n",
            // A Vera path in argument position rather than program position.
            "#!/bin/sh\necho \"{home}/bin/vera\"\nexec /usr/bin/rg \"$@\"\n",
            // Separators and quoting that each cost a review round.
            "#!/bin/sh\necho \"see; {home}/bin/vera\"\nexec /usr/bin/rg \"$@\"\n",
            "#!/bin/sh\necho a\\; {home}/bin/vera\nexec /usr/bin/rg \"$@\"\n",
            "#!/bin/sh\necho safe # ; exec \"{home}/bin/vera\"\nexec /usr/bin/rg \"$@\"\n",
            "#!/bin/sh\n\"if\" \"{home}/bin/vera\"\n",
            "#!/bin/sh\necho \"case esac\"\necho a\\) {home}/bin/vera\nexec /usr/bin/rg \"$@\"\n",
            "@echo off\r\necho ({home}/bin/vera)\r\n\"%~dp0\\rg.exe\" %*\r\n",
            "@echo off\r\necho safe; \"{home}/bin/vera\"\r\n\"%~dp0\\rg.exe\" %*\r\n",
            // The template with the wrong binary: right shape, not our install.
            "#!/bin/sh\nexec \"/opt/elsewhere/bin/vera\" \"$@\"\n",
        ] {
            let roots = roots();
            let body = body.replace("{home}", &roots.vera_home.display().to_string());
            let foreign = install_shim(&roots.home.join(".local").join("bin"), &body);

            let (_, stderr) = uninstall(&roots, false);

            assert!(foreign.exists(), "claimed a foreign launcher: {body:?}");
            assert!(stderr.contains("Left in place"), "{stderr}");
            assert!(
                stderr.contains("Vera was partially uninstalled."),
                "{stderr}"
            );
            assert!(!stderr.contains("Vera has been uninstalled."), "{stderr}");
        }
    }

    /// The recorded path is authoritative when present: a template naming a
    /// binary outside the Vera home is still ours if that is what was
    /// installed, and one naming a different binary is not.
    #[cfg(unix)]
    #[test]
    fn the_recorded_binary_path_decides_when_it_exists() {
        let recorded = Path::new("/opt/custom/vera");
        let vera_home = Path::new("/home/u/.vera");
        let bin_root = vera_home.join("bin");
        assert!(is_our_binary(recorded, Some(recorded), Some(&bin_root)));
        assert!(!is_our_binary(
            Path::new("/opt/other/vera"),
            Some(recorded),
            Some(&bin_root)
        ));
        // Containment qualifies on its own, with or without a record: an
        // intermediate link inside the Vera home has already been deleted by
        // the time a chain is resolved, so it can never match the record.
        assert!(is_our_binary(
            &vera_home.join("bin/1.3.0/x/vera"),
            None,
            Some(&bin_root)
        ));
        assert!(is_our_binary(
            &bin_root.join("current"),
            Some(recorded),
            Some(&bin_root)
        ));
        assert!(!is_our_binary(
            Path::new("/opt/custom/vera"),
            None,
            Some(&bin_root)
        ));
        assert!(!is_our_binary(
            &vera_home.join("tools/other"),
            None,
            Some(&bin_root)
        ));
        assert!(!is_our_binary(&bin_root.join("vera"), None, None));
        assert!(is_our_binary(recorded, Some(recorded), None));
    }

    #[cfg(unix)]
    #[test]
    fn uninstall_leaves_foreign_lookalikes_in_place_without_failing() {
        use std::os::unix::fs::PermissionsExt;
        let roots = roots();
        let script_dir = roots.home.join(".local").join("bin");
        fs::create_dir_all(&script_dir).unwrap();
        let foreign_script = script_dir.join("vera");
        // The content must not contain the string "vera", or it would look
        // like our shim by today's matching rule.
        fs::write(&foreign_script, "#!/bin/sh\necho hello\n").unwrap();
        fs::set_permissions(&foreign_script, fs::Permissions::from_mode(0o755)).unwrap();
        let data_dir = roots.home.join("bin");
        fs::create_dir_all(&data_dir).unwrap();
        let foreign_data = data_dir.join("vera");
        fs::write(&foreign_data, [0xcf]).unwrap();

        let (_, stderr) = uninstall(&roots, false);

        assert!(foreign_script.exists(), "deleted someone else's script");
        assert!(foreign_data.exists(), "deleted someone else's data file");
        assert!(stderr.contains("Vera has been uninstalled."), "{stderr}");
    }

    /// #212: when a recognized launcher cannot be removed, the JSON document
    /// must stop claiming `"complete": true`, name what stayed behind, and the
    /// command must not end in success. The human output carries the same
    /// honesty in both directions.
    #[cfg(unix)]
    #[test]
    fn uninstall_reports_a_leftover_instead_of_claiming_complete_removal() {
        use std::os::unix::fs::PermissionsExt;

        // The temp tree has to stay alive through every assertion, so this is
        // a loop with inline fixtures rather than a capturing closure.
        for json_output in [true, false] {
            let roots = roots();
            let binary = install_cargo_binary(&roots.home);
            let bin_dir = roots.home.join(".cargo").join("bin");
            fs::set_permissions(&bin_dir, fs::Permissions::from_mode(0o555)).unwrap();

            let (error, stdout, stderr) = capture_failing_run(&roots, json_output);

            assert!(
                binary.exists(),
                "fixture does not discriminate: the removal succeeded"
            );
            assert!(
                error
                    .as_deref()
                    .is_some_and(|e| e.contains("uninstall did not complete")),
                "a skipped removal must fail the command: {error:?}"
            );
            if json_output {
                let document: serde_json::Value =
                    serde_json::from_str(&stdout).unwrap_or_else(|e| {
                        panic!("stdout is not a single JSON document ({e}): {stdout}")
                    });
                assert_eq!(document["complete"], serde_json::json!(false), "{stdout}");
                assert_eq!(document["removed"], serde_json::json!([]), "{stdout}");
                assert_eq!(
                    document["left_behind"],
                    serde_json::json!([binary.display().to_string()]),
                    "{stdout}"
                );
            } else {
                assert!(stderr.contains("Left in place:"), "{stderr}");
                assert!(
                    stderr.contains("Vera was partially uninstalled."),
                    "{stderr}"
                );
                assert!(
                    !stderr.contains("Vera has been uninstalled."),
                    "claimed complete removal while {} remained: {stderr}",
                    binary.display()
                );
            }

            // Restore before the next iteration's temp tree replaces this one.
            fs::set_permissions(&bin_dir, fs::Permissions::from_mode(0o755)).unwrap();
        }
    }
}
