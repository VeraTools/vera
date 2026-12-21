//! Explain why a path would or would not be indexed.
//!
//! Reuses the same override specifications and ignore-rule semantics as
//! `discover_files` so diagnostics stay aligned across platforms, symlinked
//! roots, linked git worktrees, and ignored ancestor directories.

use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result};
use ignore::Match;
use ignore::gitignore::{Gitignore, GitignoreBuilder, Glob as GitignoreGlob};
use ignore::overrides::OverrideBuilder;
use tracing::warn;

use crate::config::IndexingConfig;

use super::{
    IgnoreDecision, IgnoreMatchExplanation, IgnoreStrategy, PathDecision, PathExplanation,
    PathReason, determine_ignore_strategy, is_binary_content, is_binary_extension,
    is_rst_include_fragment, override_matches_path_or_any_parents, override_specs,
    strip_root_prefix,
};

/// Explain why a path would or would not be indexed.
pub fn explain_path(root: &Path, path: &Path, config: &IndexingConfig) -> Result<PathExplanation> {
    let raw_root = if root.is_absolute() {
        root.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(root)
    };
    let canonical_root = root
        .canonicalize()
        .with_context(|| format!("failed to resolve path: {}", root.display()))?;
    let display_input = path.display().to_string();
    let Some((root_relative, relative)) =
        normalized_relative_path(&canonical_root, &raw_root, path)
    else {
        return Ok(PathExplanation {
            input_path: display_input,
            absolute_path: if path.is_absolute() {
                path.display().to_string()
            } else {
                canonical_root.join(path).display().to_string()
            },
            relative_path: None,
            decision: PathDecision::OutsideRoot,
            reason: PathReason::OutsideRoot,
            source: None,
            pattern: None,
            details: Some(format!(
                "path is outside the repository root {}",
                canonical_root.display()
            )),
        });
    };
    let candidate = canonical_root.join(&relative);
    let absolute_display = candidate.display().to_string();
    let relative_path = relative.to_string_lossy().to_string();

    // `symlink_metadata` refuses to follow only the final component, so an
    // intermediate symlinked directory would still be traversed by every check
    // below. The walker never descends through one, so nothing beneath it is
    // enumerated; reject the whole path before reading metadata, ignore rules
    // or content through the link.
    match scan_ancestors(
        &canonical_root,
        ancestor_scan_path(&root_relative, &relative),
    )? {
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

    if let Some(explanation) = explain_override_match(&canonical_root, &relative, config)? {
        return Ok(path_excluded(
            display_input,
            absolute_display,
            relative_path,
            explanation,
        ));
    }

    let mut whitelist = IgnoreDecision::None;
    if !config.no_ignore {
        let strategy = determine_ignore_strategy(&canonical_root, config)?;

        for decision in [
            explain_custom_ignore_match(&canonical_root, &relative, strategy.use_veraignore)?,
            explain_named_ignore_match(
                &canonical_root,
                &relative,
                ".ignore",
                PathReason::DotIgnore,
                false,
            )?,
            if strategy.use_gitignore {
                explain_named_ignore_match(
                    &canonical_root,
                    &relative,
                    ".gitignore",
                    PathReason::Gitignore,
                    true,
                )?
            } else {
                IgnoreDecision::None
            },
            if strategy.use_gitignore {
                explain_git_exclude_match(&canonical_root, &candidate)?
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
                    whitelist = IgnoreDecision::Whitelist(explanation);
                    // Higher-precedence whitelist overrides lower-precedence ignore files.
                    break;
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
    Clear,
    Symlink(PathBuf),
    UnresolvableAncestor,
}

fn ancestor_scan_path<'a>(as_written: &'a Path, collapsed: &'a Path) -> &'a Path {
    if cfg!(unix) { as_written } else { collapsed }
}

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

fn normalized_relative_path(
    canonical_root: &Path,
    raw_root: &Path,
    path: &Path,
) -> Option<(PathBuf, PathBuf)> {
    let relative = if path.is_absolute() {
        strip_root_prefix(canonical_root, Some(raw_root), path)?
    } else {
        path.to_path_buf()
    };
    let normalized = normalize_relative_path(&relative)?;
    Some((relative, normalized))
}

pub(super) fn normalize_relative_path(path: &Path) -> Option<PathBuf> {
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

fn explain_override_match(
    root: &Path,
    relative: &Path,
    config: &IndexingConfig,
) -> Result<Option<IgnoreMatchExplanation>> {
    for spec in override_specs(config) {
        let mut builder = OverrideBuilder::new(root);
        builder
            .add(&spec.override_glob)
            .with_context(|| format!("invalid exclusion pattern: {}", spec.pattern))?;
        let matcher = builder
            .build()
            .context("failed to build override matcher")?;
        if override_matches_path_or_any_parents(&matcher, relative) {
            return Ok(Some(IgnoreMatchExplanation {
                reason: spec.reason,
                source: Some(spec.source.to_string()),
                pattern: Some(spec.pattern),
                details: Some(spec.details.to_string()),
            }));
        }
    }
    Ok(None)
}

fn explain_custom_ignore_match(
    root: &Path,
    relative: &Path,
    use_veraignore: bool,
) -> Result<IgnoreDecision> {
    if !use_veraignore {
        return Ok(IgnoreDecision::None);
    }
    explain_named_ignore_match(root, relative, ".veraignore", PathReason::Veraignore, false)
}

fn explain_named_ignore_match(
    root: &Path,
    relative: &Path,
    filename: &str,
    reason: PathReason,
    walk_parent_repo: bool,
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
        match gitignore_matches_path_or_any_parents(&matcher, candidate, false) {
            Match::Ignore(glob) => {
                return Ok(IgnoreDecision::Ignore(glob_explanation(reason, glob)));
            }
            Match::Whitelist(glob) => {
                return Ok(IgnoreDecision::Whitelist(glob_explanation(reason, glob)));
            }
            Match::None => {}
        }
    }

    // Match WalkBuilder's `.parents(true)` for `.gitignore` in monorepo subdirectories.
    if walk_parent_repo && let Some(repo_root) = find_git_worktree_root(root) {
        let absolute = root.join(relative);
        let mut current = root.parent();
        while let Some(dir) = current {
            if !dir.starts_with(&repo_root) {
                break;
            }
            let ignore_file = dir.join(filename);
            if ignore_file.exists() {
                let (matcher, err) = Gitignore::new(&ignore_file);
                if let Some(err) = err {
                    warn!(file = %ignore_file.display(), error = %err, "ignore file parse warning");
                }
                if let Ok(candidate) = absolute.strip_prefix(dir) {
                    match gitignore_matches_path_or_any_parents(&matcher, candidate, false) {
                        Match::Ignore(glob) => {
                            return Ok(IgnoreDecision::Ignore(glob_explanation(reason, glob)));
                        }
                        Match::Whitelist(glob) => {
                            return Ok(IgnoreDecision::Whitelist(glob_explanation(reason, glob)));
                        }
                        Match::None => {}
                    }
                }
            }
            if dir == repo_root {
                break;
            }
            current = dir.parent();
        }
    }

    Ok(IgnoreDecision::None)
}

/// Locate the nearest enclosing git worktree root (if any).
fn find_git_worktree_root(start: &Path) -> Option<PathBuf> {
    let mut current = Some(start);
    while let Some(dir) = current {
        if dir.join(".git").exists() {
            return Some(dir.to_path_buf());
        }
        current = dir.parent();
    }
    None
}

/// Evaluate ignore rules (`.veraignore`, `.ignore`, `.gitignore`,
/// `.git/info/exclude`, global gitignore) with `WalkBuilder`-compatible
/// top-down directory pruning for `IncludePolicy`.
pub(super) fn is_excluded_by_ignore_rules(
    canonical_root: &Path,
    relative: &Path,
    candidate: &Path,
    strategy: &IgnoreStrategy,
) -> Result<bool> {
    let mut parents = Vec::new();
    let mut current = relative.parent();
    while let Some(parent) = current {
        if parent.as_os_str().is_empty() {
            break;
        }
        parents.push(parent);
        current = parent.parent();
    }

    for parent in parents.into_iter().rev() {
        let parent_abs = canonical_root.join(parent);
        if eval_ignore_decision(canonical_root, parent, &parent_abs, strategy, true)? == Some(true)
        {
            return Ok(true);
        }
    }

    Ok(
        eval_ignore_decision(canonical_root, relative, candidate, strategy, false)?
            .unwrap_or(false),
    )
}

fn eval_ignore_decision(
    canonical_root: &Path,
    relative: &Path,
    candidate: &Path,
    strategy: &IgnoreStrategy,
    is_dir: bool,
) -> Result<Option<bool>> {
    for decision in [
        explain_custom_ignore_match(canonical_root, relative, strategy.use_veraignore)?,
        explain_named_ignore_match(
            canonical_root,
            relative,
            ".ignore",
            PathReason::DotIgnore,
            is_dir,
        )?,
        if strategy.use_gitignore {
            explain_named_ignore_match(
                canonical_root,
                relative,
                ".gitignore",
                PathReason::Gitignore,
                is_dir,
            )?
        } else {
            IgnoreDecision::None
        },
        if strategy.use_gitignore {
            explain_git_exclude_match(canonical_root, candidate)?
        } else {
            IgnoreDecision::None
        },
        if strategy.use_gitignore {
            explain_git_global_match(candidate)?
        } else {
            IgnoreDecision::None
        },
    ] {
        match decision {
            IgnoreDecision::Ignore(_) => return Ok(Some(true)),
            IgnoreDecision::Whitelist(_) => return Ok(Some(false)),
            IgnoreDecision::None => {}
        }
    }
    Ok(None)
}

/// Read a small regular text file without blocking on FIFOs.
fn read_small_regular_file(path: &Path) -> Option<String> {
    use std::io::Read;
    let mut opts = std::fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NONBLOCK);
    }
    let mut file = opts.open(path).ok()?;
    if !file.metadata().ok()?.is_file() {
        return None;
    }
    let mut bytes = Vec::new();
    file.by_ref().take(4097).read_to_end(&mut bytes).ok()?;
    if bytes.len() > 4096 {
        return None;
    }
    String::from_utf8(bytes).ok()
}

/// Resolve `<git-common-dir>/info/exclude` for normal checkouts, subdirectories,
/// and linked worktrees where `.git` is a `gitdir:` pointer file.
fn find_git_info_exclude(start: &Path) -> Option<(PathBuf, PathBuf)> {
    let repo_root = find_git_worktree_root(start)?;
    let dot_git = repo_root.join(".git");
    let git_dir = if dot_git.is_dir() {
        dot_git
    } else if dot_git.is_file() {
        let contents = read_small_regular_file(&dot_git)?;
        let raw = contents.trim().strip_prefix("gitdir:")?.trim();
        let path = Path::new(raw);
        if path.is_absolute() {
            path.to_path_buf()
        } else {
            repo_root.join(path)
        }
    } else {
        return None;
    };

    let common_dir = if let Some(common_rel) = read_small_regular_file(&git_dir.join("commondir")) {
        let trimmed = common_rel.trim();
        if trimmed.is_empty() {
            git_dir.clone()
        } else {
            let p = Path::new(trimmed);
            if p.is_absolute() {
                p.to_path_buf()
            } else {
                git_dir.join(p)
            }
        }
    } else {
        git_dir
    };

    let exclude = common_dir.join("info").join("exclude");
    exclude.exists().then_some((repo_root, exclude))
}

fn explain_git_exclude_match(root: &Path, absolute: &Path) -> Result<IgnoreDecision> {
    let Some((repo_root, exclude)) = find_git_info_exclude(root) else {
        return Ok(IgnoreDecision::None);
    };
    let mut builder = GitignoreBuilder::new(&repo_root);
    if let Some(err) = builder.add(&exclude) {
        warn!(file = %exclude.display(), error = %err, "git exclude parse warning");
    }
    let matcher = builder
        .build()
        .context("failed to build git exclude matcher")?;
    let candidate = absolute.strip_prefix(&repo_root).unwrap_or(absolute);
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
    if ancestors
        .last()
        .is_none_or(|last| !last.as_os_str().is_empty())
    {
        ancestors.push(PathBuf::new());
    }
    ancestors
}

/// Evaluate gitignore rules top-down across ancestor directories before checking
/// `path` itself, matching `WalkBuilder`'s directory-pruning semantics (if a
/// parent directory is ignored, `WalkBuilder` never descends into it, so a child
/// `!dir/keep` rule cannot re-include files beneath it).
fn gitignore_matches_path_or_any_parents<'a>(
    matcher: &'a Gitignore,
    path: &Path,
    is_dir: bool,
) -> Match<&'a GitignoreGlob> {
    let mut parents = Vec::new();
    let mut current = path.parent();
    while let Some(parent) = current {
        if parent.as_os_str().is_empty() {
            break;
        }
        parents.push(parent);
        current = parent.parent();
    }

    let mut ancestor_whitelist: Match<&'a GitignoreGlob> = Match::None;
    for parent in parents.into_iter().rev() {
        match matcher.matched(parent, true) {
            Match::Ignore(glob) => return Match::Ignore(glob),
            Match::Whitelist(glob) => ancestor_whitelist = Match::Whitelist(glob),
            Match::None => {}
        }
    }

    match matcher.matched(path, is_dir) {
        Match::None if is_dir => ancestor_whitelist,
        decision => decision,
    }
}
