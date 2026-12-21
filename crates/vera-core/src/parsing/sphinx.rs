//! Sphinx-oriented preprocessing for reStructuredText.
//!
//! Tree-sitter gives us structural parsing (sections, directives, inline nodes),
//! but it does not resolve Sphinx semantics such as ``.. include::``.
//! This module performs lightweight source normalization before chunking:
//! - Recursively inline ``.. include::`` files (with cycle/depth/size guards)
//! - Normalize inline role syntax like ``:doc:`...``` into plain text

use std::borrow::Cow;
use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result};
use cap_std::ambient_authority;
use cap_std::fs::{Dir, OpenOptions};
use regex::Regex;

use crate::config::IndexingConfig;
use crate::discovery::{IncludePolicy, normalize_relative_include_path};

const MAX_INCLUDE_DEPTH: usize = 16;
const INCLUDE_OUTPUT_BUDGET_MULTIPLIER: u64 = 4;
const MAX_EXPANSION_CACHE_BYTES: usize = 16 * 1024 * 1024;

/// Preprocess RST text for chunking and embedding.
pub fn preprocess_rst(source: &str, current_file: &Path, repo_root: &Path) -> Result<String> {
    preprocess_rst_with_config(source, current_file, repo_root, &IndexingConfig::default())
}

/// Preprocess RST text with a configured source and include-size limit.
///
/// Expanded output is capped at four times `max_file_size_bytes`. The input
/// file is already limited to that size by discovery, so this allows normal
/// include composition while bounding recursive fan-out.
#[cfg(test)]
pub(crate) fn preprocess_rst_with_limit(
    source: &str,
    current_file: &Path,
    repo_root: &Path,
    max_file_size_bytes: u64,
) -> Result<String> {
    let config = IndexingConfig {
        max_file_size_bytes,
        ..Default::default()
    };
    preprocess_rst_with_config(source, current_file, repo_root, &config)
}

/// Preprocess RST text using full indexing configuration (size caps and
/// discovery exclusions) and capability-scoped file opens.
pub(crate) fn preprocess_rst_with_config(
    source: &str,
    current_file: &Path,
    repo_root: &Path,
    config: &IndexingConfig,
) -> Result<String> {
    let canonical_repo_root = repo_root
        .canonicalize()
        .with_context(|| format!("failed to canonicalize repo root: {}", repo_root.display()))?;
    let root_dir = Dir::open_ambient_dir(&canonical_repo_root, ambient_authority())
        .with_context(|| format!("failed to open repo root: {}", repo_root.display()))?;
    let policy = IncludePolicy::new(canonical_repo_root.clone(), config)?;

    let current_rel = relative_to_root(current_file, repo_root, &canonical_repo_root)
        .unwrap_or_else(|| PathBuf::from(current_file.file_name().unwrap_or_default()));
    let mut stack = vec![current_rel.clone()];
    let mut expansion_cache = HashMap::new();
    let mut context = IncludeResolutionContext {
        canonical_repo_root: &canonical_repo_root,
        root_dir: &root_dir,
        policy: &policy,
        stack: &mut stack,
        expansion_cache: &mut expansion_cache,
        expansion_cache_bytes: 0,
        output_budget: include_output_budget(config.max_file_size_bytes),
        max_file_size_bytes: config.max_file_size_bytes,
    };

    let (expanded, _guard_dependent) =
        resolve_includes_recursive(source, &current_rel, 0, context.output_budget, &mut context)?;

    let with_toctree = normalize_toctree_blocks(&expanded);
    let normalized = normalize_roles(&with_toctree);
    Ok(match normalized {
        Cow::Owned(s) => s,
        Cow::Borrowed(_) => match with_toctree {
            Cow::Owned(s) => s,
            Cow::Borrowed(_) => expanded,
        },
    })
}

fn relative_to_root(path: &Path, raw_root: &Path, canonical_root: &Path) -> Option<PathBuf> {
    if let Ok(canonical) = path.canonicalize()
        && let Ok(rel) = canonical.strip_prefix(canonical_root)
    {
        return normalize_relative_include_path(rel);
    }
    if let Ok(rel) = path.strip_prefix(canonical_root) {
        return normalize_relative_include_path(rel);
    }
    if let Ok(rel) = path.strip_prefix(raw_root) {
        return normalize_relative_include_path(rel);
    }
    if !path.is_absolute() {
        return normalize_relative_include_path(path);
    }
    None
}

fn include_output_budget(max_file_size_bytes: u64) -> usize {
    max_file_size_bytes
        .saturating_mul(INCLUDE_OUTPUT_BUDGET_MULTIPLIER)
        .min(usize::MAX as u64) as usize
}

fn include_re() -> &'static Regex {
    static INCLUDE_RE: OnceLock<Regex> = OnceLock::new();
    INCLUDE_RE.get_or_init(|| {
        Regex::new(r"(?m)^[ \t]*\.\.[ \t]+include::[ \t]+([^\r\n]+?)[ \t]*\r?(?:\n|$)").unwrap()
    })
}

fn role_re() -> &'static Regex {
    static ROLE_RE: OnceLock<Regex> = OnceLock::new();
    ROLE_RE.get_or_init(|| Regex::new(r":([A-Za-z0-9_:.+-]+):`([^`]+)`").unwrap())
}

fn toctree_entry_re() -> &'static Regex {
    static TOCTREE_ENTRY_RE: OnceLock<Regex> = OnceLock::new();
    TOCTREE_ENTRY_RE.get_or_init(|| Regex::new(r"^(.+?)\s*<([^>]+)>$").unwrap())
}

struct IncludeResolutionContext<'a> {
    canonical_repo_root: &'a Path,
    root_dir: &'a Dir,
    policy: &'a IncludePolicy,
    stack: &'a mut Vec<PathBuf>,
    /// Keyed by `(canonical_rel_path, depth_key)` where `depth_key` is `None`
    /// when expansion is independent of depth and `Some(depth)` when truncated
    /// by `MAX_INCLUDE_DEPTH` at that depth.
    expansion_cache: &'a mut HashMap<(PathBuf, Option<usize>), Arc<str>>,
    expansion_cache_bytes: usize,
    output_budget: usize,
    max_file_size_bytes: u64,
}

#[derive(Default, Clone, Copy)]
struct GuardState {
    cycle_dependent: bool,
    depth_truncated: bool,
}

/// Expand includes in `text`, returning the expansion plus whether any include
/// beneath it was suppressed by a cycle or depth guard.
fn resolve_includes_recursive(
    text: &str,
    current_rel: &Path,
    depth: usize,
    output_budget: usize,
    context: &mut IncludeResolutionContext<'_>,
) -> Result<(String, GuardState)> {
    let mut remaining_output_bytes = output_budget;
    let mut guards = GuardState::default();

    if depth >= MAX_INCLUDE_DEPTH {
        let mut output = String::new();
        append_with_budget(&mut output, text, &mut remaining_output_bytes);
        guards.depth_truncated = include_re().is_match(text);
        return Ok((output, guards));
    }

    let mut output = String::with_capacity(text.len().min(remaining_output_bytes));
    let mut last_end = 0usize;

    for captures in include_re().captures_iter(text) {
        if remaining_output_bytes == 0 {
            break;
        }

        let full_match = captures
            .get(0)
            .expect("include regex always has full match");
        append_with_budget(
            &mut output,
            &text[last_end..full_match.start()],
            &mut remaining_output_bytes,
        );

        if remaining_output_bytes == 0 {
            break;
        }

        let raw_ref = captures
            .get(1)
            .expect("include regex always has path capture")
            .as_str();
        let include_ref = strip_wrapping_quotes(raw_ref.trim());

        let replacement = match resolve_include_rel_path(include_ref, current_rel) {
            Some(include_rel) => {
                // Canonicalize inside the root first: missing targets and
                // symlinks escaping the repository must never probe ignore files.
                let Some(cache_key) = canonical_rel_key(&include_rel, context.canonical_repo_root)
                else {
                    append_with_budget(
                        &mut output,
                        full_match.as_str(),
                        &mut remaining_output_bytes,
                    );
                    last_end = full_match.end();
                    continue;
                };

                let excluded = context.policy.is_excluded(&include_rel)?
                    || (cache_key != include_rel && context.policy.is_excluded(&cache_key)?);
                if excluded {
                    None
                } else if context.stack.iter().any(|entry| entry == &cache_key) {
                    guards.cycle_dependent = true;
                    None
                } else if let Some(cached) = context
                    .expansion_cache
                    .get(&(cache_key.clone(), None))
                    .or_else(|| {
                        context
                            .expansion_cache
                            .get(&(cache_key.clone(), Some(depth + 1)))
                    })
                {
                    if context
                        .expansion_cache
                        .contains_key(&(cache_key.clone(), Some(depth + 1)))
                        && !context
                            .expansion_cache
                            .contains_key(&(cache_key.clone(), None))
                    {
                        guards.depth_truncated = true;
                    }
                    Some(Arc::clone(cached))
                } else {
                    match read_include_file(
                        context.root_dir,
                        &cache_key,
                        context.max_file_size_bytes,
                    )? {
                        Some(include_text) => {
                            let key_owned = cache_key.clone();
                            context.stack.push(key_owned.clone());
                            let (resolved, include_guards) = resolve_includes_recursive(
                                &include_text,
                                &key_owned,
                                depth + 1,
                                context.output_budget,
                                context,
                            )?;
                            context.stack.pop();
                            guards.cycle_dependent |= include_guards.cycle_dependent;
                            guards.depth_truncated |= include_guards.depth_truncated;
                            let resolved: Arc<str> = Arc::from(resolved);
                            if !include_guards.cycle_dependent
                                && context.expansion_cache_bytes.saturating_add(resolved.len())
                                    <= MAX_EXPANSION_CACHE_BYTES
                            {
                                let depth_key = include_guards.depth_truncated.then_some(depth + 1);
                                context.expansion_cache_bytes += resolved.len();
                                context
                                    .expansion_cache
                                    .insert((key_owned, depth_key), Arc::clone(&resolved));
                            }
                            Some(resolved)
                        }
                        None => None,
                    }
                }
            }
            None => None,
        };

        let text = replacement.as_deref().unwrap_or(full_match.as_str());
        append_with_budget(&mut output, text, &mut remaining_output_bytes);
        if replacement.is_some() && full_match.as_str().ends_with('\n') && !text.ends_with('\n') {
            append_with_budget(&mut output, "\n", &mut remaining_output_bytes);
        }
        last_end = full_match.end();
    }

    append_with_budget(&mut output, &text[last_end..], &mut remaining_output_bytes);
    Ok((output, guards))
}

fn canonical_rel_key(relative: &Path, canonical_repo_root: &Path) -> Option<PathBuf> {
    let canonical = canonical_repo_root.join(relative).canonicalize().ok()?;
    let rel = canonical.strip_prefix(canonical_repo_root).ok()?;
    normalize_relative_include_path(rel)
}

fn read_include_file(
    root_dir: &Dir,
    relative: &Path,
    max_file_size_bytes: u64,
) -> Result<Option<String>> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use cap_std::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NONBLOCK);
    }

    let file = match root_dir.open_with(relative, &opts) {
        Ok(file) => file,
        Err(err)
            if matches!(
                err.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::PermissionDenied
            ) =>
        {
            return Ok(None);
        }
        Err(_) => return Ok(None),
    };

    let metadata = match file.metadata() {
        Ok(meta) => meta,
        Err(_) => return Ok(None),
    };
    if !metadata.is_file() {
        return Ok(None);
    }

    let mut bytes = Vec::new();
    file.take(max_file_size_bytes.saturating_add(1))
        .read_to_end(&mut bytes)
        .with_context(|| format!("failed to read include: {}", relative.display()))?;

    if bytes.len() as u64 > max_file_size_bytes {
        return Ok(None);
    }

    Ok(Some(String::from_utf8_lossy(&bytes).into_owned()))
}

fn append_with_budget(output: &mut String, text: &str, remaining: &mut usize) {
    if *remaining == 0 || text.is_empty() {
        return;
    }
    let byte_count = text.len().min(*remaining);
    let end = text.floor_char_boundary(byte_count);
    output.push_str(&text[..end]);
    if end < text.len() {
        // Budget exhausted (including when a multi-byte char cannot fit);
        // stop appending so later document text is not stitched onto a truncated prefix.
        *remaining = 0;
    } else {
        *remaining -= end;
    }
}

fn resolve_include_rel_path(include_ref: &str, current_rel: &Path) -> Option<PathBuf> {
    if include_ref.is_empty() {
        return None;
    }
    let candidate = if include_ref.starts_with('/') {
        PathBuf::from(include_ref.trim_start_matches('/'))
    } else {
        current_rel
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .map_or_else(
                || PathBuf::from(include_ref),
                |parent| parent.join(include_ref),
            )
    };
    let normalized = normalize_relative_include_path(&candidate)?;
    if normalized.as_os_str().is_empty() {
        return None;
    }
    Some(normalized)
}

fn normalize_roles(text: &str) -> Cow<'_, str> {
    if !text.contains(":`") {
        return Cow::Borrowed(text);
    }
    role_re().replace_all(text, |caps: &regex::Captures<'_>| {
        let role = caps.get(1).map(|m| m.as_str()).unwrap_or("").trim();
        let body = caps.get(2).map(|m| m.as_str()).unwrap_or("").trim();
        normalize_role(role, body)
    })
}

fn normalize_toctree_blocks(text: &str) -> Cow<'_, str> {
    if !text.contains(".. toctree::") {
        return Cow::Borrowed(text);
    }

    let lines: Vec<&str> = text.split('\n').collect();
    if lines.is_empty() {
        return Cow::Borrowed(text);
    }

    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut i = 0usize;

    while i < lines.len() {
        let Some(base_indent) = toctree_indent(lines[i]) else {
            out.push(lines[i].to_string());
            i += 1;
            continue;
        };

        let mut j = i + 1;
        let mut options: Vec<(String, Option<String>)> = Vec::new();
        let mut entries: Vec<(String, String)> = Vec::new();

        while j < lines.len() {
            let line = lines[j];
            if line.trim().is_empty() {
                j += 1;
                continue;
            }

            let indent = leading_indent(line);
            if indent <= base_indent {
                break;
            }

            let trimmed = line.trim();
            if let Some((key, value)) = parse_toctree_option(trimmed) {
                options.push((key, value));
            } else if let Some((label, target)) = parse_toctree_entry(trimmed) {
                entries.push((label, target));
            }

            j += 1;
        }

        if options.is_empty() && entries.is_empty() {
            for original in &lines[i..j] {
                out.push((*original).to_string());
            }
        } else {
            out.push("[directive type=toctree]".to_string());
            for (key, value) in options {
                if let Some(value) = value {
                    out.push(format!(
                        "[directive_option key={key} value={}]",
                        normalize_inline_whitespace(&value)
                    ));
                } else {
                    out.push(format!("[directive_option key={key} value=true]"));
                }
            }

            for (label, target) in entries {
                out.push(format!(
                    "[link type=doc target={}] {}",
                    normalize_inline_whitespace(&target),
                    normalize_inline_whitespace(&label)
                ));
            }
        }

        i = j;
    }

    Cow::Owned(out.join("\n"))
}

fn toctree_indent(line: &str) -> Option<usize> {
    let trimmed = line.trim_start_matches([' ', '\t']);
    if !trimmed.starts_with(".. toctree::") {
        return None;
    }
    Some(line.len() - trimmed.len())
}

fn leading_indent(line: &str) -> usize {
    line.len() - line.trim_start_matches([' ', '\t']).len()
}

fn parse_toctree_option(trimmed: &str) -> Option<(String, Option<String>)> {
    if !trimmed.starts_with(':') {
        return None;
    }

    let rest = &trimmed[1..];
    let (key, value) = rest.split_once(':')?;
    let key = key.trim();
    if key.is_empty() {
        return None;
    }

    let value = value.trim();
    if value.is_empty() {
        Some((key.to_string(), None))
    } else {
        Some((key.to_string(), Some(value.to_string())))
    }
}

fn parse_toctree_entry(trimmed: &str) -> Option<(String, String)> {
    if trimmed.is_empty() || trimmed.starts_with(':') || trimmed.starts_with(".. ") {
        return None;
    }

    if let Some(caps) = toctree_entry_re().captures(trimmed) {
        let label = caps.get(1).map(|m| m.as_str()).unwrap_or("").trim();
        let target = caps.get(2).map(|m| m.as_str()).unwrap_or("").trim();
        if target.is_empty() {
            return None;
        }
        let label = if label.is_empty() { target } else { label };
        return Some((label.to_string(), target.to_string()));
    }

    Some((trimmed.to_string(), trimmed.to_string()))
}

fn normalize_role(role: &str, body: &str) -> String {
    let role_lower = role.to_ascii_lowercase();
    if role_lower == "doc" || role_lower == "ref" {
        let (label, target) = if let Some((label, target)) = parse_role_target(body) {
            (
                normalize_inline_whitespace(&label),
                normalize_inline_whitespace(&target),
            )
        } else {
            let value = normalize_inline_whitespace(body);
            (value.clone(), value)
        };

        return format!("[link type={role_lower} target={target}] {label}");
    }

    normalize_role_body(body)
}

fn normalize_role_body(body: &str) -> String {
    if let Some((label, target)) = parse_role_target(body) {
        let label = normalize_inline_whitespace(&label);
        let target = normalize_inline_whitespace(&target);
        if label == target {
            label
        } else {
            format!("{label} ({target})")
        }
    } else {
        normalize_inline_whitespace(body)
    }
}

fn normalize_inline_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn parse_role_target(body: &str) -> Option<(String, String)> {
    if !body.ends_with('>') {
        return None;
    }

    let start = body.rfind('<')?;
    if start == 0 {
        return None;
    }

    let label = body[..start].trim();
    let target = body[start + 1..body.len() - 1].trim();
    if target.is_empty() {
        return None;
    }

    if label.is_empty() {
        Some((target.to_string(), target.to_string()))
    } else {
        Some((label.to_string(), target.to_string()))
    }
}

fn strip_wrapping_quotes(input: &str) -> &str {
    let bytes = input.as_bytes();
    if bytes.len() >= 2 {
        let first = bytes[0];
        let last = bytes[bytes.len() - 1];
        if (first == b'"' && last == b'"') || (first == b'\'' && last == b'\'') {
            return &input[1..input.len() - 1];
        }
    }
    input
}

#[cfg(test)]
mod tests {
    use super::{preprocess_rst, preprocess_rst_with_limit};
    use std::fs;
    use std::path::Path;

    #[test]
    fn preprocess_inlines_relative_include() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        fs::create_dir_all(root.join("sub")).unwrap();
        fs::write(root.join("sub/part.rst"), "Included content\n").unwrap();

        let source_path = root.join("guide.rst");
        let source = "Title\n=====\n\n.. include:: sub/part.rst\n";
        let processed = preprocess_rst(source, &source_path, root).unwrap();

        assert!(processed.contains("Included content"));
        assert!(!processed.contains(".. include:: sub/part.rst"));
    }

    #[test]
    fn preprocess_inlines_root_relative_include() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        fs::create_dir_all(root.join("docs/includes")).unwrap();
        fs::write(
            root.join("docs/includes/common.rst.inc"),
            "Common snippet\n",
        )
        .unwrap();

        let source_path = root.join("docs/guide.rst");
        let source = ".. include:: /docs/includes/common.rst.inc\n";
        let processed = preprocess_rst(source, &source_path, root).unwrap();

        assert!(processed.contains("Common snippet"));
    }

    #[test]
    fn preprocess_bounds_dag_fanout_output() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let source_path = root.join("root.rst");
        let levels = ["a", "b", "c", "d", "e", "f", "g", "h"];
        for (index, level) in levels.iter().enumerate() {
            let content = match levels.get(index + 1) {
                Some(next) => format!(".. include:: {next}.rst\n").repeat(3),
                None => "leaf content\n".to_string(),
            };
            fs::write(root.join(format!("{level}.rst")), content).unwrap();
        }

        let source = ".. include:: a.rst\n".repeat(3);
        fs::write(&source_path, &source).unwrap();
        let processed = preprocess_rst_with_limit(&source, &source_path, root, 64).unwrap();

        assert!(processed.len() <= 256);
        assert!(processed.contains("leaf content"));
    }

    #[test]
    fn preprocess_skips_oversized_include() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let source_path = root.join("root.rst");
        let include_path = root.join("large.rst");
        let source = "before\n.. include:: large.rst\nafter\n";

        fs::write(&include_path, "x".repeat(33)).unwrap();
        let processed = preprocess_rst_with_limit(source, &source_path, root, 32).unwrap();

        assert!(processed.contains("before"));
        assert!(processed.contains(".. include:: large.rst"));
        assert!(processed.contains("after"));
        assert!(!processed.contains(&"x".repeat(33)));
    }

    /// Write the root.rst <-> child.rst cycle under `root` and expand it.
    ///
    /// Bodies are deliberately distinct from the directive text: asserting
    /// `contains("root")` would be satisfied by `.. include:: root.rst` even
    /// if nothing had been expanded.
    fn expand_include_cycle(root: &Path) -> String {
        let source_path = root.join("root.rst");
        let child_path = root.join("child.rst");

        fs::write(&child_path, "CHILD-BODY\n.. include:: root.rst\n").unwrap();
        let source = "ROOT-BODY\n.. include:: child.rst\n";
        fs::write(&source_path, source).unwrap();
        preprocess_rst_with_limit(source, &source_path, root, 128).unwrap()
    }

    /// The cycle edge back to root.rst stays literal and each body is expanded
    /// exactly once.
    ///
    /// An uncanonical stack seed fails to match the canonical entry pushed
    /// beneath it, so root.rst is expanded a second time at depth 2 and
    /// `.. include:: child.rst` survives as the literal instead. The
    /// discriminating checks are the exact expansion and the ROOT-BODY count,
    /// which reaches 2; CHILD-BODY stays at 1 in both states and is asserted
    /// as the negative half, pinning that the child body is not duplicated.
    fn assert_cycle_terminated(processed: &str) {
        assert_eq!(
            processed, "ROOT-BODY\nCHILD-BODY\n.. include:: root.rst\n",
            "cycle should terminate at the first repeat of root.rst"
        );
        assert_eq!(processed.matches("ROOT-BODY").count(), 1);
        assert_eq!(processed.matches("CHILD-BODY").count(), 1);
        assert_eq!(processed.matches(".. include::").count(), 1);
    }

    /// Diamond with a back-edge (#205): `b` and `c` include `d`, and `d`
    /// includes `b`. The cached expansion of a file on the cycle stack must not
    /// be replayed for branches whose ancestors differ, so swapping the two
    /// directives in the parent must yield the same content (the branch texts
    /// swap position, but no branch may lose or gain bodies).
    #[test]
    fn preprocess_include_expansion_is_independent_of_directive_order() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();

        fs::write(
            root.join("b.rst"),
            "B-BODY-UNIQUE-TOKEN\n.. include:: d.rst\n",
        )
        .unwrap();
        fs::write(root.join("c.rst"), "C-BODY\n.. include:: d.rst\n").unwrap();
        fs::write(root.join("d.rst"), "D-BODY\n.. include:: b.rst\n").unwrap();

        let source_path = root.join("a.rst");
        let b_first = "A-BODY\n.. include:: b.rst\n.. include:: c.rst\n";
        let c_first = "A-BODY\n.. include:: c.rst\n.. include:: b.rst\n";

        let expanded_b_first =
            preprocess_rst_with_limit(b_first, &source_path, root, 1024).unwrap();
        let expanded_c_first =
            preprocess_rst_with_limit(c_first, &source_path, root, 1024).unwrap();

        for expanded in [&expanded_b_first, &expanded_c_first] {
            assert_eq!(
                expanded.matches("B-BODY-UNIQUE-TOKEN").count(),
                2,
                "b's body must stay searchable through both branches"
            );
            assert!(expanded.contains("C-BODY"));
            assert!(expanded.contains("D-BODY"));
        }

        // The two runs inline the same material, only in swapped directive
        // order; the issue made them differ in which bodies were inlined at
        // all (86 vs 99 bytes).
        let mut lines_b_first: Vec<&str> = expanded_b_first.lines().collect();
        lines_b_first.sort_unstable();
        let mut lines_c_first: Vec<&str> = expanded_c_first.lines().collect();
        lines_c_first.sort_unstable();
        assert_eq!(lines_b_first, lines_c_first);
        assert_eq!(expanded_b_first.len(), expanded_c_first.len());
    }

    #[test]
    fn preprocess_terminates_on_include_cycle() {
        let temp = tempfile::tempdir().unwrap();
        assert_cycle_terminated(&expand_include_cycle(temp.path()));
    }

    /// Whether this catches a non-canonical stack seed depends on the path it
    /// is given, so it cannot be folded into the test above: under a `TMPDIR`
    /// that is already canonical the seed compares equal anyway and the bug
    /// does not reproduce. macOS has the symlink by luck (`/var` ->
    /// `/private/var`), Linux does not, so reaching the fixture through an
    /// explicit symlink is what makes the regression reproducible on both.
    #[cfg(unix)]
    #[test]
    fn preprocess_terminates_on_include_cycle_under_a_symlinked_root() {
        let temp = tempfile::tempdir().unwrap();
        let real_root = temp.path().canonicalize().unwrap();
        let files = real_root.join("files");
        fs::create_dir(&files).unwrap();

        let root = real_root.join("link");
        std::os::unix::fs::symlink(&files, &root).unwrap();
        assert_ne!(
            root,
            root.canonicalize().unwrap(),
            "fixture must be reached through a path that is not its own canonical form"
        );

        assert_cycle_terminated(&expand_include_cycle(&root));
    }

    #[test]
    fn preprocess_normalizes_sphinx_roles() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let source_path = root.join("guide.rst");
        let source = "See :doc:`Routing </routing>` and :ref:`parameters <config-parameters>`.";
        let processed = preprocess_rst(source, &source_path, root).unwrap();

        assert!(processed.contains("[link type=doc target=/routing] Routing"));
        assert!(processed.contains("[link type=ref target=config-parameters] parameters"));
        assert!(!processed.contains(":doc:`"));
        assert!(!processed.contains(":ref:`"));
    }

    #[test]
    fn preprocess_normalizes_multiline_roles() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let source_path = root.join("guide.rst");
        let source = "See :doc:`Config component\n</components/config>` for details.";
        let processed = preprocess_rst(source, &source_path, root).unwrap();

        assert!(processed.contains("[link type=doc target=/components/config] Config component"));
    }

    #[test]
    fn preprocess_normalizes_role_without_custom_label() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let source_path = root.join("guide.rst");
        let source = "See :doc:`/components/config` for details.";
        let processed = preprocess_rst(source, &source_path, root).unwrap();

        assert!(processed.contains("[link type=doc target=/components/config] /components/config"));
    }

    #[test]
    fn preprocess_normalizes_toctree_directive() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let source_path = root.join("guide.rst");
        let source = r#".. toctree::
   :maxdepth: 2
   :caption: Components

   /components/config
   Routing </routing>
"#;

        let processed = preprocess_rst(source, &source_path, root).unwrap();

        assert!(processed.contains("[directive type=toctree]"));
        assert!(processed.contains("[directive_option key=maxdepth value=2]"));
        assert!(processed.contains("[directive_option key=caption value=Components]"));
        assert!(processed.contains("[link type=doc target=/components/config] /components/config"));
        assert!(processed.contains("[link type=doc target=/routing] Routing"));
        assert!(!processed.contains(".. toctree::"));
    }

    #[test]
    fn preprocess_blocks_gitignored_and_veraignored_includes() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        fs::write(root.join(".gitignore"), ".env\nsecrets/\n").unwrap();
        fs::write(root.join(".env"), "API_KEY=super-secret\n").unwrap();
        fs::create_dir_all(root.join("secrets")).unwrap();
        fs::write(root.join("secrets/key.rst"), "SECRET-TOKEN\n").unwrap();
        fs::create_dir_all(root.join("docs")).unwrap();
        fs::write(root.join("docs/allowed.rst.inc"), "ALLOWED-FRAGMENT\n").unwrap();

        let source_path = root.join("docs/guide.rst");
        let source =
            ".. include:: ../.env\n.. include:: /secrets/key.rst\n.. include:: allowed.rst.inc\n";
        let processed = preprocess_rst(source, &source_path, root).unwrap();

        assert!(!processed.contains("super-secret"));
        assert!(!processed.contains("SECRET-TOKEN"));
        assert!(processed.contains("ALLOWED-FRAGMENT"));
    }

    #[test]
    fn preprocess_skips_directory_include_targets() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        fs::create_dir_all(root.join("subdir")).unwrap();
        let source_path = root.join("guide.rst");
        let source = "Before\n.. include:: subdir\nAfter\n";
        let processed = preprocess_rst(source, &source_path, root).unwrap();

        assert!(processed.contains("Before"));
        assert!(processed.contains(".. include:: subdir"));
        assert!(processed.contains("After"));
    }

    #[test]
    fn preprocess_does_not_cache_depth_truncated_subtrees() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        // Build a chain of depth 15 -> shared.rst -> leaf.rst.
        // At depth 15, shared.rst includes leaf.rst at depth 16 (MAX_INCLUDE_DEPTH),
        // which cannot expand leaf.rst's inner include. A subsequent shallow include
        // of shared.rst must still expand inner.rst instead of replaying a truncated cache.
        for i in 0..14 {
            fs::write(
                root.join(format!("c{i}.rst")),
                format!(".. include:: c{}.rst\n", i + 1),
            )
            .unwrap();
        }
        fs::write(root.join("c14.rst"), ".. include:: shared.rst\n").unwrap();
        fs::write(root.join("shared.rst"), ".. include:: leaf.rst\n").unwrap();
        fs::write(root.join("leaf.rst"), ".. include:: inner.rst\n").unwrap();
        fs::write(root.join("inner.rst"), "INNER-LEAF-EXPANDED\n").unwrap();

        let source_path = root.join("root.rst");
        let source = ".. include:: c0.rst\n.. include:: shared.rst\n";
        let processed = preprocess_rst(source, &source_path, root).unwrap();

        assert!(
            processed.contains("INNER-LEAF-EXPANDED"),
            "shallow branch must expand inner.rst instead of replaying depth-truncated cache: {processed}"
        );
    }

    #[test]
    fn preprocess_utf8_budget_truncation_does_not_stitch_later_text() {
        let mut out = String::new();
        let mut remaining = 3usize;
        super::append_with_budget(&mut out, "a😀", &mut remaining);
        assert_eq!(out, "a");
        assert_eq!(remaining, 0);
        super::append_with_budget(&mut out, "zz", &mut remaining);
        assert_eq!(out, "a");
    }

    #[test]
    fn preprocess_include_regex_does_not_match_across_newlines() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        fs::write(root.join("part.rst"), "SHOULD-NOT-INLINE\n").unwrap();
        let source_path = root.join("guide.rst");
        let source = "..\n\ninclude:: part.rst\n.. include::\n   part.rst\n";
        let processed = preprocess_rst(source, &source_path, root).unwrap();

        assert!(!processed.contains("SHOULD-NOT-INLINE"));
    }
}
