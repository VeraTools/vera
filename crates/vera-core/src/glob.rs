//! Iterative, linear-memory glob matching for `--path` filters.
//!
//! Supports `*` (within a path segment, matching any non-`/` bytes), `**/`
//! (zero or more path segments), trailing `**` (any remaining path), and a
//! bare-directory prefix fallback for wildcard-free patterns (e.g. `app/src`
//! matches `app/src/foo.ts`).
//!
//! Implemented as an iterative Thompson NFA simulation using `O(|pattern|)`
//! scratch space and zero recursion, avoiding stack overflow and quadratic
//! memory allocations on long or adversarial patterns.

use std::borrow::Cow;

/// Maximum normalized pattern length accepted by the matcher.
const MAX_GLOB_PATTERN_BYTES: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GlobToken {
    /// Standalone trailing `**` — accepts any remaining bytes.
    AnyTail,
    /// `**/` — matches zero or more `/`-terminated path segments.
    AnyDirs,
    /// `*` — matches zero or more non-`/` bytes.
    SegmentStar,
    /// Exact literal byte.
    Literal(u8),
}

/// Normalize path separators (`\` -> `/`) without allocating on Unix paths.
pub(crate) fn normalize_slashes(value: &str) -> Cow<'_, str> {
    if value.contains('\\') {
        Cow::Owned(value.replace('\\', "/"))
    } else {
        Cow::Borrowed(value)
    }
}

fn normalize_pattern(pattern: &str) -> Cow<'_, str> {
    match normalize_slashes(pattern) {
        Cow::Borrowed(s) => Cow::Borrowed(s.strip_prefix("./").unwrap_or(s).trim_end_matches('/')),
        Cow::Owned(s) => {
            let trimmed = s.strip_prefix("./").unwrap_or(&s).trim_end_matches('/');
            if trimmed.len() == s.len() {
                Cow::Owned(s)
            } else {
                Cow::Owned(trimmed.to_string())
            }
        }
    }
}

fn normalize_path(path: &str) -> Cow<'_, str> {
    match normalize_slashes(path) {
        Cow::Borrowed(s) => Cow::Borrowed(s.strip_prefix("./").unwrap_or(s)),
        Cow::Owned(s) => {
            let trimmed = s.strip_prefix("./").unwrap_or(&s);
            if trimmed.len() == s.len() {
                Cow::Owned(s)
            } else {
                Cow::Owned(trimmed.to_string())
            }
        }
    }
}

/// Compiled glob pattern with reusable NFA scratch buffers.
pub(crate) struct CompiledGlob {
    normalized: Vec<u8>,
    tokens: Vec<GlobToken>,
    has_wildcard: bool,
    too_long: bool,
}

impl CompiledGlob {
    pub(crate) fn new(pattern: &str) -> Self {
        let norm = normalize_pattern(pattern);
        Self::from_raw_bytes(norm.as_bytes())
    }

    fn from_raw_bytes(bytes: &[u8]) -> Self {
        if bytes.len() > MAX_GLOB_PATTERN_BYTES {
            return Self {
                normalized: Vec::new(),
                tokens: Vec::new(),
                has_wildcard: false,
                too_long: true,
            };
        }

        let mut tokens = Vec::with_capacity(bytes.len());
        let mut p = 0usize;
        let mut has_wildcard = false;
        while p < bytes.len() {
            if &bytes[p..] == b"**" {
                tokens.push(GlobToken::AnyTail);
                has_wildcard = true;
                break;
            }
            if bytes[p..].starts_with(b"**/") {
                // Collapse redundant consecutive `**/` tokens.
                if tokens.last() != Some(&GlobToken::AnyDirs) {
                    tokens.push(GlobToken::AnyDirs);
                }
                has_wildcard = true;
                p += 3;
                continue;
            }
            if bytes[p] == b'*' {
                if tokens.last() != Some(&GlobToken::SegmentStar) {
                    tokens.push(GlobToken::SegmentStar);
                }
                has_wildcard = true;
                p += 1;
                continue;
            }
            tokens.push(GlobToken::Literal(bytes[p]));
            p += 1;
        }

        Self {
            normalized: bytes.to_vec(),
            tokens,
            has_wildcard,
            too_long: false,
        }
    }

    pub(crate) fn matches_with_scratch(&self, path: &str, scratch: &mut GlobScratch) -> bool {
        if self.too_long {
            return false;
        }
        let norm = normalize_path(path);
        let text = norm.as_bytes();
        self.matches_normalized_bytes(text, scratch)
    }

    fn matches_normalized_bytes(&self, text: &[u8], scratch: &mut GlobScratch) -> bool {
        if self.too_long {
            return false;
        }
        if self.run_nfa(text, scratch, false) {
            return true;
        }
        // Directory-prefix fallback: a bare pattern with no wildcards (e.g.
        // `app/src`) matches any file beneath that directory (`app/src/foo.ts`).
        !self.has_wildcard
            && !self.normalized.is_empty()
            && text.starts_with(&self.normalized)
            && text.get(self.normalized.len()) == Some(&b'/')
    }

    /// True if this pattern strictly matches any proper directory ancestor of `path`.
    pub(crate) fn matches_dir_prefix_with_scratch(
        &self,
        path: &str,
        scratch: &mut GlobScratch,
    ) -> bool {
        if self.too_long {
            return false;
        }
        let norm = normalize_path(path);
        self.run_nfa(norm.as_bytes(), scratch, true)
    }

    /// Run Thompson NFA simulation over `text`.
    ///
    /// When `stop_at_dir_boundary` is `true`, returns `true` iff any proper
    /// directory prefix `text[..end]` (where `end > 0 && text[end] == b'/'`)
    /// is accepted. When `false`, returns `true` iff the full `text` is accepted.
    fn run_nfa(&self, text: &[u8], scratch: &mut GlobScratch, stop_at_dir_boundary: bool) -> bool {
        let m = self.tokens.len();
        scratch.reset(m);
        scratch.curr[0] = true;

        if close_epsilons(&self.tokens, &mut scratch.curr) {
            if !stop_at_dir_boundary {
                return true;
            }
            // Trailing `**` matches any non-empty directory prefix if `text` contains a `/` after index 0.
            return text.iter().skip(1).any(|&b| b == b'/');
        }

        for (idx, &byte) in text.iter().enumerate() {
            if stop_at_dir_boundary && idx > 0 && byte == b'/' && scratch.curr[m] {
                return true;
            }

            scratch.next.fill(false);
            scratch.next_in_dir.fill(false);

            let mut any_active = false;
            for i in 0..m {
                if scratch.curr[i] {
                    match self.tokens[i] {
                        GlobToken::AnyTail => {
                            if !stop_at_dir_boundary {
                                return true;
                            }
                            if text[idx..].contains(&b'/') && idx > 0 {
                                return true;
                            }
                            // Stay active until a `/` is seen.
                            scratch.next[i] = true;
                            any_active = true;
                        }
                        GlobToken::AnyDirs => {
                            if byte == b'/' {
                                scratch.next[i] = true;
                            } else {
                                scratch.next_in_dir[i] = true;
                            }
                            any_active = true;
                        }
                        GlobToken::SegmentStar => {
                            if byte != b'/' {
                                scratch.next[i] = true;
                                any_active = true;
                            }
                        }
                        GlobToken::Literal(expected) => {
                            if byte == expected {
                                scratch.next[i + 1] = true;
                                any_active = true;
                            }
                        }
                    }
                }
                if scratch.in_dir[i] {
                    if byte == b'/' {
                        scratch.next[i] = true;
                    } else {
                        scratch.next_in_dir[i] = true;
                    }
                    any_active = true;
                }
            }

            if !any_active {
                return false;
            }

            std::mem::swap(&mut scratch.curr, &mut scratch.next);
            std::mem::swap(&mut scratch.in_dir, &mut scratch.next_in_dir);

            if close_epsilons(&self.tokens, &mut scratch.curr) && !stop_at_dir_boundary {
                return true;
            }
        }

        !stop_at_dir_boundary && scratch.curr[m]
    }
}

/// Propagate zero-width transitions (`AnyDirs`, `SegmentStar`). Returns `true`
/// if `AnyTail` (`**` at pattern end) is reached.
fn close_epsilons(tokens: &[GlobToken], states: &mut [bool]) -> bool {
    for (i, token) in tokens.iter().enumerate() {
        if !states[i] {
            continue;
        }
        match token {
            GlobToken::AnyTail => return true,
            GlobToken::AnyDirs | GlobToken::SegmentStar => {
                states[i + 1] = true;
            }
            GlobToken::Literal(_) => {}
        }
    }
    false
}

/// Reusable `O(|pattern|)` scratch space for [`CompiledGlob`].
#[derive(Default)]
pub(crate) struct GlobScratch {
    curr: Vec<bool>,
    next: Vec<bool>,
    in_dir: Vec<bool>,
    next_in_dir: Vec<bool>,
}

impl GlobScratch {
    fn reset(&mut self, token_count: usize) {
        let len = token_count + 1;
        if self.curr.len() < len {
            self.curr.resize(len, false);
            self.next.resize(len, false);
            self.in_dir.resize(token_count, false);
            self.next_in_dir.resize(token_count, false);
        }
        self.curr[..len].fill(false);
        self.in_dir[..token_count].fill(false);
    }
}

/// Match a single path against a single glob pattern.
pub(crate) fn glob_matches(pattern: &str, path: &str) -> bool {
    let compiled = CompiledGlob::new(pattern);
    let mut scratch = GlobScratch::default();
    compiled.matches_with_scratch(path, &mut scratch)
}

#[cfg(test)]
pub(crate) fn matches_raw_bytes(pattern: &[u8], text: &[u8]) -> bool {
    let compiled = CompiledGlob::from_raw_bytes(pattern);
    let mut scratch = GlobScratch::default();
    compiled.run_nfa(text, &mut scratch, false)
}

/// Bulk glob resolution reusing compiled patterns and one scratch buffer across
/// all `distinct_paths` (OR semantics across `patterns`).
pub(crate) fn bulk_glob_allowed(patterns: &[String], distinct_paths: &[String]) -> Vec<bool> {
    if patterns.is_empty() || distinct_paths.is_empty() {
        return vec![false; distinct_paths.len()];
    }
    let compiled: Vec<CompiledGlob> = patterns.iter().map(|p| CompiledGlob::new(p)).collect();
    let mut out = vec![false; distinct_paths.len()];
    let mut scratch = GlobScratch::default();

    for (idx, path) in distinct_paths.iter().enumerate() {
        let norm = normalize_path(path);
        let bytes = norm.as_bytes();
        if compiled
            .iter()
            .any(|glob| glob.matches_normalized_bytes(bytes, &mut scratch))
        {
            out[idx] = true;
        }
    }
    out
}

/// Detects wildcarded directory patterns that match no files directly but match
/// a proper directory ancestor of at least one path.
pub(crate) fn directory_prefix_near_misses(patterns: &[String], paths: &[String]) -> Vec<String> {
    if patterns.is_empty() || paths.is_empty() {
        return Vec::new();
    }
    let mut scratch = GlobScratch::default();
    patterns
        .iter()
        .filter(|pattern| {
            let compiled = CompiledGlob::new(pattern);
            let mut matched_file = false;
            let mut matched_dir_prefix = false;
            for path in paths {
                if compiled.matches_with_scratch(path, &mut scratch) {
                    matched_file = true;
                    break;
                }
                if !matched_dir_prefix
                    && compiled.matches_dir_prefix_with_scratch(path, &mut scratch)
                {
                    matched_dir_prefix = true;
                }
            }
            !matched_file && matched_dir_prefix
        })
        .cloned()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_literal_and_repeated_wildcards_do_not_overflow_stack() {
        let long_path = format!("{}/file.rs", "a".repeat(2000));
        assert!(glob_matches(&long_path, &long_path));

        let evil_pat = format!("{}z", "**/a/".repeat(40));
        let evil_path = "a/".repeat(60);
        assert!(!glob_matches(&evil_pat, &evil_path));

        let oversized_pat = "a".repeat(MAX_GLOB_PATTERN_BYTES + 1);
        assert!(!glob_matches(&oversized_pat, &oversized_pat));
    }

    #[test]
    fn star_star_slash_respects_segment_boundaries() {
        assert!(glob_matches("**/foo.rs", "foo.rs"));
        assert!(glob_matches("**/foo.rs", "a/b/foo.rs"));
        assert!(!glob_matches("**/foo.rs", "barfoo.rs"));
        assert!(!glob_matches("**/foo.rs", "a/barfoo.rs"));
    }
}
