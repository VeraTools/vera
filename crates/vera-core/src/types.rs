//! Shared types used across Vera's core modules.

use std::collections::HashSet;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

/// Coarse scope filter for retrieval.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SearchScope {
    Source,
    Docs,
    Runtime,
    All,
}

impl std::fmt::Display for SearchScope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let value = match self {
            Self::Source => "source",
            Self::Docs => "docs",
            Self::Runtime => "runtime",
            Self::All => "all",
        };
        write!(f, "{value}")
    }
}

impl std::str::FromStr for SearchScope {
    type Err = ();

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_ascii_lowercase().as_str() {
            "source" => Ok(Self::Source),
            "docs" => Ok(Self::Docs),
            "runtime" => Ok(Self::Runtime),
            "all" => Ok(Self::All),
            _ => Err(()),
        }
    }
}

/// Filters that can be applied to search results.
///
/// All filters are optional. When set, they restrict results to only those
/// matching all specified criteria (AND semantics). Multiple path patterns
/// use OR semantics within the path filter.
#[derive(Debug, Clone, Default)]
pub struct SearchFilters {
    /// Filter by programming language (case-insensitive match).
    pub language: Option<String>,
    /// Filter by file path glob patterns (e.g., `src/**/*.rs`). Patterns use
    /// OR semantics.
    pub path_glob: Vec<String>,
    /// Restrict results to an exact set of repository-relative file paths.
    pub exact_paths: Option<Arc<HashSet<String>>>,
    /// Filter by symbol type (case-insensitive match).
    pub symbol_type: Option<String>,
    /// Coarse corpus scope filter.
    pub scope: Option<SearchScope>,
    /// Whether generated/minified files are allowed through filtering.
    ///
    /// `None` means "do not apply a generated-code filter". CLI and MCP
    /// commands set this explicitly so user-facing searches default to
    /// source-first behavior without changing internal callers.
    pub include_generated: Option<bool>,
}

impl SearchFilters {
    /// Returns true if no effective filters are active.
    ///
    /// `(scope: None | Some(All), include_generated: None | Some(true))` allows
    /// every `ContentClass` and is therefore a no-op filter.
    pub fn is_empty(&self) -> bool {
        let scope_active = matches!(
            self.scope,
            Some(SearchScope::Source | SearchScope::Docs | SearchScope::Runtime)
        );
        let generated_excluded = self.include_generated == Some(false);
        self.language.is_none()
            && self.path_glob.is_empty()
            && self.exact_paths.is_none()
            && self.symbol_type.is_none()
            && !scope_active
            && !generated_excluded
    }

    /// Returns true when the only active filter is `include_generated == Some(false)`.
    pub(crate) fn only_excludes_generated(&self) -> bool {
        let scope_active = matches!(
            self.scope,
            Some(SearchScope::Source | SearchScope::Docs | SearchScope::Runtime)
        );
        self.include_generated == Some(false)
            && !scope_active
            && self.language.is_none()
            && self.path_glob.is_empty()
            && self.exact_paths.is_none()
            && self.symbol_type.is_none()
    }

    /// Check whether a file-level candidate matches active language/path filters.
    pub fn matches_file(&self, file_path: &str, language: Language) -> bool {
        if let Some(ref lang) = self.language
            && !language.to_string().eq_ignore_ascii_case(lang)
        {
            return false;
        }

        if !self.path_glob.is_empty()
            && !self
                .path_glob
                .iter()
                .any(|pattern| glob_matches(pattern, file_path))
        {
            return false;
        }

        if let Some(ref exact_paths) = self.exact_paths {
            // Git-scope paths are `/`-normalized; indexed paths may use `\`
            // on Windows.
            if !exact_paths.contains(file_path.replace('\\', "/").as_str()) {
                return false;
            }
        }

        true
    }

    /// Check whether a symbol matches the active symbol-type filter.
    pub fn matches_symbol_type(&self, symbol_type: Option<SymbolType>) -> bool {
        if let Some(ref requested) = self.symbol_type {
            match symbol_type {
                Some(symbol_type) => {
                    if symbol_type.to_string().eq_ignore_ascii_case(requested) {
                        return true;
                    }
                    // Treat function/method as equivalent for user-facing filtering.
                    if requested.eq_ignore_ascii_case("function") {
                        return symbol_type == SymbolType::Method;
                    }
                    if requested.eq_ignore_ascii_case("method") {
                        return symbol_type == SymbolType::Function;
                    }
                    false
                }
                None => false,
            }
        } else {
            true
        }
    }

    /// Which of the active `--path` patterns match none of `files`.
    ///
    /// A pattern that matches nothing is indistinguishable in the output from a
    /// query that genuinely has no results, and the two want different fixes.
    /// Exposed so the CLI can say which pattern was the empty one rather than
    /// guessing, and pure so it can be tested without an index.
    pub fn path_patterns_matching_nothing<'a>(&'a self, files: &[impl AsRef<str>]) -> Vec<&'a str> {
        if files.is_empty() {
            return Vec::new();
        }
        self.path_glob
            .iter()
            .filter(|pattern| {
                !files
                    .iter()
                    .any(|path| glob_matches(pattern, path.as_ref()))
            })
            .map(String::as_str)
            .collect()
    }

    /// Check whether a search result matches all active filters.
    pub fn matches(&self, result: &SearchResult) -> bool {
        if !self.matches_file(&result.file_path, result.language) {
            return false;
        }

        if !self.matches_symbol_type(result.symbol_type) {
            return false;
        }

        let mut class = None;
        let mut content_class = || {
            *class.get_or_insert_with(|| {
                crate::corpus::classify_content(&result.file_path, result.language, &result.content)
            })
        };

        if let Some(scope) = self.scope
            && !crate::corpus::matches_scope(
                content_class(),
                scope,
                self.include_generated.unwrap_or(true),
            )
        {
            return false;
        }

        !(self.include_generated == Some(false)
            && matches!(content_class(), crate::corpus::ContentClass::Generated))
    }
}

/// Simple glob matching supporting `*` (any segment) and `**` (any path).
///
/// Supports common patterns: `*.rs`, `src/**/*.ts`, `**/test_*`.
/// Does not support character classes or brace expansion.
pub(crate) fn glob_matches(pattern: &str, path: &str) -> bool {
    // Normalize separators.
    let pattern = pattern.replace('\\', "/");
    let path = path.replace('\\', "/");

    // Normalize a leading `./` on both sides and a trailing `/` on the
    // pattern, so `./app/src` and `app/src/` behave like `app/src`.
    let pattern = pattern
        .strip_prefix("./")
        .unwrap_or(&pattern)
        .trim_end_matches('/');
    let path = path.strip_prefix("./").unwrap_or(&path);

    let mut matcher = GlobMatcher::new(pattern.as_bytes(), path.as_bytes());
    if matcher.matches(0, 0) {
        return true;
    }

    // Directory-prefix fallback: a bare pattern with no wildcards (e.g.
    // `app/src`) should match any file beneath that directory
    // (`app/src/foo.ts`), i.e. behave like `app/src/**`. Kept out of the
    // recursive matcher so wildcards like `*` retain single-segment semantics.
    //
    // Only `*`/`**` are wildcards in this matcher; `?` and `[` are literal
    // characters (e.g. Next.js dynamic-route dirs like `app/[slug]`), so they
    // must stay eligible for the fallback.
    if !pattern.is_empty() && !pattern.contains('*') {
        return path.starts_with(pattern) && path.as_bytes().get(pattern.len()) == Some(&b'/');
    }

    false
}

/// Detects the near-miss behind wildcarded directory patterns (#215): the
/// subset of `patterns` that selects none of `paths` as files, yet fully
/// matches a proper directory ancestor of at least one of them under strict
/// glob semantics. Callers can use this to explain empty results, because
/// appending `/**` would select the files beneath those directories.
///
/// Example: `crates/*/src` matches no file directly, but it matches the
/// directory `crates/vera-core/src`, so `crates/*/src/**` matches everything
/// beneath it.
pub fn directory_prefix_near_misses(patterns: &[String], paths: &[String]) -> Vec<String> {
    patterns
        .iter()
        .filter(|pattern| {
            !paths.iter().any(|path| glob_matches(pattern, path))
                && paths
                    .iter()
                    .any(|path| glob_matches_as_dir_prefix(pattern, path))
        })
        .cloned()
        .collect()
}

/// The `/**` spelling to suggest for an unmatched pattern, if one makes sense.
///
/// Only patterns that look like a directory prefix get one. Appending `/**` to
/// anything else produces a suggestion that cannot match: `*.rs/**` and
/// `Makefile*/**` both ask for files beneath a directory of that name, and
/// `src/**/` already ends in `**` once the trailing separator is normalized.
///
/// Separate from `path_filter_hint` so the classification can be tested
/// without an index behind it.
pub fn directory_pattern_suggestion(pattern: &str) -> Option<String> {
    let trimmed = pattern.trim_end_matches(['/', '\\']);
    let last_segment = trimmed.rsplit(['/', '\\']).next().unwrap_or(trimmed);

    let looks_like_a_directory_prefix = trimmed.contains('*')
        && !trimmed.ends_with("**")
        // A literal directory name: no extension, and not itself a glob.
        && !last_segment.contains('.')
        && !last_segment.contains('*');

    looks_like_a_directory_prefix.then(|| format!("`{trimmed}/**`"))
}

/// True when `pattern` fully matches a proper directory ancestor of `path`
/// under the strict glob matcher, i.e. treating the pattern as a directory
/// filter covers this path.
fn glob_matches_as_dir_prefix(pattern: &str, path: &str) -> bool {
    // Same normalization as `glob_matches`.
    let pattern = pattern.replace('\\', "/");
    let pattern = pattern
        .strip_prefix("./")
        .unwrap_or(&pattern)
        .trim_end_matches('/');
    let path = path.replace('\\', "/");
    let path = path.strip_prefix("./").unwrap_or(&path);

    // Each `/` marks a directory boundary whose left side is an ancestor.
    // `/` is ASCII, so it can never occur inside a multi-byte UTF-8 sequence.
    for (end, _) in path.match_indices('/') {
        if end == 0 {
            continue;
        }
        let mut matcher = GlobMatcher::new(pattern.as_bytes(), &path.as_bytes()[..end]);
        if matcher.matches(0, 0) {
            return true;
        }
    }
    false
}

/// Bulk glob resolution reusing a single matcher instance per pattern.
///
/// Tests `distinct_paths` against `patterns` (OR semantics) with one
/// `BulkGlobMatcher` reused across all paths. This avoids 10-20k
/// allocations per filtered query and preserves the memoized failing-states
/// mechanism across the loop, per the mission bulk-resolution convention.
pub(crate) fn bulk_glob_allowed(patterns: &[String], distinct_paths: &[String]) -> Vec<bool> {
    if patterns.is_empty() || distinct_paths.is_empty() {
        return vec![false; distinct_paths.len()];
    }
    // Normalize patterns once (same rules as `glob_matches`).
    let norm_patterns: Vec<Vec<u8>> = patterns
        .iter()
        .map(|p| {
            let n = p.replace('\\', "/");
            let n = n
                .strip_prefix("./")
                .unwrap_or(&n)
                .trim_end_matches('/')
                .to_string();
            n.into_bytes()
        })
        .collect();
    // Normalize paths once.
    let norm_paths: Vec<Vec<u8>> = distinct_paths
        .iter()
        .map(|p| {
            let n = p.replace('\\', "/");
            let n = n.strip_prefix("./").unwrap_or(&n).to_string();
            n.into_bytes()
        })
        .collect();
    let mut out = vec![false; distinct_paths.len()];
    let mut matcher = BulkGlobMatcher::new();
    for (idx, path_bytes) in norm_paths.iter().enumerate() {
        for pat_bytes in &norm_patterns {
            if bulk_glob_matches(&mut matcher, pat_bytes, path_bytes) {
                out[idx] = true;
                break;
            }
            // Bare-directory fallback (no wildcards): `app/src` matches `app/src/**`.
            if !pat_bytes.contains(&b'*')
                && !pat_bytes.is_empty()
                && path_bytes.starts_with(pat_bytes.as_slice())
                && path_bytes.get(pat_bytes.len()) == Some(&b'/')
            {
                out[idx] = true;
                break;
            }
        }
    }
    out
}

fn bulk_glob_matches(matcher: &mut BulkGlobMatcher, pattern: &[u8], text: &[u8]) -> bool {
    matcher.matches(pattern, text)
}

/// Reusable glob matcher that reuses its `dead` allocation across many texts
/// for the same pattern family. One instance serves an entire distinct-path
/// table (10-20k entries) without per-path allocation.
struct BulkGlobMatcher {
    dead: Vec<bool>,
}

impl BulkGlobMatcher {
    fn new() -> Self {
        Self { dead: Vec::new() }
    }

    fn matches(&mut self, pattern: &[u8], text: &[u8]) -> bool {
        let needed = (pattern.len() + 1) * (text.len() + 1);
        if self.dead.len() != needed {
            self.dead.resize(needed, false);
        }
        self.dead.fill(false);
        self.matches_inner(pattern, text, 0, 0)
    }

    fn offset(&self, text_len: usize, p: usize, t: usize) -> usize {
        (text_len + 1) * p + t
    }

    fn matches_inner(&mut self, pattern: &[u8], text: &[u8], p: usize, t: usize) -> bool {
        let cell = self.offset(text.len(), p, t);
        if self.dead[cell] {
            return false;
        }
        let matched = self.advance(pattern, text, p, t);
        if !matched {
            self.dead[cell] = true;
        }
        matched
    }

    fn advance(&mut self, pattern: &[u8], text: &[u8], p: usize, t: usize) -> bool {
        if pattern[p..] == *b"**" {
            return true;
        }
        if pattern[p..].starts_with(b"**/") {
            let rest = p + 3;
            if self.matches_inner(pattern, text, rest, t) {
                return true;
            }
            for (i, byte) in text.iter().enumerate().skip(t) {
                if *byte == b'/' && self.matches_inner(pattern, text, rest, i + 1) {
                    return true;
                }
            }
            return false;
        }
        if p == pattern.len() && t == text.len() {
            return true;
        }
        if p == pattern.len() {
            return false;
        }
        if pattern[p] == b'*' {
            let rest = p + 1;
            if self.matches_inner(pattern, text, rest, t) {
                return true;
            }
            for (i, byte) in text.iter().enumerate().skip(t) {
                if *byte == b'/' {
                    break;
                }
                if self.matches_inner(pattern, text, rest, i + 1) {
                    return true;
                }
            }
            return false;
        }
        t < text.len() && pattern[p] == text[t] && self.matches_inner(pattern, text, p + 1, t + 1)
    }
}

/// Recursive glob matcher over byte suffixes with memoized failed states.
///
/// States are addressed by absolute (pattern offset, text offset): every
/// recursive step consumes a prefix of both inputs, so suffix pairs identify
/// states uniquely. Matching plain bytes is semantically identical to matching
/// chars over UTF-8 strings: a non-boundary offset always starts on a
/// continuation byte (0x80..=0xBF), which no valid UTF-8 string begins with,
/// so attempts at those offsets fail on their first compared byte, and `/`
/// never appears inside a multi-byte sequence.
///
/// Failed states are memoized in `dead`, collapsing backtracking across
/// repeated `**/` groups from exponential to polynomial (#214). Successful
/// states need no entries: the first hit unwinds the whole search.
struct GlobMatcher<'a> {
    pattern: &'a [u8],
    text: &'a [u8],
    /// `dead[(text.len() + 1) * p + t]` records that state (p, t) fails.
    dead: Vec<bool>,
}

impl<'a> GlobMatcher<'a> {
    fn new(pattern: &'a [u8], text: &'a [u8]) -> Self {
        Self {
            pattern,
            text,
            // Cheap fresh table per call: the matcher runs once per candidate
            // file, so a process-global cache would buy nothing.
            dead: vec![false; (pattern.len() + 1) * (text.len() + 1)],
        }
    }

    fn offset(&self, p: usize, t: usize) -> usize {
        (self.text.len() + 1) * p + t
    }

    /// Match `pattern[p..]` against `text[t..]`, consulting and updating the
    /// failure memo.
    fn matches(&mut self, p: usize, t: usize) -> bool {
        let cell = self.offset(p, t);
        if self.dead[cell] {
            return false;
        }
        let matched = self.advance(p, t);
        if !matched {
            self.dead[cell] = true;
        }
        matched
    }

    fn advance(&mut self, p: usize, t: usize) -> bool {
        let pattern = self.pattern;
        let text = self.text;

        // Handle standalone `**` — matches everything (any path, any depth).
        if pattern[p..] == *b"**" {
            return true;
        }

        // Handle `**` patterns (match any path segments).
        if pattern[p..].starts_with(b"**/") {
            // `**/X` matches X at any depth.
            let rest = p + 3;
            if self.matches(rest, t) {
                return true;
            }
            for (i, byte) in text.iter().enumerate().skip(t) {
                if *byte == b'/' && self.matches(rest, i + 1) {
                    return true;
                }
            }
            return false;
        }

        if p == pattern.len() && t == text.len() {
            return true;
        }
        if p == pattern.len() {
            return false;
        }

        // Handle `*` within a segment (matches anything except `/`).
        if pattern[p] == b'*' {
            let rest = p + 1;
            if self.matches(rest, t) {
                return true;
            }
            for (i, byte) in text.iter().enumerate().skip(t) {
                if *byte == b'/' {
                    break;
                }
                if self.matches(rest, i + 1) {
                    return true;
                }
            }
            return false;
        }

        // Match literal characters.
        t < text.len() && pattern[p] == text[t] && self.matches(p + 1, t + 1)
    }
}

/// Compose the display form of a symbol name, appending ` (part N)` when needed.
///
/// This is the single source of truth for part suffix formation. Identity logic
/// never decomposes a name; display always recomposes via this helper.
pub fn display_symbol_name(bare: &str, part_index: Option<u32>) -> String {
    match part_index {
        Some(idx) => format!("{bare} (part {idx})"),
        None => bare.to_string(),
    }
}

/// A chunk of source code extracted from a parsed file.
///
/// This is the fundamental unit that gets indexed, embedded, and retrieved.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Chunk {
    /// Unique identifier for this chunk.
    pub id: String,
    /// Repository-relative file path.
    pub file_path: String,
    /// 1-based start line in the source file.
    pub line_start: u32,
    /// 1-based end line in the source file (inclusive).
    pub line_end: u32,
    /// The actual source code content of this chunk.
    pub content: String,
    /// Detected programming language.
    pub language: Language,
    /// Type of symbol this chunk represents (if any).
    pub symbol_type: Option<SymbolType>,
    /// Name of the symbol (if applicable).
    pub symbol_name: Option<String>,
    /// 1-based part index for split symbols, `None` for unsplit symbols and gap chunks.
    pub part_index: Option<u32>,
}

impl Chunk {
    /// Display name including part suffix when applicable.
    pub fn display_name(&self) -> Option<String> {
        self.symbol_name
            .as_deref()
            .map(|bare| display_symbol_name(bare, self.part_index))
    }

    /// Convert the chunk into a search result with the given relevance score.
    pub(crate) fn into_search_result(self, score: f64) -> SearchResult {
        SearchResult {
            file_path: self.file_path,
            line_start: self.line_start,
            line_end: self.line_end,
            content: self.content,
            language: self.language,
            score,
            symbol_name: self.symbol_name,
            symbol_type: self.symbol_type,
            part_index: self.part_index,
        }
    }
}

/// Programming language of a source file or chunk.
///
/// `Serialize`/`Deserialize` are implemented in terms of `Display`/`FromStr`
/// rather than derived, so the JSON wire name is always the same string
/// `--lang` accepts. A derived `rename_all` lowercases the Rust variant name,
/// which silently diverges for any variant not named after its own wire name.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Language {
    Rust,
    TypeScript,
    JavaScript,
    Python,
    Go,
    Java,
    C,
    Cpp,
    Ruby,
    Swift,
    Kotlin,
    Scala,
    Zig,
    Lua,
    Bash,
    CSharp,
    Php,
    Haskell,
    Elixir,
    Dart,
    Sql,
    Hcl,
    Protobuf,
    /// Structural / config / web formats (Tier 1B).
    Html,
    Css,
    Scss,
    Vue,
    GraphQl,
    CMake,
    Dockerfile,
    Xml,
    /// Tier 2A code languages.
    ObjectiveC,
    Perl,
    Julia,
    Nix,
    OCaml,
    Groovy,
    Clojure,
    CommonLisp,
    Erlang,
    FSharp,
    Fortran,
    PowerShell,
    R,
    /// Tier 2A code languages batch 2.
    Matlab,
    DLang,
    Fish,
    Zsh,
    Luau,
    Scheme,
    Racket,
    Elm,
    Glsl,
    Hlsl,
    /// Tier 2B structural/config/frontend/doc languages.
    Svelte,
    Astro,
    Makefile,
    Ini,
    Nginx,
    Prisma,
    Rst,
    /// Data / config formats (Tier 0 — no tree-sitter grammar).
    Toml,
    Yaml,
    Json,
    Markdown,
    /// Fallback for unrecognized file types (Tier 0).
    Unknown,
}

impl Language {
    /// Detect language from a full filename (for extensionless files like Dockerfile, CMakeLists.txt, Makefile).
    pub fn from_filename(name: &str) -> Option<Self> {
        let lower = name.to_ascii_lowercase();
        if lower.ends_with(".rst.inc") {
            return Some(Self::Rst);
        }

        match lower.as_str() {
            "dockerfile" => Some(Self::Dockerfile),
            "cmakelists.txt" => Some(Self::CMake),
            "makefile" | "gnumakefile" => Some(Self::Makefile),
            "nginx.conf" => Some(Self::Nginx),
            _ => None,
        }
    }

    /// Detect language from a file extension.
    pub fn from_extension(ext: &str) -> Self {
        match ext.to_lowercase().as_str() {
            "rs" => Self::Rust,
            "ts" | "tsx" => Self::TypeScript,
            "js" | "jsx" | "mjs" | "cjs" => Self::JavaScript,
            "py" | "pyi" => Self::Python,
            "go" => Self::Go,
            "java" => Self::Java,
            "c" | "h" => Self::C,
            "cpp" | "cc" | "cxx" | "hpp" | "hxx" | "hh" => Self::Cpp,
            "rb" => Self::Ruby,
            "swift" => Self::Swift,
            "kt" | "kts" => Self::Kotlin,
            "scala" | "sc" => Self::Scala,
            "zig" => Self::Zig,
            "lua" => Self::Lua,
            "sh" | "bash" => Self::Bash,
            "cs" => Self::CSharp,
            "php" => Self::Php,
            "hs" => Self::Haskell,
            "ex" | "exs" => Self::Elixir,
            "dart" => Self::Dart,
            "sql" => Self::Sql,
            "tf" | "hcl" => Self::Hcl,
            "proto" => Self::Protobuf,
            "html" | "htm" => Self::Html,
            "css" => Self::Css,
            "scss" => Self::Scss,
            "vue" => Self::Vue,
            "graphql" | "gql" => Self::GraphQl,
            "cmake" => Self::CMake,
            "xml" | "xsl" | "xsd" | "svg" => Self::Xml,
            "m" | "mm" => Self::ObjectiveC,
            "pl" | "pm" => Self::Perl,
            "jl" => Self::Julia,
            "nix" => Self::Nix,
            "ml" | "mli" => Self::OCaml,
            "groovy" => Self::Groovy,
            "clj" | "cljs" | "cljc" => Self::Clojure,
            "lisp" | "cl" | "lsp" => Self::CommonLisp,
            "erl" | "hrl" => Self::Erlang,
            "fs" | "fsi" | "fsx" => Self::FSharp,
            "f" | "f90" | "f95" => Self::Fortran,
            "ps1" | "psm1" => Self::PowerShell,
            "r" => Self::R,
            "mlx" => Self::Matlab,
            "d" | "di" => Self::DLang,
            "fish" => Self::Fish,
            "zsh" => Self::Zsh,
            "luau" => Self::Luau,
            "scm" | "ss" => Self::Scheme,
            "rkt" => Self::Racket,
            "elm" => Self::Elm,
            "glsl" | "vert" | "frag" | "geom" | "comp" | "tesc" | "tese" => Self::Glsl,
            "hlsl" | "hlsli" | "fx" => Self::Hlsl,
            "svelte" => Self::Svelte,
            "astro" => Self::Astro,
            "ini" | "cfg" | "conf" => Self::Ini,
            "nginx" => Self::Nginx,
            "prisma" => Self::Prisma,
            "rst" => Self::Rst,
            "toml" => Self::Toml,
            "yaml" | "yml" => Self::Yaml,
            "json" => Self::Json,
            "md" | "markdown" => Self::Markdown,
            _ => Self::Unknown,
        }
    }

    /// Whether this language is best indexed as a whole-file document chunk.
    ///
    /// Config and prose formats tend to answer queries about the file as a
    /// whole ("Cargo.toml workspace configuration"), where splitting into
    /// small windows loses the strongest lexical/path signal.
    pub fn prefers_file_chunking(self) -> bool {
        matches!(
            self,
            Self::Toml
                | Self::Yaml
                | Self::Json
                | Self::Markdown
                | Self::Ini
                | Self::Nginx
                | Self::Makefile
                | Self::Dockerfile
                | Self::CMake
        )
    }

    /// Whether this language is primarily document/config oriented.
    pub fn is_document_like(self) -> bool {
        matches!(
            self,
            Self::Toml
                | Self::Yaml
                | Self::Json
                | Self::Markdown
                | Self::Ini
                | Self::Nginx
                | Self::Makefile
                | Self::Dockerfile
                | Self::CMake
                | Self::Rst
        )
    }
}

impl std::fmt::Display for Language {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = match self {
            Self::Rust => "rust",
            Self::TypeScript => "typescript",
            Self::JavaScript => "javascript",
            Self::Python => "python",
            Self::Go => "go",
            Self::Java => "java",
            Self::C => "c",
            Self::Cpp => "cpp",
            Self::Ruby => "ruby",
            Self::Swift => "swift",
            Self::Kotlin => "kotlin",
            Self::Scala => "scala",
            Self::Zig => "zig",
            Self::Lua => "lua",
            Self::Bash => "bash",
            Self::CSharp => "csharp",
            Self::Php => "php",
            Self::Haskell => "haskell",
            Self::Elixir => "elixir",
            Self::Dart => "dart",
            Self::Sql => "sql",
            Self::Hcl => "hcl",
            Self::Protobuf => "protobuf",
            Self::Html => "html",
            Self::Css => "css",
            Self::Scss => "scss",
            Self::Vue => "vue",
            Self::GraphQl => "graphql",
            Self::CMake => "cmake",
            Self::Dockerfile => "dockerfile",
            Self::Xml => "xml",
            Self::ObjectiveC => "objectivec",
            Self::Perl => "perl",
            Self::Julia => "julia",
            Self::Nix => "nix",
            Self::OCaml => "ocaml",
            Self::Groovy => "groovy",
            Self::Clojure => "clojure",
            Self::CommonLisp => "commonlisp",
            Self::Erlang => "erlang",
            Self::FSharp => "fsharp",
            Self::Fortran => "fortran",
            Self::PowerShell => "powershell",
            Self::R => "r",
            Self::Matlab => "matlab",
            Self::DLang => "d",
            Self::Fish => "fish",
            Self::Zsh => "zsh",
            Self::Luau => "luau",
            Self::Scheme => "scheme",
            Self::Racket => "racket",
            Self::Elm => "elm",
            Self::Glsl => "glsl",
            Self::Hlsl => "hlsl",
            Self::Svelte => "svelte",
            Self::Astro => "astro",
            Self::Makefile => "makefile",
            Self::Ini => "ini",
            Self::Nginx => "nginx",
            Self::Prisma => "prisma",
            Self::Rst => "rst",
            Self::Toml => "toml",
            Self::Yaml => "yaml",
            Self::Json => "json",
            Self::Markdown => "markdown",
            Self::Unknown => "unknown",
        };
        write!(f, "{name}")
    }
}

impl std::str::FromStr for Language {
    type Err = ();

    /// Parse a language string (as produced by `Display`) back into the enum.
    /// Returns `Language::Unknown` on unrecognized input (via `Err(())`).
    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s {
            "rust" => Ok(Self::Rust),
            "typescript" => Ok(Self::TypeScript),
            "javascript" => Ok(Self::JavaScript),
            "python" => Ok(Self::Python),
            "go" => Ok(Self::Go),
            "java" => Ok(Self::Java),
            "c" => Ok(Self::C),
            "cpp" => Ok(Self::Cpp),
            "ruby" => Ok(Self::Ruby),
            "swift" => Ok(Self::Swift),
            "kotlin" => Ok(Self::Kotlin),
            "scala" => Ok(Self::Scala),
            "zig" => Ok(Self::Zig),
            "lua" => Ok(Self::Lua),
            "bash" => Ok(Self::Bash),
            "csharp" => Ok(Self::CSharp),
            "php" => Ok(Self::Php),
            "haskell" => Ok(Self::Haskell),
            "elixir" => Ok(Self::Elixir),
            "dart" => Ok(Self::Dart),
            "sql" => Ok(Self::Sql),
            "hcl" => Ok(Self::Hcl),
            "protobuf" => Ok(Self::Protobuf),
            "html" => Ok(Self::Html),
            "css" => Ok(Self::Css),
            "scss" => Ok(Self::Scss),
            "vue" => Ok(Self::Vue),
            "graphql" => Ok(Self::GraphQl),
            "cmake" => Ok(Self::CMake),
            "dockerfile" => Ok(Self::Dockerfile),
            "xml" => Ok(Self::Xml),
            "objectivec" => Ok(Self::ObjectiveC),
            "perl" => Ok(Self::Perl),
            "julia" => Ok(Self::Julia),
            "nix" => Ok(Self::Nix),
            "ocaml" => Ok(Self::OCaml),
            "groovy" => Ok(Self::Groovy),
            "clojure" => Ok(Self::Clojure),
            "commonlisp" => Ok(Self::CommonLisp),
            "erlang" => Ok(Self::Erlang),
            "fsharp" => Ok(Self::FSharp),
            "fortran" => Ok(Self::Fortran),
            "powershell" => Ok(Self::PowerShell),
            "r" => Ok(Self::R),
            "matlab" => Ok(Self::Matlab),
            "d" => Ok(Self::DLang),
            "fish" => Ok(Self::Fish),
            "zsh" => Ok(Self::Zsh),
            "luau" => Ok(Self::Luau),
            "scheme" => Ok(Self::Scheme),
            "racket" => Ok(Self::Racket),
            "elm" => Ok(Self::Elm),
            "glsl" => Ok(Self::Glsl),
            "hlsl" => Ok(Self::Hlsl),
            "svelte" => Ok(Self::Svelte),
            "astro" => Ok(Self::Astro),
            "makefile" => Ok(Self::Makefile),
            "ini" => Ok(Self::Ini),
            "nginx" => Ok(Self::Nginx),
            "prisma" => Ok(Self::Prisma),
            "rst" => Ok(Self::Rst),
            "toml" => Ok(Self::Toml),
            "yaml" => Ok(Self::Yaml),
            "json" => Ok(Self::Json),
            "markdown" => Ok(Self::Markdown),
            "unknown" => Ok(Self::Unknown),
            _ => Err(()),
        }
    }
}

impl Serialize for Language {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for Language {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let name = String::deserialize(deserializer)?;
        let language = if name == "dlang" {
            Ok(Self::DLang)
        } else {
            name.parse()
        };
        language.map_err(|()| {
            serde::de::Error::invalid_value(
                serde::de::Unexpected::Str(&name),
                &"a language name accepted by --lang",
            )
        })
    }
}

/// Type of symbol extracted from source code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SymbolType {
    Function,
    Method,
    Class,
    Struct,
    Enum,
    Trait,
    Interface,
    TypeAlias,
    Constant,
    Variable,
    Module,
    /// A fallback chunk not aligned to a specific symbol.
    Block,
}

impl std::fmt::Display for SymbolType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = match self {
            Self::Function => "function",
            Self::Method => "method",
            Self::Class => "class",
            Self::Struct => "struct",
            Self::Enum => "enum",
            Self::Trait => "trait",
            Self::Interface => "interface",
            Self::TypeAlias => "type_alias",
            Self::Constant => "constant",
            Self::Variable => "variable",
            Self::Module => "module",
            Self::Block => "block",
        };
        write!(f, "{name}")
    }
}

/// A search result returned by the retrieval pipeline ("context capsule").
///
/// Every field is always present in JSON serialization for schema consistency.
/// `symbol_name` and `symbol_type` serialize as `null` when not applicable
/// (e.g., for fallback/block chunks that don't correspond to a named symbol).
/// `part_index` is `null` for unsplit symbols and a 1-based `u32` for split parts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    /// Repository-relative file path.
    pub file_path: String,
    /// 1-based start line.
    pub line_start: u32,
    /// 1-based end line (inclusive).
    pub line_end: u32,
    /// The code content of this result (complete symbol body, not truncated).
    pub content: String,
    /// Programming language.
    pub language: Language,
    /// Pipeline-specific ranking value, which may be rank-normalized.
    /// Returned ordering is authoritative. Scores are not probabilities and
    /// are not comparable across queries.
    pub score: f64,
    /// Symbol name (`null` if the result doesn't correspond to a named symbol).
    pub symbol_name: Option<String>,
    /// Symbol type (`null` if the result doesn't correspond to a typed symbol).
    pub symbol_type: Option<SymbolType>,
    /// 1-based part index for split symbols, `null` for unsplit symbols.
    pub part_index: Option<u32>,
}

impl SearchResult {
    /// Display name including part suffix when applicable.
    pub fn display_name(&self) -> Option<String> {
        self.symbol_name
            .as_deref()
            .map(|bare| display_symbol_name(bare, self.part_index))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_from_extension_rust() {
        assert_eq!(Language::from_extension("rs"), Language::Rust);
    }

    #[test]
    fn language_from_extension_typescript() {
        assert_eq!(Language::from_extension("ts"), Language::TypeScript);
        assert_eq!(Language::from_extension("tsx"), Language::TypeScript);
    }

    #[test]
    fn language_from_extension_python() {
        assert_eq!(Language::from_extension("py"), Language::Python);
        assert_eq!(Language::from_extension("pyi"), Language::Python);
    }

    #[test]
    fn language_from_extension_unknown() {
        assert_eq!(Language::from_extension("xyz"), Language::Unknown);
    }

    #[test]
    fn language_from_extension_case_insensitive() {
        assert_eq!(Language::from_extension("RS"), Language::Rust);
        assert_eq!(Language::from_extension("Py"), Language::Python);
    }

    // ── Tier 1B extension mapping tests ─────────────────────────

    #[test]
    fn language_from_extension_html() {
        assert_eq!(Language::from_extension("html"), Language::Html);
        assert_eq!(Language::from_extension("htm"), Language::Html);
    }

    #[test]
    fn language_from_extension_css() {
        assert_eq!(Language::from_extension("css"), Language::Css);
    }

    #[test]
    fn language_from_extension_scss() {
        assert_eq!(Language::from_extension("scss"), Language::Scss);
    }

    #[test]
    fn language_from_extension_vue() {
        assert_eq!(Language::from_extension("vue"), Language::Vue);
    }

    #[test]
    fn language_from_extension_graphql() {
        assert_eq!(Language::from_extension("graphql"), Language::GraphQl);
        assert_eq!(Language::from_extension("gql"), Language::GraphQl);
    }

    #[test]
    fn language_from_extension_cmake() {
        assert_eq!(Language::from_extension("cmake"), Language::CMake);
    }

    #[test]
    fn language_from_extension_xml() {
        assert_eq!(Language::from_extension("xml"), Language::Xml);
        assert_eq!(Language::from_extension("xsl"), Language::Xml);
        assert_eq!(Language::from_extension("xsd"), Language::Xml);
        assert_eq!(Language::from_extension("svg"), Language::Xml);
    }

    #[test]
    fn language_from_filename_dockerfile() {
        assert_eq!(
            Language::from_filename("Dockerfile"),
            Some(Language::Dockerfile)
        );
        assert_eq!(
            Language::from_filename("dockerfile"),
            Some(Language::Dockerfile)
        );
    }

    #[test]
    fn language_from_filename_cmakelists() {
        assert_eq!(
            Language::from_filename("CMakeLists.txt"),
            Some(Language::CMake)
        );
    }

    #[test]
    fn language_from_filename_unknown() {
        assert_eq!(Language::from_filename("main.rs"), None);
        assert_eq!(Language::from_filename("README.md"), None);
    }

    #[test]
    fn language_display() {
        assert_eq!(Language::Rust.to_string(), "rust");
        assert_eq!(Language::TypeScript.to_string(), "typescript");
        assert_eq!(Language::Unknown.to_string(), "unknown");
    }

    #[test]
    fn language_legacy_dlang_json_alias_preserves_canonical_wire_name() {
        assert_eq!(
            serde_json::from_str::<Language>(r#""dlang""#).unwrap(),
            Language::DLang
        );
        assert_eq!(serde_json::to_string(&Language::DLang).unwrap(), r#""d""#);
        assert!("dlang".parse::<Language>().is_err());
    }

    #[test]
    fn language_display_tier1b() {
        assert_eq!(Language::Html.to_string(), "html");
        assert_eq!(Language::Css.to_string(), "css");
        assert_eq!(Language::Scss.to_string(), "scss");
        assert_eq!(Language::Vue.to_string(), "vue");
        assert_eq!(Language::GraphQl.to_string(), "graphql");
        assert_eq!(Language::CMake.to_string(), "cmake");
        assert_eq!(Language::Dockerfile.to_string(), "dockerfile");
        assert_eq!(Language::Xml.to_string(), "xml");
    }

    // ── Tier 2A extension mapping tests ─────────────────────────

    #[test]
    fn language_from_extension_objectivec() {
        assert_eq!(Language::from_extension("m"), Language::ObjectiveC);
        assert_eq!(Language::from_extension("mm"), Language::ObjectiveC);
    }

    #[test]
    fn language_from_extension_perl() {
        assert_eq!(Language::from_extension("pl"), Language::Perl);
        assert_eq!(Language::from_extension("pm"), Language::Perl);
    }

    #[test]
    fn language_from_extension_julia() {
        assert_eq!(Language::from_extension("jl"), Language::Julia);
    }

    #[test]
    fn language_from_extension_nix() {
        assert_eq!(Language::from_extension("nix"), Language::Nix);
    }

    #[test]
    fn language_from_extension_ocaml() {
        assert_eq!(Language::from_extension("ml"), Language::OCaml);
        assert_eq!(Language::from_extension("mli"), Language::OCaml);
    }

    #[test]
    fn language_from_extension_groovy() {
        assert_eq!(Language::from_extension("groovy"), Language::Groovy);
    }

    #[test]
    fn language_from_extension_clojure() {
        assert_eq!(Language::from_extension("clj"), Language::Clojure);
        assert_eq!(Language::from_extension("cljs"), Language::Clojure);
        assert_eq!(Language::from_extension("cljc"), Language::Clojure);
    }

    #[test]
    fn language_from_extension_commonlisp() {
        assert_eq!(Language::from_extension("lisp"), Language::CommonLisp);
        assert_eq!(Language::from_extension("cl"), Language::CommonLisp);
        assert_eq!(Language::from_extension("lsp"), Language::CommonLisp);
    }

    #[test]
    fn language_from_extension_erlang() {
        assert_eq!(Language::from_extension("erl"), Language::Erlang);
        assert_eq!(Language::from_extension("hrl"), Language::Erlang);
    }

    #[test]
    fn language_from_extension_fsharp() {
        assert_eq!(Language::from_extension("fs"), Language::FSharp);
        assert_eq!(Language::from_extension("fsi"), Language::FSharp);
        assert_eq!(Language::from_extension("fsx"), Language::FSharp);
    }

    #[test]
    fn language_from_extension_fortran() {
        assert_eq!(Language::from_extension("f"), Language::Fortran);
        assert_eq!(Language::from_extension("f90"), Language::Fortran);
        assert_eq!(Language::from_extension("f95"), Language::Fortran);
    }

    #[test]
    fn language_from_extension_powershell() {
        assert_eq!(Language::from_extension("ps1"), Language::PowerShell);
        assert_eq!(Language::from_extension("psm1"), Language::PowerShell);
    }

    #[test]
    fn language_from_extension_r() {
        assert_eq!(Language::from_extension("r"), Language::R);
        assert_eq!(Language::from_extension("R"), Language::R);
    }

    // ── Tier 2A batch 2 extension mapping tests ─────────────────

    #[test]
    fn language_from_extension_matlab() {
        assert_eq!(Language::from_extension("mlx"), Language::Matlab);
    }

    #[test]
    fn language_from_extension_dlang() {
        assert_eq!(Language::from_extension("d"), Language::DLang);
        assert_eq!(Language::from_extension("di"), Language::DLang);
    }

    #[test]
    fn language_from_extension_fish() {
        assert_eq!(Language::from_extension("fish"), Language::Fish);
    }

    #[test]
    fn language_from_extension_zsh() {
        assert_eq!(Language::from_extension("zsh"), Language::Zsh);
    }

    #[test]
    fn language_from_extension_luau() {
        assert_eq!(Language::from_extension("luau"), Language::Luau);
    }

    #[test]
    fn language_from_extension_scheme() {
        assert_eq!(Language::from_extension("scm"), Language::Scheme);
        assert_eq!(Language::from_extension("ss"), Language::Scheme);
    }

    #[test]
    fn language_from_extension_racket() {
        assert_eq!(Language::from_extension("rkt"), Language::Racket);
    }

    #[test]
    fn language_from_extension_elm() {
        assert_eq!(Language::from_extension("elm"), Language::Elm);
    }

    #[test]
    fn language_from_extension_glsl() {
        assert_eq!(Language::from_extension("glsl"), Language::Glsl);
        assert_eq!(Language::from_extension("vert"), Language::Glsl);
        assert_eq!(Language::from_extension("frag"), Language::Glsl);
    }

    #[test]
    fn language_from_extension_hlsl() {
        assert_eq!(Language::from_extension("hlsl"), Language::Hlsl);
        assert_eq!(Language::from_extension("hlsli"), Language::Hlsl);
        assert_eq!(Language::from_extension("fx"), Language::Hlsl);
    }

    #[test]
    fn language_display_tier2a_batch2() {
        assert_eq!(Language::Matlab.to_string(), "matlab");
        assert_eq!(Language::DLang.to_string(), "d");
        assert_eq!(Language::Fish.to_string(), "fish");
        assert_eq!(Language::Zsh.to_string(), "zsh");
        assert_eq!(Language::Luau.to_string(), "luau");
        assert_eq!(Language::Scheme.to_string(), "scheme");
        assert_eq!(Language::Racket.to_string(), "racket");
        assert_eq!(Language::Elm.to_string(), "elm");
        assert_eq!(Language::Glsl.to_string(), "glsl");
        assert_eq!(Language::Hlsl.to_string(), "hlsl");
    }

    // ── Tier 2B extension mapping tests ─────────────────

    #[test]
    fn language_from_extension_svelte() {
        assert_eq!(Language::from_extension("svelte"), Language::Svelte);
    }

    #[test]
    fn language_from_extension_astro() {
        assert_eq!(Language::from_extension("astro"), Language::Astro);
    }

    #[test]
    fn language_from_extension_ini() {
        assert_eq!(Language::from_extension("ini"), Language::Ini);
        assert_eq!(Language::from_extension("cfg"), Language::Ini);
        assert_eq!(Language::from_extension("conf"), Language::Ini);
    }

    #[test]
    fn language_from_extension_nginx() {
        assert_eq!(Language::from_extension("nginx"), Language::Nginx);
    }

    #[test]
    fn language_from_extension_prisma() {
        assert_eq!(Language::from_extension("prisma"), Language::Prisma);
    }

    #[test]
    fn language_from_extension_rst() {
        assert_eq!(Language::from_extension("rst"), Language::Rst);
    }

    #[test]
    fn language_from_filename_makefile() {
        assert_eq!(
            Language::from_filename("Makefile"),
            Some(Language::Makefile)
        );
        assert_eq!(
            Language::from_filename("makefile"),
            Some(Language::Makefile)
        );
        assert_eq!(
            Language::from_filename("GNUmakefile"),
            Some(Language::Makefile)
        );
    }

    #[test]
    fn language_from_filename_nginx_conf() {
        assert_eq!(Language::from_filename("nginx.conf"), Some(Language::Nginx));
    }

    #[test]
    fn language_from_filename_rst_inc() {
        assert_eq!(
            Language::from_filename("choice_translation_domain_disabled.rst.inc"),
            Some(Language::Rst)
        );
    }

    #[test]
    fn language_display_tier2b() {
        assert_eq!(Language::Svelte.to_string(), "svelte");
        assert_eq!(Language::Astro.to_string(), "astro");
        assert_eq!(Language::Makefile.to_string(), "makefile");
        assert_eq!(Language::Ini.to_string(), "ini");
        assert_eq!(Language::Nginx.to_string(), "nginx");
        assert_eq!(Language::Prisma.to_string(), "prisma");
        assert_eq!(Language::Rst.to_string(), "rst");
    }

    #[test]
    fn language_display_tier2a() {
        assert_eq!(Language::ObjectiveC.to_string(), "objectivec");
        assert_eq!(Language::Perl.to_string(), "perl");
        assert_eq!(Language::Julia.to_string(), "julia");
        assert_eq!(Language::Nix.to_string(), "nix");
        assert_eq!(Language::OCaml.to_string(), "ocaml");
        assert_eq!(Language::Groovy.to_string(), "groovy");
        assert_eq!(Language::Clojure.to_string(), "clojure");
        assert_eq!(Language::CommonLisp.to_string(), "commonlisp");
        assert_eq!(Language::Erlang.to_string(), "erlang");
        assert_eq!(Language::FSharp.to_string(), "fsharp");
        assert_eq!(Language::Fortran.to_string(), "fortran");
        assert_eq!(Language::PowerShell.to_string(), "powershell");
        assert_eq!(Language::R.to_string(), "r");
    }

    #[test]
    fn symbol_type_display() {
        assert_eq!(SymbolType::Function.to_string(), "function");
        assert_eq!(SymbolType::Class.to_string(), "class");
        assert_eq!(SymbolType::Block.to_string(), "block");
    }

    #[test]
    fn chunk_serialization_round_trip() {
        let chunk = Chunk {
            id: "test-1".to_string(),
            file_path: "src/main.rs".to_string(),
            line_start: 1,
            line_end: 10,
            content: "fn main() {}".to_string(),
            language: Language::Rust,
            symbol_type: Some(SymbolType::Function),
            symbol_name: Some("main".to_string()),
            part_index: None,
        };
        let json = serde_json::to_string(&chunk).unwrap();
        let deserialized: Chunk = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized.id, "test-1");
        assert_eq!(deserialized.file_path, "src/main.rs");
        assert_eq!(deserialized.language, Language::Rust);
        assert_eq!(deserialized.symbol_name, Some("main".to_string()));
    }

    #[test]
    fn search_result_serialization_includes_null_fields() {
        let result = SearchResult {
            file_path: "lib.rs".to_string(),
            line_start: 5,
            line_end: 20,
            content: "pub fn example() {}".to_string(),
            language: Language::Rust,
            score: 0.95,
            symbol_name: None,
            symbol_type: None,
            part_index: None,
        };
        let json = serde_json::to_string(&result).unwrap();
        // Null fields must be present (not omitted) for schema consistency.
        assert!(json.contains("symbol_name"));
        assert!(json.contains("symbol_type"));
        // Parse and verify they are JSON null.
        let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert!(parsed["symbol_name"].is_null());
        assert!(parsed["symbol_type"].is_null());
    }

    #[test]
    fn search_result_serialization_includes_symbol_fields() {
        let result = SearchResult {
            file_path: "lib.rs".to_string(),
            line_start: 5,
            line_end: 20,
            content: "pub fn example() {}".to_string(),
            language: Language::Rust,
            score: 0.95,
            symbol_name: Some("example".to_string()),
            symbol_type: Some(SymbolType::Function),
            part_index: None,
        };
        let json = serde_json::to_string(&result).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed["symbol_name"], "example");
        assert_eq!(parsed["symbol_type"], "function");
    }

    #[test]
    fn search_result_schema_consistent_with_and_without_symbols() {
        let with_symbols = SearchResult {
            file_path: "a.rs".to_string(),
            line_start: 1,
            line_end: 10,
            content: "fn foo() {}".to_string(),
            language: Language::Rust,
            score: 0.9,
            symbol_name: Some("foo".to_string()),
            symbol_type: Some(SymbolType::Function),
            part_index: None,
        };
        let without_symbols = SearchResult {
            file_path: "b.rs".to_string(),
            line_start: 1,
            line_end: 5,
            content: "// some code".to_string(),
            language: Language::Rust,
            score: 0.5,
            symbol_name: None,
            symbol_type: None,
            part_index: None,
        };

        let json_with: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&with_symbols).unwrap()).unwrap();
        let json_without: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&without_symbols).unwrap()).unwrap();

        // Both must have exactly the same set of keys.
        let keys_with: std::collections::BTreeSet<_> =
            json_with.as_object().unwrap().keys().collect();
        let keys_without: std::collections::BTreeSet<_> =
            json_without.as_object().unwrap().keys().collect();
        assert_eq!(
            keys_with, keys_without,
            "schema must be consistent: same keys regardless of symbol presence"
        );
    }

    // ── SearchFilters tests ─────────────────────────────────────

    fn make_test_result(
        file: &str,
        lang: Language,
        sym_name: Option<&str>,
        sym_type: Option<SymbolType>,
    ) -> SearchResult {
        SearchResult {
            file_path: file.to_string(),
            line_start: 1,
            line_end: 10,
            content: "test content".to_string(),
            language: lang,
            score: 1.0,
            symbol_name: sym_name.map(|s| s.to_string()),
            symbol_type: sym_type,
            part_index: None,
        }
    }

    #[test]
    fn filters_empty_matches_everything() {
        let filters = SearchFilters::default();
        assert!(filters.is_empty());
        let result = make_test_result("src/main.rs", Language::Rust, None, None);
        assert!(filters.matches(&result));
    }

    #[test]
    fn filter_by_language() {
        let filters = SearchFilters {
            language: Some("rust".to_string()),
            ..Default::default()
        };
        let rust_result = make_test_result("a.rs", Language::Rust, None, None);
        let py_result = make_test_result("a.py", Language::Python, None, None);
        assert!(filters.matches(&rust_result));
        assert!(!filters.matches(&py_result));
    }

    #[test]
    fn filter_by_language_case_insensitive() {
        let filters = SearchFilters {
            language: Some("Rust".to_string()),
            ..Default::default()
        };
        let result = make_test_result("a.rs", Language::Rust, None, None);
        assert!(filters.matches(&result));
    }

    #[test]
    fn filter_by_symbol_type() {
        let filters = SearchFilters {
            symbol_type: Some("function".to_string()),
            ..Default::default()
        };
        let func = make_test_result(
            "a.rs",
            Language::Rust,
            Some("foo"),
            Some(SymbolType::Function),
        );
        let cls = make_test_result(
            "a.py",
            Language::Python,
            Some("Bar"),
            Some(SymbolType::Class),
        );
        let method = make_test_result(
            "a.ts",
            Language::TypeScript,
            Some("baz"),
            Some(SymbolType::Method),
        );
        let none_sym = make_test_result("a.rs", Language::Rust, None, None);
        assert!(filters.matches(&func));
        assert!(filters.matches(&method));
        assert!(!filters.matches(&cls));
        assert!(!filters.matches(&none_sym));
    }

    #[test]
    fn filter_by_symbol_type_method_matches_function() {
        let filters = SearchFilters {
            symbol_type: Some("method".to_string()),
            ..Default::default()
        };
        let method = make_test_result(
            "a.ts",
            Language::TypeScript,
            Some("baz"),
            Some(SymbolType::Method),
        );
        let function = make_test_result(
            "a.rs",
            Language::Rust,
            Some("foo"),
            Some(SymbolType::Function),
        );
        let class = make_test_result(
            "a.py",
            Language::Python,
            Some("Bar"),
            Some(SymbolType::Class),
        );
        assert!(filters.matches(&method));
        assert!(filters.matches(&function));
        assert!(!filters.matches(&class));
    }

    #[test]
    fn filter_by_symbol_type_case_insensitive() {
        let filters = SearchFilters {
            symbol_type: Some("Function".to_string()),
            ..Default::default()
        };
        let func = make_test_result(
            "a.rs",
            Language::Rust,
            Some("foo"),
            Some(SymbolType::Function),
        );
        assert!(filters.matches(&func));
    }

    #[test]
    fn filter_by_path_glob_extension() {
        let filters = SearchFilters {
            path_glob: vec!["*.rs".to_string()],
            ..Default::default()
        };
        let rs = make_test_result("main.rs", Language::Rust, None, None);
        let py = make_test_result("main.py", Language::Python, None, None);
        assert!(filters.matches(&rs));
        assert!(!filters.matches(&py));
    }

    #[test]
    fn filter_by_path_glob_directory() {
        let filters = SearchFilters {
            path_glob: vec!["src/**/*.rs".to_string()],
            ..Default::default()
        };
        let in_src = make_test_result("src/lib.rs", Language::Rust, None, None);
        let deep = make_test_result("src/a/b/c.rs", Language::Rust, None, None);
        let outside = make_test_result("tests/test.rs", Language::Rust, None, None);
        assert!(filters.matches(&in_src));
        assert!(filters.matches(&deep));
        assert!(!filters.matches(&outside));
    }

    #[test]
    fn filter_by_path_glob_doublestar_prefix() {
        let filters = SearchFilters {
            path_glob: vec!["**/test_*.py".to_string()],
            ..Default::default()
        };
        let deep = make_test_result("tests/unit/test_auth.py", Language::Python, None, None);
        let top = make_test_result("test_main.py", Language::Python, None, None);
        let no_match = make_test_result("src/auth.py", Language::Python, None, None);
        assert!(filters.matches(&deep));
        assert!(filters.matches(&top));
        assert!(!filters.matches(&no_match));
    }

    #[test]
    fn filter_by_path_glob_matches_any_pattern() {
        let filters = SearchFilters {
            path_glob: vec!["src/**/*.rs".to_string(), "tests/**/*.py".to_string()],
            ..Default::default()
        };
        let rust = make_test_result("src/lib.rs", Language::Rust, None, None);
        let python = make_test_result("tests/unit/test_auth.py", Language::Python, None, None);
        let other = make_test_result("docs/guide.md", Language::Markdown, None, None);
        assert!(filters.matches(&rust));
        assert!(filters.matches(&python));
        assert!(!filters.matches(&other));
    }

    #[test]
    fn filter_combined_lang_and_type() {
        let filters = SearchFilters {
            language: Some("rust".to_string()),
            symbol_type: Some("struct".to_string()),
            ..Default::default()
        };
        let rust_struct = make_test_result(
            "a.rs",
            Language::Rust,
            Some("Foo"),
            Some(SymbolType::Struct),
        );
        let rust_func = make_test_result(
            "b.rs",
            Language::Rust,
            Some("bar"),
            Some(SymbolType::Function),
        );
        let py_class = make_test_result(
            "c.py",
            Language::Python,
            Some("Baz"),
            Some(SymbolType::Class),
        );
        assert!(filters.matches(&rust_struct));
        assert!(!filters.matches(&rust_func));
        assert!(!filters.matches(&py_class));
    }

    #[test]
    fn filter_by_scope_source_rejects_docs() {
        let filters = SearchFilters {
            scope: Some(SearchScope::Source),
            ..Default::default()
        };
        let source = make_test_result("src/lib.rs", Language::Rust, None, None);
        let docs = make_test_result("docs/query-guide.md", Language::Markdown, None, None);
        assert!(filters.matches(&source));
        assert!(!filters.matches(&docs));
    }

    #[test]
    fn filter_excludes_generated_when_requested() {
        let filters = SearchFilters {
            include_generated: Some(false),
            ..Default::default()
        };
        let generated = SearchResult {
            file_path: "dist/app.min.js".to_string(),
            line_start: 1,
            line_end: 1,
            content: format!("function x(){{{}}}", "a=1;".repeat(600)),
            language: Language::JavaScript,
            score: 1.0,
            symbol_name: None,
            symbol_type: None,
            part_index: None,
        };
        assert!(!filters.matches(&generated));
    }

    #[test]
    fn filter_by_exact_paths() {
        let mut exact_paths = HashSet::new();
        exact_paths.insert("src/lib.rs".to_string());
        let filters = SearchFilters {
            exact_paths: Some(Arc::new(exact_paths)),
            ..Default::default()
        };

        let allowed = make_test_result("src/lib.rs", Language::Rust, None, None);
        let blocked = make_test_result("src/main.rs", Language::Rust, None, None);
        assert!(filters.matches(&allowed));
        assert!(!filters.matches(&blocked));

        // Git-scope paths are `/`-normalized; indexed paths may use `\` on
        // Windows. The filter must match either separator.
        let windows_allowed = make_test_result("src\\lib.rs", Language::Rust, None, None);
        assert!(filters.matches(&windows_allowed));
    }

    #[test]
    fn scope_runtime_accepts_runtime_extracts() {
        let filters = SearchFilters {
            scope: Some(SearchScope::Runtime),
            ..Default::default()
        };
        let runtime = make_test_result(
            "/tmp/installed-game-runtime/Game.pretty.js",
            Language::JavaScript,
            None,
            None,
        );
        assert!(filters.matches(&runtime));
    }

    // ── glob_matches tests ──────────────────────────────────────

    #[test]
    fn glob_star_matches_extension() {
        assert!(glob_matches("*.rs", "main.rs"));
        assert!(!glob_matches("*.rs", "main.py"));
    }

    #[test]
    fn glob_star_does_not_cross_slash() {
        assert!(!glob_matches("*.rs", "src/main.rs"));
    }

    #[test]
    fn glob_doublestar_matches_any_depth() {
        assert!(glob_matches("**/*.rs", "main.rs"));
        assert!(glob_matches("**/*.rs", "src/main.rs"));
        assert!(glob_matches("**/*.rs", "src/a/b/main.rs"));
    }

    #[test]
    fn glob_literal_prefix() {
        assert!(glob_matches("src/*.rs", "src/lib.rs"));
        assert!(!glob_matches("src/*.rs", "tests/lib.rs"));
    }

    #[test]
    fn glob_exact_match() {
        assert!(glob_matches("src/main.rs", "src/main.rs"));
        assert!(!glob_matches("src/main.rs", "src/lib.rs"));
    }

    #[test]
    fn glob_empty_pattern_matches_empty() {
        assert!(glob_matches("", ""));
        assert!(!glob_matches("", "something"));
    }

    #[test]
    fn glob_standalone_doublestar_matches_everything() {
        assert!(glob_matches("**", "main.rs"));
        assert!(glob_matches("**", "src/main.rs"));
        assert!(glob_matches("**", "src/a/b/c/main.rs"));
        assert!(glob_matches("**", ""));
    }

    #[test]
    fn glob_prefix_with_standalone_doublestar() {
        // Pattern like `src/**` should match any file under src/
        assert!(glob_matches("src/**", "src/main.rs"));
        assert!(glob_matches("src/**", "src/a/b/c.rs"));
        assert!(!glob_matches("src/**", "tests/main.rs"));
    }

    #[test]
    fn glob_bare_directory_matches_files_beneath() {
        // Bare directory pattern (no wildcards) behaves like `app/src/**`.
        assert!(glob_matches("app/src", "app/src/foo.ts"));
        assert!(glob_matches("app/src", "app/src/bar/baz.rs"));
        // But not siblings or unrelated directories.
        assert!(!glob_matches("app/src", "app/srcs/foo.ts"));
        assert!(!glob_matches("app/src", "other/src/foo.ts"));
        // Single-segment bare directory.
        assert!(glob_matches("src", "src/foo.rs"));
        assert!(!glob_matches("src", "srcs/foo.rs"));
        // The directory path itself (exact, no trailing file) still matches.
        assert!(glob_matches("app/src", "app/src"));
        // `?` and `[` are literals in this matcher, not wildcards, so bare
        // directories containing them (e.g. Next.js `app/[slug]`) still get
        // the directory-prefix fallback.
        assert!(glob_matches("app/[slug]", "app/[slug]/page.tsx"));
        assert!(!glob_matches("app/[slug]", "app/other/page.tsx"));
    }

    #[test]
    fn glob_trailing_slash_pattern_matches_directory() {
        // A trailing slash on the pattern is normalized away.
        assert!(glob_matches("app/src/", "app/src/foo.ts"));
        assert!(!glob_matches("app/src/", "app/srcs/foo.ts"));
    }

    #[test]
    fn glob_leading_dot_slash_is_normalized() {
        // `./app/src` behaves like `app/src` against unprefixed paths.
        assert!(glob_matches("./app/src", "app/src/foo.ts"));
        // And a `./`-prefixed path is normalized too.
        assert!(glob_matches("app/src", "./app/src/foo.ts"));
    }

    #[test]
    fn filter_by_path_plain_directory_prefix() {
        let filters = SearchFilters {
            path_glob: vec!["app/src".to_string()],
            ..Default::default()
        };
        let inside = make_test_result("app/src/foo.ts", Language::TypeScript, None, None);
        let deep = make_test_result("app/src/bar/baz.rs", Language::Rust, None, None);
        let sibling = make_test_result("app/srcs/foo.ts", Language::TypeScript, None, None);
        let other = make_test_result("other/src/foo.ts", Language::TypeScript, None, None);
        assert!(filters.matches(&inside));
        assert!(filters.matches(&deep));
        assert!(!filters.matches(&sibling));
        assert!(!filters.matches(&other));

        // A wildcard pattern must NOT get directory-prefix treatment: `app/*`
        // stays single-segment and does not match nested files.
        let wildcard = SearchFilters {
            path_glob: vec!["app/*".to_string()],
            ..Default::default()
        };
        assert!(!wildcard.matches(&deep));
    }

    #[test]
    fn single_star_does_not_cross_directory_boundary() {
        // `src/*` must not match `src/bar/baz` — `*` is single-segment only.
        let filters = SearchFilters {
            path_glob: vec!["src/*".to_string()],
            ..Default::default()
        };
        let shallow = make_test_result("src/foo.rs", Language::Rust, None, None);
        let deep = make_test_result("src/bar/baz.rs", Language::Rust, None, None);
        assert!(filters.matches(&shallow));
        assert!(!filters.matches(&deep));
    }

    #[test]
    fn glob_star_handles_unicode_filename_without_panicking() {
        assert!(!glob_matches(
            "**/*kvm*",
            "docs/Daily Briefing — 2026-06-16.md"
        ));
        assert!(glob_matches("**/*kvm*", "docs/Daily Briefing — kvm.md"));
    }

    // ── glob matcher regressions (#214, #215) ───────────────────

    /// Exact copy of the pre-#214 char-based recursion, kept here so the
    /// memoized rewrite can be proven result-identical on generated inputs.
    fn legacy_glob_match(pattern: &str, text: &str) -> bool {
        if pattern == "**" {
            return true;
        }
        if let Some(rest) = pattern.strip_prefix("**/") {
            if legacy_glob_match(rest, text) {
                return true;
            }
            for (i, ch) in text.char_indices() {
                let next = i + ch.len_utf8();
                if ch == '/' && legacy_glob_match(rest, &text[next..]) {
                    return true;
                }
            }
            return false;
        }
        if pattern.is_empty() && text.is_empty() {
            return true;
        }
        if pattern.is_empty() {
            return false;
        }
        if let Some(rest) = pattern.strip_prefix('*') {
            if legacy_glob_match(rest, text) {
                return true;
            }
            for (i, ch) in text.char_indices() {
                if ch == '/' {
                    break;
                }
                let next = i + ch.len_utf8();
                if legacy_glob_match(rest, &text[next..]) {
                    return true;
                }
            }
            return false;
        }
        let mut p_chars = pattern.chars();
        let mut t_chars = text.chars();
        if let (Some(pc), Some(tc)) = (p_chars.next(), t_chars.next())
            && pc == tc
        {
            return legacy_glob_match(p_chars.as_str(), t_chars.as_str());
        }
        false
    }

    fn glob_memoized(pattern: &str, text: &str) -> bool {
        let mut matcher = GlobMatcher::new(pattern.as_bytes(), text.as_bytes());
        matcher.matches(0, 0)
    }

    /// Every string of length <= max_len over the given symbols.
    fn all_strings(symbols: &[char], max_len: usize) -> Vec<String> {
        let mut out = vec![String::new()];
        let mut frontier = vec![String::new()];
        for _ in 0..max_len {
            let mut next = Vec::new();
            for base in &frontier {
                for sym in symbols {
                    let mut candidate = base.clone();
                    candidate.push(*sym);
                    next.push(candidate);
                }
            }
            out.extend(next.iter().cloned());
            frontier = next;
        }
        out
    }

    #[test]
    fn glob_memoized_results_identical_to_legacy_exhaustive_inputs() {
        let symbols = ['a', 'b', '/', '*', '.'];
        let patterns = all_strings(&symbols, 4);
        let texts = all_strings(&symbols, 4);
        for pattern in &patterns {
            for text in &texts {
                assert_eq!(
                    glob_memoized(pattern, text),
                    legacy_glob_match(pattern, text),
                    "divergence on pattern={pattern:?} text={text:?}"
                );
            }
        }
    }

    #[test]
    fn glob_memoized_results_identical_to_legacy_random_unicode_inputs() {
        let xorshift = |state: &mut u64| {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            *state
        };
        let symbols = ['a', 'r', 's', '/', '*', '.', 'é', '是'];
        let mut state = 0x1234_5678_9abc_def0u64;
        for _ in 0..2000 {
            let len = (xorshift(&mut state) % 13) as usize + 4;
            let mut s = String::new();
            for _ in 0..len {
                s.push(symbols[(xorshift(&mut state) as usize) % symbols.len()]);
            }
            assert_eq!(
                glob_memoized(&s.clone(), "a/b.rs"),
                legacy_glob_match(&s, "a/b.rs"),
                "divergence on pattern {s:?}"
            );
            assert_eq!(
                glob_memoized("**/*.rs", &s),
                legacy_glob_match("**/*.rs", &s),
                "divergence on text {s:?}"
            );
        }
    }

    #[test]
    fn glob_repeated_doublestar_groups_stay_polynomial() {
        // Pattern from issue #214: ('**/' * n) + suffix previously took
        // exponential time (44s measured at n=80).
        let pattern = std::iter::repeat_n("**/", 64).collect::<String>() + "x";
        let path = "src/retrieval/hybrid_fusion_pipeline_impl.rs";
        let started = std::time::Instant::now();
        assert!(!glob_matches(&pattern, path));
        assert!(
            started.elapsed() < std::time::Duration::from_secs(1),
            "64 repeated '**/' groups took {:?}; backtracking memoization regressed",
            started.elapsed()
        );

        // A matching variant must stay fast too.
        let reachable = std::iter::repeat_n("**/", 64).collect::<String>() + path;
        let started = std::time::Instant::now();
        assert!(glob_matches(&reachable, path));
        assert!(
            started.elapsed() < std::time::Duration::from_secs(1),
            "matching deep '**/' chain took {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn directory_prefix_near_misses_flags_wildcard_directory_patterns() {
        let files = [
            "crates/vera-core/src/types.rs".to_string(),
            "crates/vera-cli/src/main.rs".to_string(),
            "README.md".to_string(),
        ];
        let patterns = vec![
            "crates/*/src".to_string(),
            "crates/**/src".to_string(),
            "**/src".to_string(),
            // Directly matches a file: not a near miss.
            "crates/**/*.rs".to_string(),
            // No indexed directory equals this literal.
            "crates/nope/src".to_string(),
        ];
        assert_eq!(
            directory_prefix_near_misses(&patterns, &files),
            ["crates/*/src", "crates/**/src", "**/src"]
        );
    }

    #[test]
    fn directory_prefix_near_misses_empty_cases() {
        // Nothing to filter against: never a near miss.
        let patterns = vec!["**/src".to_string()];
        assert!(directory_prefix_near_misses(&patterns, &[]).is_empty());
        // Patterns are checked per pattern; an empty pattern list stays empty.
        let files = vec!["crates/vera-core/src/types.rs".to_string()];
        assert!(directory_prefix_near_misses(&[], &files).is_empty());
    }

    // ── path_patterns_matching_nothing + directory_pattern_suggestion (#250) ──

    #[test]
    fn path_patterns_matching_nothing_names_only_the_empty_ones() {
        let files = vec![
            "crates/vera-core/src/lib.rs".to_string(),
            "docs/guide.md".to_string(),
        ];

        // The wildcard-free directory pattern matches via the prefix fallback,
        // the wildcarded one matches no file at all. Both spellings look the
        // same to a user, which is why the empty one has to be named.
        let filters = SearchFilters {
            path_glob: vec![
                "crates/vera-core/src".to_string(),
                "crates/*/src".to_string(),
            ],
            ..Default::default()
        };
        assert_eq!(
            filters.path_patterns_matching_nothing(&files),
            vec!["crates/*/src"]
        );

        // Nothing to report when every pattern matched something: a genuinely
        // empty result set must stay quiet.
        let ok = SearchFilters {
            path_glob: vec!["crates/**/*.rs".to_string(), "docs/*.md".to_string()],
            ..Default::default()
        };
        assert!(ok.path_patterns_matching_nothing(&files).is_empty());

        // An empty index is not the filter's doing: every pattern would look
        // unmatched and the note would blame the wrong thing.
        let empty: Vec<String> = Vec::new();
        assert!(filters.path_patterns_matching_nothing(&empty).is_empty());

        // And no filter means nothing to say.
        assert!(
            SearchFilters::default()
                .path_patterns_matching_nothing(&files)
                .is_empty()
        );
    }

    #[test]
    fn path_patterns_matching_nothing_literal_no_match() {
        let files = vec!["src/main.rs".to_string(), "src/lib.rs".to_string()];
        let filters = SearchFilters {
            path_glob: vec!["src/auth.rs".to_string()],
            ..Default::default()
        };
        assert_eq!(
            filters.path_patterns_matching_nothing(&files),
            vec!["src/auth.rs"]
        );
        // Exact literal that exists matches.
        let ok = SearchFilters {
            path_glob: vec!["src/main.rs".to_string()],
            ..Default::default()
        };
        assert!(ok.path_patterns_matching_nothing(&files).is_empty());
    }

    #[test]
    fn path_patterns_matching_nothing_wildcard_match() {
        let files = vec![
            "src/main.rs".to_string(),
            "src/lib.rs".to_string(),
            "tests/test_auth.py".to_string(),
        ];
        // Wildcard that matches at least one file is not reported.
        let wildcard_ok = SearchFilters {
            path_glob: vec!["src/*.rs".to_string()],
            ..Default::default()
        };
        assert!(
            wildcard_ok
                .path_patterns_matching_nothing(&files)
                .is_empty()
        );

        // Wildcard that matches nothing is reported.
        let wildcard_miss = SearchFilters {
            path_glob: vec!["src/*.py".to_string()],
            ..Default::default()
        };
        assert_eq!(
            wildcard_miss.path_patterns_matching_nothing(&files),
            vec!["src/*.py"]
        );

        // Single-segment `*` must not cross directory boundary.
        let deep = SearchFilters {
            path_glob: vec!["src/*".to_string()],
            ..Default::default()
        };
        // src/* matches src/main.rs but not deeper; still considered a match
        // because at least one file matched, so nothing to report.
        assert!(deep.path_patterns_matching_nothing(&files).is_empty());

        // But with only deep files, src/* matches nothing.
        let only_deep = vec!["src/a/b/c.rs".to_string()];
        assert_eq!(
            deep.path_patterns_matching_nothing(&only_deep),
            vec!["src/*"]
        );
    }

    #[test]
    fn path_patterns_matching_nothing_recursive_doublestar() {
        let files = vec![
            "src/a/b/c.rs".to_string(),
            "src/main.rs".to_string(),
            "crates/vera-core/src/lib.rs".to_string(),
        ];
        // ** matches any depth.
        let rec = SearchFilters {
            path_glob: vec!["src/**".to_string()],
            ..Default::default()
        };
        assert!(rec.path_patterns_matching_nothing(&files).is_empty());

        let any_rs = SearchFilters {
            path_glob: vec!["**/*.rs".to_string()],
            ..Default::default()
        };
        assert!(any_rs.path_patterns_matching_nothing(&files).is_empty());

        // Non-matching recursive still reported.
        let miss = SearchFilters {
            path_glob: vec!["**/*.py".to_string()],
            ..Default::default()
        };
        assert_eq!(miss.path_patterns_matching_nothing(&files), vec!["**/*.py"]);

        // Standalone ** matches everything, never reported.
        let all = SearchFilters {
            path_glob: vec!["**".to_string()],
            ..Default::default()
        };
        assert!(all.path_patterns_matching_nothing(&files).is_empty());
    }

    #[test]
    fn path_patterns_matching_nothing_multi_pattern_returns_only_misses() {
        let files = vec![
            "crates/vera-core/src/lib.rs".to_string(),
            "docs/guide.md".to_string(),
            "src/main.rs".to_string(),
        ];
        let filters = SearchFilters {
            path_glob: vec![
                "crates/**/*.rs".to_string(), // matches
                "src/*.py".to_string(),       // misses
                "docs/*.md".to_string(),      // matches
                "nonexistent/**".to_string(), // misses
            ],
            ..Default::default()
        };
        assert_eq!(
            filters.path_patterns_matching_nothing(&files),
            vec!["src/*.py", "nonexistent/**"]
        );

        // All miss.
        let all_miss = SearchFilters {
            path_glob: vec!["a/*.rs".to_string(), "b/*.py".to_string()],
            ..Default::default()
        };
        assert_eq!(
            all_miss.path_patterns_matching_nothing(&files),
            vec!["a/*.rs", "b/*.py"]
        );

        // All match.
        let all_match = SearchFilters {
            path_glob: vec!["crates/**/*.rs".to_string(), "docs/*.md".to_string()],
            ..Default::default()
        };
        assert!(all_match.path_patterns_matching_nothing(&files).is_empty());
    }

    #[test]
    fn path_patterns_matching_nothing_bare_directory_prefix_fallback() {
        let files = vec![
            "app/src/foo.ts".to_string(),
            "app/src/bar/baz.rs".to_string(),
        ];
        // Bare directory without wildcard matches via prefix fallback.
        let bare = SearchFilters {
            path_glob: vec!["app/src".to_string()],
            ..Default::default()
        };
        assert!(bare.path_patterns_matching_nothing(&files).is_empty());

        let files2 = vec!["crates/vera-core/src/lib.rs".to_string()];
        let filters = SearchFilters {
            path_glob: vec!["crates/*/src".to_string()],
            ..Default::default()
        };
        assert_eq!(
            filters.path_patterns_matching_nothing(&files2),
            vec!["crates/*/src"]
        );
    }

    #[test]
    fn directory_pattern_suggestion_only_for_directory_shaped_patterns() {
        // The case the hint exists for: a wildcarded directory prefix, which
        // matches no file on its own.
        assert_eq!(
            directory_pattern_suggestion("crates/*/src").as_deref(),
            Some("`crates/*/src/**`")
        );
        // A trailing separator is normalized, not carried into the suggestion.
        assert_eq!(
            directory_pattern_suggestion("crates/*/src/").as_deref(),
            Some("`crates/*/src/**`")
        );
        assert_eq!(
            directory_pattern_suggestion("crates/*/src\\").as_deref(),
            Some("`crates/*/src/**`")
        );

        // Everything below would produce a suggestion that cannot match.
        for pattern in [
            "*.rs",        // extension glob: `*.rs/**` wants files under a dir named `*.rs`
            "src/*.ts",    // same, with a prefix
            "Makefile*",   // extensionless file glob, still not a directory
            "src/**",      // already recursive
            "src/**/",     // already recursive, with a trailing separator
            "crates/*",    // last segment is itself a glob, not a directory name
            "src",         // no wildcard: the prefix fallback already covers it
            "src/auth.rs", // file with extension
            "a/b/c",       // no wildcard
        ] {
            assert_eq!(
                directory_pattern_suggestion(pattern),
                None,
                "{pattern} must not get a `/**` suggestion"
            );
        }
    }

    #[test]
    fn directory_pattern_suggestion_wildcard_directory_variants() {
        assert_eq!(
            directory_pattern_suggestion("src/*/auth").as_deref(),
            Some("`src/*/auth/**`")
        );
        assert_eq!(
            directory_pattern_suggestion("a/**/b/c").as_deref(),
            Some("`a/**/b/c/**`")
        );
        // Last segment contains dot -> file-like, no suggestion
        assert_eq!(directory_pattern_suggestion("src/*.rs"), None);
        assert_eq!(directory_pattern_suggestion("src/auth/*.rs"), None);
        // Last segment is glob -> no suggestion
        assert_eq!(directory_pattern_suggestion("src/*"), None);
        assert_eq!(directory_pattern_suggestion("src/a/*"), None);
    }
}
