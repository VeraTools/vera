//! Shared query-parsing and path utilities used across ranking and search.

/// Count directory separators in a path.
pub(crate) fn path_depth(path: &str) -> usize {
    path.matches('/').count() + path.matches('\\').count()
}

/// Return a filename without its final extension.
pub(crate) fn file_stem(filename: &str) -> &str {
    filename
        .rsplit_once('.')
        .map(|(stem, _)| stem)
        .unwrap_or(filename)
}

/// Strip non-identifier punctuation from the edges of a query token.
pub(crate) fn trim_query_token(token: &str) -> &str {
    token.trim_matches(|ch: char| {
        !ch.is_ascii_alphanumeric() && !matches!(ch, '.' | '_' | '-' | '/')
    })
}

/// Common English sentence-leading / question stopwords that must never be
/// mistaken for code identifiers even when capitalized.
pub(crate) fn is_english_lead_stopword(token: &str) -> bool {
    matches!(
        token.to_ascii_lowercase().as_str(),
        "a" | "an"
            | "the"
            | "and"
            | "or"
            | "but"
            | "not"
            | "for"
            | "from"
            | "with"
            | "into"
            | "about"
            | "in"
            | "on"
            | "at"
            | "to"
            | "of"
            | "by"
            | "as"
            | "if"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "do"
            | "does"
            | "did"
            | "can"
            | "could"
            | "would"
            | "should"
            | "will"
            | "shall"
            | "may"
            | "might"
            | "must"
            | "has"
            | "have"
            | "had"
            | "how"
            | "what"
            | "where"
            | "when"
            | "why"
            | "which"
            | "who"
            | "this"
            | "that"
            | "these"
            | "those"
            | "all"
            | "any"
            | "each"
            | "some"
            | "no"
            | "show"
            | "find"
            | "list"
            | "explain"
            | "describe"
            | "check"
            | "make"
            | "use"
            | "using"
            | "get"
            | "i"
            | "we"
            | "you"
            | "they"
            | "it"
            | "my"
            | "our"
            | "your"
            | "its"
            | "their"
    )
}

/// Check whether a token looks like a compound identifier (snake_case, `::` path,
/// or internal CamelCase / camelCase transition). Plain title-cased English
/// words like `"How"` or `"Explain"` return `false`.
pub(crate) fn looks_like_compound_identifier(token: &str) -> bool {
    if token.is_empty() || is_english_lead_stopword(token) {
        return false;
    }
    if token.contains('_') || token.contains("::") {
        return true;
    }
    let bytes = token.as_bytes();
    // Internal lower -> upper transition (`parseConfig`, `StateManager`).
    if bytes
        .windows(2)
        .any(|pair| pair[0].is_ascii_lowercase() && pair[1].is_ascii_uppercase())
    {
        return true;
    }
    // Acronym prefix followed by lowercase word (`HTTPServer`, `IOError`).
    if bytes.windows(3).any(|w| {
        w[0].is_ascii_uppercase() && w[1].is_ascii_uppercase() && w[2].is_ascii_lowercase()
    }) {
        return true;
    }
    false
}

/// Check whether a token is a capitalized single-word type candidate (e.g.,
/// `"Blueprint"`, `"Run"`, `"Session"` in `"Blueprint class definition"`),
/// excluding English stopwords.
pub(crate) fn is_capitalized_type_candidate(token: &str) -> bool {
    !token.is_empty()
        && !is_english_lead_stopword(token)
        && token.as_bytes().first().is_some_and(u8::is_ascii_uppercase)
        && token
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

/// Check whether a token looks like a filename (case-insensitive for known
/// extensionless build files like `Dockerfile` and `Makefile`).
pub(crate) fn looks_like_filename(token: &str) -> bool {
    token.eq_ignore_ascii_case("dockerfile")
        || token.eq_ignore_ascii_case("makefile")
        || token.eq_ignore_ascii_case("cmakelists.txt")
        || token.eq_ignore_ascii_case("nginx.conf")
        || token.contains('.')
}

/// Check whether the first non-empty content line declares a public symbol
/// (pub/export/public/class/interface).
pub(crate) fn content_declares_public_symbol(content: &str) -> bool {
    content.lines().find_map(|line| {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return None;
        }
        Some(
            trimmed.starts_with("pub ")
                || trimmed.starts_with("export ")
                || trimmed.starts_with("public ")
                || trimmed.starts_with("class ")
                || trimmed.starts_with("interface "),
        )
    }) == Some(true)
}

/// Check whether the first non-empty content line starts an impl block.
pub(crate) fn content_starts_with_impl(content: &str) -> bool {
    content
        .lines()
        .find(|line| !line.trim().is_empty())
        .is_some_and(|line| line.trim_start().starts_with("impl "))
}

/// Generate a unique key for a search result to detect overlaps.
///
/// Uses file_path + line_start + line_end as a composite key, since
/// SearchResult doesn't carry the chunk ID but these fields uniquely
/// identify a chunk within the index.
pub(crate) fn result_key(result: &crate::types::SearchResult) -> String {
    format!(
        "{}:{}:{}",
        result.file_path, result.line_start, result.line_end
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Language, SearchResult};

    #[test]
    fn result_key_format() {
        let r = SearchResult {
            file_path: "src/main.rs".to_string(),
            line_start: 10,
            line_end: 20,
            content: String::new(),
            score: 1.0,
            symbol_name: None,
            symbol_type: None,
            language: Language::Rust,
            part_index: None,
        };
        assert_eq!(result_key(&r), "src/main.rs:10:20");
    }
}
