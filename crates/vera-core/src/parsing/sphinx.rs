//! Sphinx-oriented normalization for reStructuredText.
//!
//! Rewrites toctree directives and inline roles such as ``:doc:`...``` into
//! plain text before chunking. The output has the same number of lines as the
//! input, so chunk line numbers point at the real file. ``.. include::`` is left
//! as written: the included file is indexed under its own path.

use std::borrow::Cow;
use std::sync::OnceLock;

use regex::Regex;

/// Normalize RST text for chunking and embedding, line for line.
pub(crate) fn normalize_rst(source: &str) -> String {
    normalize_roles(&normalize_toctree_blocks(source)).into_owned()
}

fn role_re() -> &'static Regex {
    static ROLE_RE: OnceLock<Regex> = OnceLock::new();
    ROLE_RE.get_or_init(|| Regex::new(r":([A-Za-z0-9_:.+-]+):`([^`]+)`").unwrap())
}

fn toctree_entry_re() -> &'static Regex {
    static TOCTREE_ENTRY_RE: OnceLock<Regex> = OnceLock::new();
    TOCTREE_ENTRY_RE.get_or_init(|| Regex::new(r"^(.+?)\s*<([^>]+)>$").unwrap())
}

fn normalize_roles(text: &str) -> Cow<'_, str> {
    if !text.contains(":`") {
        return Cow::Borrowed(text);
    }
    role_re().replace_all(text, |caps: &regex::Captures<'_>| {
        // A role can span lines. Keep its line breaks so later lines stay put.
        let line_breaks = "\n".repeat(caps[0].matches('\n').count());
        normalize_role(caps[1].trim(), caps[2].trim()) + &line_breaks
    })
}

fn normalize_toctree_blocks(text: &str) -> Cow<'_, str> {
    if !text.contains(".. toctree::") {
        return Cow::Borrowed(text);
    }

    let mut toctree: Option<usize> = None;
    let lines: Vec<Cow<'_, str>> = text
        .split('\n')
        .map(|line| {
            if let Some(indent) = toctree_indent(line) {
                toctree = Some(indent);
                return Cow::Borrowed("[directive type=toctree]");
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                return Cow::Borrowed(line);
            }
            if toctree.is_none_or(|indent| leading_indent(line) <= indent) {
                toctree = None;
                return Cow::Borrowed(line);
            }
            if let Some((key, value)) = parse_toctree_option(trimmed) {
                let value = value.as_deref().unwrap_or("true");
                Cow::Owned(format!(
                    "[directive_option key={key} value={}]",
                    normalize_inline_whitespace(value)
                ))
            } else if let Some((label, target)) = parse_toctree_entry(trimmed) {
                Cow::Owned(format!(
                    "[link type=doc target={}] {}",
                    normalize_inline_whitespace(&target),
                    normalize_inline_whitespace(&label)
                ))
            } else {
                Cow::Borrowed(line)
            }
        })
        .collect();

    Cow::Owned(lines.join("\n"))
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

#[cfg(test)]
mod tests {
    use super::normalize_rst;

    #[test]
    fn normalizes_sphinx_roles() {
        let normalized = normalize_rst(
            "See :doc:`Routing </routing>` and :ref:`parameters <config-parameters>`.",
        );

        assert!(normalized.contains("[link type=doc target=/routing] Routing"));
        assert!(normalized.contains("[link type=ref target=config-parameters] parameters"));
        assert!(!normalized.contains(":doc:`"));
        assert!(!normalized.contains(":ref:`"));
    }

    #[test]
    fn normalizes_role_without_custom_label() {
        assert!(
            normalize_rst("See :doc:`/components/config` for details.")
                .contains("[link type=doc target=/components/config] /components/config")
        );
    }

    #[test]
    fn normalization_keeps_every_line_in_place() {
        let source = "Guide\n=====\n\n.. toctree::\n   :maxdepth: 2\n   :hidden:\n\n   /components/config\n   Routing </routing>\n\nSee :doc:`Config component\n</components/config>` for details.\n\n.. include:: ../CHANGES.rst\n\nLast line\n";
        let normalized = normalize_rst(source);
        let lines: Vec<&str> = normalized.lines().collect();

        assert_eq!(lines.len(), source.lines().count());
        assert_eq!(lines[3], "[directive type=toctree]");
        assert_eq!(lines[4], "[directive_option key=maxdepth value=2]");
        assert_eq!(lines[5], "[directive_option key=hidden value=true]");
        assert_eq!(
            lines[7],
            "[link type=doc target=/components/config] /components/config"
        );
        assert_eq!(lines[8], "[link type=doc target=/routing] Routing");
        assert_eq!(
            lines[10],
            "See [link type=doc target=/components/config] Config component"
        );
        assert_eq!(lines[13], ".. include:: ../CHANGES.rst");
        assert_eq!(lines[15], "Last line");
    }
}
