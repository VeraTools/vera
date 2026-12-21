//! Error text for remote model APIs that is safe to print.
//!
//! Endpoint URLs can carry private hostnames or keys in query strings, and
//! response bodies can echo credentials, so neither reaches user-facing text.

use std::error::Error as _;
use std::sync::OnceLock;

use regex::Regex;

const MAX_BODY_CHARS: usize = 500;

/// Describe a transport failure without its URL, including the underlying
/// cause (for example `connection refused`) that reqwest keeps in `source()`.
pub(crate) fn describe_transport_error(error: reqwest::Error) -> String {
    let error = error.without_url();
    let mut text = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        let cause_text = cause.to_string();
        if !text.contains(&cause_text) {
            text.push_str(": ");
            text.push_str(&cause_text);
        }
        source = cause.source();
    }
    redact_secrets(&text)
}

/// Bound an error response body to printable ASCII, cut at 500 characters,
/// with URLs and bearer tokens removed.
#[cfg(test)]
pub(crate) fn sanitize_error_body(body: &str) -> String {
    sanitize_error_body_with_secrets(body, &[])
}

/// Bound an error response body to printable ASCII, cut at 500 characters,
/// stripping any exact configured secret literals as well as URLs and tokens.
pub(crate) fn sanitize_error_body_with_secrets(body: &str, secrets: &[&str]) -> String {
    let max_secret_chars = secrets
        .iter()
        .map(|secret| secret.trim().chars().count())
        .max()
        .unwrap_or(0);
    let truncated: String = body
        .chars()
        .take(MAX_BODY_CHARS.saturating_add(max_secret_chars))
        .collect();
    let printable = truncated.replace(|c: char| !c.is_ascii_graphic() && c != ' ', " ");
    let mut sanitized = redact_secrets(printable.trim());
    for secret in secrets {
        let trimmed = secret.trim();
        if trimmed.len() >= 8
            && !trimmed.eq_ignore_ascii_case("none")
            && !"[redacted]".contains(trimmed)
            && !"[url]".contains(trimmed)
            && sanitized.contains(trimmed)
        {
            sanitized = sanitized.replace(trimmed, "[redacted]");
        }
    }
    let sanitized: String = sanitized.chars().take(MAX_BODY_CHARS).collect();
    let sanitized = sanitized.trim();
    if sanitized.is_empty() {
        "no details available".to_string()
    } else {
        sanitized.to_string()
    }
}

fn redact_secrets(text: &str) -> String {
    static PATTERNS: OnceLock<[(Regex, &str); 3]> = OnceLock::new();
    let patterns = PATTERNS.get_or_init(|| {
        let pattern = |re: &str| Regex::new(re).expect("valid redaction pattern");
        [
            (pattern(r#"(?i)[a-z][a-z0-9+.-]*://[^\s"'<>()]+"#), "[url]"),
            (
                pattern(r#"(?i)\b(bearer|basic)\s+[^\s"',;}]+"#),
                "$1 [redacted]",
            ),
            (
                pattern(
                    r#"(?i)\b((?:api[_-]?key|access[_-]?token|token|secret|password|authorization)["']?\s*[:=]\s*["']?)[^\s"',;}&]+"#,
                ),
                "${1}[redacted]",
            ),
        ]
    });
    let mut redacted = text.to_string();
    for (pattern, replacement) in patterns {
        redacted = pattern.replace_all(&redacted, *replacement).into_owned();
    }
    redacted
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn body_drops_urls_tokens_and_control_characters() {
        let body = "bad key\tBearer sk-secret for (https://host.internal/v1?key=abc) retry";
        assert_eq!(
            sanitize_error_body(body),
            "bad key Bearer [redacted] for ([url]) retry"
        );
        assert_eq!(
            sanitize_error_body(r#"{"error":"Bearer sk-secret","api_key":"sk-other"}"#),
            r#"{"error":"Bearer [redacted]","api_key":"[redacted]"}"#
        );
        assert_eq!(
            sanitize_error_body("bearer   sk-secret token=abc&x=1"),
            "bearer [redacted] token=[redacted]&x=1"
        );
        assert_eq!(
            sanitize_error_body("maximum input length is 8192 tokens; max_tokens=8192"),
            "maximum input length is 8192 tokens; max_tokens=8192"
        );
        assert_eq!(sanitize_error_body(" \n "), "no details available");
    }

    #[test]
    fn body_strips_exact_configured_secrets_echoed_in_prose() {
        let secret = "sk-proj-very-secret-token-999";
        let body = format!("Rejected request: unrecognized credential {secret} on account");
        let sanitized = sanitize_error_body_with_secrets(&body, &[secret]);
        assert!(!sanitized.contains(secret), "{sanitized}");
        assert!(sanitized.contains("[redacted]"), "{sanitized}");

        // Short keys and bearer/token= contexts must redact cleanly without doubled brackets.
        let bearer =
            sanitize_error_body_with_secrets("Rejected Bearer xyz and token=xyz", &["xyz"]);
        assert_eq!(bearer, "Rejected Bearer [redacted] and token=[redacted]");
    }

    #[test]
    fn body_stays_within_500_bytes_at_multibyte_boundaries() {
        assert_eq!(sanitize_error_body(&"a".repeat(1000)).len(), 500);
        let sanitized = sanitize_error_body(&("a".repeat(499) + "🦀"));
        assert!(sanitized.len() <= 500);
    }

    #[tokio::test]
    async fn transport_error_names_the_cause_without_the_url() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!(
            "http://{}/v1/embeddings?key=secret",
            listener.local_addr().unwrap()
        );
        drop(listener);

        crate::init_tls();
        let error = reqwest::Client::new().post(&url).send().await.unwrap_err();
        let text = describe_transport_error(error);

        assert!(
            !text.contains("127.0.0.1") && !text.contains("secret"),
            "{text}"
        );
        assert!(text.starts_with("error sending request: "), "{text}");
        assert!(text.to_lowercase().contains("connect"), "{text}");
    }

    #[test]
    fn sanitize_error_body_with_secrets_scrubs_echoed_credentials_in_prose() {
        let body = "Upstream rejected credential sk-live-9876543210 during validation";
        let sanitized = sanitize_error_body_with_secrets(body, &["sk-live-9876543210"]);
        assert!(
            !sanitized.contains("sk-live-9876543210"),
            "secret leaked in {sanitized}"
        );
        assert!(sanitized.contains("[redacted]"));
    }
}
