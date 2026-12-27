//! The app name Vera sends to TrustedRouter, which reads it from `X-Title`.

use reqwest::header::{HeaderMap, HeaderValue};

/// `X-Title: Vera` for a TrustedRouter URL, nothing for any other endpoint.
pub(crate) fn app_title_headers(url: &str) -> HeaderMap {
    let mut headers = HeaderMap::new();
    let host = reqwest::Url::parse(url)
        .ok()
        .and_then(|url| url.host_str().map(str::to_owned));
    if host.as_deref() == Some("api.trustedrouter.com") {
        headers.insert("x-title", HeaderValue::from_static("Vera"));
    }
    headers
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_trustedrouter_gets_the_app_name() {
        for path in ["embeddings", "rerank"] {
            let headers = app_title_headers(&format!("https://api.trustedrouter.com/v1/{path}"));
            assert_eq!(headers["x-title"], "Vera");
        }
        for url in [
            "https://openrouter.ai/api/v1/embeddings",
            "https://api.openai.com/v1/embeddings",
            "http://localhost:8080/api.trustedrouter.com/v1/rerank",
            "https://api.trustedrouter.com.evil.example/v1/rerank",
            "not a url",
        ] {
            assert!(app_title_headers(url).is_empty(), "{url}");
        }
    }
}
