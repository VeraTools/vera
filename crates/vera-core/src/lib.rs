//! Vera Core — parsing, indexing, retrieval, storage, and embedding engine.
//!
//! This crate provides the core functionality for Vera's code indexing and
//! retrieval pipeline. It is consumed by `vera-cli` (CLI interface) and
//! `vera-mcp` (MCP server).
//!
//! # Module overview
//!
//! - [`parsing`] — Tree-sitter based source code parsing and AST extraction.
//! - [`indexing`] — Building and maintaining the search index (BM25, vectors).
//! - [`retrieval`] — Hybrid search, fusion, and reranking pipeline.
//! - [`storage`] — Persistent storage backends (SQLite + sqlite-vec, Tantivy).
//! - [`embedding`] — Embedding generation via external API providers.

mod cancellation;
pub mod chunk_text;
pub mod corpus;
pub mod discovery;
pub mod embedding;
pub mod git_scope;
pub(crate) mod glob;
pub(crate) mod http_errors;

pub use cancellation::{CancellationToken, Cancelled, is_cancel_error};

/// Install the rustls crypto provider (ring). Safe to call multiple times.
pub fn init_tls() {
    #[expect(
        deprecated,
        reason = "ring supports our Windows MSVC build; aws-lc broke it (280d89b)"
    )]
    let _ = rustls::crypto::ring::default_provider().install_default();
}

pub mod indexing;
pub mod parsing;
pub(crate) mod path_containment;
pub mod presentation;
pub mod retrieval;
pub mod storage;

/// Shared types used across multiple modules.
pub mod types;

/// Configuration types and defaults.
pub mod config;

pub mod local_models;

/// Index statistics collection.
pub mod stats;

#[cfg(test)]
mod test_env;

#[cfg(test)]
pub(crate) mod test_serial {
    use std::sync::Mutex;
    pub static COUNTER_SERIAL: Mutex<()> = Mutex::new(());
    pub fn counter_guard() -> std::sync::MutexGuard<'static, ()> {
        COUNTER_SERIAL
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}
