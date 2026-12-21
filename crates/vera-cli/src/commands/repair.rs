//! `vera repair` — repair the configured backend by re-fetching missing assets.

use vera_core::config::InferenceBackend;

use crate::commands::setup;
use crate::state;

fn load_saved_once(
    slot: &mut Option<Option<vera_core::config::store::StoredConfig>>,
) -> Option<&vera_core::config::store::StoredConfig> {
    slot.get_or_insert_with(|| match state::load_saved_config() {
        Ok(cfg) => Some(cfg),
        Err(err) => {
            eprintln!("Warning: ignoring broken saved config during repair: {err:#}");
            None
        }
    })
    .as_ref()
}

pub fn run(backend: Option<InferenceBackend>, api: bool, json_output: bool) -> anyhow::Result<()> {
    // Load saved config at most once, and only when the saved backend or local
    // ONNX model setting is actually needed.
    let mut cached_stored: Option<Option<vera_core::config::store::StoredConfig>> = None;

    let effective_backend = if api {
        InferenceBackend::Api
    } else if let Some(backend) = backend {
        backend
    } else if let Some(saved_backend) = load_saved_once(&mut cached_stored)
        .and_then(vera_core::config::store::saved_backend_from_config)
    {
        saved_backend
    } else {
        vera_core::config::resolve_backend(None)
    };
    let local_embedding_model = if effective_backend.is_onnx() {
        Some(
            load_saved_once(&mut cached_stored)
                .and_then(|cfg| cfg.local_embedding_model.clone())
                .unwrap_or_default(),
        )
    } else {
        None
    };

    setup::repair_backend(
        effective_backend,
        local_embedding_model,
        json_output,
        "Vera repair complete.",
    )
}
