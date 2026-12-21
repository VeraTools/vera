//! `vera watch` command: watch a project directory and auto-update the index.

use anyhow::Result;

/// Run the watch command until interrupted (`SIGINT` or `SIGTERM`), then stop
/// the file watcher and cancel any in-flight incremental update cleanly.
pub fn run(path: &str, json: bool) -> Result<()> {
    let start = std::path::Path::new(path)
        .canonicalize()
        .map_err(|e| anyhow::anyhow!("Failed to resolve path: {e}"))?;
    // Watch the index that covers `path`, like `vera update`, so `vera watch .`
    // from a subdirectory does not watch a directory without its own index.
    let repo_path = crate::helpers::resolve_index_root(&start)?;

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| anyhow::anyhow!("Failed to create signal runtime: {e}"))?;
    let mut interrupt = crate::helpers::wait_for_interrupt(rt.handle())
        .map_err(|e| anyhow::anyhow!("Failed to register signal handlers: {e}"))?;

    let handle = vera_mcp::watcher::start_watching_with_progress(&repo_path)
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    if json {
        println!(
            "{}",
            serde_json::json!({
                "status": "watching",
                "path": repo_path.display().to_string(),
                "message": "Watching for file changes. Index will auto-update. Press Ctrl-C to stop."
            })
        );
    } else {
        eprintln!(
            "Watching {} for file changes. Index will auto-update. Press Ctrl-C to stop.",
            repo_path.display()
        );
    }

    rt.block_on(interrupt.recv());
    if !json {
        eprintln!("Stopping watcher... press Ctrl-C again to force exit.");
    }
    // Cancels any in-flight update cooperatively and joins the worker thread
    // before the process exits; a second interrupt force-exits with status 130.
    rt.block_on(async {
        let mut stop_task = tokio::task::spawn_blocking(move || drop(handle));
        tokio::select! {
            biased;
            _ = &mut stop_task => {}
            _ = interrupt.recv() => {
                std::process::exit(130);
            }
        }
    });
    Ok(())
}
