//! CLI handlers for `vera references` and `vera dead-code`.

use anyhow::Result;

use crate::helpers::{
    SearchFilterArgs, apply_git_scope, output_results, prepare_indexed_repo,
    rewrite_absolute_path_filters, vera_command_hint,
};
use crate::state;

/// Run the `vera references <symbol>` command.
#[allow(
    clippy::too_many_arguments,
    reason = "References accepts the existing command dispatch parameters for filters and output"
)]
pub fn run(
    symbol: &str,
    callees: bool,
    receiver: Option<&str>,
    path: Vec<String>,
    limit: Option<usize>,
    git_scope: Option<vera_core::git_scope::GitScope>,
    json: bool,
    raw: bool,
    compact: bool,
) -> Result<()> {
    let config = state::load_runtime_config()?;
    let result_limit = limit.unwrap_or(20);
    let (cwd, index_dir) = prepare_indexed_repo(&config.indexing)?;
    let mut filters = apply_git_scope(
        &cwd,
        &SearchFilterArgs {
            path,
            scope: Some("source".into()),
            ..Default::default()
        }
        .to_filters(),
        git_scope.as_ref(),
    )?;
    rewrite_absolute_path_filters(&cwd, &mut filters.path_glob);

    if callees {
        if receiver.is_some() {
            anyhow::bail!("--receiver cannot be used with --callees (callers only)");
        }
        if (compact || raw) && !json {
            eprintln!(
                "warning: --compact and --raw only apply to caller lookups and are ignored with --callees"
            );
        }
        let mut results = vera_core::stats::find_callees(&cwd, symbol)?;
        results.retain(|result| {
            filters.matches_file(&result.file_path, vera_core::types::Language::Unknown)
        });
        let truncated = results.len() > result_limit;
        results.truncate(result_limit);
        if json {
            println!("{}", serde_json::to_string(&results)?);
        } else if results.is_empty() {
            println!("No callees found for '{symbol}'.");
        } else {
            println!(
                "Symbols called by '{symbol}' ({} results):\n",
                results.len()
            );
            for r in &results {
                println!("  {}:{} → {}", r.file_path, r.line, r.callee);
            }
        }
        if truncated {
            print_limit_note(result_limit, "callees");
        }
    } else {
        let search = vera_core::retrieval::search_callers_through(
            &index_dir,
            symbol,
            receiver,
            result_limit,
            &filters,
        )?;
        let results = &search.results;
        if results.is_empty() && !json && !raw {
            if search.changed_files.is_empty() {
                println!("No callers found for '{symbol}'.");
            } else {
                println!("No callers found for '{symbol}' in unchanged files.");
            }
        } else {
            output_results(
                results,
                json,
                raw,
                compact,
                config.retrieval.max_output_chars,
            );
            if receiver.is_none() && !json {
                print_receiver_hint(&index_dir, symbol)?;
            }
        }
        if results.is_empty()
            && let Some(hint) = vera_core::retrieval::qualified_symbol_hint(symbol)
        {
            eprintln!("{hint}");
        }
        if search.truncated {
            print_limit_note(result_limit, "callers");
        }
        if let Some(warning) = search.changed_files_warning(&vera_command_hint(&cwd)) {
            eprintln!("{warning}");
        }
    }
    Ok(())
}

fn print_limit_note(limit: usize, what: &str) {
    eprintln!("note: only the first {limit} {what} are shown. Raise --limit to see more.");
}

/// Report the receivers these call sites went through when more than one is
/// present, or else that several functions share the name.
///
/// Callers are matched by name, so `state.add_url_rule()` and
/// `app.add_url_rule()` land in the same answer even though they reach
/// different definitions. Naming the receivers makes that ambiguity visible
/// and points at `--receiver` for narrowing it.
fn print_receiver_hint(index_dir: &std::path::Path, symbol: &str) -> Result<()> {
    let store =
        vera_core::storage::metadata::MetadataStore::open_existing(&index_dir.join("metadata.db"))?;
    let receivers = store.caller_qualifiers(symbol)?;
    if receivers.len() < 2 {
        use vera_core::types::SymbolType::{Function, Method};
        // Long functions are split into parts; count only the first.
        let definitions = store
            .get_chunks_by_symbol_name(symbol)?
            .iter()
            .filter(|chunk| matches!(chunk.symbol_type, Some(Function | Method)))
            .filter(|chunk| chunk.part_index.is_none_or(|part| part == 1))
            .count();
        if definitions > 1 {
            eprintln!(
                "\n{definitions} definitions are named '{symbol}'. Callers are matched by name and may belong to any of them."
            );
        }
        return Ok(());
    }
    let listed: Vec<String> = receivers
        .iter()
        .take(5)
        .map(|(name, count)| format!("{name} ({count})"))
        .collect();
    eprintln!(
        "\nCalled through {} receivers: {}. Narrow with --receiver <name>.",
        receivers.len(),
        listed.join(", ")
    );
    Ok(())
}

/// Run the `vera dead-code` command.
pub fn run_dead_code(json: bool) -> Result<()> {
    let config = state::load_runtime_config()?;
    let (cwd, _) = prepare_indexed_repo(&config.indexing)?;
    let results = vera_core::stats::find_dead_symbols(&cwd)?;

    if json {
        println!("{}", serde_json::to_string(&results)?);
    } else if results.is_empty() {
        println!("No dead code found.");
    } else {
        println!("Potentially unused symbols ({} results):\n", results.len());
        for r in &results {
            let stype = r.symbol_type.as_deref().unwrap_or("symbol");
            println!("  {}:{} {} {}", r.file_path, r.line, stype, r.symbol_name);
        }
    }
    Ok(())
}
