//! `vera structural` — agent-oriented structural search intents.

use clap::ValueEnum;

use crate::helpers::{output_results, prepare_indexed_search, timing};
use crate::state;

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum StructuralIntent {
    #[value(alias = "defs")]
    Definitions,
    Env,
    Routes,
    Sql,
    #[value(alias = "impl")]
    Impls,
}

fn kind_for(intent: StructuralIntent) -> vera_core::retrieval::StructuralSearchKind {
    match intent {
        StructuralIntent::Definitions => vera_core::retrieval::StructuralSearchKind::Definitions,
        StructuralIntent::Env => vera_core::retrieval::StructuralSearchKind::EnvReads,
        StructuralIntent::Routes => vera_core::retrieval::StructuralSearchKind::RouteHandlers,
        StructuralIntent::Sql => vera_core::retrieval::StructuralSearchKind::SqlQueries,
        StructuralIntent::Impls => vera_core::retrieval::StructuralSearchKind::Implementations,
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Structural search retains the existing CLI filters and output dispatch interface"
)]
pub fn run(
    intent: StructuralIntent,
    query: Option<&str>,
    limit: Option<usize>,
    filters: &vera_core::types::SearchFilters,
    json_output: bool,
    raw: bool,
    timing: bool,
    git_scope: Option<vera_core::git_scope::GitScope>,
    compact: bool,
) -> anyhow::Result<()> {
    let config = state::load_runtime_config()?;
    let (index_dir, filters) =
        prepare_indexed_search(&config.indexing, filters, git_scope.as_ref())?;

    let kind = kind_for(intent);

    let results = timing::timed("search", || {
        vera_core::retrieval::search_structural(
            &index_dir,
            kind,
            query,
            limit.unwrap_or(20),
            &filters,
        )
    })?;

    timing::timed("output", || {
        output_results(
            &results,
            json_output,
            raw,
            compact,
            config.retrieval.max_output_chars,
        );
        if results.is_empty() {
            crate::helpers::print_no_results_note(&filters, json_output || raw);
        }
    });

    if timing {
        timing::print_timings();
    }

    Ok(())
}
