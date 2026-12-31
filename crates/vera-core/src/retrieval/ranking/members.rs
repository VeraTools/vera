//! Prefer a matching member over the class-like chunk that contains it.
//!
//! A class chunk repeats the code of its methods, and both the structural prior
//! and per-file saturation favour it over them. A question about one method then
//! returns the whole class. When retrieval itself ranked the method higher, the
//! two trade places, which leaves the order of files in that ranking unchanged.
//! Any enclosing chunk repeats its functions this way, so modules count too.

use std::collections::{HashMap, HashSet};

use crate::retrieval::query_classifier::QueryType;
use crate::retrieval::query_utils::result_key;
use crate::types::{SearchResult, SymbolType};

use super::query::QueryFeatures;

/// Whether the query leaves open which kind of symbol it wants.
pub(super) fn accepts_members(features: &QueryFeatures) -> bool {
    features.query_type == QueryType::NaturalLanguage
        && features.exact_identifier.is_none()
        && features.requested_symbol_types.is_empty()
        && !features.mentions_definition
}

/// Record each result's position before ranking priors reorder the pool.
pub(super) fn retrieval_positions(pool: &[SearchResult]) -> HashMap<String, usize> {
    let mut positions = HashMap::with_capacity(pool.len());
    for (position, result) in pool.iter().enumerate() {
        positions.entry(result_key(result)).or_insert(position);
    }
    positions
}

/// Swap each container with the member retrieval ranked highest, if that member
/// was retrieved ahead of the container. A container whose name is in
/// `named_symbols` was asked for and keeps its place.
pub(super) fn surface_members(
    ranked: &mut [SearchResult],
    retrieval_positions: &HashMap<String, usize>,
    named_symbols: &[String],
) {
    let positions: HashMap<String, usize> = ranked
        .iter()
        .map(result_key)
        .filter_map(|key| {
            retrieval_positions
                .get(&key)
                .map(|&position| (key, position))
        })
        .collect();
    let position = |result: &SearchResult| positions.get(&result_key(result)).copied();

    // A swapped container moves down the list, where the loop meets it again.
    let mut handled = HashSet::new();
    for index in 0..ranked.len() {
        let container = &ranked[index];
        let is_named = container
            .symbol_name
            .as_ref()
            .is_some_and(|name| named_symbols.contains(name));
        if is_member(container) || is_named || !handled.insert(result_key(container)) {
            continue;
        }
        let Some(container_position) = position(container) else {
            continue;
        };
        let member = (index + 1..ranked.len())
            .filter(|&candidate| {
                is_member(&ranked[candidate]) && encloses(container, &ranked[candidate])
            })
            .filter_map(|candidate| Some((position(&ranked[candidate])?, candidate)))
            .filter(|&(member_position, _)| member_position < container_position)
            .min();
        if let Some((_, member)) = member {
            ranked.swap(index, member);
        }
    }
}

fn is_member(result: &SearchResult) -> bool {
    matches!(
        result.symbol_type,
        Some(SymbolType::Function | SymbolType::Method)
    )
}

fn encloses(container: &SearchResult, member: &SearchResult) -> bool {
    container.file_path == member.file_path
        && container.line_start <= member.line_start
        && container.line_end >= member.line_end
        && (container.line_start, container.line_end) != (member.line_start, member.line_end)
}
