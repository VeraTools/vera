//! Symbol-aware chunking and Tier 0 fallback.
//!
//! Converts extracted AST symbols into [`Chunk`]s. Handles:
//! - Symbol → chunk mapping with metadata
//! - Large symbol splitting (>configured threshold)
//! - Gap chunks for inter-symbol code (imports, module-level statements)
//! - Tier 0 fallback: sliding-window line-based chunking for unknown languages

use crate::chunk_text::file_name;
use crate::config::IndexingConfig;
use crate::types::{Chunk, Language, SymbolType};

use super::extractor::RawSymbol;

/// Default sliding-window size for Tier 0 fallback (lines).
const TIER0_WINDOW_SIZE: u32 = 50;
/// Default overlap for Tier 0 sliding-window (lines).
const TIER0_OVERLAP: u32 = 10;

/// Line comment markers per language family. Used to recognise doc comments.
fn comment_prefixes(language: Language) -> &'static [&'static str] {
    match language {
        Language::Python
        | Language::Ruby
        | Language::Bash
        | Language::Fish
        | Language::Zsh
        | Language::Yaml
        | Language::Toml
        | Language::Perl
        | Language::R
        | Language::Julia
        | Language::Elixir
        | Language::Dockerfile
        | Language::Nix
        | Language::Hcl
        | Language::Makefile
        | Language::CMake
        | Language::PowerShell
        | Language::Nginx
        | Language::Ini
        | Language::GraphQl => &["#"],
        Language::Lua | Language::Luau | Language::Sql | Language::Haskell | Language::Elm => {
            &["--"]
        }
        Language::Erlang | Language::Matlab => &["%"],
        Language::Fortran => &["!"],
        Language::Clojure | Language::CommonLisp | Language::Scheme | Language::Racket => &[";"],
        Language::OCaml => &["(*"],
        Language::Html | Language::Vue | Language::Astro | Language::Svelte => &["<!--"],
        _ => &["//"],
    }
}

fn block_comment_delimiters(language: Language) -> Option<(&'static str, &'static str)> {
    if language == Language::OCaml {
        return Some(("(*", "*)"));
    }
    if comment_prefixes(language).first() == Some(&"//") {
        return Some(("/*", "*/"));
    }
    None
}

/// True if `line` (already trimmed of leading whitespace) is a single-line comment
/// prefix for `language` (not a C block-comment interior `*`).
fn is_line_comment(line: &str, language: Language) -> bool {
    comment_prefixes(language)
        .iter()
        .any(|prefix| line.starts_with(prefix))
}

/// True if `line` (trimmed of leading whitespace) is an attribute/decorator/template
/// header that may sit between a doc comment and its target declaration.
fn is_attribute_line(line: &str, language: Language) -> bool {
    match language {
        Language::Rust => line.starts_with("#["),
        Language::Python
        | Language::Java
        | Language::Kotlin
        | Language::TypeScript
        | Language::JavaScript
        | Language::Dart
        | Language::Scala => line.starts_with('@'),
        Language::Php => line.starts_with("#["),
        Language::CSharp => line.starts_with('['),
        Language::Cpp => {
            line.starts_with("[[")
                || line.starts_with("template<")
                || line.starts_with("template <")
        }
        _ => false,
    }
}

/// Walk upward from `sym_start` (bounded below by `min_row`) to find the first
/// line of any doc comment attached to this symbol, optionally walking past
/// intervening attribute/decorator lines only when a comment precedes them.
fn find_doc_comment_start(lines: &[&str], sym_start: u32, min_row: u32, language: Language) -> u32 {
    let mut attach_start = sym_start;
    let mut row = sym_start;
    let mut in_block_comment = false;
    let block_delims = block_comment_delimiters(language);

    while row > min_row {
        let Some(raw_line) = lines.get((row - 1) as usize) else {
            break;
        };
        let line = raw_line.trim();
        if in_block_comment {
            if let Some((open, _)) = block_delims
                && line.contains(open)
            {
                in_block_comment = false;
                attach_start = row - 1;
            }
            row -= 1;
            continue;
        }
        if line.is_empty() {
            break; // blank line: any comment above is not attached
        }
        if let Some((open, close)) = block_delims
            && !is_line_comment(line, language)
            && line.ends_with(close)
        {
            if line.starts_with(open) {
                attach_start = row - 1;
                row -= 1;
                continue;
            }
            if !line.contains(open) {
                in_block_comment = true;
                row -= 1;
                continue;
            }
            // A trailing block comment on a code line (e.g. `const X = 1; /* note */`)
            // is not a doc comment for the following item.
            break;
        }
        if is_line_comment(line, language) {
            attach_start = row - 1;
            row -= 1;
            continue;
        }
        if is_attribute_line(line, language) {
            // Keep scanning upward past attributes, but only pull them into
            // `attach_start` if an actual doc comment is found above them.
            row -= 1;
            continue;
        }
        break;
    }

    attach_start
}

#[derive(Clone, Copy)]
struct ActiveContainer {
    start_byte: usize,
    end_byte: usize,
    start_row: u32,
    end_row: u32,
    prev_child_end_row: u32,
}

impl ActiveContainer {
    fn contains(&self, symbol: &RawSymbol) -> bool {
        if self.end_byte > 0 && symbol.end_byte > 0 {
            symbol.start_byte > self.start_byte && symbol.end_byte <= self.end_byte
        } else {
            (symbol.start_row as u32) > self.start_row && (symbol.end_row as u32) <= self.end_row
        }
    }
}

/// Create chunks from extracted symbols (Tier 1A: symbol-aware chunking).
///
/// Produces one chunk per symbol. Large symbols exceeding `max_chunk_lines`
/// are split into sub-chunks with no content gaps. Inter-symbol gaps
/// (imports, blank lines, module-level code) are captured as gap chunks.
pub fn chunks_from_symbols(
    symbols: &[RawSymbol],
    source: &str,
    file_path: &str,
    language: Language,
    config: &IndexingConfig,
) -> Vec<Chunk> {
    let lines: Vec<&str> = source.lines().collect();
    let total_lines = lines.len() as u32;
    let mut chunks = Vec::new();
    let mut chunk_index: u32 = 0;

    // Count how many symbols start or end on each row so symbols sharing a
    // minified line can slice their exact AST byte span instead of copying the
    // full line once per symbol.
    let mut row_symbol_counts: std::collections::HashMap<u32, u32> =
        std::collections::HashMap::new();
    for symbol in symbols {
        let start = symbol.start_row as u32;
        let end = symbol.end_row as u32;
        *row_symbol_counts.entry(start).or_insert(0) += 1;
        if end != start {
            *row_symbol_counts.entry(end).or_insert(0) += 1;
        }
    }

    // Track top-level coverage to identify gaps, plus active containers so
    // nested methods/items still attach their own doc comments.
    let mut covered_end_row: u32 = 0;
    let mut container_stack: Vec<ActiveContainer> = Vec::new();

    for (idx, symbol) in symbols.iter().enumerate() {
        while let Some(top) = container_stack.last() {
            if top.contains(symbol) {
                break;
            }
            container_stack.pop();
        }

        let raw_sym_start = symbol.start_row as u32;
        let sym_end = symbol.end_row as u32;

        // A documentation comment documents the symbol below it; attaching it
        // to the symbol chunk keeps the topical prose, the signature, and the
        // symbol metadata in one retrievable unit instead of stranding the
        // doc text in a symbol-less gap chunk.
        let doc_floor = match container_stack.last() {
            Some(parent) => parent
                .prev_child_end_row
                .max(parent.start_row.saturating_add(1)),
            None => covered_end_row,
        };
        let sym_start = find_doc_comment_start(&lines, raw_sym_start, doc_floor, language);

        let sym_lines = sym_end.saturating_sub(sym_start) + 1;

        // Capture gap before this symbol (imports, blank lines, etc.)
        if sym_start > covered_end_row {
            let gap_content = join_lines(&lines, covered_end_row, sym_start.saturating_sub(1));
            if !gap_content.trim().is_empty() {
                chunks.push(Chunk {
                    id: format!("{file_path}:{chunk_index}"),
                    file_path: file_path.to_string(),
                    line_start: covered_end_row + 1, // 1-based
                    line_end: sym_start,             // 1-based
                    content: gap_content,
                    language,
                    symbol_type: Some(SymbolType::Block),
                    symbol_name: None,
                    part_index: None,
                });
                chunk_index += 1;
            }
        }

        // Split large symbols into sub-chunks (`max_chunk_lines == 0` disables line-count splitting).
        let has_nested_symbol = config.max_chunk_lines > 0
            && sym_lines > config.max_chunk_lines
            && language == Language::Bash
            && symbols[idx + 1..]
                .iter()
                .take_while(|child| child.start_byte < symbol.end_byte)
                .any(|child| {
                    child.start_byte > symbol.start_byte
                        && child.end_byte <= symbol.end_byte
                        && child.end_byte > child.start_byte
                });
        if config.max_chunk_lines > 0 && sym_lines > config.max_chunk_lines && !has_nested_symbol {
            let sub_chunks = split_large_symbol(
                symbol,
                sym_start,
                &lines,
                file_path,
                language,
                config.max_chunk_lines,
                &mut chunk_index,
            );
            chunks.extend(sub_chunks);
        } else {
            let shares_line = row_symbol_counts.get(&raw_sym_start).copied().unwrap_or(0) > 1
                || row_symbol_counts.get(&sym_end).copied().unwrap_or(0) > 1;
            let content = if shares_line
                && sym_start == raw_sym_start
                && symbol.start_byte < symbol.end_byte
                && symbol.end_byte <= source.len()
                && source.is_char_boundary(symbol.start_byte)
                && source.is_char_boundary(symbol.end_byte)
            {
                source[symbol.start_byte..symbol.end_byte].to_string()
            } else {
                join_lines(&lines, sym_start, sym_end)
            };
            chunks.push(Chunk {
                id: format!("{file_path}:{chunk_index}"),
                file_path: file_path.to_string(),
                line_start: sym_start + 1, // 1-based
                line_end: sym_end + 1,     // 1-based
                content,
                language,
                symbol_type: Some(symbol.symbol_type),
                symbol_name: symbol.name.clone(),
                part_index: None,
            });
            chunk_index += 1;
        }

        if let Some(parent) = container_stack.last_mut() {
            parent.prev_child_end_row = parent.prev_child_end_row.max(sym_end.saturating_add(1));
        }

        let this_container = ActiveContainer {
            start_byte: symbol.start_byte,
            end_byte: symbol.end_byte,
            start_row: raw_sym_start,
            end_row: sym_end,
            prev_child_end_row: raw_sym_start.saturating_add(1),
        };
        if symbols
            .get(idx + 1)
            .is_some_and(|next| this_container.contains(next))
        {
            container_stack.push(this_container);
        }

        // Extractors emit a parent (impl, class, namespace) alongside its
        // children, and symbols are sorted by start byte, so the parent is
        // seen first. Advancing monotonically stops a child from rewinding
        // coverage back inside the parent, which would make every span
        // between children look like an uncovered gap.
        covered_end_row = covered_end_row.max(sym_end + 1);
    }

    // Trailing gap after last symbol
    if covered_end_row < total_lines {
        let gap_content = join_lines(&lines, covered_end_row, total_lines.saturating_sub(1));
        if !gap_content.trim().is_empty() {
            chunks.push(Chunk {
                id: format!("{file_path}:{chunk_index}"),
                file_path: file_path.to_string(),
                line_start: covered_end_row + 1, // 1-based
                line_end: total_lines,           // 1-based
                content: gap_content,
                language,
                symbol_type: Some(SymbolType::Block),
                symbol_name: None,
                part_index: None,
            });
        }
    }

    chunks
}

/// Create a single whole-file chunk.
///
/// Used for config and document-like files where the filename and full file
/// context are more important than symbol-level segmentation.
pub fn whole_file_chunk(source: &str, file_path: &str, language: Language) -> Vec<Chunk> {
    if source.trim().is_empty() {
        return Vec::new();
    }

    vec![Chunk {
        id: format!("{file_path}:0"),
        file_path: file_path.to_string(),
        line_start: 1,
        line_end: source.lines().count().max(1) as u32,
        content: source.to_string(),
        language,
        symbol_type: Some(SymbolType::Block),
        symbol_name: Some(file_name(file_path).to_string()),
        part_index: None,
    }]
}

/// Split a large symbol into sub-chunks of at most `max_lines` lines.
///
/// Uses smart boundary detection: prefers splitting after closing braces (`}`),
/// semicolons, or blank lines rather than at arbitrary line counts. Falls back
/// to the hard `max_lines` limit when no good boundary exists nearby.
fn split_large_symbol(
    symbol: &RawSymbol,
    start_row: u32,
    lines: &[&str],
    file_path: &str,
    language: Language,
    max_lines: u32,
    chunk_index: &mut u32,
) -> Vec<Chunk> {
    let max_lines = max_lines.max(1);
    let mut chunks = Vec::new();
    let start = start_row;
    let end = symbol.end_row as u32;
    let mut current = start;
    let mut part = 1u32;

    while current <= end {
        let ideal_end = current.saturating_add(max_lines - 1).min(end);
        let chunk_end = if ideal_end >= end {
            end
        } else {
            find_split_boundary(lines, current, ideal_end, max_lines)
        };
        let content = join_lines(lines, current, chunk_end);
        chunks.push(Chunk {
            id: format!("{file_path}:{}", *chunk_index),
            file_path: file_path.to_string(),
            line_start: current + 1, // 1-based
            line_end: chunk_end + 1, // 1-based
            content,
            language,
            symbol_type: Some(symbol.symbol_type),
            symbol_name: symbol.name.clone(),
            part_index: Some(part),
        });

        *chunk_index += 1;
        part += 1;
        current = chunk_end.saturating_add(1);
    }

    chunks
}

/// Find the best line to split at, searching backward from `ideal_end`.
///
/// Looks for (in priority order): closing brace on its own line, semicolon at
/// end of line, blank line. Searches up to 30% of `max_lines` backward. If no
/// good boundary is found, returns `ideal_end` (hard split).
fn find_split_boundary(lines: &[&str], start: u32, ideal_end: u32, max_lines: u32) -> u32 {
    let lookback = (max_lines * 3 / 10)
        .max(3)
        .min(ideal_end.saturating_sub(start));
    let search_start = ideal_end.saturating_sub(lookback);

    // Pass 1: closing brace alone on a line (strongest boundary).
    for row in (search_start..=ideal_end).rev() {
        let trimmed = lines.get(row as usize).map(|l| l.trim()).unwrap_or("");
        if trimmed == "}" || trimmed == "};" || trimmed == "}," {
            return row;
        }
    }

    // Pass 2: line ending with semicolon or blank line.
    for row in (search_start..=ideal_end).rev() {
        let trimmed = lines.get(row as usize).map(|l| l.trim()).unwrap_or("");
        if trimmed.is_empty() || trimmed.ends_with(';') {
            return row;
        }
    }

    ideal_end
}

/// A Markdown fenced code block marker and its minimum closing length.
#[derive(Clone, Copy)]
struct MarkdownFence {
    marker: char,
    length: usize,
}

fn markdown_fence(line: &str) -> Option<MarkdownFence> {
    let indentation = line.bytes().take_while(|byte| *byte == b' ').count();
    if indentation > 3 {
        return None;
    }

    let rest = &line[indentation..];
    let marker = rest.chars().next()?;
    if marker != '`' && marker != '~' {
        return None;
    }

    let length = rest
        .chars()
        .take_while(|character| *character == marker)
        .count();
    (length >= 3).then_some(MarkdownFence { marker, length })
}

fn markdown_fence_closes(line: &str, fence: MarkdownFence) -> bool {
    let indentation = line.bytes().take_while(|byte| *byte == b' ').count();
    if indentation > 3 {
        return false;
    }

    let rest = &line[indentation..];
    let marker_count = rest
        .chars()
        .take_while(|character| *character == fence.marker)
        .count();
    marker_count >= fence.length && rest.chars().skip(marker_count).all(char::is_whitespace)
}

/// Parse a CommonMark ATX heading (`0..=3` leading spaces, `1..=6` `#`s,
/// followed by space or tab, with non-empty heading text).
fn parse_atx_heading(line: &str) -> Option<&str> {
    let indentation = line.bytes().take_while(|byte| *byte == b' ').count();
    if indentation > 3 {
        return None;
    }
    let rest = &line[indentation..];
    let hashes = rest.bytes().take_while(|byte| *byte == b'#').count();
    if !(1..=6).contains(&hashes) {
        return None;
    }
    let after_hashes = &rest[hashes..];
    if !after_hashes.starts_with([' ', '\t']) {
        return None;
    }
    let heading = after_hashes.trim();
    (!heading.is_empty()).then_some(heading)
}

/// Split a markdown file into section-based chunks.
///
/// Each CommonMark ATX heading (# through ######) starts a new chunk. Content
/// before the first heading becomes a chunk named after the file. This produces
/// better search results than whole-file chunking because each section has a
/// focused topic and heading as its symbol name.
pub fn markdown_section_chunks(source: &str, file_path: &str) -> Vec<Chunk> {
    if source.trim().is_empty() {
        return Vec::new();
    }

    let lines: Vec<&str> = source.lines().collect();
    let mut chunks = Vec::new();
    let mut chunk_index: u32 = 0;

    // Track current section
    let mut section_start: usize = 0;
    let mut section_name: Option<String> = None;
    let mut fence: Option<MarkdownFence> = None;

    for (i, line) in lines.iter().enumerate() {
        if let Some(active_fence) = fence {
            if markdown_fence_closes(line, active_fence) {
                fence = None;
            }
            continue;
        }

        if let Some(opening_fence) = markdown_fence(line) {
            fence = Some(opening_fence);
            continue;
        }

        if let Some(heading) = parse_atx_heading(line) {
            // Flush previous section
            if i > section_start {
                let content = join_lines(&lines, section_start as u32, (i - 1) as u32);
                if !content.trim().is_empty() {
                    let name = section_name
                        .take()
                        .unwrap_or_else(|| file_name(file_path).to_string());
                    chunks.push(Chunk {
                        id: format!("{file_path}:{chunk_index}"),
                        file_path: file_path.to_string(),
                        line_start: section_start as u32 + 1,
                        line_end: i as u32,
                        content,
                        language: Language::Markdown,
                        symbol_type: Some(SymbolType::Block),
                        symbol_name: Some(name),
                        part_index: None,
                    });
                    chunk_index += 1;
                }
            }

            section_start = i;
            section_name = Some(heading.to_string());
        }
    }

    // Flush final section
    let content = join_lines(&lines, section_start as u32, (lines.len() - 1) as u32);
    if !content.trim().is_empty() {
        let name = section_name.unwrap_or_else(|| file_name(file_path).to_string());
        chunks.push(Chunk {
            id: format!("{file_path}:{chunk_index}"),
            file_path: file_path.to_string(),
            line_start: section_start as u32 + 1,
            line_end: lines.len() as u32,
            content,
            language: Language::Markdown,
            symbol_type: Some(SymbolType::Block),
            symbol_name: Some(name),
            part_index: None,
        });
    }

    // If no headings found, fall back to single whole-file chunk
    if chunks.is_empty() {
        return whole_file_chunk(source, file_path, Language::Markdown);
    }

    chunks
}

/// Split an RST file into heading-based chunks.
///
/// `headings` is expected to come from tree-sitter title nodes as
/// `(start_row, title_text)` pairs (0-based rows).
pub fn rst_section_chunks(source: &str, file_path: &str, headings: &[(u32, String)]) -> Vec<Chunk> {
    if source.trim().is_empty() {
        return Vec::new();
    }

    let lines: Vec<&str> = source.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }

    let mut sections: Vec<(usize, String)> = headings
        .iter()
        .filter_map(|(row, title)| {
            let row = *row as usize;
            if row >= lines.len() {
                return None;
            }
            let normalized = title.split_whitespace().collect::<Vec<_>>().join(" ");
            if normalized.is_empty() {
                return None;
            }
            Some((row, normalized))
        })
        .collect();

    sections.sort_by_key(|(row, _)| *row);
    sections.dedup_by(|a, b| a.0 == b.0);

    if sections.is_empty() {
        return whole_file_chunk(source, file_path, Language::Rst);
    }

    let mut chunks = Vec::new();
    let mut chunk_index: u32 = 0;

    let first_start = sections[0].0 as u32;
    if first_start > 0 {
        let preface = join_lines(&lines, 0, first_start.saturating_sub(1));
        if !preface.trim().is_empty() {
            chunks.push(Chunk {
                id: format!("{file_path}:{chunk_index}"),
                file_path: file_path.to_string(),
                line_start: 1,
                line_end: first_start,
                content: preface,
                language: Language::Rst,
                symbol_type: Some(SymbolType::Block),
                symbol_name: Some(file_name(file_path).to_string()),
                part_index: None,
            });
            chunk_index += 1;
        }
    }

    for (idx, (start_row, title)) in sections.iter().enumerate() {
        let end_row = if idx + 1 < sections.len() {
            sections[idx + 1].0.saturating_sub(1)
        } else {
            lines.len().saturating_sub(1)
        };

        if end_row < *start_row {
            continue;
        }

        let content = join_lines(&lines, *start_row as u32, end_row as u32);
        if content.trim().is_empty() {
            continue;
        }

        chunks.push(Chunk {
            id: format!("{file_path}:{chunk_index}"),
            file_path: file_path.to_string(),
            line_start: *start_row as u32 + 1,
            line_end: end_row as u32 + 1,
            content,
            language: Language::Rst,
            symbol_type: Some(SymbolType::Block),
            symbol_name: Some(title.clone()),
            part_index: None,
        });
        chunk_index += 1;
    }

    if chunks.is_empty() {
        return whole_file_chunk(source, file_path, Language::Rst);
    }

    chunks
}

/// Tier 0 fallback: sliding-window line-based chunking.
///
/// Used for files with no tree-sitter grammar support. Produces overlapping
/// chunks of `TIER0_WINDOW_SIZE` lines with `TIER0_OVERLAP` overlap.
pub fn tier0_line_chunks(source: &str, file_path: &str, language: Language) -> Vec<Chunk> {
    let lines: Vec<&str> = source.lines().collect();
    let total = lines.len() as u32;

    if total == 0 {
        return Vec::new();
    }

    let mut chunks = Vec::new();
    let mut start: u32 = 0;
    let mut chunk_index: u32 = 0;
    let step = TIER0_WINDOW_SIZE.saturating_sub(TIER0_OVERLAP);

    while start < total {
        let end = (start + TIER0_WINDOW_SIZE - 1).min(total - 1);
        let content = join_lines(&lines, start, end);

        if !content.trim().is_empty() {
            chunks.push(Chunk {
                id: format!("{file_path}:{chunk_index}"),
                file_path: file_path.to_string(),
                line_start: start + 1, // 1-based
                line_end: end + 1,     // 1-based
                content,
                language,
                symbol_type: Some(SymbolType::Block),
                symbol_name: None,
                part_index: None,
            });
            chunk_index += 1;
        }

        if end + 1 >= total || step == 0 {
            break;
        }
        start += step;
    }

    chunks
}

/// Split a single line exceeding `max_bytes` into UTF-8-valid segments of at
/// most `max_bytes` bytes (or a single scalar if `max_bytes` is smaller than
/// one UTF-8 character).
fn split_long_line(line: &str, max_bytes: usize) -> Vec<&str> {
    let mut segments = Vec::new();
    let mut start = 0usize;
    while start < line.len() {
        let remaining = &line[start..];
        if remaining.len() <= max_bytes {
            segments.push(remaining);
            break;
        }
        let mut end = remaining.floor_char_boundary(max_bytes);
        if end == 0 {
            end = remaining
                .chars()
                .next()
                .map_or(remaining.len(), char::len_utf8);
        }
        segments.push(&remaining[..end]);
        start += end;
    }
    segments
}

/// Split chunks that exceed `max_bytes` into smaller sub-chunks at line
/// boundaries (and at UTF-8 char boundaries when a single line exceeds
/// `max_bytes`).
///
/// Uses a byte-length pre-filter: chunks already under the limit are passed
/// through untouched. When a symbol already split by line count is further
/// split by byte budget, its `part_index` values are renumbered monotonically
/// across the resulting sequence so no `(symbol_name, part_index)` collides.
pub fn split_oversized_chunks(chunks: Vec<Chunk>, max_bytes: usize) -> Vec<Chunk> {
    if max_bytes == 0 {
        return chunks;
    }

    let mut result = Vec::with_capacity(chunks.len());
    let mut needs_renumber = false;

    for chunk in chunks {
        if chunk.content.len() <= max_bytes {
            result.push(chunk);
            continue;
        }

        let lines: Vec<&str> = chunk.content.lines().collect();
        let mut pieces: Vec<(u32, u32, String)> = Vec::new();
        let mut current: usize = 0;

        while current < lines.len() {
            if lines[current].len() > max_bytes {
                let line_num = chunk.line_start + current as u32;
                for segment in split_long_line(lines[current], max_bytes) {
                    pieces.push((line_num, line_num, segment.to_string()));
                }
                current += 1;
                continue;
            }

            let start = current;
            let mut byte_len = lines[current].len();
            current += 1;
            while current < lines.len() {
                let added = 1 + lines[current].len(); // '\n' + line
                if byte_len + added > max_bytes {
                    break;
                }
                byte_len += added;
                current += 1;
            }
            let end = current - 1;
            pieces.push((
                chunk.line_start + start as u32,
                chunk.line_start + end as u32,
                lines[start..=end].join("\n"),
            ));
        }

        if pieces.len() <= 1 {
            if let Some((line_start, line_end, content)) = pieces.into_iter().next() {
                result.push(Chunk {
                    line_start,
                    line_end,
                    content,
                    ..chunk
                });
            }
            continue;
        }

        if chunk.part_index.is_some() {
            needs_renumber = true;
        }

        for (idx, (line_start, line_end, content)) in pieces.into_iter().enumerate() {
            let part = (idx as u32) + 1;
            let part_index = chunk.symbol_name.as_ref().map(|_| part);
            result.push(Chunk {
                id: format!("{}:{part}", chunk.id),
                file_path: chunk.file_path.clone(),
                line_start,
                line_end,
                content,
                language: chunk.language,
                symbol_type: chunk.symbol_type,
                symbol_name: chunk.symbol_name.clone(),
                part_index,
            });
        }
    }

    if needs_renumber {
        let mut i = 0;
        while i < result.len() {
            if result[i].part_index.is_none() || result[i].symbol_name.is_none() {
                i += 1;
                continue;
            }
            fn base_id(id: &str) -> &str {
                // Line-split chunks use `{file}:{idx}:{part}` and byte-split
                // sub-chunks append another `:{sub}`, so compare logical symbol
                // groups without merging adjacent overloaded methods that start
                // fresh at a different `{idx}`.
                let mut parts = id.rsplitn(3, ':');
                let _ = parts.next();
                parts.next().unwrap_or(id)
            }
            let group_id = base_id(&result[i].id).to_string();
            let mut j = i + 1;
            while j < result.len()
                && result[j].part_index.is_some()
                && result[j].file_path == result[i].file_path
                && result[j].symbol_name == result[i].symbol_name
                && result[j].symbol_type == result[i].symbol_type
                && (result[j].part_index != Some(1) || base_id(&result[j].id) == group_id)
            {
                j += 1;
            }
            for (offset, chunk) in result[i..j].iter_mut().enumerate() {
                chunk.part_index = Some((offset as u32) + 1);
            }
            i = j;
        }
    }

    result
}

/// Join lines from `start_row` to `end_row` (inclusive, 0-based) into a string.
fn join_lines(lines: &[&str], start_row: u32, end_row: u32) -> String {
    let start = start_row as usize;
    let end = (end_row as usize).min(lines.len().saturating_sub(1));
    if start > end || start >= lines.len() {
        return String::new();
    }
    lines[start..=end].join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parsing::extractor::RawSymbol;
    use crate::types::SymbolType;

    fn default_config() -> IndexingConfig {
        IndexingConfig {
            max_chunk_lines: 200,
            ..Default::default()
        }
    }

    #[test]
    fn single_symbol_becomes_one_chunk() {
        let source = "fn hello() {\n    println!(\"hi\");\n}\n";
        let symbols = vec![RawSymbol {
            name: Some("hello".to_string()),
            symbol_type: SymbolType::Function,
            start_byte: 0,
            end_byte: source.len(),
            start_row: 0,
            end_row: 2,
        }];
        let chunks = chunks_from_symbols(
            &symbols,
            source,
            "test.rs",
            Language::Rust,
            &default_config(),
        );
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].symbol_name, Some("hello".to_string()));
        assert_eq!(chunks[0].symbol_type, Some(SymbolType::Function));
        assert_eq!(chunks[0].line_start, 1);
        assert_eq!(chunks[0].line_end, 3);
    }

    #[test]
    fn gap_between_symbols_captured() {
        let source = "use std::io;\n\nfn hello() {\n}\n\nfn world() {\n}\n";
        let symbols = vec![
            RawSymbol {
                name: Some("hello".to_string()),
                symbol_type: SymbolType::Function,
                start_byte: 0,
                end_byte: 0,
                start_row: 2,
                end_row: 3,
            },
            RawSymbol {
                name: Some("world".to_string()),
                symbol_type: SymbolType::Function,
                start_byte: 0,
                end_byte: 0,
                start_row: 5,
                end_row: 6,
            },
        ];
        let chunks = chunks_from_symbols(
            &symbols,
            source,
            "test.rs",
            Language::Rust,
            &default_config(),
        );
        // Should have: gap (imports), hello, world
        assert!(
            chunks.len() >= 2,
            "expected >= 2 chunks, got {}",
            chunks.len()
        );
        // First chunk should be the gap (imports)
        assert_eq!(chunks[0].symbol_type, Some(SymbolType::Block));
        assert!(chunks[0].content.contains("use std::io"));
    }

    #[test]
    fn nested_children_emit_no_gap_chunks() {
        // Extractors push the `impl` and each of its methods, sorted by start
        // byte. The span between two methods and the impl's closing brace are
        // already inside the parent chunk and must not be emitted again.
        let source = "impl Token {\n    /// Create a token.\n    fn new() -> Self {\n        Self\n    }\n\n    /// Cancel the token.\n    fn cancel(&self) {}\n}\n";
        let symbols = vec![
            RawSymbol {
                name: Some("Token".to_string()),
                symbol_type: SymbolType::Block,
                start_byte: 0,
                end_byte: source.len(),
                start_row: 0,
                end_row: 8,
            },
            RawSymbol {
                name: Some("new".to_string()),
                symbol_type: SymbolType::Method,
                start_byte: 40,
                end_byte: 80,
                start_row: 2,
                end_row: 4,
            },
            RawSymbol {
                name: Some("cancel".to_string()),
                symbol_type: SymbolType::Method,
                start_byte: 110,
                end_byte: 130,
                start_row: 7,
                end_row: 7,
            },
        ];
        let chunks = chunks_from_symbols(
            &symbols,
            source,
            "token.rs",
            Language::Rust,
            &default_config(),
        );

        let names: Vec<_> = chunks.iter().map(|c| c.symbol_name.clone()).collect();
        assert_eq!(
            names,
            vec![
                Some("Token".to_string()),
                Some("new".to_string()),
                Some("cancel".to_string()),
            ],
            "only the parent and its two children should be chunked, got {chunks:?}"
        );
        assert!(
            !chunks.iter().any(|c| c.content.trim() == "}"),
            "the parent's closing brace must not become its own chunk"
        );
        assert!(
            chunks[1].content.contains("/// Create a token."),
            "nested method `new` should attach its leading doc comment: {:?}",
            chunks[1].content
        );
        assert!(
            chunks[2].content.contains("/// Cancel the token."),
            "nested method `cancel` should attach its leading doc comment: {:?}",
            chunks[2].content
        );
    }

    #[test]
    fn large_bash_dispatcher_keeps_parent_whole_and_emits_case_chunks() {
        let source = r#"function nvm() {
  case "$1" in
    use)
      echo use
      ;;
    deactivate)
      echo deactivate
      ;;
    install)
      echo install
      ;;
    *)
      echo other
      ;;
  esac
}"#;
        let grammar = crate::parsing::languages::tree_sitter_grammar(Language::Bash).unwrap();
        let mut parser = tree_sitter::Parser::new();
        parser.set_language(&grammar).unwrap();
        let tree = parser.parse(source, None).unwrap();
        let symbols =
            crate::parsing::extractor::extract_symbols(&tree, source.as_bytes(), Language::Bash);
        let config = IndexingConfig {
            max_chunk_lines: 4,
            ..Default::default()
        };
        let chunks = chunks_from_symbols(&symbols, source, "nvm.sh", Language::Bash, &config);

        let names: Vec<_> = chunks
            .iter()
            .map(|chunk| chunk.symbol_name.as_deref())
            .collect();
        assert_eq!(
            names,
            vec![
                Some("nvm"),
                Some("nvm use"),
                Some("nvm deactivate"),
                Some("nvm install"),
                Some("nvm *"),
            ]
        );
        assert_eq!((chunks[0].line_start, chunks[0].line_end), (1, 16));
        assert_eq!((chunks[1].line_start, chunks[1].line_end), (3, 5));
        assert_eq!((chunks[2].line_start, chunks[2].line_end), (6, 8));
        assert_eq!((chunks[3].line_start, chunks[3].line_end), (9, 11));
        assert_eq!((chunks[4].line_start, chunks[4].line_end), (12, 14));
        assert!(chunks[0].content.contains("esac"));
        assert!(chunks.iter().all(|chunk| {
            !chunk
                .symbol_name
                .as_deref()
                .unwrap_or_default()
                .contains("part")
        }));
    }

    #[test]
    fn gap_after_nested_parent_still_captured() {
        // Monotonic coverage must not swallow real code that follows the
        // parent, only the spans the parent already covers.
        let source = "impl Token {\n    fn new() -> Self {\n        Self\n    }\n}\n\nstatic REGISTRY: &str = \"tokens\";\n";
        let symbols = vec![
            RawSymbol {
                name: Some("Token".to_string()),
                symbol_type: SymbolType::Block,
                start_byte: 0,
                end_byte: 60,
                start_row: 0,
                end_row: 4,
            },
            RawSymbol {
                name: Some("new".to_string()),
                symbol_type: SymbolType::Method,
                start_byte: 17,
                end_byte: 55,
                start_row: 1,
                end_row: 3,
            },
        ];
        let chunks = chunks_from_symbols(
            &symbols,
            source,
            "token.rs",
            Language::Rust,
            &default_config(),
        );

        let names: Vec<_> = chunks.iter().map(|c| c.symbol_name.clone()).collect();
        assert_eq!(
            names,
            vec![Some("Token".to_string()), Some("new".to_string()), None],
            "the parent and its child must still be chunked before the trailing gap, got {chunks:?}"
        );

        let trailing = chunks
            .iter()
            .find(|c| c.symbol_name.is_none())
            .expect("trailing top-level code should still produce a gap chunk");
        assert_eq!(trailing.symbol_type, Some(SymbolType::Block));
        assert_eq!(trailing.line_start, 6);
        assert_eq!(trailing.line_end, 7);
        assert!(trailing.content.contains("static REGISTRY"));
    }

    #[test]
    fn large_symbol_split_into_sub_chunks() {
        // Create a large function (10 lines, with max_chunk_lines=3)
        let mut lines = vec!["fn big() {".to_string()];
        for i in 0..8 {
            lines.push(format!("    let x{i} = {i};"));
        }
        lines.push("}".to_string());
        let source = lines.join("\n");

        let symbols = vec![RawSymbol {
            name: Some("big".to_string()),
            symbol_type: SymbolType::Function,
            start_byte: 0,
            end_byte: source.len(),
            start_row: 0,
            end_row: 9,
        }];

        let config = IndexingConfig {
            max_chunk_lines: 3,
            ..Default::default()
        };
        let chunks = chunks_from_symbols(&symbols, &source, "test.rs", Language::Rust, &config);

        // 10 lines / 3 lines per chunk = 4 sub-chunks (3+3+3+1)
        assert_eq!(
            chunks.len(),
            4,
            "expected 4 sub-chunks, got {}",
            chunks.len()
        );

        // Verify no content gaps: reconstruct and compare
        let mut all_content = String::new();
        for (i, chunk) in chunks.iter().enumerate() {
            if i > 0 {
                all_content.push('\n');
            }
            all_content.push_str(&chunk.content);
            // Sub-chunks store bare name plus part_index
            assert_eq!(
                chunk.symbol_name.as_deref(),
                Some("big"),
                "sub-chunk should store bare name"
            );
            assert_eq!(
                chunk.part_index,
                Some((i as u32) + 1),
                "sub-chunk part_index should be 1-based"
            );
            assert_eq!(
                chunk.display_name(),
                Some(format!("big (part {})", i + 1)),
                "display name should compose suffix"
            );
        }
        assert_eq!(all_content, source);
    }

    #[test]
    fn tier0_fallback_produces_chunks() {
        let mut lines = Vec::new();
        for i in 0..120 {
            lines.push(format!("line {i}"));
        }
        let source = lines.join("\n");

        let chunks = tier0_line_chunks(&source, "data.xyz", Language::Unknown);
        // 120 lines, window=50, overlap=10, step=40
        // Chunks: [0..49], [40..89], [80..119] = 3 chunks
        assert_eq!(
            chunks.len(),
            3,
            "expected 3 tier0 chunks, got {}",
            chunks.len()
        );

        // All chunks should have Block type
        for chunk in &chunks {
            assert_eq!(chunk.symbol_type, Some(SymbolType::Block));
            assert_eq!(chunk.language, Language::Unknown);
        }

        // First chunk starts at line 1
        assert_eq!(chunks[0].line_start, 1);
        assert_eq!(chunks[0].line_end, 50);

        // Second chunk overlaps
        assert_eq!(chunks[1].line_start, 41);
        assert_eq!(chunks[1].line_end, 90);
    }

    #[test]
    fn tier0_empty_source_no_chunks() {
        let chunks = tier0_line_chunks("", "empty.xyz", Language::Unknown);
        assert!(chunks.is_empty());
    }

    #[test]
    fn tier0_small_file_one_chunk() {
        let source = "line 1\nline 2\nline 3";
        let chunks = tier0_line_chunks(source, "small.xyz", Language::Unknown);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].line_start, 1);
        assert_eq!(chunks[0].line_end, 3);
    }

    #[test]
    fn chunks_have_correct_file_path() {
        let source = "fn foo() {}\n";
        let symbols = vec![RawSymbol {
            name: Some("foo".to_string()),
            symbol_type: SymbolType::Function,
            start_byte: 0,
            end_byte: source.len(),
            start_row: 0,
            end_row: 0,
        }];
        let chunks = chunks_from_symbols(
            &symbols,
            source,
            "src/lib.rs",
            Language::Rust,
            &default_config(),
        );
        assert_eq!(chunks[0].file_path, "src/lib.rs");
    }

    #[test]
    fn chunks_have_unique_ids() {
        let source = "fn a() {}\nfn b() {}\n";
        let symbols = vec![
            RawSymbol {
                name: Some("a".to_string()),
                symbol_type: SymbolType::Function,
                start_byte: 0,
                end_byte: 0,
                start_row: 0,
                end_row: 0,
            },
            RawSymbol {
                name: Some("b".to_string()),
                symbol_type: SymbolType::Function,
                start_byte: 0,
                end_byte: 0,
                start_row: 1,
                end_row: 1,
            },
        ];
        let chunks = chunks_from_symbols(
            &symbols,
            source,
            "test.rs",
            Language::Rust,
            &default_config(),
        );
        let ids: Vec<_> = chunks.iter().map(|c| &c.id).collect();
        let unique: std::collections::HashSet<_> = ids.iter().collect();
        assert_eq!(ids.len(), unique.len(), "all chunk IDs should be unique");
    }

    #[test]
    fn whole_file_chunk_uses_filename_as_symbol() {
        let chunks = whole_file_chunk("[workspace]\nmembers = []\n", "Cargo.toml", Language::Toml);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].symbol_name.as_deref(), Some("Cargo.toml"));
        assert_eq!(chunks[0].line_start, 1);
        assert_eq!(chunks[0].line_end, 2);
    }

    #[test]
    fn markdown_fenced_comments_do_not_start_sections() {
        let source =
            "# Real Title\n\n```python\n# this is a comment\nx = 1\n```\n## Next Title\ntext\n";

        let chunks = markdown_section_chunks(source, "README.md");

        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].symbol_name.as_deref(), Some("Real Title"));
        assert!(chunks[0].content.contains("# this is a comment"));
        assert_eq!(chunks[1].symbol_name.as_deref(), Some("Next Title"));
    }

    #[test]
    fn markdown_fences_support_tildes_and_commonmark_indentation() {
        let source = "# Title\n\n   ~~~yaml\n   # not a heading\n   ~~~\n## Next\n";

        let chunks = markdown_section_chunks(source, "README.md");

        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].symbol_name.as_deref(), Some("Title"));
        assert!(
            !chunks[0]
                .symbol_name
                .as_deref()
                .unwrap()
                .contains("not a heading")
        );
        assert_eq!(chunks[1].symbol_name.as_deref(), Some("Next"));
    }

    #[test]
    fn markdown_unclosed_fence_keeps_following_hashes_in_section() {
        let source = "# Title\n\n~~~python\n# comment\n## not a heading\n";

        let chunks = markdown_section_chunks(source, "README.md");

        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].symbol_name.as_deref(), Some("Title"));
        assert!(chunks[0].content.contains("## not a heading"));
    }

    #[test]
    fn line_count_split_stores_bare_name_and_part_index() {
        let mut lines = vec!["fn big() {".to_string()];
        for i in 0..8 {
            lines.push(format!("    let x{i} = {i};"));
        }
        lines.push("}".to_string());
        let source = lines.join("\n");
        let symbols = vec![RawSymbol {
            name: Some("big".to_string()),
            symbol_type: SymbolType::Function,
            start_byte: 0,
            end_byte: source.len(),
            start_row: 0,
            end_row: 9,
        }];
        let config = IndexingConfig {
            max_chunk_lines: 3,
            ..Default::default()
        };
        let chunks = chunks_from_symbols(&symbols, &source, "test.rs", Language::Rust, &config);
        assert!(chunks.len() > 1);
        for (idx, chunk) in chunks.iter().enumerate() {
            assert_eq!(chunk.symbol_name.as_deref(), Some("big"));
            assert_eq!(chunk.part_index, Some((idx as u32) + 1));
            assert_eq!(
                chunk.display_name(),
                Some(format!("big (part {})", idx + 1))
            );
        }
    }

    #[test]
    fn byte_budget_single_part_stays_bare() {
        let content = "fn tiny() { let x = 1; }".to_string();
        let chunk = Chunk {
            id: "src/lib.rs:0".to_string(),
            file_path: "src/lib.rs".to_string(),
            line_start: 1,
            line_end: 1,
            content: content.clone(),
            language: Language::Rust,
            symbol_type: Some(SymbolType::Function),
            symbol_name: Some("tiny".to_string()),
            part_index: None,
        };
        let result = split_oversized_chunks(vec![chunk.clone()], 10_000);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].id, chunk.id);
        assert_eq!(result[0].symbol_name.as_deref(), Some("tiny"));
        assert_eq!(result[0].part_index, None);
        assert_eq!(result[0].display_name().as_deref(), Some("tiny"));
    }

    #[test]
    fn byte_budget_split_stores_bare_and_part_index() {
        let lines: Vec<String> = (0..30).map(|i| format!("line {i} content")).collect();
        let content = lines.join("\n");
        let chunk = Chunk {
            id: "src/large.rs:0".to_string(),
            file_path: "src/large.rs".to_string(),
            line_start: 1,
            line_end: 30,
            content,
            language: Language::Rust,
            symbol_type: Some(SymbolType::Function),
            symbol_name: Some("LargeFn".to_string()),
            part_index: None,
        };
        // Force split with tiny max_bytes
        let result = split_oversized_chunks(vec![chunk], 50);
        assert!(result.len() > 1);
        for (idx, c) in result.iter().enumerate() {
            assert_eq!(c.symbol_name.as_deref(), Some("LargeFn"));
            assert_eq!(c.part_index, Some((idx as u32) + 1));
            assert_eq!(
                c.display_name(),
                Some(format!("LargeFn (part {})", idx + 1))
            );
            assert_eq!(c.id, format!("src/large.rs:0:{}", idx + 1));
        }
    }

    #[test]
    fn literal_part_suffix_is_verbatim() {
        // Symbol legitimately named "foo (part 2)" should not be decomposed
        let source = "fn foo() {}\n";
        let symbols = vec![RawSymbol {
            name: Some("foo (part 2)".to_string()),
            symbol_type: SymbolType::Function,
            start_byte: 0,
            end_byte: source.len(),
            start_row: 0,
            end_row: 0,
        }];
        let chunks = chunks_from_symbols(
            &symbols,
            source,
            "test.rs",
            Language::Rust,
            &default_config(),
        );
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].symbol_name.as_deref(), Some("foo (part 2)"));
        assert_eq!(chunks[0].part_index, None);
        assert_eq!(chunks[0].display_name().as_deref(), Some("foo (part 2)"));
    }

    #[test]
    fn display_helper_is_single_source() {
        // Compose is the single source; decompose never used for identity
        assert_eq!(
            crate::types::display_symbol_name("myfn", Some(2)),
            "myfn (part 2)"
        );
        assert_eq!(crate::types::display_symbol_name("myfn", None), "myfn");
        assert_eq!(
            crate::types::display_symbol_name("foo (part 2)", None),
            "foo (part 2)"
        );
        assert_eq!(
            crate::types::display_symbol_name("foo (part 2)", Some(1)),
            "foo (part 2) (part 1)"
        );
    }

    #[test]
    fn split_threshold_probes_are_uniform_across_sites() {
        // SizeProbe190 (≈198 lines, below threshold) must remain single-part
        // and SizeProbe195/200 (>200 lines) must split, all storing bare names.
        // This exercises the line-count split site uniformly.
        for (probe, expected_parts) in [
            ("SizeProbe190", 1),
            ("SizeProbe195", 2),
            ("SizeProbe200", 2),
        ] {
            let line_count = match probe {
                "SizeProbe190" => 198,
                "SizeProbe195" => 203,
                _ => 208,
            };
            let mut lines = vec![format!("export function {probe}() {{")];
            for i in 0..(line_count - 2) {
                lines.push(format!("  const line{i} = {i};"));
            }
            lines.push("}".to_string());
            let source = lines.join("\n");
            let symbols = vec![RawSymbol {
                name: Some(probe.to_string()),
                symbol_type: SymbolType::Function,
                start_byte: 0,
                end_byte: source.len(),
                start_row: 0,
                end_row: line_count - 1,
            }];
            let chunks = chunks_from_symbols(
                &symbols,
                &source,
                &format!("src/sizes/{probe}.tsx"),
                Language::TypeScript,
                &default_config(),
            );
            let probe_chunks: Vec<_> = chunks
                .iter()
                .filter(|c| c.symbol_name.as_deref() == Some(probe))
                .collect();
            if expected_parts == 1 {
                assert_eq!(
                    probe_chunks.len(),
                    1,
                    "{probe} should not split: got {} chunks",
                    probe_chunks.len()
                );
                assert_eq!(probe_chunks[0].part_index, None);
            } else {
                assert!(
                    probe_chunks.len() >= 2,
                    "{probe} should split: got {} chunks",
                    probe_chunks.len()
                );
                for (idx, chunk) in probe_chunks.iter().enumerate() {
                    assert_eq!(
                        chunk.symbol_name.as_deref(),
                        Some(probe),
                        "split parts must keep bare name"
                    );
                    assert_eq!(chunk.part_index, Some((idx as u32) + 1));
                }
            }
        }

        // Byte-budget site must produce the same bare + part_index shape.
        let content = "line content\n".repeat(50);
        let chunk = Chunk {
            id: "src/large.rs:0".to_string(),
            file_path: "src/large.rs".to_string(),
            line_start: 1,
            line_end: 50,
            content: content.clone(),
            language: Language::Rust,
            symbol_type: Some(SymbolType::Function),
            symbol_name: Some("ByteProbe".to_string()),
            part_index: None,
        };
        let unsplit = split_oversized_chunks(vec![chunk.clone()], 10_000);
        assert_eq!(unsplit.len(), 1);
        assert_eq!(unsplit[0].symbol_name.as_deref(), Some("ByteProbe"));
        assert_eq!(unsplit[0].part_index, None);

        let split = split_oversized_chunks(vec![chunk], 200);
        assert!(split.len() >= 2);
        for (idx, c) in split.iter().enumerate() {
            assert_eq!(c.symbol_name.as_deref(), Some("ByteProbe"));
            assert_eq!(c.part_index, Some((idx as u32) + 1));
        }
    }

    #[test]
    fn max_chunk_lines_zero_disables_line_splitting_without_panic() {
        let source = "fn a() {\n    let x = 1;\n    let y = 2;\n}\n";
        let symbols = vec![RawSymbol {
            name: Some("a".to_string()),
            symbol_type: SymbolType::Function,
            start_byte: 0,
            end_byte: source.len(),
            start_row: 0,
            end_row: 3,
        }];
        let config = IndexingConfig {
            max_chunk_lines: 0,
            ..Default::default()
        };
        let chunks = chunks_from_symbols(&symbols, source, "test.rs", Language::Rust, &config);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].part_index, None);
    }

    #[test]
    fn shared_minified_line_slices_by_ast_byte_span() {
        let mut source = String::new();
        let mut symbols = Vec::new();
        for i in 0..50 {
            let start = source.len();
            let decl = format!("function f{i}(){{return {i};}}");
            source.push_str(&decl);
            let end = source.len();
            symbols.push(RawSymbol {
                name: Some(format!("f{i}")),
                symbol_type: SymbolType::Function,
                start_byte: start,
                end_byte: end,
                start_row: 0,
                end_row: 0,
            });
        }
        let chunks = chunks_from_symbols(
            &symbols,
            &source,
            "bundle.js",
            Language::JavaScript,
            &default_config(),
        );
        assert_eq!(chunks.len(), 50);
        let total_bytes: usize = chunks.iter().map(|c| c.content.len()).sum();
        assert_eq!(total_bytes, source.len());
    }

    #[test]
    fn single_oversized_line_is_split_at_utf8_boundaries() {
        let chunk = Chunk {
            id: "min.js:0".to_string(),
            file_path: "min.js".to_string(),
            line_start: 1,
            line_end: 1,
            content: "é".repeat(40), // 80 bytes on one line
            language: Language::JavaScript,
            symbol_type: Some(SymbolType::Block),
            symbol_name: Some("min.js".to_string()),
            part_index: None,
        };
        let split = split_oversized_chunks(vec![chunk], 25);
        assert!(split.len() >= 4);
        assert!(split.iter().all(|c| c.content.len() <= 25));
        let reconstructed: String = split.iter().map(|c| c.content.as_str()).collect();
        assert_eq!(reconstructed, "é".repeat(40));
    }

    #[test]
    fn byte_splitting_preserves_monotonic_part_indices_across_line_splits() {
        let make_part = |part: u32| {
            Chunk {
            id: format!("big.rs:{}", part - 1),
            file_path: "big.rs".to_string(),
            line_start: (part - 1) * 4 + 1,
            line_end: part * 4,
            content: "let value = 1234567890;\nlet next = 1234567890;\nlet third = 1234567890;\nlet fourth = 1234567890;".to_string(),
            language: Language::Rust,
            symbol_type: Some(SymbolType::Function),
            symbol_name: Some("huge".to_string()),
            part_index: Some(part),
        }
        };
        let split = split_oversized_chunks(vec![make_part(1), make_part(2)], 50);
        assert!(split.len() >= 4);
        let parts: Vec<_> = split.iter().map(|c| c.part_index).collect();
        let expected: Vec<_> = (1..=split.len() as u32).map(Some).collect();
        assert_eq!(parts, expected);
    }

    #[test]
    fn doc_comment_attaches_past_attributes_and_ignores_pointer_deref() {
        let source = "/// Computes the answer.\n#[inline]\nfn answer() -> i32 { 42 }\n";
        let symbols = vec![RawSymbol {
            name: Some("answer".to_string()),
            symbol_type: SymbolType::Function,
            start_byte: source.find("fn answer").unwrap(),
            end_byte: source.len(),
            start_row: 2,
            end_row: 2,
        }];
        let chunks = chunks_from_symbols(
            &symbols,
            source,
            "lib.rs",
            Language::Rust,
            &default_config(),
        );
        assert_eq!(chunks.len(), 1);
        assert!(chunks[0].content.contains("/// Computes the answer."));
        assert!(chunks[0].content.contains("#[inline]"));

        let c_source = "*ptr = 0;\nvoid reset(void) {}\n";
        let c_symbols = vec![RawSymbol {
            name: Some("reset".to_string()),
            symbol_type: SymbolType::Function,
            start_byte: c_source.find("void reset").unwrap(),
            end_byte: c_source.len(),
            start_row: 1,
            end_row: 1,
        }];
        let c_chunks =
            chunks_from_symbols(&c_symbols, c_source, "a.c", Language::C, &default_config());
        let reset = c_chunks
            .iter()
            .find(|c| c.symbol_name.as_deref() == Some("reset"))
            .unwrap();
        assert!(!reset.content.contains("*ptr = 0;"));
    }

    #[test]
    fn tier0_does_not_emit_duplicate_tail_chunk_for_50_lines() {
        let source = (1..=50)
            .map(|i| format!("line {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        let chunks = tier0_line_chunks(&source, "fifty.xyz", Language::Unknown);
        assert_eq!(chunks.len(), 1);
        assert_eq!((chunks[0].line_start, chunks[0].line_end), (1, 50));
    }

    #[test]
    fn markdown_ignores_indented_code_hashtags_and_empty_headings() {
        let source = "# Real\n\n    # indented comment\n#hashtag prose\n### \n## Next\nbody\n";
        let chunks = markdown_section_chunks(source, "README.md");
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].symbol_name.as_deref(), Some("Real"));
        assert!(chunks[0].content.contains("# indented comment"));
        assert!(chunks[0].content.contains("#hashtag prose"));
        assert_eq!(chunks[1].symbol_name.as_deref(), Some("Next"));
    }

    // ── Issue #196 hypothesis: ~750-char chunks (DEFAULT OFF, byte-identical when off) ──
}
