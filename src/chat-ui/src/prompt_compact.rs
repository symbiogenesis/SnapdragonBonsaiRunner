//! Lossless prompt and text-attachment formatting compaction with control-token safety.
#![forbid(unsafe_code)]

const PIPE_SPELLINGS: &[&str] = &[
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|object_ref_start|>",
    "<|object_ref_end|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|quad_start|>",
    "<|quad_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|fim_pad|>",
    "<|repo_name|>",
    "<|file_sep|>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<|audio_pad|>",
];
const SLASH_SPELLINGS: &[&str] = &["</tool_call>", "</tool_response>", "</think>"];
const T_SPELLINGS: &[&str] = &[
    "<tool_call>",
    "<tool_response>",
    "<think>",
    "<tts_pad>",
    "<tts_text_bos>",
    "<tts_text_eod>",
    "<tts_text_bos_single>",
];

/// Exact 33-token Qwen/Bonsai control-token detector aligned with `bonsai-broker`.
pub(crate) fn contains_control_tokens(text: &str) -> bool {
    let bytes = text.as_bytes();
    memchr::memchr_iter(b'<', bytes).any(|offset| {
        let remainder = &bytes[offset..];
        let candidates = match remainder.get(1) {
            Some(b'|') => PIPE_SPELLINGS,
            Some(b'/') => SLASH_SPELLINGS,
            Some(b't') => T_SPELLINGS,
            _ => return false,
        };
        candidates
            .iter()
            .any(|spelling| remainder.starts_with(spelling.as_bytes()))
    })
}

/// Returns the longest contiguous run of `` ` `` characters in `text`.
pub(crate) fn longest_backtick_run(text: &str) -> usize {
    let mut best = 0_usize;
    let mut current = 0_usize;
    for ch in text.chars() {
        if ch == '`' {
            current += 1;
            best = best.max(current);
        } else {
            current = 0;
        }
    }
    best
}

fn trim_end_horizontal(text: &str) -> &str {
    text.trim_end_matches([' ', '\t'])
}

#[derive(Clone, Copy)]
struct LineSlice<'a> {
    content: &'a str,
    has_terminator: bool,
}

fn split_normalized_lines(text: &str) -> Vec<LineSlice<'_>> {
    let bytes = text.as_bytes();
    let mut lines = Vec::new();
    let mut start = 0_usize;
    let mut i = 0_usize;
    while i < bytes.len() {
        if bytes[i] == b'\r' {
            let term_len = if bytes.get(i + 1) == Some(&b'\n') {
                2
            } else {
                1
            };
            lines.push(LineSlice {
                content: &text[start..i],
                has_terminator: true,
            });
            i += term_len;
            start = i;
        } else if bytes[i] == b'\n' {
            lines.push(LineSlice {
                content: &text[start..i],
                has_terminator: true,
            });
            i += 1;
            start = i;
        } else {
            i += 1;
        }
    }
    if start < bytes.len() {
        lines.push(LineSlice {
            content: &text[start..],
            has_terminator: false,
        });
    }
    lines
}

/// Losslessly compacts imported text attachments while preserving exact line count,
/// leading indentation, and presence/absence of a trailing newline.
pub(crate) fn compact_attachment_text(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    let lines = split_normalized_lines(text);
    let mut out = String::with_capacity(text.len());
    for line in lines {
        out.push_str(trim_end_horizontal(line.content));
        if line.has_terminator {
            out.push('\n');
        }
    }
    if out.len() > text.len() || (!contains_control_tokens(text) && contains_control_tokens(&out)) {
        return text.replace("\r\n", "\n");
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct CodeFence {
    ch: char,
    len: usize,
}

fn parse_opening_fence(line: &str) -> Option<CodeFence> {
    let bytes = line.as_bytes();
    let indent = bytes.iter().take(3).take_while(|&&b| b == b' ').count();
    let rest = &line[indent..];
    let first = rest.chars().next()?;
    if first != '`' && first != '~' {
        return None;
    }
    let len = rest.chars().take_while(|&ch| ch == first).count();
    if len < 3 {
        return None;
    }
    let info = &rest[len..];
    if first == '`' && info.contains('`') {
        return None;
    }
    Some(CodeFence { ch: first, len })
}

fn is_closing_fence(line: &str, open: CodeFence) -> bool {
    let bytes = line.as_bytes();
    let indent = bytes.iter().take(3).take_while(|&&b| b == b' ').count();
    let rest = trim_end_horizontal(&line[indent..]);
    let mut len = 0_usize;
    for ch in rest.chars() {
        if ch != open.ch {
            return false;
        }
        len += 1;
    }
    len >= open.len
}

fn find_matching_backticks(bytes: &[u8], start: usize, run_len: usize) -> Option<usize> {
    let mut i = start;
    while i < bytes.len() {
        if bytes[i] == b'`' {
            let mut count = 0_usize;
            while bytes.get(i + count) == Some(&b'`') {
                count += 1;
            }
            if count == run_len {
                return Some(i + count);
            }
            i += count;
        } else {
            i += 1;
        }
    }
    None
}

fn unescaped_pipe_offsets(line: &str) -> Vec<usize> {
    let bytes = line.as_bytes();
    let mut offsets = Vec::new();
    let mut i = 0_usize;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => {
                // Skip the backslash and the following UTF-8 character so escaped
                // pipes (`\|`) or escaped backticks are ignored while `\\|` stays unescaped.
                i += 1;
                if let Some(ch) = line[i..].chars().next() {
                    i += ch.len_utf8();
                }
            }
            b'`' => {
                let mut run_len = 0_usize;
                while bytes.get(i + run_len) == Some(&b'`') {
                    run_len += 1;
                }
                if let Some(end) = find_matching_backticks(bytes, i + run_len, run_len) {
                    i = end;
                } else {
                    i += run_len;
                }
            }
            b'|' => {
                offsets.push(i);
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }
    offsets
}

fn is_horizontal_blank(s: &str) -> bool {
    s.bytes().all(|b| b == b' ' || b == b'\t')
}

fn split_table_cells(line: &str) -> Option<Vec<&str>> {
    let pipes = unescaped_pipe_offsets(line);
    let first = *pipes.first()?;
    let last = *pipes.last()?;
    let has_leading = is_horizontal_blank(&line[..first]);
    let has_trailing = is_horizontal_blank(&line[last + 1..]) && (!has_leading || pipes.len() >= 2);

    let mut cells = Vec::with_capacity(pipes.len() + 1);
    if !has_leading {
        cells.push(line[..first].trim_matches([' ', '\t']));
    }
    for window in pipes.windows(2) {
        cells.push(line[window[0] + 1..window[1]].trim_matches([' ', '\t']));
    }
    if !has_trailing {
        cells.push(line[last + 1..].trim_matches([' ', '\t']));
    }
    if cells.is_empty() {
        return None;
    }
    Some(cells)
}

fn parse_delimiter_cell(cell: &str) -> Option<&'static str> {
    if cell.is_empty() {
        return None;
    }
    let left_colon = cell.starts_with(':');
    let right_colon = cell.ends_with(':');
    let start = usize::from(left_colon);
    let end = cell.len().saturating_sub(usize::from(right_colon));
    if start >= end {
        return None;
    }
    let dashes = &cell[start..end];
    if dashes.is_empty() || !dashes.bytes().all(|b| b == b'-') {
        return None;
    }
    Some(match (left_colon, right_colon) {
        (true, true) => ":---:",
        (true, false) => ":---",
        (false, true) => "---:",
        (false, false) => "---",
    })
}

fn parse_delimiter_row(line: &str, expected_cols: usize) -> Option<Vec<&'static str>> {
    let cells = split_table_cells(line)?;
    if cells.len() != expected_cols {
        return None;
    }
    cells.into_iter().map(parse_delimiter_cell).collect()
}

fn format_table_data_row(out: &mut String, cells: &[&str]) {
    out.push('|');
    for cell in cells {
        if cell.is_empty() {
            out.push_str(" |");
        } else {
            out.push(' ');
            out.push_str(cell);
            out.push_str(" |");
        }
    }
}

fn format_delimiter_row(out: &mut String, delimiters: &[&str]) {
    out.push('|');
    for delimiter in delimiters {
        out.push_str(delimiter);
        out.push('|');
    }
}

fn try_compact_table(lines: &[&str], start: usize) -> Option<(usize, String)> {
    let header_line = lines.get(start)?;
    if header_line.starts_with("    ")
        || header_line.starts_with('\t')
        || parse_opening_fence(header_line).is_some()
    {
        return None;
    }
    let delimiter_line = lines.get(start + 1)?;
    if parse_opening_fence(delimiter_line).is_some() {
        return None;
    }
    let header_cells = split_table_cells(header_line)?;
    let delimiters = parse_delimiter_row(delimiter_line, header_cells.len())?;

    let mut body_rows: Vec<Vec<&str>> = Vec::new();
    let mut end = start + 2;
    while let Some(&row_line) = lines.get(end) {
        if row_line.is_empty() || parse_opening_fence(row_line).is_some() {
            break;
        }
        let Some(row_cells) = split_table_cells(row_line) else {
            break;
        };
        body_rows.push(row_cells);
        end += 1;
    }

    let original_bytes: usize = lines[start..end]
        .iter()
        .map(|line| line.len())
        .sum::<usize>()
        .saturating_add(end - start - 1);

    let mut compacted = String::with_capacity(original_bytes);
    format_table_data_row(&mut compacted, &header_cells);
    compacted.push('\n');
    format_delimiter_row(&mut compacted, &delimiters);
    for row_cells in &body_rows {
        compacted.push('\n');
        format_table_data_row(&mut compacted, row_cells);
    }

    if compacted.len() < original_bytes {
        Some((end, compacted))
    } else {
        None
    }
}

fn collapse_divider_line(line: &str) -> Option<&'static str> {
    let trimmed = line.trim_matches([' ', '\t']);
    let mut chars = trimmed.chars();
    let first = chars.next()?;
    let replacement = match first {
        '-' | '─' | '━' | '═' => "---",
        '=' => "===",
        '_' => "___",
        '*' => "***",
        _ => return None,
    };
    let mut count = 1_usize;
    for ch in chars {
        if ch != first {
            return None;
        }
        count += 1;
    }
    (count >= 6).then_some(replacement)
}

/// Losslessly compacts user-prompt and memory-card formatting outside fenced code blocks
/// without altering meaning, word spacing, or code contents.
pub(crate) fn compact_prompt_text(text: &str) -> String {
    let stripped = text.strip_prefix('\u{FEFF}').unwrap_or(text).trim();
    if stripped.is_empty() {
        return String::new();
    }
    let normalized_lines: Vec<&str> = split_normalized_lines(stripped)
        .into_iter()
        .map(|line| trim_end_horizontal(line.content))
        .collect();

    let mut out = String::with_capacity(stripped.len());
    let mut fence: Option<CodeFence> = None;
    let mut blank_run = 0_usize;
    let mut idx = 0_usize;

    while idx < normalized_lines.len() {
        let line = normalized_lines[idx];
        if let Some(open) = fence {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(line);
            if is_closing_fence(line, open) {
                fence = None;
            }
            blank_run = 0;
            idx += 1;
            continue;
        }

        if let Some(open) = parse_opening_fence(line) {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(line);
            fence = Some(open);
            blank_run = 0;
            idx += 1;
            continue;
        }

        if line.is_empty() {
            if blank_run == 0 && !out.is_empty() {
                out.push('\n');
                blank_run = 1;
            }
            idx += 1;
            continue;
        }

        if let Some((next_idx, compacted_table)) = try_compact_table(&normalized_lines, idx) {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&compacted_table);
            blank_run = 0;
            idx = next_idx;
            continue;
        }

        if !out.is_empty() {
            out.push('\n');
        }
        if let Some(divider) = collapse_divider_line(line) {
            out.push_str(divider);
        } else {
            out.push_str(line);
        }
        blank_run = 0;
        idx += 1;
    }

    if out.len() > text.len() || (!contains_control_tokens(text) && contains_control_tokens(&out)) {
        return stripped.to_owned();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_attachment_text_normalizes_line_endings_and_trailing_space_only() {
        assert_eq!(compact_attachment_text(""), "");
        let input = "  fn main() {   \r\n    let x = 1;\t \r\n\r\n\t   \r}\t\r\n";
        let expected = "  fn main() {\n    let x = 1;\n\n\n}\n";
        let actual = compact_attachment_text(input);
        assert_eq!(actual, expected);
        assert_eq!(actual.lines().count(), 5);
        assert_eq!(compact_attachment_text("  no newline  "), "  no newline");
        assert!(actual.len() <= input.len());
    }

    #[test]
    fn compact_prompt_text_strips_bom_crlf_trailing_ws_and_collapses_blank_runs() {
        let input = "\u{FEFF}  \r\nFirst line   \r\n\r\n\r\n\r\nSecond line\t \rThird line  \n\n\n";
        let expected = "First line\n\nSecond line\nThird line";
        let actual = compact_prompt_text(input);
        assert_eq!(actual, expected);
        assert!(actual.len() <= input.len());
        assert_eq!(compact_prompt_text(&actual), actual);
    }

    #[test]
    fn compact_prompt_text_preserves_fenced_code_blocks_verbatim() {
        let input = concat!(
            "Intro\n\n\n\n",
            "```rust\n",
            "fn demo() {   \r\n",
            "\n\n\n",
            "| padded | table |\n",
            "|--------|-------|\n",
            "================\n",
            "}\n",
            "```\n\n\n",
            "~~~md\n",
            "````\n",
            "| a   | b   |\n",
            "|-----|-----|\n",
            "---\n\n\n",
            "~~~\n\n\n",
            "Outro"
        );
        let expected = concat!(
            "Intro\n\n",
            "```rust\n",
            "fn demo() {\n",
            "\n\n\n",
            "| padded | table |\n",
            "|--------|-------|\n",
            "================\n",
            "}\n",
            "```\n\n",
            "~~~md\n",
            "````\n",
            "| a   | b   |\n",
            "|-----|-----|\n",
            "---\n\n\n",
            "~~~\n\n",
            "Outro"
        );
        let actual = compact_prompt_text(input);
        assert_eq!(actual, expected);
        assert!(actual.len() <= input.len());
        assert_eq!(compact_prompt_text(&actual), actual);
    }

    #[test]
    fn compact_prompt_text_compacts_padded_tables_and_respects_edge_cases() {
        let input = concat!(
            "| Left            | Right             | Center            | Notes               |\r\n",
            "|:----------------|------------------:|:-----------------:|---------------------|\r\n",
            "| `a | b`         | c \\| d            |                   | trailing \\|         |\r\n",
            "| one             | two               | three             | four                |\r\n"
        );
        let expected = concat!(
            "| Left | Right | Center | Notes |\n",
            "|:---|---:|:---:|---|\n",
            "| `a | b` | c \\| d | | trailing \\| |\n",
            "| one | two | three | four |"
        );
        let actual = compact_prompt_text(input);
        assert_eq!(actual, expected);
        assert!(actual.len() < input.len());
        assert_eq!(compact_prompt_text(&actual), actual);

        // Already-minimal tables must never expand.
        let minimal = "|a|b|\n|-|-|\n|1|2|";
        assert_eq!(compact_prompt_text(minimal), minimal);

        // Non-table lines containing `|` (e.g., match arms / shell commands) stay untouched.
        let non_table = "echo a | grep b\nfoo | bar";
        assert_eq!(compact_prompt_text(non_table), non_table);
    }

    #[test]
    fn compact_prompt_text_collapses_dividers_and_preserves_control_token_safety() {
        let dividers = concat!(
            "Title\n",
            "====================\n",
            "--------------------\n",
            "____________________\n",
            "********************\n",
            "────────────────────\n",
            "Short --- ok ====="
        );
        let expected_dividers = concat!(
            "Title\n",
            "===\n",
            "---\n",
            "___\n",
            "***\n",
            "---\n",
            "Short --- ok ====="
        );
        let actual_dividers = compact_prompt_text(dividers);
        assert_eq!(actual_dividers, expected_dividers);
        assert_eq!(compact_prompt_text(&actual_dividers), actual_dividers);

        let tricky_table = "|   <   | im_start |   >   |\n|-------|----------|-------|\n|       |          |       |";
        let compacted_tricky = compact_prompt_text(tricky_table);
        assert!(!contains_control_tokens(&compacted_tricky));
        assert_eq!(
            compacted_tricky,
            "| < | im_start | > |\n|---|---|---|\n| | | |"
        );
    }
}
