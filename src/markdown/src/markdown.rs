//! Render only the documented native subset; other constructs retain source.
use super::{
    Builder, CodeBlockSegment, ImageBlock, STYLE_ITALIC, STYLE_STRIKE, STYLE_STRONG, Segment, Style,
};
use bonsai_markdown_wire::{MAX_SEGMENTS, SyntaxToken};
use markdown_syntax::{
    Block, CodeBlock, CodeBlockKind, Escape, FenceMarker, Inline, MathInlineKind, Span,
};
use std::ops::Range;

const INDENT_UNIT: &str = "    ";
const INDENT_BLOCK: &str = "                                ";

// Markdown sees \( and \[ as escapes. Pair them within one inline container,
// using the original bytes so emphasis and escaped punctuation inside the
// formula survive. Stop at the next opener too, keeping failed scans linear.
fn escaped_math(open: &Escape, tail: &[Inline]) -> Option<(Span, usize)> {
    let close = if open.value == '(' { ')' } else { ']' };
    for (index, inline) in tail.iter().enumerate() {
        match inline {
            Inline::Escape(node) if node.value == close => {
                let span = Span::new(open.meta.span?.start, node.meta.span?.end);
                return Some((span, index + 1));
            }
            Inline::Escape(node) if matches!(node.value, '(' | '[' | ')' | ']') => break,
            Inline::Code(_) | Inline::Math(_) => break,
            _ => {}
        }
    }
    None
}

impl Builder<'_> {
    fn emit_ordered_marker(&mut self, mut number: u64, style: Style) {
        let mut buf = [b' '; 24];
        buf[23] = b' ';
        buf[22] = b'.';
        let mut pos = 22;
        loop {
            pos -= 1;
            let digit = u8::try_from(number % 10).unwrap_or(0);
            buf[pos] = b'0' + digit;
            number /= 10;
            if number == 0 {
                break;
            }
        }
        if let Ok(marker) = std::str::from_utf8(&buf[pos..24]) {
            self.generated(marker, style);
        }
    }

    fn emit_code_block(&mut self, node: &CodeBlock) {
        let lang = super::syntax::Language::from_info(node.info.as_deref());
        let plain_code = Style::NORMAL.with_code_token(SyntaxToken::Plain);
        // Map each de-indented code line back to its actual source,
        // excluding the fence/info string and container prefixes.
        let mut start = node.meta.span.map_or(0, |span| span.start);
        let end = node.meta.span.map_or(start, |span| span.end);
        if matches!(node.kind, CodeBlockKind::Fenced { .. }) {
            start += self
                .source
                .get(start..end)
                .and_then(|source| source.find('\n'))
                .map_or(end - start, |offset| offset + 1);
        }
        let code_value = node.value.strip_suffix('\n').unwrap_or(&node.value);
        let mut lexer_state = super::syntax::LexerState::default();
        for line in code_value.split_inclusive('\n') {
            let Some(rest) = self.source.get(start..end) else {
                self.out.limited = true;
                return;
            };
            let physical_end = rest.find('\n').map_or(end, |offset| start + offset + 1);
            let value = line.trim_end_matches('\n');
            if !value.is_empty() {
                let range = self
                    .source
                    .get(start..physical_end)
                    .and_then(|source| source.find(value))
                    .map(|offset| start + offset..start + offset + value.len());
                let Some(range) = range else {
                    // Split indentation tabs can synthesize spaces.
                    // Keep exact source rather than search later lines
                    // repeatedly or associate text with the wrong line.
                    self.out.limited = true;
                    return;
                };
                self.out
                    .append_code_line(self.source, value, range, lang, &mut lexer_state);
            }
            start = physical_end;
            if line.ends_with('\n') {
                self.generated("\n", plain_code);
            }
        }
    }

    pub(super) fn blocks(&mut self, blocks: &[Block], style: Style, depth: usize, tight: bool) {
        for (index, block) in blocks.iter().enumerate() {
            if self.out.limited {
                return;
            }
            if depth == 0 && self.out.quote_depth == 0 {
                if let Block::CodeBlock(node) = block {
                    if self.out.images_emitted < super::svg::MAX_SVG_IMAGES
                        && let Some(image) = self.extract_svg_image(node)
                    {
                        self.push_image(image);
                        continue;
                    }
                    if let Some(info) = node.info.as_deref()
                        && ["math", "latex", "tex"]
                            .iter()
                            .any(|language| info.trim().eq_ignore_ascii_case(language))
                        && let Some(span) = node.meta.span
                        && self.closed_fence_content(node).is_some()
                        && self.emit_math(
                            span.start..span.end,
                            fenced_math(&node.value),
                            true,
                            style,
                        )
                    {
                        continue;
                    }
                    if self.out.segments.len() + 2 < MAX_SEGMENTS {
                        self.out.flush_text();
                        let language = super::syntax::sanitize_language(node.info.as_deref());
                        self.emit_code_block(node);
                        if self.out.limited {
                            return;
                        }
                        let layout = self.out.take_current_layout();
                        self.out
                            .segments
                            .push(Segment::CodeBlock(CodeBlockSegment { language, layout }));
                        continue;
                    }
                } else if let Block::BlockQuote(node) = block
                    && self.out.segments.len() + 2 < MAX_SEGMENTS
                {
                    self.out.flush_text();
                    self.out.quote_depth = 1;
                    self.out.in_quote_segment = true;
                    self.blocks(&node.children, style, 0, false);
                    self.out.in_quote_segment = false;
                    self.out.quote_depth = 0;
                    if self.out.limited {
                        return;
                    }
                    let layout = self.out.take_current_layout();
                    self.out.segments.push(Segment::BlockQuote(layout));
                    continue;
                }
            }
            if index != 0 {
                self.ensure_trailing_newlines(if tight { 1 } else { 2 });
            }
            match block {
                Block::Paragraph(node) => self.inlines(&node.children, style),
                Block::MathBlock(node) => {
                    // The Markdown parser also closes at EOF and treats any
                    // text on the opening line as metadata. Require both
                    // delimiters and recover that text as part of the formula.
                    let formula = node.meta.span.and_then(|span| {
                        self.source
                            .get(span.start..span.end)?
                            .trim()
                            .strip_prefix("$$")?
                            .strip_suffix("$$")
                    });
                    self.math_or_literal(node.meta.span, formula, true, style);
                }
                Block::Heading(node) => {
                    let heading = Style {
                        flags: style.flags | STYLE_STRONG,
                        size: match node.depth {
                            1 => 28,
                            2 => 24,
                            3 => 21,
                            4 => 19,
                            5 => 17,
                            _ => 16,
                        },
                    };
                    self.inlines(&node.children, heading);
                }
                Block::BlockQuote(node) => {
                    self.out.quote_depth += 1;
                    self.blocks(&node.children, style, depth, false);
                    self.out.quote_depth -= 1;
                }
                Block::List(node) => {
                    let mut number = node
                        .children
                        .first()
                        .and_then(|item| item.number)
                        .unwrap_or(1);
                    for (index, item) in node.children.iter().enumerate() {
                        if index != 0 {
                            self.ensure_trailing_newlines(if node.tight { 1 } else { 2 });
                        }
                        self.generated_repeated(INDENT_UNIT, INDENT_BLOCK, depth, style);
                        if node.ordered {
                            self.emit_ordered_marker(number, style);
                            number = number.saturating_add(1);
                        } else {
                            self.generated("• ", style);
                        }
                        if let Some(checked) = item.checked {
                            self.generated(if checked { "☑ " } else { "☐ " }, style);
                        }
                        self.blocks(&item.children, style, depth + 1, node.tight);
                    }
                }
                Block::CodeBlock(node) => {
                    self.emit_code_block(node);
                }
                Block::ThematicBreak(_) => self.generated("────", style),
                Block::Table(node) => {
                    for (row_index, row) in node.rows.iter().enumerate() {
                        if row_index != 0 {
                            self.ensure_trailing_newlines(1);
                        }
                        let cell_style = if row_index == 0 {
                            style.with_flag(STYLE_STRONG)
                        } else {
                            style
                        };
                        for (cell_index, cell) in row.cells.iter().enumerate() {
                            if cell_index != 0 {
                                self.generated("  │  ", style);
                            }
                            self.inlines(&cell.children, cell_style);
                        }
                    }
                }
                Block::BlankLine(_) => self.ensure_trailing_newlines(2),
                Block::Definition(_) => {}
                // HTML and extensions stay visible and inert. Never route any
                // model output into a browser, image loader or code executor.
                _ => self.literal(block.span(), style),
            }
        }
    }

    fn extract_svg_image(&self, node: &CodeBlock) -> Option<ImageBlock> {
        let language = node.info.as_deref()?.split_whitespace().next()?;
        if !language.eq_ignore_ascii_case("svg") {
            return None;
        }
        let source = self.closed_fence_content(node)?;
        let svg = self.source.get(source.clone())?;
        let (intrinsic_width, intrinsic_height) = super::svg::inspect(svg)?;
        Some(ImageBlock {
            source,
            intrinsic_width,
            intrinsic_height,
        })
    }

    fn closed_fence_content(&self, node: &CodeBlock) -> Option<Range<usize>> {
        let CodeBlockKind::Fenced { marker, length } = node.kind else {
            return None;
        };
        let span = node.meta.span?;
        let block = self.source.get(span.start..span.end)?;
        let open_end_rel = block.find('\n')? + 1;
        let content_start = span.start.checked_add(open_end_rel)?;
        let after_open = block.get(open_end_rel..)?;
        let without_trailing_nl = after_open.strip_suffix('\n').unwrap_or(after_open);
        let without_trailing_nl = without_trailing_nl
            .strip_suffix('\r')
            .unwrap_or(without_trailing_nl);
        let last_line_start_rel = without_trailing_nl.rfind('\n').map_or(0, |pos| pos + 1);
        let last_line = without_trailing_nl.get(last_line_start_rel..)?;
        let marker_char = match marker {
            FenceMarker::Backtick => '`',
            FenceMarker::Tilde => '~',
        };
        let trimmed = last_line.trim_start_matches(' ');
        let leading_spaces = last_line.len() - trimmed.len();
        let fence_count = trimmed.chars().take_while(|ch| *ch == marker_char).count();
        let after_fence = trimmed.get(fence_count..)?;
        if leading_spaces > 3
            || fence_count < length
            || !after_fence.bytes().all(|byte| matches!(byte, b' ' | b'\t'))
        {
            return None;
        }
        let content_end = content_start.checked_add(last_line_start_rel)?;
        if content_start >= content_end {
            return None;
        }
        Some(content_start..content_end)
    }

    fn math_or_literal(
        &mut self,
        span: Option<Span>,
        formula: Option<&str>,
        display: bool,
        style: Style,
    ) {
        if let (Some(span), Some(formula)) = (span, formula)
            && self.emit_math(span.start..span.end, formula.trim(), display, style)
        {
            return;
        }
        self.literal(span, style);
    }

    fn inlines(&mut self, mut inlines: &[Inline], style: Style) {
        while let Some((inline, rest)) = inlines.split_first() {
            inlines = rest;
            if self.out.limited {
                return;
            }
            match inline {
                Inline::Text(node) => self.value(&node.value, node.meta.span, style),
                Inline::Math(node) => {
                    let display = matches!(node.kind, MathInlineKind::Dollar { dollars: 2 });
                    self.math_or_literal(node.meta.span, Some(&node.value), display, style);
                }
                Inline::Escape(node) if matches!(node.value, '(' | '[') => {
                    if let Some((span, consumed)) = escaped_math(node, rest) {
                        let formula = self.source.get(span.start + 2..span.end.saturating_sub(2));
                        self.math_or_literal(Some(span), formula, node.value == '[', style);
                        inlines = &rest[consumed..];
                    } else {
                        self.literal(node.meta.span, style);
                    }
                }
                Inline::Escape(node) => {
                    self.value(node.value.encode_utf8(&mut [0; 4]), node.meta.span, style)
                }
                Inline::CharacterReference(node) => {
                    if let Some(value) = node.value() {
                        self.value(&value, node.meta.span, style);
                    } else {
                        self.literal(node.meta.span, style);
                    }
                }
                Inline::Emphasis(node) => {
                    self.inlines(&node.children, style.with_flag(STYLE_ITALIC))
                }
                Inline::Strong(node) => self.inlines(&node.children, style.with_flag(STYLE_STRONG)),
                Inline::Delete(node) => self.inlines(&node.children, style.with_flag(STYLE_STRIKE)),
                Inline::Code(node) => {
                    let span = node.meta.span.and_then(|span| {
                        let source = self.source.get(span.start..span.end)?;
                        let width = source.bytes().take_while(|byte| *byte == b'`').count();
                        Some(Span::new(
                            span.start + width,
                            span.end.saturating_sub(width),
                        ))
                    });
                    self.value(&node.value, span, style.with_code_style(false));
                }
                Inline::Link(node) => self.inlines(&node.children, style),
                Inline::LinkReference(node) => self.inlines(&node.children, style),
                Inline::Image(node) => self.inlines(&node.alt, style),
                Inline::ImageReference(node) => self.inlines(&node.alt, style),
                Inline::Autolink(node) => self.value(&node.text, node.meta.span, style),
                Inline::SoftBreak(_) | Inline::LineBreak(_) => {
                    self.value("\n", inline.span(), style)
                }
                _ => self.literal(inline.span(), style),
            }
        }
    }
}

// Models sometimes include a second pair of delimiters in a LaTeX fence.
fn fenced_math(content: &str) -> &str {
    let text = content.trim();
    for (open, close) in [("$$", "$$"), ("$", "$"), (r"\[", r"\]"), (r"\(", r"\)")] {
        if let Some(formula) = text.strip_prefix(open).and_then(|s| s.strip_suffix(close)) {
            return formula.trim();
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use crate::{STYLE_STRONG, Segment, parse_document, parse_layout};

    #[test]
    fn latex_spans_keep_markdown_and_exact_utf8_ranges() {
        let source = r"**界** $x^2$ and \(y_1\).";
        let layout = parse_layout(source);
        assert_eq!(layout.text, "界 \u{fffc} and \u{fffc}.");
        assert!(
            layout
                .style_at_byte(0)
                .is_some_and(|style| style.flags & STYLE_STRONG != 0)
        );
        let mapped: Vec<_> = layout
            .mappings
            .iter()
            .filter(|mapping| &layout.text[mapping.display.clone()] == "\u{fffc}")
            .map(|mapping| &source[mapping.source.clone()])
            .collect();
        assert_eq!(mapped, ["$x^2$", r"\(y_1\)"]);
    }

    #[test]
    fn latex_displays_accept_closed_dollars_brackets_and_named_fences() {
        for source in [
            "$$x^2$$",
            "$$\r\nx^2\r\n$$",
            "\\[\nx^2\n\\]",
            "~~~LaTeX\nx^2\n~~~",
            "````math\nx^2\n````",
            "```tex\n\\[ x^2 \\]\n```",
        ] {
            assert_eq!(parse_layout(source).text.trim(), "\u{fffc}", "{source:?}");
        }
    }

    #[test]
    fn latex_preserves_prices_code_and_incomplete_sources() {
        for source in [
            "$5 and $10",
            "$5-$10",
            "$x^2",
            "$$\nx^2",
            r"\(x^2",
            r"\[\frac{1}{\]",
            r"$\frac{1}{$",
        ] {
            assert_eq!(parse_layout(source).text, source);
        }
        assert_eq!(parse_layout(r"\$x\$ and `\(x\)`").text, r"$x$ and \(x\)");
        for source in [
            "```text\n$x$\n```",
            "```math\nx^2",
            "````latex\nx^2\n```",
            "```tex\n\\frac{1}{\n```",
        ] {
            assert!(
                matches!(
                    parse_document(source).segments.as_slice(),
                    [Segment::CodeBlock(_)]
                ),
                "{source:?}"
            );
        }
    }
}
