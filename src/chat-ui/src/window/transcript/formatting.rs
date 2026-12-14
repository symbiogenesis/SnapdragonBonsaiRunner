//! Bounded native Markdown presentation; original message bytes stay in history.
#![forbid(unsafe_code)]
use super::{egui, search};
use crate::window::image_cache::PrehashedSvg;
use bonsai_markdown_wire::MAX_MARKDOWN_BYTES;
use std::{ops::Range, sync::Arc};

pub(in crate::window) mod math;
mod pending;
pub(in crate::window) mod presentation;
pub(crate) mod wire;
pub(super) use pending::Pending;
#[cfg(test)]
mod tests;

const MAX_STYLE_SPANS: usize = 16_384;
const MAX_RENDERED_BYTES: usize = 4 * MAX_MARKDOWN_BYTES;

pub(super) const CODE_BLOCK_HEADER_HEIGHT: f32 = 32.0;
pub(super) const CODE_BLOCK_PAD_X: f32 = 14.0;
pub(super) const CODE_BLOCK_PAD_Y: f32 = 10.0;
pub(super) const BLOCK_QUOTE_BAR_WIDTH: f32 = 3.5;
pub(super) const BLOCK_QUOTE_PAD_LEFT: f32 = 16.0;
pub(super) const BLOCK_QUOTE_PAD_RIGHT: f32 = 40.0;
pub(super) const BLOCK_QUOTE_PAD_Y: f32 = 10.0;
pub(super) const BLOCK_QUOTE_MIN_HEIGHT: f32 = 40.0;

pub(super) fn code_block_text_width(width: f32) -> f32 {
    (width - 2.0 * CODE_BLOCK_PAD_X).max(64.0)
}

pub(super) fn block_quote_text_width(width: f32) -> f32 {
    (width - BLOCK_QUOTE_PAD_LEFT - BLOCK_QUOTE_PAD_RIGHT).max(64.0)
}

#[derive(Clone)]
struct Mapping {
    source: Range<usize>,
    display: Range<usize>,
    verbatim: bool,
    equation: Option<Arc<math::Equation>>,
}

/// Ordered content runs, avoiding a per-byte map for long responses.
#[derive(Default)]
pub(super) struct SourceMap {
    entries: Vec<Mapping>,
    display_bytes: usize,
}

impl SourceMap {
    // Callers supply UTF-8 boundaries from the source Find scanner. Direct
    // content runs preserve those boundaries; normalized runs use an endpoint.
    pub(super) fn offset(&self, source_byte: usize) -> usize {
        self.entries
            .get(
                self.entries
                    .partition_point(|entry| entry.source.end <= source_byte),
            )
            .map_or(self.display_bytes, |entry| {
                entry.display.start
                    + if entry.verbatim {
                        source_byte.saturating_sub(entry.source.start)
                    } else {
                        0
                    }
            })
    }

    pub(super) fn range(&self, source: Range<usize>) -> Range<usize> {
        let first = self
            .entries
            .partition_point(|entry| entry.source.end <= source.start);
        let last = self
            .entries
            .partition_point(|entry| entry.source.start < source.end);
        if first >= last {
            let offset = self.offset(source.start);
            return offset..offset;
        }
        let start = self.offset(source.start);
        let entry = &self.entries[last - 1];
        let end = if entry.verbatim {
            entry.display.start + source.end.min(entry.source.end) - entry.source.start
        } else {
            entry.display.end
        };
        start..end
    }

    fn exact_match(&self, source: &Range<usize>) -> bool {
        let first = self
            .entries
            .partition_point(|entry| entry.source.end <= source.start);
        let last = self
            .entries
            .partition_point(|entry| entry.source.start < source.end);
        first < last
            && self.entries[first..last].iter().all(|entry| {
                entry.equation.is_none()
                    && (entry.verbatim
                        || (source.start <= entry.source.start && source.end >= entry.source.end))
            })
    }

    fn covers_exact(&self, source: &Range<usize>) -> bool {
        let (Some(first), Some(last)) = (self.entries.first(), self.entries.last()) else {
            return false;
        };
        source.start >= first.source.start
            && source.end <= last.source.end
            && self.exact_match(source)
    }

    pub(super) fn verbatim(source: Range<usize>, display_bytes: usize) -> Arc<Self> {
        Arc::new(Self {
            entries: vec![Mapping {
                equation: None,
                source,
                display: 0..display_bytes,
                verbatim: true,
            }],
            display_bytes,
        })
    }

    pub(super) fn first_source_start(&self) -> Option<usize> {
        self.entries.first().map(|entry| entry.source.start)
    }
}

#[derive(Clone, Copy)]
struct RenderStyle<'a> {
    width: f32,
    text_size: f32,
    visuals: &'a egui::Visuals,
}

impl<'a> RenderStyle<'a> {
    fn body_format(self) -> egui::TextFormat {
        presentation::body_format(self.text_size, self.visuals)
    }

    fn highlighted(self, mut format: egui::TextFormat) -> egui::TextFormat {
        format.background = self.visuals.selection.bg_fill;
        format.color = self.visuals.selection.stroke.color;
        format
    }

    fn new_job(self, capacity: usize) -> egui::text::LayoutJob {
        let mut job = egui::text::LayoutJob {
            text: String::with_capacity(capacity),
            ..Default::default()
        };
        job.wrap.max_width = self.width;
        job
    }
}

pub(super) struct Layout {
    pub(super) job: egui::text::LayoutJob,
    pub(super) source_map: Arc<SourceMap>,
    pub(super) chunk_digest: Option<u64>,
}

pub(super) enum BodySegment {
    Text(Layout),
    ReusedText(super::TextSegmentCache),
    CodeBlock {
        language: Arc<str>,
        layout: Layout,
    },
    ReusedCodeBlock {
        language: Arc<str>,
        text: super::TextSegmentCache,
    },
    BlockQuote(Layout),
    ReusedBlockQuote(super::TextSegmentCache),
    Image {
        svg: PrehashedSvg,
        intrinsic_size: egui::Vec2,
    },
}

#[derive(Clone, Copy, Default)]
pub(super) struct LayoutPrefix {
    pub(super) segments: usize,
    pub(super) images: usize,
    pub(super) code_blocks: usize,
    pub(super) block_quotes: usize,
}

pub(super) struct DocumentLayout {
    pub(super) tail: Vec<BodySegment>,
    pub(super) generating: bool,
    pub(super) anchor: Option<PrefixAnchor>,
    pub(super) retained: LayoutPrefix,
}

impl DocumentLayout {
    fn fresh(tail: Vec<BodySegment>, generating: bool) -> Self {
        Self {
            tail,
            generating,
            anchor: None,
            retained: LayoutPrefix::default(),
        }
    }
}

fn append_highlighted_slice(
    text: &str,
    base_offset: usize,
    normal: egui::TextFormat,
    style: RenderStyle<'_>,
    matches: &[search::Match],
    use_presentation: bool,
    job: &mut egui::text::LayoutJob,
) {
    let emit = |job: &mut egui::text::LayoutJob, slice: &str, format: egui::TextFormat| {
        if use_presentation {
            presentation::append(job, slice, format, style.text_size);
        } else {
            job.append(slice, 0.0, format);
        }
    };
    let mut cursor = 0;
    let abs_end = base_offset + text.len();
    for found in matches {
        if found.range.end <= base_offset {
            continue;
        }
        if found.range.start >= abs_end {
            break;
        }
        let start = found
            .range
            .start
            .saturating_sub(base_offset)
            .min(text.len());
        let end = found.range.end.saturating_sub(base_offset).min(text.len());
        if end <= start {
            continue;
        }
        if cursor < start {
            emit(job, &text[cursor..start], normal.clone());
        }
        emit(job, &text[start..end], style.highlighted(normal.clone()));
        cursor = end;
    }
    if cursor < text.len() {
        emit(job, &text[cursor..], normal);
    }
}

fn next_match_slice<'a>(
    matches: &'a [search::Match],
    cursor: &mut usize,
    abs_start: usize,
    abs_end: usize,
) -> &'a [search::Match] {
    while matches
        .get(*cursor)
        .is_some_and(|found| found.range.end <= abs_start)
    {
        *cursor += 1;
    }
    let mut slice_end = *cursor;
    while matches
        .get(slice_end)
        .is_some_and(|found| found.range.start < abs_end)
    {
        slice_end += 1;
    }
    let slice = &matches[*cursor..slice_end];
    while matches
        .get(*cursor)
        .is_some_and(|found| found.range.end <= abs_end)
    {
        *cursor += 1;
    }
    slice
}

fn plain_slice(
    body: &str,
    base_offset: usize,
    source_range: Range<usize>,
    style: RenderStyle<'_>,
    format: egui::TextFormat,
    matches: &[search::Match],
    use_presentation: bool,
) -> Layout {
    let slice = &body[source_range.clone()];
    let abs_start = base_offset + source_range.start;
    let abs_end = base_offset + source_range.end;
    let mut job = style.new_job(slice.len());
    append_highlighted_slice(
        slice,
        abs_start,
        format,
        style,
        matches,
        use_presentation,
        &mut job,
    );
    Layout {
        job,
        source_map: SourceMap::verbatim(abs_start..abs_end, slice.len()),
        chunk_digest: None,
    }
}

fn plain(
    body: &str,
    width: f32,
    format: egui::TextFormat,
    visuals: &egui::Visuals,
    matches: &[search::Match],
) -> Layout {
    let style = RenderStyle {
        width,
        text_size: format.font_id.size,
        visuals,
    };
    plain_slice(body, 0, 0..body.len(), style, format, matches, false)
}

fn fence_marker(line: &str) -> Option<(u8, usize, &str)> {
    let bytes = line.as_bytes();
    let mut spaces = 0_usize;
    while spaces < 3 && bytes.get(spaces) == Some(&b' ') {
        spaces += 1;
    }
    let rest = &line[spaces..];
    let first = *rest.as_bytes().first()?;
    if first != b'`' && first != b'~' && first != b'$' {
        return None;
    }
    let count = rest.bytes().take_while(|&byte| byte == first).count();
    let after = &rest[count..];
    let valid = if first == b'$' {
        count == 2 && !after.contains('$')
    } else {
        count >= 3
    };
    valid.then_some((first, count, after))
}

fn top_level_block_ranges(text: &str) -> Vec<(usize, usize)> {
    if text.is_empty() {
        return vec![(0, 0)];
    }
    let mut blocks = Vec::new();
    let mut block_start = 0_usize;
    let mut offset = 0_usize;
    let mut fence: Option<(u8, usize)> = None;
    let mut last_non_blank_end = 0_usize;
    let mut in_blank_gap = false;

    for line in text.split_inclusive('\n') {
        let line_start = offset;
        let line_end = offset + line.len();
        offset = line_end;

        if let Some((fence_ch, fence_len)) = fence {
            if let Some((ch, count, after)) = fence_marker(line)
                && ch == fence_ch
                && count >= fence_len
                && after
                    .bytes()
                    .all(|byte| matches!(byte, b' ' | b'\t' | b'\r' | b'\n'))
            {
                fence = None;
            }
            last_non_blank_end = line_end;
            in_blank_gap = false;
            continue;
        }

        if let Some((ch, count, info)) = fence_marker(line)
            && (ch == b'~' || !info.contains('`'))
        {
            if in_blank_gap && last_non_blank_end > block_start {
                blocks.push((block_start, last_non_blank_end));
                block_start = line_start;
            }
            fence = Some((ch, count));
            last_non_blank_end = line_end;
            in_blank_gap = false;
            continue;
        }

        if line == "\n" || line == "\r\n" {
            if !in_blank_gap && line_start > block_start {
                let mut trimmed = line_start;
                if text[block_start..trimmed].ends_with('\n') {
                    trimmed -= 1;
                    if text[block_start..trimmed].ends_with('\r') {
                        trimmed -= 1;
                    }
                }
                last_non_blank_end = trimmed;
                in_blank_gap = true;
            }
            continue;
        }

        if in_blank_gap && last_non_blank_end > block_start {
            blocks.push((block_start, last_non_blank_end));
            block_start = line_start;
        }
        last_non_blank_end = line_end;
        in_blank_gap = false;
    }

    if block_start < text.len() || blocks.is_empty() {
        blocks.push((block_start, text.len()));
    }
    blocks
}

fn plain_chunked(
    body: &str,
    base_offset: usize,
    style: RenderStyle<'_>,
    matches: &[search::Match],
    use_presentation: bool,
) -> Vec<BodySegment> {
    let normal = style.body_format();
    let ranges = top_level_block_ranges(body);
    let mut out = Vec::with_capacity(ranges.len());
    let mut match_cursor = 0_usize;
    for (start, end) in ranges {
        let block_matches = next_match_slice(
            matches,
            &mut match_cursor,
            base_offset + start,
            base_offset + end,
        );
        let layout = plain_slice(
            body,
            base_offset,
            start..end,
            style,
            normal.clone(),
            block_matches,
            use_presentation,
        );
        out.push(BodySegment::Text(layout));
    }
    out
}

#[derive(Clone, Copy, Default)]
pub(super) struct SourcePrefix {
    pub(super) segments: usize,
    bytes: usize,
    highlights: Option<super::HighlightKey>,
}

impl SourcePrefix {
    fn highlight_key(
        bytes: usize,
        matches: &[search::Match],
        query_revision: u64,
    ) -> Option<super::HighlightKey> {
        // A range that starts before the boundary can also highlight its
        // neighbor across a paragraph break. The Find scanner preserves the
        // existing ordered ranges on append for an unchanged query.
        let count = matches.partition_point(|found| found.range.start < bytes);
        (count != 0).then_some(super::HighlightKey {
            query_revision,
            count,
        })
    }

    pub(super) fn matches_highlights(self, matches: &[search::Match], query_revision: u64) -> bool {
        self.highlights == Self::highlight_key(self.bytes, matches, query_revision)
    }
}

pub(super) fn layout_source_tail(
    body: &str,
    prefix: SourcePrefix,
    width: f32,
    text_size: f32,
    visuals: &egui::Visuals,
    matches: &[search::Match],
    query_revision: u64,
) -> (Vec<BodySegment>, SourcePrefix) {
    let style = RenderStyle {
        width,
        text_size,
        visuals,
    };
    let tail = &body[prefix.bytes..];
    let ranges = top_level_block_ranges(tail);
    let last = ranges.len() - 1;
    let (start, _) = ranges[last];
    // A final bare CR can still become part of a blank CRLF line. In that
    // case the previous block and the gap can change on the next append.
    let settled = if &tail[start..] == "\r" { 0 } else { last };
    let next_bytes = prefix.bytes + ranges[settled].0;
    let next = SourcePrefix {
        segments: prefix.segments + settled,
        bytes: next_bytes,
        highlights: SourcePrefix::highlight_key(next_bytes, matches, query_revision),
    };
    let normal = style.body_format();
    let mut match_cursor = matches.partition_point(|found| found.range.end <= prefix.bytes);
    let segments = ranges
        .into_iter()
        .map(|(start, end)| {
            let block_matches = next_match_slice(
                matches,
                &mut match_cursor,
                prefix.bytes + start,
                prefix.bytes + end,
            );
            BodySegment::Text(plain_slice(
                tail,
                prefix.bytes,
                start..end,
                style,
                normal.clone(),
                block_matches,
                false,
            ))
        })
        .collect();
    (segments, next)
}

#[cfg(test)]
fn parse_layout(body: &str) -> wire::TextSegment {
    let fallback = || wire::TextSegment {
        text: body.to_owned(),
        spans: (!body.is_empty())
            .then_some(wire::StyleSpan::plain(0, body.len()))
            .into_iter()
            .collect(),
        source_map: SourceMap::verbatim(0..body.len(), body.len()),
    };
    let Some(doc) = wire::decode(body, &parse_wire(body)) else {
        return fallback();
    };
    match doc.segments.into_iter().next() {
        Some(wire::Segment::Text(segment)) => segment,
        _ => fallback(),
    }
}

#[cfg(test)]
pub(super) fn parse_wire(body: &str) -> Vec<u8> {
    bonsai_markdown::parse(body)
}

fn compute_tail_start(body: &str, prefix_len: usize, parsed: Option<&wire::TextSegment>) -> usize {
    if prefix_len >= body.len() {
        return prefix_len;
    }
    let Some(parsed) = parsed else {
        return prefix_len;
    };
    let mapped_end = parsed
        .source_map
        .entries
        .last()
        .map_or(0, |entry| entry.source.end);
    let trailing_ws = body[mapped_end.min(prefix_len)..prefix_len]
        .bytes()
        .rev()
        .take_while(|byte| matches!(byte, b' ' | b'\t' | b'\r' | b'\n'))
        .count();
    let emitted_ws = parsed
        .text
        .bytes()
        .rev()
        .take(trailing_ws)
        .take_while(|byte| matches!(byte, b' ' | b'\t' | b'\r' | b'\n'))
        .count();
    prefix_len - (trailing_ws - emitted_ws)
}

fn render_parsed_text_segment(
    body_prefix: &str,
    style: RenderStyle<'_>,
    matches: &[search::Match],
    parsed: &wire::TextSegment,
    tail_start: usize,
    append_tail: bool,
) -> Layout {
    let normal = style.body_format();
    let highlights: Vec<_> = matches
        .iter()
        .filter(|found| found.range.end <= tail_start)
        .map(|found| parsed.source_map.range(found.range.clone()))
        .collect();
    let has_tail = append_tail && tail_start < body_prefix.len();
    let tail_len = if has_tail {
        body_prefix.len() - tail_start
    } else {
        0
    };
    let mut job = style.new_job(parsed.text.len() + tail_len);
    let mut span_cursor = 0_usize;
    let mut match_cursor = 0_usize;
    visit_styled_runs(
        parsed,
        0..parsed.text.len(),
        style,
        &highlights,
        &mut span_cursor,
        &mut match_cursor,
        |run, effective| {
            math::append(&mut job, parsed, run, effective, style);
            true
        },
    );
    let source_map = if has_tail {
        let tail_display_start = job.text.len();
        append_highlighted_slice(
            &body_prefix[tail_start..],
            tail_start,
            normal,
            style,
            matches,
            true,
            &mut job,
        );
        let mut entries = parsed.source_map.entries.clone();
        entries.push(Mapping {
            equation: None,
            source: tail_start..body_prefix.len(),
            display: tail_display_start..job.text.len(),
            verbatim: true,
        });
        Arc::new(SourceMap {
            entries,
            display_bytes: job.text.len(),
        })
    } else {
        Arc::clone(&parsed.source_map)
    };
    Layout {
        job,
        source_map,
        chunk_digest: None,
    }
}

#[cfg(test)]
fn layout_job(
    body: &str,
    structured: bool,
    width: f32,
    text_size: f32,
    visuals: &egui::Visuals,
    matches: &[search::Match],
    parsed: Option<(&wire::TextSegment, usize)>,
) -> Layout {
    let normal = presentation::body_format(text_size, visuals);
    let Some((parsed, prefix_len)) = parsed.filter(|_| structured) else {
        return plain(body, width, normal, visuals, matches);
    };
    if prefix_len > body.len() || !body.is_char_boundary(prefix_len) {
        return plain(body, width, normal, visuals, matches);
    }
    let tail_start = compute_tail_start(body, prefix_len, Some(parsed));
    if matches.iter().any(|found| {
        if found.range.end <= tail_start {
            !parsed.source_map.exact_match(&found.range)
        } else {
            found.range.start < tail_start
        }
    }) {
        return plain(body, width, normal, visuals, matches);
    }
    render_parsed_text_segment(
        body,
        RenderStyle {
            width,
            text_size,
            visuals,
        },
        matches,
        parsed,
        tail_start,
        true,
    )
}

fn parsed_block_ranges(parsed: &wire::TextSegment) -> Vec<(usize, usize)> {
    if parsed.text.is_empty() {
        return vec![(0, 0)];
    }
    let bytes = parsed.text.as_bytes();
    let mut blocks = Vec::new();
    let mut chunk_start = 0_usize;
    let mut span_idx = 0_usize;
    let mut pos = 0_usize;
    while pos + 1 < bytes.len() {
        if bytes[pos] == b'\n' && bytes[pos + 1] == b'\n' {
            while parsed
                .spans
                .get(span_idx)
                .is_some_and(|span| span.end <= pos + 1)
            {
                span_idx += 1;
            }
            let second_in_code_block = parsed
                .spans
                .get(span_idx)
                .is_some_and(|span| span.start <= pos + 1 && span.is_code_block());
            let mut gap_end = pos + 2;
            while bytes.get(gap_end) == Some(&b'\n') {
                gap_end += 1;
            }
            if !second_in_code_block && pos > chunk_start && gap_end < bytes.len() {
                blocks.push((chunk_start, pos));
                chunk_start = gap_end;
            }
            pos = gap_end;
        } else {
            pos += 1;
        }
    }
    if chunk_start < parsed.text.len() || blocks.is_empty() {
        blocks.push((chunk_start, parsed.text.len()));
    }
    blocks
}

fn parsed_ends_in_code_block(parsed: &wire::TextSegment) -> bool {
    parsed.spans.last().is_some_and(|span| span.is_code_block())
}

pub(in crate::window::transcript) struct ParsedDocument {
    parts: Vec<Arc<wire::Document>>,
    has_images: bool,
}

impl ParsedDocument {
    fn from_single(doc: Arc<wire::Document>) -> Self {
        let has_images = doc
            .segments
            .iter()
            .any(|segment| matches!(segment, wire::Segment::Image(_)));
        Self {
            parts: vec![doc],
            has_images,
        }
    }

    fn from_parts(settled: &[Arc<wire::Document>], tail: Arc<wire::Document>) -> Self {
        let mut parts = Vec::with_capacity(settled.len() + 1);
        let mut has_images = false;
        for doc in settled {
            has_images |= doc
                .segments
                .iter()
                .any(|segment| matches!(segment, wire::Segment::Image(_)));
            parts.push(Arc::clone(doc));
        }
        has_images |= tail
            .segments
            .iter()
            .any(|segment| matches!(segment, wire::Segment::Image(_)));
        parts.push(tail);
        Self { parts, has_images }
    }

    fn segments(&self) -> impl Iterator<Item = &wire::Segment> {
        self.parts.iter().flat_map(|doc| doc.segments.iter())
    }

    fn last_segment(&self) -> Option<&wire::Segment> {
        self.parts.last().and_then(|doc| doc.segments.last())
    }

    fn last_text(&self) -> Option<&wire::TextSegment> {
        self.parts
            .iter()
            .rev()
            .find_map(|doc| doc.segments.iter().rev().find_map(wire::Segment::text))
    }

    const fn has_images(&self) -> bool {
        self.has_images
    }
}

fn rebase_source_map(map: &mut Arc<SourceMap>, offset: usize) {
    if offset == 0 {
        return;
    }
    if let Some(inner) = Arc::get_mut(map) {
        for entry in &mut inner.entries {
            entry.source.start += offset;
            entry.source.end += offset;
        }
    } else {
        let entries = map
            .entries
            .iter()
            .map(|entry| Mapping {
                source: (entry.source.start + offset)..(entry.source.end + offset),
                ..entry.clone()
            })
            .collect();
        *map = Arc::new(SourceMap {
            entries,
            display_bytes: map.display_bytes,
        });
    }
}

fn clone_text_segment_with_offset(seg: &wire::TextSegment, offset: usize) -> wire::TextSegment {
    let entries = seg
        .source_map
        .entries
        .iter()
        .map(|entry| Mapping {
            source: (entry.source.start + offset)..(entry.source.end + offset),
            ..entry.clone()
        })
        .collect();
    wire::TextSegment {
        text: seg.text.clone(),
        spans: seg.spans.clone(),
        source_map: Arc::new(SourceMap {
            entries,
            display_bytes: seg.source_map.display_bytes,
        }),
    }
}

fn rebase_document(doc: Arc<wire::Document>, offset: usize) -> Arc<wire::Document> {
    if offset == 0 {
        return doc;
    }
    match Arc::try_unwrap(doc) {
        Ok(mut owned) => {
            for segment in &mut owned.segments {
                match segment {
                    wire::Segment::Text(text) | wire::Segment::BlockQuote(text) => {
                        rebase_source_map(&mut text.source_map, offset);
                    }
                    wire::Segment::CodeBlock(code) => {
                        rebase_source_map(&mut code.text.source_map, offset);
                    }
                    wire::Segment::Image(_) => {}
                }
            }
            Arc::new(owned)
        }
        Err(shared) => {
            let segments = shared
                .segments
                .iter()
                .map(|segment| match segment {
                    wire::Segment::Text(text) => {
                        wire::Segment::Text(clone_text_segment_with_offset(text, offset))
                    }
                    wire::Segment::CodeBlock(code) => {
                        wire::Segment::CodeBlock(wire::CodeBlockSegment {
                            language: Arc::clone(&code.language),
                            text: clone_text_segment_with_offset(&code.text, offset),
                        })
                    }
                    wire::Segment::BlockQuote(text) => {
                        wire::Segment::BlockQuote(clone_text_segment_with_offset(text, offset))
                    }
                    wire::Segment::Image(image) => wire::Segment::Image(image.clone()),
                })
                .collect();
            Arc::new(wire::Document { segments })
        }
    }
}

fn is_list_marker(after_indent: &str) -> bool {
    let bytes = after_indent.as_bytes();
    let Some(&first) = bytes.first() else {
        return false;
    };
    if matches!(first, b'-' | b'*' | b'+') {
        return bytes
            .get(1)
            .is_none_or(|&next| matches!(next, b' ' | b'\t' | b'\r' | b'\n'));
    }
    let digits = bytes
        .iter()
        .take_while(|byte| byte.is_ascii_digit())
        .count();
    if !(1..=9).contains(&digits) {
        return false;
    }
    matches!(bytes.get(digits), Some(b'.' | b')'))
        && bytes
            .get(digits + 1)
            .is_none_or(|&next| matches!(next, b' ' | b'\t' | b'\r' | b'\n'))
}

/// Returns strictly increasing byte offsets inside `suffix` that begin a new
/// top-level block immediately after a complete blank-line separator, outside
/// open fenced code blocks, lists, blockquotes, indented code, and tables.
fn safe_top_level_splits(suffix: &str) -> Vec<usize> {
    let mut splits = Vec::new();
    let mut offset = 0_usize;
    let mut fence: Option<(u8, usize)> = None;
    let mut in_list = false;
    let mut in_blockquote = false;
    let mut in_indented_code = false;
    let mut prev_was_table = false;
    let mut saw_non_blank = false;
    let mut saw_blank_gap = false;

    for line in suffix.split_inclusive('\n') {
        let line_start = offset;
        offset += line.len();

        if let Some((fence_ch, fence_len)) = fence {
            if let Some((ch, count, after)) = fence_marker(line)
                && ch == fence_ch
                && count >= fence_len
                && after
                    .bytes()
                    .all(|byte| matches!(byte, b' ' | b'\t' | b'\r' | b'\n'))
            {
                fence = None;
            }
            saw_non_blank = true;
            saw_blank_gap = false;
            continue;
        }

        if line
            .bytes()
            .all(|byte| matches!(byte, b' ' | b'\t' | b'\r' | b'\n'))
        {
            if line.ends_with('\n') && saw_non_blank {
                saw_blank_gap = true;
            }
            continue;
        }

        let leading_spaces = line.bytes().take_while(|&byte| byte == b' ').count();
        let starts_with_tab = line.starts_with('\t');
        let is_indented_code_line = starts_with_tab || leading_spaces >= 4;
        let is_indented_any = starts_with_tab || leading_spaces >= 1;
        let trimmed = if leading_spaces <= 3 {
            &line[leading_spaces..]
        } else {
            ""
        };
        let opening_fence =
            fence_marker(line).filter(|&(ch, _, info)| ch == b'~' || !info.contains('`'));
        let is_blockquote_line = leading_spaces <= 3 && trimmed.starts_with('>');
        let is_list_line = leading_spaces <= 3 && is_list_marker(trimmed);
        let is_table_line = line.contains('|');

        if saw_blank_gap {
            let blocked = (in_list && (is_indented_any || is_list_line))
                || (in_blockquote && is_blockquote_line)
                || (in_indented_code && is_indented_code_line)
                || (prev_was_table && is_table_line);
            if !blocked {
                splits.push(line_start);
                in_list = false;
                in_blockquote = false;
                in_indented_code = false;
            }
            saw_blank_gap = false;
        }

        saw_non_blank = true;
        if let Some((ch, count, _)) = opening_fence {
            fence = Some((ch, count));
            if !in_list {
                in_indented_code = false;
            }
            prev_was_table = false;
        } else if is_list_line {
            in_list = true;
            in_blockquote = false;
            in_indented_code = false;
            prev_was_table = false;
        } else if is_blockquote_line {
            in_blockquote = true;
            in_indented_code = false;
            prev_was_table = false;
        } else if is_indented_code_line && !in_list {
            in_indented_code = true;
            prev_was_table = false;
        } else {
            prev_was_table = !in_list && !in_blockquote && is_table_line;
        }
    }

    splits
}

fn slice_text_segment_prefix(
    seg: &wire::TextSegment,
    display_end: usize,
    map_end: usize,
) -> Option<wire::TextSegment> {
    if display_end == 0 || !seg.text.is_char_boundary(display_end) {
        return None;
    }
    let text = seg.text[..display_end].to_owned();
    let mut spans = Vec::new();
    for &span in &seg.spans {
        if span.start >= display_end {
            break;
        }
        let mut clipped = span;
        clipped.end = span.end.min(display_end);
        if clipped.start < clipped.end {
            spans.push(clipped);
        }
    }
    if spans.last().is_none_or(|span| span.end != display_end) {
        return None;
    }
    let entries = seg.source_map.entries[..map_end].to_vec();
    Some(wire::TextSegment {
        text,
        spans,
        source_map: Arc::new(SourceMap {
            entries,
            display_bytes: display_end,
        }),
    })
}

fn slice_text_at_source_split(
    seg: &wire::TextSegment,
    abs_split: usize,
) -> Option<wire::TextSegment> {
    let entries = &seg.source_map.entries;
    let map_idx = entries.partition_point(|entry| entry.source.end <= abs_split);
    if map_idx == 0 || map_idx >= entries.len() {
        return None;
    }
    if entries[map_idx].source.start < abs_split {
        return None;
    }
    let prev_display_end = entries[map_idx - 1].display.end;
    let next_display_start = entries[map_idx].display.start;
    let blocks = parsed_block_ranges(seg);
    let mut matching_end = None;
    let mut match_count = 0_usize;
    for pair in blocks.windows(2) {
        let (_, c_end) = pair[0];
        let (next_start, _) = pair[1];
        if c_end >= prev_display_end && next_start <= next_display_start {
            matching_end = Some(c_end);
            match_count += 1;
        }
    }
    if match_count != 1 {
        return None;
    }
    slice_text_segment_prefix(seg, matching_end?, map_idx)
}

fn slice_doc_prefix(
    suffix: &str,
    base_offset: usize,
    doc: &wire::Document,
    rel_split: usize,
) -> Option<wire::Document> {
    let abs_split = base_offset + rel_split;
    let mut out_segments = Vec::new();
    for (seg_idx, segment) in doc.segments.iter().enumerate() {
        match segment {
            wire::Segment::Text(text_seg) => {
                let entries = &text_seg.source_map.entries;
                let (Some(first), Some(last)) = (entries.first(), entries.last()) else {
                    return None;
                };
                if first.source.start >= abs_split {
                    return (!out_segments.is_empty()).then_some(wire::Document {
                        segments: out_segments,
                    });
                }
                if last.source.end <= abs_split {
                    if seg_idx + 1 == doc.segments.len() {
                        return None;
                    }
                    out_segments.push(wire::Segment::Text(clone_text_segment_with_offset(
                        text_seg, 0,
                    )));
                    continue;
                }
                let prefix_seg = slice_text_at_source_split(text_seg, abs_split)?;
                out_segments.push(wire::Segment::Text(prefix_seg));
                return Some(wire::Document {
                    segments: out_segments,
                });
            }
            wire::Segment::CodeBlock(code) => {
                let entries = &code.text.source_map.entries;
                let (Some(first), Some(last)) = (entries.first(), entries.last()) else {
                    return None;
                };
                if first.source.start >= abs_split {
                    return (!out_segments.is_empty()).then_some(wire::Document {
                        segments: out_segments,
                    });
                }
                if last.source.end <= abs_split {
                    if seg_idx + 1 == doc.segments.len() {
                        return None;
                    }
                    out_segments.push(wire::Segment::CodeBlock(wire::CodeBlockSegment {
                        language: Arc::clone(&code.language),
                        text: clone_text_segment_with_offset(&code.text, 0),
                    }));
                    continue;
                }
                return None;
            }
            wire::Segment::BlockQuote(quote) => {
                let entries = &quote.source_map.entries;
                let (Some(first), Some(last)) = (entries.first(), entries.last()) else {
                    return None;
                };
                if first.source.start >= abs_split {
                    return (!out_segments.is_empty()).then_some(wire::Document {
                        segments: out_segments,
                    });
                }
                if last.source.end <= abs_split {
                    if seg_idx + 1 == doc.segments.len() {
                        return None;
                    }
                    out_segments.push(wire::Segment::BlockQuote(clone_text_segment_with_offset(
                        quote, 0,
                    )));
                    continue;
                }
                return None;
            }
            wire::Segment::Image(image) => {
                let next_text_abs = doc.segments[seg_idx + 1..]
                    .iter()
                    .find_map(|later| later.text().and_then(|t| t.source_map.first_source_start()));
                match next_text_abs {
                    Some(next_start) if next_start <= abs_split => {
                        out_segments.push(wire::Segment::Image(image.clone()));
                    }
                    Some(next_start) => {
                        let next_rel = next_start.checked_sub(base_offset)?;
                        if suffix.get(rel_split..next_rel)?.contains(&*image.svg) {
                            return (!out_segments.is_empty()).then_some(wire::Document {
                                segments: out_segments,
                            });
                        }
                        if suffix.get(..rel_split)?.contains(&*image.svg) {
                            out_segments.push(wire::Segment::Image(image.clone()));
                        } else {
                            return None;
                        }
                    }
                    None => {
                        if suffix.get(rel_split..)?.contains(&*image.svg)
                            && !suffix.get(..rel_split)?.contains(&*image.svg)
                        {
                            return (!out_segments.is_empty()).then_some(wire::Document {
                                segments: out_segments,
                            });
                        }
                        return None;
                    }
                }
            }
        }
    }
    None
}

fn extract_settled_prefix(
    suffix: &str,
    base_offset: usize,
    suffix_doc: &wire::Document,
) -> Option<(usize, Arc<wire::Document>)> {
    let splits = safe_top_level_splits(suffix);
    for &rel_split in splits.iter().rev() {
        if let Some(doc) = slice_doc_prefix(suffix, base_offset, suffix_doc, rel_split) {
            return Some((base_offset + rel_split, Arc::new(doc)));
        }
    }
    None
}

pub(super) struct PrefixAnchor {
    pub(super) doc: Arc<ParsedDocument>,
    pub(super) prefix_segments: usize,
    pub(super) prefix_images: usize,
    pub(super) prefix_code_blocks: usize,
    pub(super) prefix_block_quotes: usize,
    // Cumulative widget counts through each immutable, nonfinal parser part.
    settled_parts: Vec<LayoutPrefix>,
    last_block_display_start: usize,
    last_block_span_cursor: usize,
    last_block_mapping_cursor: usize,
    tail_start: usize,
}

impl PrefixAnchor {
    fn retain_shared_parts(mut self, doc: &ParsedDocument, cached_len: usize) -> Vec<LayoutPrefix> {
        let shared = self
            .settled_parts
            .iter()
            .zip(
                self.doc
                    .parts
                    .iter()
                    .zip(doc.parts.iter().take(doc.parts.len().saturating_sub(1))),
            )
            .take_while(|(end, (old, new))| end.segments <= cached_len && Arc::ptr_eq(old, new))
            .count();
        self.settled_parts.truncate(shared);
        self.settled_parts
    }
}

#[derive(Clone, Copy, Default)]
struct ParsedCursors {
    span: usize,
    highlight: usize,
    mapping: usize,
}

impl ParsedCursors {
    fn advance_parsed_to(&mut self, parsed: &wire::TextSegment, display_start: usize) {
        while parsed
            .spans
            .get(self.span)
            .is_some_and(|span| span.end <= display_start)
        {
            self.span += 1;
        }
        while parsed
            .source_map
            .entries
            .get(self.mapping)
            .is_some_and(|entry| entry.display.end <= display_start)
        {
            self.mapping += 1;
        }
    }

    fn advance_past(
        &mut self,
        parsed: &wire::TextSegment,
        highlights: &[Range<usize>],
        display_end: usize,
    ) {
        self.advance_parsed_to(parsed, display_end);
        while highlights
            .get(self.highlight)
            .is_some_and(|found| found.end <= display_end)
        {
            self.highlight += 1;
        }
    }
}

struct LastBlockAnchor {
    prefix_blocks: usize,
    display_start: usize,
    span_cursor: usize,
    mapping_cursor: usize,
}

fn visit_chunk_mappings(
    entries: &[Mapping],
    cursor: &mut usize,
    display: Range<usize>,
    mut visit: impl FnMut(Mapping) -> bool,
) -> bool {
    if display.start >= display.end {
        return true;
    }
    while let Some(entry) = entries.get(*cursor) {
        if entry.display.end <= display.start {
            *cursor += 1;
            continue;
        }
        if entry.display.start >= display.end {
            break;
        }
        let d_start = entry.display.start.max(display.start);
        let d_end = entry.display.end.min(display.end);
        let source = if entry.verbatim {
            let s_start = entry.source.start + (d_start - entry.display.start);
            let s_end = entry.source.start + (d_end - entry.display.start);
            s_start..s_end
        } else {
            entry.source.clone()
        };
        let mapped = Mapping {
            source,
            display: (d_start - display.start)..(d_end - display.start),
            verbatim: entry.verbatim,
            equation: entry.equation.clone(),
        };
        if !visit(mapped) {
            return false;
        }
        if entry.display.end <= display.end {
            *cursor += 1;
        } else {
            break;
        }
    }
    true
}

fn build_parsed_chunk_source_map(
    entries: &[Mapping],
    mapping_cursor: &mut usize,
    display: Range<usize>,
    tail: Option<(Range<usize>, Range<usize>)>,
    total_display_bytes: usize,
) -> Arc<SourceMap> {
    let mut out = Vec::new();
    visit_chunk_mappings(entries, mapping_cursor, display, |mapped| {
        out.push(mapped);
        true
    });
    if let Some((source, display)) = tail {
        out.push(Mapping {
            equation: None,
            source,
            display,
            verbatim: true,
        });
    }
    Arc::new(SourceMap {
        entries: out,
        display_bytes: total_display_bytes,
    })
}

fn visit_styled_runs(
    parsed: &wire::TextSegment,
    range: Range<usize>,
    style: RenderStyle<'_>,
    highlights: &[Range<usize>],
    span_cursor: &mut usize,
    match_cursor: &mut usize,
    mut visit: impl FnMut(Range<usize>, egui::TextFormat) -> bool,
) -> bool {
    if range.start >= range.end {
        return true;
    }
    while let Some(&span) = parsed.spans.get(*span_cursor) {
        if span.end <= range.start {
            *span_cursor += 1;
            continue;
        }
        if span.start >= range.end {
            break;
        }
        let format = presentation::text_format(span, style.text_size, style.visuals);
        let mut cursor = span.start.max(range.start);
        let end = span.end.min(range.end);
        while cursor < end {
            while highlights
                .get(*match_cursor)
                .is_some_and(|found| found.end <= cursor)
            {
                *match_cursor += 1;
            }
            let found = highlights
                .get(*match_cursor)
                .filter(|found| found.start < end);
            let (until, highlighted) = match found {
                Some(found) if found.start <= cursor => (found.end.min(end), true),
                Some(found) => (found.start.min(end), false),
                None => (end, false),
            };
            let effective = if highlighted {
                style.highlighted(format.clone())
            } else {
                format.clone()
            };
            if !visit(cursor..until, effective) {
                return false;
            }
            cursor = until;
        }
        if span.end <= range.end {
            *span_cursor += 1;
        } else {
            break;
        }
    }
    true
}

struct TailPlan<'a> {
    body: &'a str,
    start: usize,
    ranges: Vec<(usize, usize)>,
    breaks_before: bool,
    matches: &'a [search::Match],
}

impl<'a> TailPlan<'a> {
    fn new(
        body: &'a str,
        start: usize,
        parsed: &wire::TextSegment,
        matches: &'a [search::Match],
    ) -> Self {
        let has_tail = start < body.len();
        let ranges = if has_tail {
            top_level_block_ranges(&body[start..])
        } else {
            Vec::new()
        };
        let breaks_before = has_tail
            && !parsed_ends_in_code_block(parsed)
            && (parsed.text.ends_with("\n\n") || body[..start].ends_with("\n\n"));
        Self {
            body,
            start,
            ranges,
            breaks_before,
            matches,
        }
    }

    fn is_present(&self) -> bool {
        !self.ranges.is_empty()
    }

    fn combined_first(&self) -> Option<(usize, usize)> {
        (self.is_present() && !self.breaks_before)
            .then(|| self.ranges.first().copied())
            .flatten()
    }

    fn tail_skip(&self) -> usize {
        usize::from(self.is_present() && !self.breaks_before)
    }

    fn append_remaining(
        &self,
        style: RenderStyle<'_>,
        normal: &egui::TextFormat,
        layouts: &mut Vec<Layout>,
    ) {
        let mut tail_match_cursor = self
            .matches
            .partition_point(|found| found.range.end <= self.start);
        for &(t_start, t_end) in self.ranges.iter().skip(self.tail_skip()) {
            let abs_start = self.start + t_start;
            let abs_end = self.start + t_end;
            let slice_matches =
                next_match_slice(self.matches, &mut tail_match_cursor, abs_start, abs_end);
            let mut job = style.new_job(t_end - t_start);
            append_highlighted_slice(
                &self.body[abs_start..abs_end],
                abs_start,
                normal.clone(),
                style,
                slice_matches,
                true,
                &mut job,
            );
            let display_bytes = job.text.len();
            layouts.push(Layout {
                job,
                source_map: SourceMap::verbatim(abs_start..abs_end, display_bytes),
                chunk_digest: None,
            });
        }
    }
}

struct Fnv1a(u64);

impl Fnv1a {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }

    fn write_u8(&mut self, value: u8) {
        self.0 ^= u64::from(value);
        self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
    }

    fn write_u32(&mut self, value: u32) {
        self.write_bytes(&value.to_le_bytes());
    }

    fn write_usize(&mut self, value: usize) {
        self.write_bytes(&u64::try_from(value).unwrap_or(u64::MAX).to_le_bytes());
    }

    fn write_str(&mut self, text: &str) {
        self.write_usize(text.len());
        self.write_bytes(text.as_bytes());
    }

    fn write_color(&mut self, color: egui::Color32) {
        self.write_bytes(&color.to_array());
    }
}

struct ChunkRenderer<'a> {
    parsed: &'a wire::TextSegment,
    style: RenderStyle<'a>,
    normal: egui::TextFormat,
    highlights: &'a [Range<usize>],
}

impl<'a> ChunkRenderer<'a> {
    fn chunk_digest(&self, chunk: Range<usize>, cursors: ParsedCursors) -> u64 {
        self.chunk_digest_with_tag(chunk, cursors, None)
    }

    fn chunk_digest_with_tag(
        &self,
        chunk: Range<usize>,
        mut cursors: ParsedCursors,
        tag: Option<&str>,
    ) -> u64 {
        let mut hasher = Fnv1a::new();
        if let Some(tag) = tag {
            hasher.write_u8(1);
            hasher.write_str(tag);
        } else {
            hasher.write_u8(0);
        }
        hasher.write_str(&self.parsed.text[chunk.clone()]);

        let mut mapping_count = 0_usize;
        visit_chunk_mappings(
            &self.parsed.source_map.entries,
            &mut cursors.mapping,
            chunk.clone(),
            |mapped| {
                hasher.write_usize(mapped.source.start);
                hasher.write_usize(mapped.source.end);
                hasher.write_usize(mapped.display.start);
                hasher.write_usize(mapped.display.end);
                hasher.write_u8(u8::from(mapped.verbatim));
                if let Some(eq) = mapped.equation {
                    hasher.write_str(&eq.source);
                    hasher.write_u8(u8::from(eq.display));
                }
                mapping_count += 1;
                true
            },
        );
        hasher.write_usize(mapping_count);

        let mut span_count = 0_usize;
        while let Some(&span) = self.parsed.spans.get(cursors.span) {
            if span.end <= chunk.start {
                cursors.span += 1;
                continue;
            }
            if span.start >= chunk.end {
                break;
            }
            let start = span.start.max(chunk.start) - chunk.start;
            let end = span.end.min(chunk.end) - chunk.start;
            if start < end {
                let flags = u8::from(span.is_code())
                    | (u8::from(span.is_code_block()) << 1)
                    | (u8::from(span.is_italic()) << 2)
                    | (u8::from(span.is_strong()) << 3)
                    | (u8::from(span.is_strike()) << 4)
                    | (span.syntax_token().to_u8() << 5);
                hasher.write_usize(start);
                hasher.write_usize(end);
                hasher.write_u8(flags);
                hasher.write_u8(span.size());
                span_count += 1;
            }
            if span.end <= chunk.end {
                cursors.span += 1;
            } else {
                break;
            }
        }
        hasher.write_usize(span_count);

        let mut highlight_count = 0_usize;
        while let Some(found) = self.highlights.get(cursors.highlight) {
            if found.end <= chunk.start {
                cursors.highlight += 1;
                continue;
            }
            if found.start >= chunk.end {
                break;
            }
            let start = found.start.max(chunk.start) - chunk.start;
            let end = found.end.min(chunk.end) - chunk.start;
            if start < end {
                hasher.write_usize(start);
                hasher.write_usize(end);
                highlight_count += 1;
            }
            if found.end <= chunk.end {
                cursors.highlight += 1;
            } else {
                break;
            }
        }
        hasher.write_usize(highlight_count);

        hasher.write_u32(self.style.width.to_bits());
        hasher.write_u32(self.style.text_size.to_bits());
        hasher.write_color(self.style.visuals.text_color());
        hasher.write_color(self.style.visuals.strong_text_color());
        hasher.write_color(self.style.visuals.code.bg_color);
        hasher.write_color(self.style.visuals.selection.bg_fill);
        hasher.write_color(self.style.visuals.selection.stroke.color);
        hasher.write_u8(u8::from(crate::window::appearance::has_native_italics()));
        hasher.write_u8(u8::from(crate::window::appearance::has_native_code_italic()));
        hasher.write_u8(u8::from(self.style.visuals.dark_mode));
        hasher.write_u8(u8::from(crate::window::appearance::is_high_contrast(
            self.style.visuals,
        )));
        match self.style.visuals.override_text_color {
            Some(override_color) => {
                hasher.write_u8(1);
                hasher.write_color(override_color);
            }
            None => hasher.write_u8(0),
        }

        hasher.0
    }

    fn matches_cached(
        &self,
        prev: &super::TextSegmentCache,
        chunk: Range<usize>,
        cursors: ParsedCursors,
    ) -> bool {
        let Some(prev_digest) = prev.chunk_digest else {
            return false;
        };
        if prev.body.job.text.len() != chunk.end - chunk.start {
            return false;
        }
        prev_digest == self.chunk_digest(chunk, cursors)
    }

    fn render_block(
        &self,
        chunk: Range<usize>,
        tail: Option<&TailPlan<'_>>,
        cursors: &mut ParsedCursors,
    ) -> Layout {
        let mut effective_end = chunk.end;
        let mut combined_tail = None;
        if let Some(tail) = tail.filter(|tail| tail.is_present()) {
            if tail.breaks_before {
                let trimmed = self.parsed.text[chunk.start..effective_end].trim_end_matches('\n');
                if !trimmed.is_empty() {
                    effective_end = chunk.start + trimmed.len();
                }
            } else {
                combined_tail = tail.combined_first();
            }
        }
        let pre_cursors = *cursors;
        let tail_len = combined_tail.map_or(0, |(s, e)| e - s);
        let mut job = self.style.new_job((effective_end - chunk.start) + tail_len);
        visit_styled_runs(
            self.parsed,
            chunk.start..effective_end,
            self.style,
            self.highlights,
            &mut cursors.span,
            &mut cursors.highlight,
            |run, effective| {
                math::append(&mut job, self.parsed, run, effective, self.style);
                true
            },
        );
        let tail_mapping = combined_tail.zip(tail).map(|((t_start, t_end), tail)| {
            let tail_display_start = job.text.len();
            let abs_start = tail.start + t_start;
            let abs_end = tail.start + t_end;
            let tail_idx = tail
                .matches
                .partition_point(|found| found.range.end <= abs_start);
            let tail_end_idx = tail_idx
                + tail.matches[tail_idx..].partition_point(|found| found.range.start < abs_end);
            append_highlighted_slice(
                &tail.body[abs_start..abs_end],
                abs_start,
                self.normal.clone(),
                self.style,
                &tail.matches[tail_idx..tail_end_idx],
                true,
                &mut job,
            );
            (abs_start..abs_end, tail_display_start..job.text.len())
        });
        let source_map = build_parsed_chunk_source_map(
            &self.parsed.source_map.entries,
            &mut cursors.mapping,
            chunk.start..effective_end,
            tail_mapping,
            job.text.len(),
        );
        let chunk_digest = if tail.is_none_or(|plan| !plan.is_present()) {
            Some(self.chunk_digest(chunk.start..effective_end, pre_cursors))
        } else {
            None
        };
        Layout {
            job,
            source_map,
            chunk_digest,
        }
    }

    fn render_chunked(
        &self,
        tail: Option<&TailPlan<'_>>,
        previous_segments: Option<&[super::CachedSegment]>,
        prev_cursor: &mut usize,
    ) -> (Vec<BodySegment>, LastBlockAnchor) {
        let blocks = parsed_block_ranges(self.parsed);
        let tail_count = tail.map_or(0, |plan| plan.ranges.len());
        let mut segments = Vec::with_capacity(blocks.len() + tail_count);
        let mut cursors = ParsedCursors::default();
        let mut anchor = LastBlockAnchor {
            prefix_blocks: 0,
            display_start: 0,
            span_cursor: 0,
            mapping_cursor: 0,
        };
        let tail_present = tail.is_some_and(TailPlan::is_present);

        for (idx, &(chunk_start, chunk_end)) in blocks.iter().enumerate() {
            let is_last_parsed = idx + 1 == blocks.len();
            if is_last_parsed {
                cursors.advance_parsed_to(self.parsed, chunk_start);
                anchor = LastBlockAnchor {
                    prefix_blocks: idx,
                    display_start: chunk_start,
                    span_cursor: cursors.span,
                    mapping_cursor: cursors.mapping,
                };
            }
            if (!is_last_parsed || !tail_present)
                && let Some(super::CachedSegment::Text(prev)) =
                    previous_segments.and_then(|prevs| prevs.get(*prev_cursor))
                && self.matches_cached(prev, chunk_start..chunk_end, cursors)
            {
                cursors.advance_past(self.parsed, self.highlights, chunk_end);
                *prev_cursor += 1;
                segments.push(BodySegment::ReusedText(prev.clone_settled()));
                continue;
            }
            let block_tail = is_last_parsed.then_some(tail).flatten();
            segments.push(BodySegment::Text(self.render_block(
                chunk_start..chunk_end,
                block_tail,
                &mut cursors,
            )));
        }

        if let Some(tail) = tail {
            let mut tail_layouts =
                Vec::with_capacity(tail.ranges.len().saturating_sub(tail.tail_skip()));
            tail.append_remaining(self.style, &self.normal, &mut tail_layouts);
            segments.extend(tail_layouts.into_iter().map(BodySegment::Text));
        }

        (segments, anchor)
    }
}

pub(super) fn layout_document_tail(
    body: &str,
    width: f32,
    text_size: f32,
    visuals: &egui::Visuals,
    matches: &[search::Match],
    anchor: &PrefixAnchor,
    streaming_visible_prefix: Option<usize>,
) -> Option<(Vec<BodySegment>, bool)> {
    if let Some(prefix_end) = streaming_visible_prefix
        && matches
            .last()
            .is_some_and(|found| found.range.end > prefix_end)
    {
        return None;
    }
    let effective_end = streaming_visible_prefix.unwrap_or(body.len());
    let generating = streaming_visible_prefix.is_some();
    let effective_body = &body[..effective_end];
    let tail_start = anchor.tail_start;
    if tail_start > effective_body.len() || !effective_body.is_char_boundary(tail_start) {
        return None;
    }
    let tail_match_idx = matches.partition_point(|found| found.range.end <= tail_start);
    if matches[tail_match_idx..]
        .iter()
        .any(|found| found.range.start < tail_start)
    {
        return None;
    }
    let has_images = anchor.doc.has_images();
    let style = RenderStyle {
        width,
        text_size,
        visuals,
    };
    match anchor.doc.last_segment()? {
        wire::Segment::Text(last_text) => {
            let min_source = last_text
                .source_map
                .entries
                .get(anchor.last_block_mapping_cursor)
                .map_or(tail_start, |entry| entry.source.start);
            let prefix_match_start =
                matches[..tail_match_idx].partition_point(|found| found.range.end <= min_source);
            let highlights: Vec<_> = matches[prefix_match_start..tail_match_idx]
                .iter()
                .map(|found| last_text.source_map.range(found.range.clone()))
                .collect();
            let tail = TailPlan::new(
                effective_body,
                tail_start,
                last_text,
                &matches[tail_match_idx..],
            );
            let renderer = ChunkRenderer {
                parsed: last_text,
                style,
                normal: style.body_format(),
                highlights: &highlights,
            };
            let mut cursors = ParsedCursors {
                span: anchor.last_block_span_cursor,
                highlight: 0,
                mapping: anchor.last_block_mapping_cursor,
            };
            let mut layouts = Vec::with_capacity(1 + tail.ranges.len());
            layouts.push(renderer.render_block(
                anchor.last_block_display_start..last_text.text.len(),
                Some(&tail),
                &mut cursors,
            ));
            tail.append_remaining(style, &renderer.normal, &mut layouts);
            let mut rendered = Vec::with_capacity(layouts.len());
            let allow_empty = anchor.prefix_segments == 0 && !has_images && !generating;
            for out in layouts {
                if !out.job.text.is_empty() || allow_empty {
                    rendered.push(BodySegment::Text(out));
                }
            }
            Some((rendered, generating))
        }
        wire::Segment::Image(_) | wire::Segment::CodeBlock(_) | wire::Segment::BlockQuote(_) => {
            let rendered = if tail_start < effective_body.len() {
                plain_chunked(
                    &effective_body[tail_start..],
                    tail_start,
                    style,
                    &matches[tail_match_idx..],
                    true,
                )
            } else {
                Vec::new()
            };
            Some((rendered, generating))
        }
    }
}

fn slice_segment_matches<'a>(
    matches: &'a [search::Match],
    match_cursor: &mut usize,
    layout: &wire::TextSegment,
    tail_start: usize,
    include_tail: bool,
) -> &'a [search::Match] {
    while matches
        .get(*match_cursor)
        .is_some_and(|found| found.range.end <= tail_start)
        && !layout
            .source_map
            .covers_exact(&matches[*match_cursor].range)
        && layout
            .source_map
            .entries
            .last()
            .is_some_and(|entry| matches[*match_cursor].range.end <= entry.source.start)
    {
        *match_cursor += 1;
    }
    let mut slice_end = *match_cursor;
    while let Some(found) = matches.get(slice_end) {
        if found.range.end <= tail_start {
            if layout.source_map.covers_exact(&found.range) {
                slice_end += 1;
            } else {
                break;
            }
        } else if include_tail && found.range.start >= tail_start {
            slice_end += 1;
        } else {
            break;
        }
    }
    let slice = &matches[*match_cursor..slice_end];
    *match_cursor = slice_end;
    slice
}

#[expect(
    clippy::too_many_arguments,
    reason = "Document layout tracks parsed prefix chunks, streaming SVG tails, Find matches and reusable segments."
)]
pub(super) fn layout_document(
    body: &str,
    structured: bool,
    width: f32,
    text_size: f32,
    visuals: &egui::Visuals,
    matches: &[search::Match],
    parsed: Option<(&Arc<ParsedDocument>, usize)>,
    streaming_visible_prefix: Option<usize>,
    streaming_chunks: bool,
    previous_segments: Option<&[super::CachedSegment]>,
    previous_anchor: Option<PrefixAnchor>,
) -> DocumentLayout {
    let style = RenderStyle {
        width,
        text_size,
        visuals,
    };
    let plain_doc = |text: &str, generating: bool| {
        if streaming_chunks {
            DocumentLayout::fresh(plain_chunked(text, 0, style, matches, false), generating)
        } else {
            DocumentLayout::fresh(
                vec![BodySegment::Text(plain(
                    text,
                    width,
                    style.body_format(),
                    visuals,
                    matches,
                ))],
                generating,
            )
        }
    };
    if !structured {
        return plain_doc(body, false);
    }
    if let Some(prefix_end) = streaming_visible_prefix
        && matches.iter().any(|found| found.range.end > prefix_end)
    {
        // A Find match hits inside the incomplete streaming SVG block: reveal raw source.
        return plain_doc(body, false);
    }
    let effective_end = streaming_visible_prefix.unwrap_or(body.len());
    let generating = streaming_visible_prefix.is_some();
    let effective_body = &body[..effective_end];

    let Some((doc, prefix_len)) = parsed else {
        if effective_body.is_empty() && generating {
            return DocumentLayout::fresh(Vec::new(), true);
        }
        return plain_doc(effective_body, generating);
    };
    if prefix_len > effective_body.len() || !effective_body.is_char_boundary(prefix_len) {
        return plain_doc(body, false);
    }
    let last_text = doc.last_text();
    let tail_start = compute_tail_start(effective_body, prefix_len, last_text);
    let match_unmapped = matches.iter().any(|found| {
        if found.range.end <= tail_start {
            !doc.segments().any(|segment| {
                segment
                    .text()
                    .is_some_and(|layout| layout.source_map.covers_exact(&found.range))
            })
        } else {
            found.range.start < tail_start
        }
    });
    if match_unmapped {
        return plain_doc(body, false);
    }

    let has_images = doc.has_images();
    let ends_with_text = matches!(doc.last_segment(), Some(wire::Segment::Text(_)));
    // The newly parsed tail can change styling and source mappings. Retain
    // only parser parts whose exact validated owners precede that tail.
    let remember_parts = streaming_chunks && matches.is_empty();
    let mut settled_parts = if remember_parts {
        previous_anchor
            .zip(previous_segments)
            .map_or_else(Vec::new, |(anchor, prevs)| {
                anchor.retain_shared_parts(doc, prevs.len())
            })
    } else {
        Vec::new()
    };
    let retained = settled_parts.last().copied().unwrap_or_default();
    let previous_segments = previous_segments.map(|prevs| &prevs[retained.segments..]);
    let remaining_parts = &doc.parts[settled_parts.len()..];
    let mut rendered = Vec::with_capacity(
        remaining_parts
            .iter()
            .map(|part| part.segments.len())
            .sum::<usize>()
            + 1,
    );
    let mut prefix_segments = 0_usize;
    let mut prefix_images = retained.images;
    let mut prefix_code_blocks = retained.code_blocks;
    let mut prefix_block_quotes = retained.block_quotes;
    let mut last_anchor = LastBlockAnchor {
        prefix_blocks: 0,
        display_start: 0,
        span_cursor: 0,
        mapping_cursor: 0,
    };
    let mut match_cursor = 0_usize;
    let mut prev_cursor = 0_usize;

    let segments = remaining_parts
        .iter()
        .enumerate()
        .flat_map(|(index, part)| {
            let last_part = index + 1 == remaining_parts.len();
            part.segments
                .iter()
                .enumerate()
                .map(move |(index, segment)| (segment, last_part, index + 1 == part.segments.len()))
        });
    for (segment, last_part, last_in_part) in segments {
        match segment {
            wire::Segment::Text(layout) => {
                let is_last = last_part && last_in_part;
                let seg_matches =
                    slice_segment_matches(matches, &mut match_cursor, layout, tail_start, is_last);
                if streaming_chunks {
                    let highlights: Vec<_> = seg_matches
                        .iter()
                        .filter(|found| found.range.end <= tail_start)
                        .map(|found| layout.source_map.range(found.range.clone()))
                        .collect();
                    let append_tail = is_last && ends_with_text;
                    let tail = append_tail
                        .then(|| TailPlan::new(effective_body, tail_start, layout, seg_matches));
                    let renderer = ChunkRenderer {
                        parsed: layout,
                        style,
                        normal: style.body_format(),
                        highlights: &highlights,
                    };
                    let (chunks, blk_anchor) =
                        renderer.render_chunked(tail.as_ref(), previous_segments, &mut prev_cursor);
                    let allow_empty = retained.segments == 0
                        && rendered.is_empty()
                        && is_last
                        && !has_images
                        && !generating;
                    let chunk_non_empty = |out: &BodySegment| match out {
                        BodySegment::Text(layout) => !layout.job.text.is_empty() || allow_empty,
                        BodySegment::ReusedText(reused) => {
                            !reused.body.job.text.is_empty() || allow_empty
                        }
                        BodySegment::CodeBlock { .. }
                        | BodySegment::ReusedCodeBlock { .. }
                        | BodySegment::BlockQuote(_)
                        | BodySegment::ReusedBlockQuote(_)
                        | BodySegment::Image { .. } => true,
                    };
                    if append_tail {
                        prefix_segments =
                            retained.segments + rendered.len() + blk_anchor.prefix_blocks;
                        last_anchor = blk_anchor;
                    }
                    for out in chunks {
                        if chunk_non_empty(&out) {
                            rendered.push(out);
                        }
                    }
                } else {
                    let out = render_parsed_text_segment(
                        effective_body,
                        style,
                        seg_matches,
                        layout,
                        tail_start,
                        is_last && ends_with_text,
                    );
                    if !out.job.text.is_empty() || (!has_images && !generating) {
                        rendered.push(BodySegment::Text(out));
                    }
                }
            }
            wire::Segment::CodeBlock(code) => {
                let seg_matches = slice_segment_matches(
                    matches,
                    &mut match_cursor,
                    &code.text,
                    tail_start,
                    false,
                );
                let code_style = RenderStyle {
                    width: code_block_text_width(width),
                    ..style
                };
                let digest = if streaming_chunks {
                    let highlights: Vec<_> = seg_matches
                        .iter()
                        .filter(|found| found.range.end <= tail_start)
                        .map(|found| code.text.source_map.range(found.range.clone()))
                        .collect();
                    let renderer = ChunkRenderer {
                        parsed: &code.text,
                        style: code_style,
                        normal: code_style.body_format(),
                        highlights: &highlights,
                    };
                    Some(renderer.chunk_digest_with_tag(
                        0..code.text.text.len(),
                        ParsedCursors::default(),
                        Some(&code.language),
                    ))
                } else {
                    None
                };
                if let (Some(digest), Some(super::CachedSegment::CodeBlock { language, text, .. })) = (
                    digest,
                    previous_segments.and_then(|prevs| prevs.get(prev_cursor)),
                ) && language == &code.language
                    && text.chunk_digest == Some(digest)
                    && text.body.job.text.len() == code.text.text.len()
                {
                    prev_cursor += 1;
                    rendered.push(BodySegment::ReusedCodeBlock {
                        language: Arc::clone(&code.language),
                        text: text.clone_settled(),
                    });
                } else {
                    if matches!(
                        previous_segments.and_then(|prevs| prevs.get(prev_cursor)),
                        Some(super::CachedSegment::CodeBlock { .. })
                    ) {
                        prev_cursor += 1;
                    }
                    let mut out = render_parsed_text_segment(
                        effective_body,
                        code_style,
                        seg_matches,
                        &code.text,
                        tail_start,
                        false,
                    );
                    out.chunk_digest = digest;
                    rendered.push(BodySegment::CodeBlock {
                        language: Arc::clone(&code.language),
                        layout: out,
                    });
                }
                prefix_code_blocks += 1;
            }
            wire::Segment::BlockQuote(quote) => {
                let seg_matches =
                    slice_segment_matches(matches, &mut match_cursor, quote, tail_start, false);
                let quote_style = RenderStyle {
                    width: block_quote_text_width(width),
                    ..style
                };
                let digest = if streaming_chunks {
                    let highlights: Vec<_> = seg_matches
                        .iter()
                        .filter(|found| found.range.end <= tail_start)
                        .map(|found| quote.source_map.range(found.range.clone()))
                        .collect();
                    let renderer = ChunkRenderer {
                        parsed: quote,
                        style: quote_style,
                        normal: quote_style.body_format(),
                        highlights: &highlights,
                    };
                    Some(renderer.chunk_digest_with_tag(
                        0..quote.text.len(),
                        ParsedCursors::default(),
                        None,
                    ))
                } else {
                    None
                };
                if let (Some(digest), Some(super::CachedSegment::BlockQuote { text, .. })) = (
                    digest,
                    previous_segments.and_then(|prevs| prevs.get(prev_cursor)),
                ) && text.chunk_digest == Some(digest)
                    && text.body.job.text.len() == quote.text.len()
                {
                    prev_cursor += 1;
                    rendered.push(BodySegment::ReusedBlockQuote(text.clone_settled()));
                } else {
                    if matches!(
                        previous_segments.and_then(|prevs| prevs.get(prev_cursor)),
                        Some(super::CachedSegment::BlockQuote { .. })
                    ) {
                        prev_cursor += 1;
                    }
                    let mut out = render_parsed_text_segment(
                        effective_body,
                        quote_style,
                        seg_matches,
                        quote,
                        tail_start,
                        false,
                    );
                    out.chunk_digest = digest;
                    rendered.push(BodySegment::BlockQuote(out));
                }
                prefix_block_quotes += 1;
            }
            wire::Segment::Image(image) => {
                if matches!(
                    previous_segments.and_then(|prevs| prevs.get(prev_cursor)),
                    Some(super::CachedSegment::Image { .. })
                ) {
                    prev_cursor += 1;
                }
                rendered.push(BodySegment::Image {
                    svg: image.svg.clone(),
                    intrinsic_size: egui::vec2(image.intrinsic_width, image.intrinsic_height),
                });
                prefix_images += 1;
            }
        }
        if remember_parts && last_in_part && !last_part {
            settled_parts.push(LayoutPrefix {
                segments: retained.segments + rendered.len(),
                images: prefix_images,
                code_blocks: prefix_code_blocks,
                block_quotes: prefix_block_quotes,
            });
        }
    }
    if !ends_with_text {
        prefix_segments = retained.segments + rendered.len();
    }
    if !ends_with_text && tail_start < effective_body.len() {
        let tail_text = &effective_body[tail_start..];
        let tail_match_start = matches.partition_point(|found| found.range.end <= tail_start);
        let tail_matches = &matches[tail_match_start..];
        if streaming_chunks {
            rendered.extend(plain_chunked(
                tail_text,
                tail_start,
                style,
                tail_matches,
                true,
            ));
        } else {
            let mut job = style.new_job(tail_text.len());
            append_highlighted_slice(
                tail_text,
                tail_start,
                style.body_format(),
                style,
                tail_matches,
                true,
                &mut job,
            );
            let display_bytes = job.text.len();
            let source_map = SourceMap::verbatim(tail_start..effective_body.len(), display_bytes);
            rendered.push(BodySegment::Text(Layout {
                job,
                source_map,
                chunk_digest: None,
            }));
        }
    }
    let anchor = streaming_chunks.then(|| PrefixAnchor {
        doc: Arc::clone(doc),
        prefix_segments,
        prefix_images,
        prefix_code_blocks,
        prefix_block_quotes,
        settled_parts,
        last_block_display_start: last_anchor.display_start,
        last_block_span_cursor: last_anchor.span_cursor,
        last_block_mapping_cursor: last_anchor.mapping_cursor,
        tail_start,
    });
    DocumentLayout {
        tail: rendered,
        generating,
        anchor,
        retained,
    }
}

pub(super) fn code_panels(galley: &egui::Galley) -> Arc<[egui::Rect]> {
    presentation::code_panels(galley)
}

#[cfg(test)]
mod streaming_tests {
    use super::*;

    fn decode_doc(source: &str) -> Arc<wire::Document> {
        Arc::new(
            wire::decode(source, &parse_wire(source)).unwrap_or_else(|| wire::Document {
                segments: Vec::new(),
            }),
        )
    }

    #[test]
    fn latex_streaming_retains_math_when_rebasing_mixed_segments() -> Result<(), &'static str> {
        assert!(safe_top_level_splits("$$\nx+y\n\n+z").is_empty());
        let prefix = "Intro 界\n\n";
        let suffix = "A $x^2$.\n\n> See \\(y_1\\).\n\n```text\n$x$\n```";
        let source = format!("{prefix}{suffix}");
        let tail = rebase_document(decode_doc(suffix), prefix.len());
        let parsed = Arc::new(ParsedDocument::from_parts(&[decode_doc(prefix)], tail));
        let layout = layout_document(
            &source,
            true,
            420.0,
            16.0,
            &egui::Visuals::dark(),
            &[],
            Some((&parsed, source.len())),
            None,
            true,
            None,
            None,
        );
        let Some(BodySegment::Text(text)) = layout.tail.get(1) else {
            return Err("missing inline equation");
        };
        assert_eq!(
            math::copy_text(&text.job.text, &text.source_map),
            "A $x^2$."
        );
        let mapped = text
            .source_map
            .entries
            .iter()
            .find(|entry| entry.equation.is_some())
            .ok_or("unmapped equation")?;
        assert_eq!(&source[mapped.source.clone()], "$x^2$");
        assert!(
            matches!(layout.tail.get(2), Some(BodySegment::BlockQuote(quote))
            if math::copy_text(&quote.job.text, &quote.source_map) == r"See \(y_1\).")
        );
        assert!(
            matches!(layout.tail.get(3), Some(BodySegment::CodeBlock {layout, ..}) if layout.job.text == "$x$")
        );
        Ok(())
    }

    #[test]
    fn settled_prefix_splitting_respects_fences_lists_blockquotes_and_tables() {
        // Open fenced code block with blank line inside must NOT split prematurely.
        assert!(safe_top_level_splits("```rust\nlet x = 1;\n\nlet y = 2;").is_empty());

        // Closed fenced code block splits only after closing fence + blank line + next block.
        let closed_fence = "```rust\nlet x = 1;\n\nlet y = 2;\n```\n\nAfter";
        assert_eq!(
            safe_top_level_splits(closed_fence),
            vec![closed_fence.find("After").unwrap_or_default()]
        );

        // Nested list with blank lines and indented continuation must NOT split inside the list.
        let nested_list = "- first\n  - nested\n\n    continuation\n\n- second\n\nAfter list";
        assert_eq!(
            safe_top_level_splits(nested_list),
            vec![nested_list.find("After list").unwrap_or_default()]
        );

        // Blockquotes with internal/adjacent quote paragraphs must NOT split prematurely.
        let quotes = "> line 1\n>\n> line 2\n\n> second quote\n\nAfter quote";
        assert_eq!(
            safe_top_level_splits(quotes),
            vec![quotes.find("After quote").unwrap_or_default()]
        );

        // Table splits only after blank line + following block.
        let table = "| A | B |\n| - | - |\n| 1 | 2 |\n\nAfter table";
        assert_eq!(
            safe_top_level_splits(table),
            vec![table.find("After table").unwrap_or_default()]
        );
    }

    #[test]
    fn settled_prefix_rebase_and_find_matches_across_settled_and_tail_blocks()
    -> Result<(), &'static str> {
        let full = "# Heading 界\n\nSettled **needle** block.\n\nActive **needle** tail";
        let full_doc = decode_doc(full);
        let (settled_len, settled_doc) =
            extract_settled_prefix(full, 0, &full_doc).ok_or("expected settled split")?;
        assert_eq!(&full[settled_len..], "Active **needle** tail");

        let suffix = &full[settled_len..];
        let rebased_suffix = rebase_document(decode_doc(suffix), settled_len);
        let merged = Arc::new(ParsedDocument::from_parts(&[settled_doc], rebased_suffix));

        let first_needle = full.find("needle").ok_or("missing first needle")?;
        let second_needle = full.rfind("needle").ok_or("missing second needle")?;
        let matches = [
            search::Match {
                message: 1,
                range: first_needle..first_needle + "needle".len(),
            },
            search::Match {
                message: 1,
                range: second_needle..second_needle + "needle".len(),
            },
        ];
        let visuals = egui::Visuals::dark();
        let layout = layout_document(
            full,
            true,
            600.0,
            16.0,
            &visuals,
            &matches,
            Some((&merged, full.len())),
            None,
            true,
            None,
            None,
        );
        let segments = layout.tail;
        assert!(!layout.generating);
        assert_eq!(segments.len(), 3);
        let BodySegment::Text(settled_layout) = &segments[1] else {
            return Err("expected settled text layout");
        };
        let BodySegment::Text(tail_layout) = &segments[2] else {
            return Err("expected tail text layout");
        };
        assert_eq!(
            settled_layout
                .job
                .text
                .get(settled_layout.source_map.range(matches[0].range.clone())),
            Some("needle")
        );
        assert_eq!(
            tail_layout
                .job
                .text
                .get(tail_layout.source_map.range(matches[1].range.clone())),
            Some("needle")
        );
        Ok(())
    }

    #[test]
    fn streaming_layout_retains_shared_parser_parts_and_refreshes_the_entire_tail()
    -> Result<(), &'static str> {
        use egui_kittest::Harness;

        let completed = "# Heading 界\n\n```svg\n<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 10 10\"><rect width=\"10\" height=\"10\"/></svg>\n```\n\nSettled **bold** block.\n\n";
        let old_source = format!("{completed}Active tail");
        let (settled_len, settled) =
            extract_settled_prefix(&old_source, 0, &decode_doc(&old_source))
                .ok_or("expected shared settled parser part")?;
        assert_eq!(settled_len, completed.len());
        let merged = |suffix: &str| {
            Arc::new(ParsedDocument::from_parts(
                std::slice::from_ref(&settled),
                rebase_document(decode_doc(suffix), settled_len),
            ))
        };
        let old_doc = merged("Active tail");
        let new_suffix = "Active tail with *emphasis*";
        let new_doc = merged(new_suffix);
        let parsed_len = settled_len + new_suffix.len();
        let new_source = format!("{completed}{new_suffix} buffered 界\n\nSecond\n\nNext 🌱");
        let width = 600.0;
        let text_size = 16.0;

        let verify = |ui: &mut egui::Ui| -> Result<(), &'static str> {
            let old = layout_document(
                &old_source,
                true,
                width,
                text_size,
                ui.visuals(),
                &[],
                Some((&old_doc, old_source.len())),
                None,
                true,
                None,
                None,
            );
            let mut transcript = super::super::Transcript::default();
            transcript.push(super::super::Role::Assistant, old_source.clone());
            let mut cached = Vec::new();
            transcript.messages[0].append_cached_segments(
                ui,
                width,
                old.tail,
                old.generating,
                LayoutPrefix::default(),
                None,
                &mut cached,
            );
            assert_eq!(cached.len(), 4);
            let new = layout_document(
                &new_source,
                true,
                width,
                text_size,
                ui.visuals(),
                &[],
                Some((&new_doc, parsed_len)),
                None,
                true,
                Some(&cached),
                old.anchor,
            );
            assert_eq!(new.retained.segments, 3);
            assert_eq!(new.retained.images, 1);
            assert_eq!(new.tail.len(), 3);
            let anchor = new.anchor.ok_or("missing merged streaming anchor")?;
            assert_eq!(anchor.prefix_segments, 3);
            let extended = format!("{new_source} continued");
            let (tail, generating) = layout_document_tail(
                &extended,
                width,
                text_size,
                ui.visuals(),
                &[],
                &anchor,
                None,
            )
            .ok_or("missing appended streaming tail")?;
            assert!(!generating);
            assert_eq!(tail.len(), 3);
            for (segment, text) in tail.iter().zip([
                "Active tail with emphasis buffered 界",
                "Second",
                "Next 🌱 continued",
            ]) {
                assert!(matches!(segment, BodySegment::Text(layout) if layout.job.text == text));
            }
            Ok(())
        };
        let mut result = Err("missing UI frame");
        Harness::builder()
            .with_context_setup(crate::window::configure_test_context)
            .build_ui(|ui| result = verify(ui))
            .run();
        result
    }

    #[test]
    fn text_segment_cache_digest_matches_settled_blocks_and_invalidates_on_changes()
    -> Result<(), &'static str> {
        use egui_kittest::Harness;

        let source = "# Title\n\nSettled **bold** `code` block.\n\nActive tail";
        let doc = decode_doc(source);
        let parsed = match doc.segments.first() {
            Some(wire::Segment::Text(text)) => text,
            _ => return Err("expected text segment"),
        };
        let blocks = parsed_block_ranges(parsed);
        let chunk = blocks[1].0..blocks[1].1;
        let mut cursors = ParsedCursors::default();
        cursors.advance_parsed_to(parsed, chunk.start);

        let visuals = egui::Visuals::dark();
        let style = RenderStyle {
            width: 600.0,
            text_size: 16.0,
            visuals: &visuals,
        };
        let renderer = ChunkRenderer {
            parsed,
            style,
            normal: style.body_format(),
            highlights: &[],
        };
        let mut render_cursors = cursors;
        let layout = renderer.render_block(chunk.clone(), None, &mut render_cursors);
        let digest = layout.chunk_digest.ok_or("expected settled chunk digest")?;

        // Build a real TextSegmentCache via Harness fonts.
        let mut cache_slot: Option<super::super::TextSegmentCache> = None;
        let mut job_opt = Some(layout.job);
        let mut source_map_opt = Some(layout.source_map);
        let mut h = Harness::builder()
            .with_size([200.0, 100.0])
            .with_context_setup(crate::window::configure_test_context)
            .build_ui(|ui| {
                if let (Some(job), Some(source_map)) = (job_opt.take(), source_map_opt.take()) {
                    let body = ui.fonts_mut(|fonts| fonts.layout_job(job));
                    cache_slot = Some(super::super::TextSegmentCache {
                        equations: Arc::default(),
                        code_panels: code_panels(&body),
                        body,
                        source_map,
                        underline: Vec::new(),
                        chunk_digest: Some(digest),
                    });
                }
            });
        h.step();
        drop(h);
        let cache = cache_slot.ok_or("expected built cache")?;

        // 1. Unchanged block matches in O(1).
        assert!(renderer.matches_cached(&cache, chunk.clone(), cursors));

        // 2. Unkeyed cache (chunk_digest = None) fails closed.
        let mut unkeyed = cache.clone_settled();
        unkeyed.chunk_digest = None;
        assert!(!renderer.matches_cached(&unkeyed, chunk.clone(), cursors));

        // 3. Theme change invalidates digest.
        let mut mutated_visuals = visuals.clone();
        mutated_visuals.code.bg_color = egui::Color32::RED;
        let theme_style = RenderStyle {
            width: 600.0,
            text_size: 16.0,
            visuals: &mutated_visuals,
        };
        let theme_renderer = ChunkRenderer {
            parsed,
            style: theme_style,
            normal: theme_style.body_format(),
            highlights: &[],
        };
        assert!(!theme_renderer.matches_cached(&cache, chunk.clone(), cursors));

        // 4. Search highlight change invalidates digest.
        let bold_rel = parsed.text[chunk.clone()]
            .find("bold")
            .ok_or("missing bold")?;
        let hl_range = chunk.start + bold_rel..chunk.start + bold_rel + 4;
        let search_renderer = ChunkRenderer {
            parsed,
            style: RenderStyle {
                width: 600.0,
                text_size: 16.0,
                visuals: &visuals,
            },
            normal: style.body_format(),
            highlights: std::slice::from_ref(&hl_range),
        };
        assert!(!search_renderer.matches_cached(&cache, chunk.clone(), cursors));

        // 5. Span change (even with identical text) invalidates digest.
        let mut mutated_spans = parsed.spans.clone();
        for span in &mut mutated_spans {
            if span.start >= chunk.start && span.end <= chunk.end && span.is_strong() {
                *span = wire::StyleSpan::plain(span.start, span.end);
            }
        }
        let span_parsed = wire::TextSegment {
            text: parsed.text.clone(),
            spans: mutated_spans,
            source_map: Arc::clone(&parsed.source_map),
        };
        let span_renderer = ChunkRenderer {
            parsed: &span_parsed,
            style: RenderStyle {
                width: 600.0,
                text_size: 16.0,
                visuals: &visuals,
            },
            normal: style.body_format(),
            highlights: &[],
        };
        assert!(!span_renderer.matches_cached(&cache, chunk.clone(), cursors));

        // 6. Text change (same byte length) invalidates digest.
        let mut text_bytes = parsed.text.clone().into_bytes();
        let edit_pos = chunk.start + bold_rel;
        text_bytes[edit_pos] = b'X';
        let text_parsed = wire::TextSegment {
            text: String::from_utf8(text_bytes).map_err(|_| "invalid utf8")?,
            spans: parsed.spans.clone(),
            source_map: Arc::clone(&parsed.source_map),
        };
        let text_renderer = ChunkRenderer {
            parsed: &text_parsed,
            style: RenderStyle {
                width: 600.0,
                text_size: 16.0,
                visuals: &visuals,
            },
            normal: style.body_format(),
            highlights: &[],
        };
        assert!(!text_renderer.matches_cached(&cache, chunk.clone(), cursors));

        // 7. SourceMap change invalidates digest.
        let mut shifted_map = parsed
            .source_map
            .entries
            .iter()
            .cloned()
            .collect::<Vec<_>>();
        for entry in &mut shifted_map {
            entry.source.start += 1;
            entry.source.end += 1;
        }
        let map_parsed = wire::TextSegment {
            text: parsed.text.clone(),
            spans: parsed.spans.clone(),
            source_map: Arc::new(SourceMap {
                entries: shifted_map,
                display_bytes: parsed.source_map.display_bytes,
            }),
        };
        let map_renderer = ChunkRenderer {
            parsed: &map_parsed,
            style: RenderStyle {
                width: 600.0,
                text_size: 16.0,
                visuals: &visuals,
            },
            normal: style.body_format(),
            highlights: &[],
        };
        assert!(!map_renderer.matches_cached(&cache, chunk, cursors));

        Ok(())
    }
}
