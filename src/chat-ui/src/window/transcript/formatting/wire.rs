//! The parser can return only bounded, inert text and native style choices.
//! Every field is checked again in the trusted process before egui sees it.
use super::{MAX_MARKDOWN_BYTES, MAX_RENDERED_BYTES, MAX_STYLE_SPANS, Mapping, SourceMap};
use crate::window::image_cache::PrehashedSvg;
use bonsai_markdown_wire::{
    MARKDOWN_SEGMENTED_MAGIC as MAGIC_SEGMENTED, MARKDOWN_TEXT_MAGIC as MAGIC, MATH_DISPLAY,
    MATH_INLINE, MATH_OBJECT, MAX_EQUATIONS, MAX_LANGUAGE_BYTES,
    MAX_MARKDOWN_RESPONSE_BYTES as MAX_FRAME_BYTES, MAX_MATH_HEIGHT, MAX_MATH_PIXELS,
    MAX_MATH_WIDTH, MAX_SEGMENTS, SEGMENT_BLOCK_QUOTE, SEGMENT_CODE_BLOCK, SEGMENT_IMAGE,
    SEGMENT_TEXT, STYLE_SYNTAX_MASK, STYLE_SYNTAX_SHIFT, SyntaxToken, is_valid_language_byte,
};
use std::{ops::Range, sync::Arc};

const MAX_SVG_IMAGES: usize = 8;
const SECTION_BYTES: usize = 10;
const MAPPING_BYTES: usize = 17;
const CODE: u8 = 1;
const ITALIC: u8 = 2;
const STRONG: u8 = 4;
const STRIKE: u8 = 8;
const CODE_BLOCK: u8 = 16;
const KNOWN_FLAGS: u8 = CODE | ITALIC | STRONG | STRIKE | CODE_BLOCK;

/// Validated byte span and bitflag style run decoded from a worker packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StyleSpan {
    pub(super) start: usize,
    pub(super) end: usize,
    flags: u8,
    size: u8,
}

impl StyleSpan {
    pub(super) const fn plain(start: usize, end: usize) -> Self {
        Self {
            start,
            end,
            flags: 0,
            size: 16,
        }
    }

    pub(super) const fn is_code(self) -> bool {
        self.flags & CODE != 0
    }

    pub(super) const fn is_code_block(self) -> bool {
        self.flags & CODE_BLOCK != 0
    }

    pub(super) const fn is_italic(self) -> bool {
        self.flags & ITALIC != 0
    }

    pub(super) const fn is_strong(self) -> bool {
        self.flags & STRONG != 0
    }

    pub(super) const fn is_strike(self) -> bool {
        self.flags & STRIKE != 0
    }

    pub(super) const fn size(self) -> u8 {
        self.size
    }

    pub(super) const fn syntax_token(self) -> SyntaxToken {
        if !self.is_code_block() {
            return SyntaxToken::Plain;
        }
        match SyntaxToken::from_u8((self.flags & STYLE_SYNTAX_MASK) >> STYLE_SYNTAX_SHIFT) {
            Some(token) => token,
            None => SyntaxToken::Plain,
        }
    }
}

pub(super) struct TextSegment {
    pub(super) text: String,
    pub(super) spans: Vec<StyleSpan>,
    pub(super) source_map: Arc<SourceMap>,
}

pub(super) struct CodeBlockSegment {
    pub(super) language: Arc<str>,
    pub(super) text: TextSegment,
}

#[derive(Clone)]
pub(super) struct ImageBlock {
    pub(super) svg: PrehashedSvg,
    pub(super) intrinsic_width: f32,
    pub(super) intrinsic_height: f32,
}

pub(super) enum Segment {
    Text(TextSegment),
    Image(ImageBlock),
    CodeBlock(CodeBlockSegment),
    BlockQuote(TextSegment),
}

impl Segment {
    pub(super) const fn text(&self) -> Option<&TextSegment> {
        match self {
            Self::Text(text) | Self::BlockQuote(text) => Some(text),
            Self::CodeBlock(code) => Some(&code.text),
            Self::Image(_) => None,
        }
    }
}

pub(crate) struct Document {
    pub(super) segments: Vec<Segment>,
}

struct Reader<'a> {
    bytes: &'a [u8],
    position: usize,
    equations: usize,
    pixels: usize,
    exhausted: bool,
}

impl<'a> Reader<'a> {
    fn take(&mut self, count: usize) -> Option<&'a [u8]> {
        let end = self.position.checked_add(count)?;
        let bytes = self.bytes.get(self.position..end)?;
        self.position = end;
        Some(bytes)
    }

    fn byte(&mut self) -> Option<u8> {
        self.take(1)?.first().copied()
    }

    fn short(&mut self) -> Option<u16> {
        Some(u16::from_le_bytes(self.take(2)?.try_into().ok()?))
    }

    fn equation(
        &mut self,
        source: &str,
        display: bool,
    ) -> Option<Option<Arc<super::math::Equation>>> {
        let width = self.short()?;
        let height = self.short()?;
        let baseline = self.short()?;
        if !(1..=MAX_MATH_WIDTH).contains(&width)
            || !(1..=MAX_MATH_HEIGHT).contains(&height)
            || baseline > height
            || self.equations >= MAX_EQUATIONS
        {
            return None;
        }
        let count = usize::from(width) * usize::from(height);
        self.pixels = self.pixels.checked_add(count)?;
        if self.pixels > MAX_MATH_PIXELS {
            return None;
        }
        self.equations += 1;
        let alpha = self.take(count)?;
        if !alpha.iter().any(|&a| a != 0) {
            return None;
        }
        let mask = super::math::Equation::new(source, display, width, height, baseline, alpha);
        self.exhausted |= mask.is_none();
        Some(mask)
    }

    fn bits(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    fn count(&mut self) -> Option<usize> {
        usize::try_from(self.bits()?).ok()
    }

    fn range(&mut self) -> Option<Range<usize>> {
        Some(self.count()?..self.count()?)
    }

    fn remaining(&self) -> usize {
        self.bytes.len() - self.position
    }
}

fn valid_style(flags: u8, size: u8) -> bool {
    if flags & CODE_BLOCK != 0 {
        flags & CODE != 0 && flags & (ITALIC | STRONG | STRIKE) == 0 && size == 16
    } else {
        flags & !KNOWN_FLAGS == 0 && [16, 17, 18, 19, 20, 21, 22, 24, 28].contains(&size)
    }
}

fn content_range(text: &str, range: &Range<usize>, previous_end: usize) -> bool {
    range.start >= previous_end
        && range.start < range.end
        && range.end <= text.len()
        && text.is_char_boundary(range.start)
        && text.is_char_boundary(range.end)
}

fn decode_text_segment(
    source: &str,
    reader: &mut Reader<'_>,
    previous_source_end: &mut usize,
    rendered_bytes: &mut usize,
    span_count: &mut usize,
    text_budget: usize,
    aggregate_spans: bool,
) -> Option<TextSegment> {
    let text_len = reader.count()?;
    // An untrusted worker cannot inflate hundreds of tiny messages to a MiB
    // each. This also bounds aggregate parsed text by retained source bytes.
    *rendered_bytes = rendered_bytes.checked_add(text_len)?;
    if *rendered_bytes > text_budget {
        return None;
    }
    let text = std::str::from_utf8(reader.take(text_len)?).ok()?;
    if source.is_empty() && !text.is_empty() {
        return None;
    }
    let section_count = reader.count()?;
    if section_count > MAX_STYLE_SPANS
        || reader.remaining() < section_count.checked_mul(SECTION_BYTES)?.checked_add(4)?
    {
        return None;
    }
    let mut spans = Vec::with_capacity(section_count);
    let mut display_end = 0;
    for _ in 0..section_count {
        let range = reader.range()?;
        let flags = reader.byte()?;
        let size = reader.byte()?;
        if range.start != display_end
            || !content_range(text, &range, display_end)
            || !valid_style(flags, size)
        {
            return None;
        }
        spans.push(StyleSpan {
            start: range.start,
            end: range.end,
            flags,
            size,
        });
        display_end = range.end;
    }
    if display_end != text.len() {
        return None;
    }
    let mapping_count = reader.count()?;
    if mapping_count > MAX_STYLE_SPANS
        || reader.remaining() < mapping_count.checked_mul(MAPPING_BYTES)?
    {
        return None;
    }
    if aggregate_spans {
        *span_count = span_count
            .checked_add(section_count)?
            .checked_add(mapping_count)?;
        if *span_count > MAX_STYLE_SPANS {
            return None;
        }
    }
    let mut entries = Vec::with_capacity(mapping_count);
    let mut previous_display_end = 0;
    for _ in 0..mapping_count {
        let source_range = reader.range()?;
        let display_range = reader.range()?;
        let tag = reader.byte()?;
        let verbatim = tag == 1;
        if !content_range(source, &source_range, *previous_source_end)
            || !content_range(text, &display_range, previous_display_end)
            || (verbatim && source.get(source_range.clone())? != text.get(display_range.clone())?)
        {
            return None;
        }
        *previous_source_end = source_range.end;
        previous_display_end = display_range.end;
        let equation = match tag {
            0 | 1 => None,
            MATH_INLINE | MATH_DISPLAY if text.get(display_range.clone()) == Some(MATH_OBJECT) => {
                let index = spans.partition_point(|span| span.end <= display_range.start);
                if spans.get(index)?.is_code() {
                    return None;
                }
                reader.equation(source.get(source_range.clone())?, tag == MATH_DISPLAY)?
            }
            _ => return None,
        };
        entries.push(Mapping {
            equation,
            source: source_range,
            display: display_range,
            verbatim,
        });
    }
    Some(TextSegment {
        text: text.to_owned(),
        spans,
        source_map: Arc::new(SourceMap {
            entries,
            display_bytes: text_len,
        }),
    })
}

fn decode_code_block_segment(
    source: &str,
    reader: &mut Reader<'_>,
    previous_source_end: &mut usize,
    rendered_bytes: &mut usize,
    span_count: &mut usize,
    text_budget: usize,
) -> Option<CodeBlockSegment> {
    let lang_len = usize::from(reader.byte()?);
    if lang_len > MAX_LANGUAGE_BYTES {
        return None;
    }
    let lang_bytes = reader.take(lang_len)?;
    if !lang_bytes.iter().all(|&byte| is_valid_language_byte(byte)) {
        return None;
    }
    let language = Arc::from(std::str::from_utf8(lang_bytes).ok()?);
    let text = decode_text_segment(
        source,
        reader,
        previous_source_end,
        rendered_bytes,
        span_count,
        text_budget,
        true,
    )?;
    if !text.spans.iter().all(|span| span.is_code_block()) {
        return None;
    }
    Some(CodeBlockSegment { language, text })
}

const MIN_INTRINSIC_DIM: f32 = 1.0e-3;
const MAX_INTRINSIC_DIM: f32 = 1.0e7;

fn decode_image_segment(
    source: &str,
    reader: &mut Reader<'_>,
    previous_source_end: &mut usize,
    images: &mut usize,
) -> Option<ImageBlock> {
    if *images >= MAX_SVG_IMAGES {
        return None;
    }
    *images += 1;
    let source_range = reader.range()?;
    let intrinsic_width = f32::from_bits(reader.bits()?);
    let intrinsic_height = f32::from_bits(reader.bits()?);
    if !content_range(source, &source_range, *previous_source_end)
        || !(MIN_INTRINSIC_DIM..=MAX_INTRINSIC_DIM).contains(&intrinsic_width)
        || !(MIN_INTRINSIC_DIM..=MAX_INTRINSIC_DIM).contains(&intrinsic_height)
    {
        return None;
    }
    let svg = PrehashedSvg::from_str(source.get(source_range.clone())?);
    *previous_source_end = source_range.end;
    Some(ImageBlock {
        svg,
        intrinsic_width,
        intrinsic_height,
    })
}

/// The trusted decoder accepts no native objects, coordinates, actionable
/// paths/URLs or arbitrary style parameters. All strings remain display text.
/// Source maps establish safe offsets, not truth of an untrusted parser's
/// Markdown interpretation or normalized content.
pub(crate) fn decode(source: &str, bytes: &[u8]) -> Option<Document> {
    if source.len() > MAX_MARKDOWN_BYTES || bytes.len() > MAX_FRAME_BYTES {
        return None;
    }
    let mut reader = Reader {
        bytes,
        position: 0,
        pixels: 0,
        equations: 0,
        exhausted: false,
    };
    let doc = decode_document(source, &mut reader)?;
    // Global coverage storage can fill while browsing long histories. A
    // valid response still completes without terminating the parser session.
    if reader.exhausted {
        return Some(Document {
            segments: vec![Segment::Text(TextSegment {
                text: source.to_owned(),
                spans: vec![StyleSpan::plain(0, source.len())],
                source_map: SourceMap::verbatim(0..source.len(), source.len()),
            })],
        });
    }
    Some(doc)
}

fn decode_document(source: &str, reader: &mut Reader<'_>) -> Option<Document> {
    let magic = reader.take(MAGIC.len())?;
    let text_budget = MAX_RENDERED_BYTES.min(source.len().saturating_mul(4));
    let mut previous_source_end = 0;
    let mut rendered_bytes = 0;
    let mut span_count = 0;
    if magic == MAGIC {
        let segment = decode_text_segment(
            source,
            reader,
            &mut previous_source_end,
            &mut rendered_bytes,
            &mut span_count,
            text_budget,
            false,
        )?;
        if reader.remaining() != 0 {
            return None;
        }
        return Some(Document {
            segments: vec![Segment::Text(segment)],
        });
    }
    if magic != MAGIC_SEGMENTED {
        return None;
    }
    let segment_count = reader.count()?;
    if segment_count == 0 || segment_count > MAX_SEGMENTS {
        return None;
    }
    let mut images = 0;
    let mut segments = Vec::with_capacity(segment_count);
    for _ in 0..segment_count {
        match reader.byte()? {
            SEGMENT_TEXT => segments.push(Segment::Text(decode_text_segment(
                source,
                reader,
                &mut previous_source_end,
                &mut rendered_bytes,
                &mut span_count,
                text_budget,
                true,
            )?)),
            SEGMENT_IMAGE => segments.push(Segment::Image(decode_image_segment(
                source,
                reader,
                &mut previous_source_end,
                &mut images,
            )?)),
            SEGMENT_CODE_BLOCK => segments.push(Segment::CodeBlock(decode_code_block_segment(
                source,
                reader,
                &mut previous_source_end,
                &mut rendered_bytes,
                &mut span_count,
                text_budget,
            )?)),
            SEGMENT_BLOCK_QUOTE => segments.push(Segment::BlockQuote(decode_text_segment(
                source,
                reader,
                &mut previous_source_end,
                &mut rendered_bytes,
                &mut span_count,
                text_budget,
                true,
            )?)),
            _ => return None,
        }
    }
    if reader.remaining() != 0 {
        return None;
    }
    Some(Document { segments })
}

#[cfg(test)]
pub(crate) use tests::test_packet;

#[cfg(test)]
mod tests {
    use super::*;

    type Section = (u32, u32, u8, u8);
    type Map = (u32, u32, u32, u32, u8);

    enum TestSegment<'a> {
        Text {
            text: &'a str,
            sections: &'a [Section],
            mappings: &'a [Map],
        },
        Image {
            source: Range<u32>,
            width: f32,
            height: f32,
        },
        CodeBlock {
            language: &'a [u8],
            text: &'a str,
            sections: &'a [Section],
            mappings: &'a [Map],
        },
        BlockQuote {
            text: &'a str,
            sections: &'a [Section],
            mappings: &'a [Map],
        },
    }

    fn first_text(document: Document) -> Option<TextSegment> {
        match document.segments.into_iter().next()? {
            Segment::Text(segment) => Some(segment),
            Segment::Image(_) | Segment::CodeBlock(_) | Segment::BlockQuote(_) => None,
        }
    }

    fn push_text_body(bytes: &mut Vec<u8>, text: &str, sections: &[Section], mappings: &[Map]) {
        bytes.extend_from_slice(&u32::try_from(text.len()).unwrap_or_default().to_le_bytes());
        bytes.extend_from_slice(text.as_bytes());
        bytes.extend_from_slice(
            &u32::try_from(sections.len())
                .unwrap_or_default()
                .to_le_bytes(),
        );
        for (start, end, flags, size) in sections {
            bytes.extend_from_slice(&start.to_le_bytes());
            bytes.extend_from_slice(&end.to_le_bytes());
            bytes.extend_from_slice(&[*flags, *size]);
        }
        bytes.extend_from_slice(
            &u32::try_from(mappings.len())
                .unwrap_or_default()
                .to_le_bytes(),
        );
        for (source_start, source_end, display_start, display_end, verbatim) in mappings {
            for value in [source_start, source_end, display_start, display_end] {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            bytes.push(*verbatim);
        }
    }

    pub(crate) fn test_packet(text: &str) -> Vec<u8> {
        let len = u32::try_from(text.len()).unwrap_or_default();
        packet(text, &[(0, len, 0, 16)], &[(0, len, 0, len, 1)])
    }

    fn packet(text: &str, sections: &[Section], mappings: &[Map]) -> Vec<u8> {
        let mut bytes = Vec::from(*b"BMD1");
        push_text_body(&mut bytes, text, sections, mappings);
        bytes
    }

    fn bmd2_packet(segments: &[TestSegment<'_>]) -> Vec<u8> {
        let mut bytes = Vec::from(*b"BMD2");
        bytes.extend_from_slice(
            &u32::try_from(segments.len())
                .unwrap_or_default()
                .to_le_bytes(),
        );
        for segment in segments {
            match segment {
                TestSegment::Text {
                    text,
                    sections,
                    mappings,
                } => {
                    bytes.push(SEGMENT_TEXT);
                    push_text_body(&mut bytes, text, sections, mappings);
                }
                TestSegment::Image {
                    source,
                    width,
                    height,
                } => {
                    bytes.push(SEGMENT_IMAGE);
                    bytes.extend_from_slice(&source.start.to_le_bytes());
                    bytes.extend_from_slice(&source.end.to_le_bytes());
                    bytes.extend_from_slice(&width.to_bits().to_le_bytes());
                    bytes.extend_from_slice(&height.to_bits().to_le_bytes());
                }
                TestSegment::CodeBlock {
                    language,
                    text,
                    sections,
                    mappings,
                } => {
                    bytes.push(SEGMENT_CODE_BLOCK);
                    bytes.push(u8::try_from(language.len()).unwrap_or(u8::MAX));
                    bytes.extend_from_slice(language);
                    push_text_body(&mut bytes, text, sections, mappings);
                }
                TestSegment::BlockQuote {
                    text,
                    sections,
                    mappings,
                } => {
                    bytes.push(SEGMENT_BLOCK_QUOTE);
                    push_text_body(&mut bytes, text, sections, mappings);
                }
            }
        }
        bytes
    }

    fn fixture() -> Vec<u8> {
        packet(
            "界 &",
            &[(0, 3, STRONG, 22), (3, 5, 0, 16)],
            &[(2, 5, 0, 3, 1), (7, 8, 3, 4, 1), (8, 13, 4, 5, 0)],
        )
    }

    #[test]
    fn markdown_wire_decodes_unicode_styles_and_normalized_maps() -> Result<(), &'static str> {
        let source = "**界** &amp;";
        let segment = decode(source, &fixture())
            .and_then(first_text)
            .ok_or("Valid independent fixture was rejected.")?;
        assert_eq!(segment.text, "界 &");
        assert_eq!(
            segment.spans,
            [
                StyleSpan {
                    start: 0,
                    end: 3,
                    flags: STRONG,
                    size: 22,
                },
                StyleSpan {
                    start: 3,
                    end: 5,
                    flags: 0,
                    size: 16,
                },
            ]
        );
        assert_eq!(segment.source_map.range(2..5), 0..3);
        assert_eq!(segment.source_map.range(8..13), 4..5);
        assert_eq!(segment.source_map.entries.len(), 3);
        assert!(decode("", &packet("", &[], &[])).is_some());
        Ok(())
    }

    #[test]
    fn latex_wire_requires_bounded_nonempty_masks_on_exact_object_ranges() {
        let mut valid = packet(MATH_OBJECT, &[(0, 3, 0, 16)], &[(0, 3, 0, 3, MATH_INLINE)]);
        let header = valid.len();
        valid.extend_from_slice(&[2, 0, 1, 0, 1, 0, 0, 255]);
        assert!(decode("$x$", &valid).is_some());
        for end in header..valid.len() {
            assert!(decode("$x$", &valid[..end]).is_none());
        }
        for (offset, value) in [
            (header, 0),
            (header + 1, 255),
            (header + 2, 0),
            (header + 4, 2),
            (header + 7, 0),
        ] {
            let mut forged = valid.clone();
            forged[offset] = value;
            assert!(decode("$x$", &forged).is_none());
        }
        valid[8..11].copy_from_slice(b"abc");
        assert!(decode("$x$", &valid).is_none());
    }

    #[test]
    fn markdown_wire_rejects_truncation_lengths_counts_and_surplus() {
        let source = "**界** &amp;";
        let valid = fixture();
        for end in 0..valid.len() {
            assert!(
                decode(source, &valid[..end]).is_none(),
                "Accepted truncated frame at {end}."
            );
        }
        for offset in [4, 8 + "界 &".len()] {
            let mut forged = valid.clone();
            forged[offset..offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());
            assert!(decode(source, &forged).is_none());
        }
        let mut forged = valid.clone();
        forged.push(0);
        assert!(decode(source, &forged).is_none());
        let mut forged = valid.clone();
        forged[0] = b'X';
        assert!(decode(source, &forged).is_none());
        let mut forged = valid;
        let maps_at = 12 + "界 &".len() + 2 * SECTION_BYTES;
        forged[maps_at..maps_at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(decode(source, &forged).is_none());
        assert!(decode(&"x".repeat(MAX_MARKDOWN_BYTES + 1), &fixture()).is_none());
        assert!(decode(source, &vec![0; MAX_FRAME_BYTES + 1]).is_none());
        assert!(decode("x", &packet("yyyyy", &[(0, 5, 0, 16)], &[])).is_none());
    }

    #[test]
    fn markdown_wire_rejects_invalid_styles_gaps_and_unicode_boundaries() {
        let source = "界";
        for section in [
            (0, 3, 16, 16),
            (0, 3, 32, 16),
            (0, 3, 0, 255),
            (1, 3, 0, 16),
            (0, 1, 0, 16),
            (0, 4, 0, 16),
            (3, 0, 0, 16),
            (0, 0, 0, 16),
        ] {
            assert!(decode(source, &packet(source, &[section], &[(0, 3, 0, 3, 1)])).is_none());
        }
        assert!(decode("ab", &packet("ab", &[(0, 1, 0, 16), (0, 2, 0, 16)], &[])).is_none());
        assert!(decode(source, &packet(source, &[], &[])).is_none());
        let mut invalid_utf8 = packet(source, &[(0, 3, 0, 16)], &[]);
        invalid_utf8[8] = 255;
        assert!(decode(source, &invalid_utf8).is_none());
    }

    #[test]
    fn markdown_wire_admits_only_fixed_code_block_and_heading_styles() -> Result<(), &'static str> {
        for size in [16, 17, 19, 21, 24, 28] {
            let bytes = packet("heading", &[(0, 7, STRONG, size)], &[(0, 7, 0, 7, 1)]);
            assert!(decode("heading", &bytes).is_some());
        }
        let bytes = packet("code", &[(0, 4, CODE | CODE_BLOCK, 16)], &[(0, 4, 0, 4, 1)]);
        let segment = decode("code", &bytes)
            .and_then(first_text)
            .ok_or("Valid block style rejected")?;
        assert_eq!(
            segment.spans,
            [StyleSpan {
                start: 0,
                end: 4,
                flags: CODE | CODE_BLOCK,
                size: 16,
            }]
        );
        assert!(segment.spans[0].is_code_block() && segment.spans[0].is_code());
        assert_eq!(segment.spans[0].syntax_token(), SyntaxToken::Plain);
        let kw_flags = CODE | CODE_BLOCK | (SyntaxToken::Keyword.to_u8() << STYLE_SYNTAX_SHIFT);
        let kw_doc = decode(
            "code",
            &packet("code", &[(0, 4, kw_flags, 16)], &[(0, 4, 0, 4, 1)]),
        )
        .and_then(first_text)
        .ok_or("Valid syntax-token code style rejected")?;
        assert_eq!(kw_doc.spans[0].syntax_token(), SyntaxToken::Keyword);
        for flags in [
            CODE_BLOCK,
            CODE_BLOCK | STRONG,
            CODE_BLOCK | CODE | ITALIC,
            CODE | (SyntaxToken::Keyword.to_u8() << STYLE_SYNTAX_SHIFT),
            32,
            255,
        ] {
            assert!(decode("code", &packet("code", &[(0, 4, flags, 16)], &[])).is_none());
        }
        for size in [0, 15, 23, 29, 255] {
            assert!(
                decode(
                    "code",
                    &packet("code", &[(0, 4, CODE | CODE_BLOCK, size)], &[])
                )
                .is_none()
            );
        }
        Ok(())
    }

    #[test]
    fn markdown_wire_rejects_source_spoofing_and_unordered_maps() {
        for mapping in [
            (1, 3, 0, 3, 0),
            (0, 4, 0, 3, 0),
            (0, 3, 1, 3, 0),
            (0, 3, 0, 4, 0),
            (0, 3, 0, 0, 0),
            (0, 3, 0, 3, 2),
        ] {
            assert!(decode("界", &packet("界", &[(0, 3, 0, 16)], &[mapping])).is_none());
        }
        assert!(decode("界", &packet("海", &[(0, 3, 0, 16)], &[(0, 3, 0, 3, 1)])).is_none());
        for maps in [
            [(1, 2, 0, 1, 0), (0, 1, 1, 2, 0)],
            [(0, 1, 1, 2, 0), (1, 2, 0, 1, 0)],
            [(0, 2, 0, 1, 0), (1, 2, 1, 2, 0)],
            [(0, 1, 0, 2, 0), (1, 2, 1, 2, 0)],
        ] {
            assert!(decode("ab", &packet("ab", &[(0, 2, 0, 16)], &maps)).is_none());
        }
        assert!(decode("", &packet("injected", &[(0, 8, 0, 16)], &[])).is_none());
    }

    #[test]
    fn markdown_bmd2_decodes_segmented_images_and_rejects_invalid_segments()
    -> Result<(), &'static str> {
        let source = "Hi\n\n```svg\n<svg/>\n```\n\nBye";
        let image_start = u32::try_from("Hi\n\n".len()).map_err(|_| "offset overflow")?;
        let image_end = image_start
            + u32::try_from("```svg\n<svg/>\n```".len()).map_err(|_| "offset overflow")?;
        let bye_start = image_end + 2;
        let bye_end = u32::try_from(source.len()).map_err(|_| "offset overflow")?;
        let valid = bmd2_packet(&[
            TestSegment::Text {
                text: "Hi",
                sections: &[(0, 2, 0, 16)],
                mappings: &[(0, 2, 0, 2, 1)],
            },
            TestSegment::Image {
                source: image_start..image_end,
                width: 320.0,
                height: 240.0,
            },
            TestSegment::Text {
                text: "Bye",
                sections: &[(0, 3, 0, 16)],
                mappings: &[(bye_start, bye_end, 0, 3, 1)],
            },
        ]);
        let doc = decode(source, &valid).ok_or("Valid BMD2 document rejected")?;
        assert_eq!(doc.segments.len(), 3);
        assert!(matches!(
            &doc.segments[1],
            Segment::Image(image)
                if &*image.svg == "```svg\n<svg/>\n```"
                    && (image.intrinsic_width - 320.0).abs() < f32::EPSILON
                    && (image.intrinsic_height - 240.0).abs() < f32::EPSILON
        ));

        // Non-monotonic text after image must fail.
        assert!(
            decode(
                source,
                &bmd2_packet(&[
                    TestSegment::Image {
                        source: image_start..image_end,
                        width: 100.0,
                        height: 100.0,
                    },
                    TestSegment::Text {
                        text: "Hi",
                        sections: &[(0, 2, 0, 16)],
                        mappings: &[(0, 2, 0, 2, 1)],
                    },
                ])
            )
            .is_none()
        );

        // Non-finite, zero, negative, extreme float, and > MAX_SVG_IMAGES segments must fail.
        for bad_dims in [
            (0.0, 100.0),
            (100.0, -1.0),
            (f32::NAN, 100.0),
            (100.0, f32::INFINITY),
            (f32::MIN_POSITIVE, 100.0),
            (100.0, f32::MAX),
        ] {
            assert!(
                decode(
                    source,
                    &bmd2_packet(&[TestSegment::Image {
                        source: image_start..image_end,
                        width: bad_dims.0,
                        height: bad_dims.1,
                    }])
                )
                .is_none()
            );
        }
        assert!(decode(source, &bmd2_packet(&[])).is_none());
        let too_many_segments: Vec<_> = (0..=MAX_SEGMENTS)
            .map(|_| TestSegment::Text {
                text: "",
                sections: &[],
                mappings: &[],
            })
            .collect();
        assert!(decode(source, &bmd2_packet(&too_many_segments)).is_none());
        let too_many_images: Vec<_> = (0..=MAX_SVG_IMAGES)
            .map(|_| TestSegment::Image {
                source: image_start..image_end,
                width: 10.0,
                height: 10.0,
            })
            .collect();
        assert!(decode(source, &bmd2_packet(&too_many_images)).is_none());

        // CodeBlock and BlockQuote segments decode with syntax tokens and reject bad language/spans.
        let seg_source = "```rust\nlet x = 1;\n```\n\n> quoted";
        let let_at = u32::try_from("```rust\n".len()).map_err(|_| "offset overflow")?;
        let line_end = let_at + u32::try_from("let x = 1;".len()).map_err(|_| "offset overflow")?;
        let quote_at = u32::try_from(seg_source.find("quoted").ok_or("missing quoted")?)
            .map_err(|_| "offset overflow")?;
        let quote_end = quote_at + 6;
        let kw_flags = CODE | CODE_BLOCK | (SyntaxToken::Keyword.to_u8() << STYLE_SYNTAX_SHIFT);
        let plain_code = CODE | CODE_BLOCK;
        let valid_blocks = bmd2_packet(&[
            TestSegment::CodeBlock {
                language: b"rust",
                text: "let x = 1;",
                sections: &[(0, 3, kw_flags, 16), (3, 10, plain_code, 16)],
                mappings: &[(let_at, line_end, 0, 10, 1)],
            },
            TestSegment::BlockQuote {
                text: "quoted",
                sections: &[(0, 6, 0, 16)],
                mappings: &[(quote_at, quote_end, 0, 6, 1)],
            },
        ]);
        let decoded_blocks =
            decode(seg_source, &valid_blocks).ok_or("Valid CodeBlock/BlockQuote rejected")?;
        assert_eq!(decoded_blocks.segments.len(), 2);
        assert!(matches!(
            &decoded_blocks.segments[0],
            Segment::CodeBlock(cb)
                if cb.language.as_ref() == "rust"
                    && cb.text.spans[0].syntax_token() == SyntaxToken::Keyword
        ));
        assert!(matches!(
            &decoded_blocks.segments[1],
            Segment::BlockQuote(q) if q.text == "quoted"
        ));

        for bad_lang in [&b"bad lang"[..], &[b'a'; MAX_LANGUAGE_BYTES + 1]] {
            let bad = bmd2_packet(&[TestSegment::CodeBlock {
                language: bad_lang,
                text: "let x = 1;",
                sections: &[(0, 10, plain_code, 16)],
                mappings: &[(let_at, line_end, 0, 10, 1)],
            }]);
            assert!(decode(seg_source, &bad).is_none());
        }
        let non_code_span = bmd2_packet(&[TestSegment::CodeBlock {
            language: b"rust",
            text: "let x = 1;",
            sections: &[(0, 10, 0, 16)],
            mappings: &[(let_at, line_end, 0, 10, 1)],
        }]);
        assert!(decode(seg_source, &non_code_span).is_none());
        Ok(())
    }
}
