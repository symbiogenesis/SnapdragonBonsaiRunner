use super::{
    DocumentLayout, Layout, STYLE_CODE, STYLE_CODE_BLOCK, STYLE_ITALIC, STYLE_STRIKE, STYLE_STRONG,
    Segment, parse, parse_document, parse_layout, rasterize, serve, svg,
};
use bonsai_markdown_wire::{
    MARKDOWN_SEGMENTED_MAGIC, MARKDOWN_TEXT_MAGIC, MATH_DISPLAY, MATH_INLINE, MATH_OBJECT,
    MAX_MATH_HEIGHT, MAX_MATH_PIXELS, MAX_MATH_WIDTH, SEGMENT_BLOCK_QUOTE, SEGMENT_CODE_BLOCK,
    SEGMENT_IMAGE, SEGMENT_TEXT, SyntaxToken, is_valid_language_byte,
};
use std::io::{self, Cursor, Read as _};

const VALID_SVG: &str = "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 120 60\"><rect width=\"120\" height=\"60\" fill=\"#204080\"/><circle cx=\"60\" cy=\"30\" r=\"20\" fill=\"#ffaa22\"/></svg>";
const SCRIPT_SVG: &str = "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 32 32\"><script>alert(1)</script><rect width=\"32\" height=\"32\"/></svg>";
const EXTERNAL_HREF_SVG: &str = "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 32 32\"><image href=\"https://evil.example/pixel.png\" width=\"32\" height=\"32\"/></svg>";

fn markdown_frame(ticket: u64, bytes: &[u8]) -> io::Result<Vec<u8>> {
    let mut frame = b"BSMD0001".to_vec();
    frame.extend_from_slice(&ticket.to_le_bytes());
    frame.extend_from_slice(
        &u32::try_from(bytes.len())
            .map_err(io::Error::other)?
            .to_le_bytes(),
    );
    frame.extend_from_slice(bytes);
    Ok(frame)
}

fn raster_frame(ticket: u64, max_w: u32, max_h: u32, svg_src: &[u8]) -> io::Result<Vec<u8>> {
    let mut frame = b"BSMG0001".to_vec();
    frame.extend_from_slice(&ticket.to_le_bytes());
    let len = svg_src
        .len()
        .checked_add(8)
        .ok_or_else(|| io::Error::other("raster frame length overflow"))?;
    frame.extend_from_slice(&u32::try_from(len).map_err(io::Error::other)?.to_le_bytes());
    frame.extend_from_slice(&max_w.to_le_bytes());
    frame.extend_from_slice(&max_h.to_le_bytes());
    frame.extend_from_slice(svg_src);
    Ok(frame)
}

struct WireReader<'a> {
    bytes: &'a [u8],
    pos: usize,
    math_pixels: usize,
}

impl<'a> WireReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            pos: 0,
            math_pixels: 0,
        }
    }

    fn take(&mut self, len: usize) -> io::Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| io::Error::other("wire offset overflow"))?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| io::Error::other("truncated wire packet"))?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> io::Result<u8> {
        self.take(1)?
            .first()
            .copied()
            .ok_or_else(|| io::Error::other("missing byte"))
    }

    fn read_u16(&mut self) -> io::Result<u16> {
        let bytes: [u8; 2] = self
            .take(2)?
            .try_into()
            .map_err(|_| io::Error::other("invalid u16 slice"))?;
        Ok(u16::from_le_bytes(bytes))
    }

    fn read_u32(&mut self) -> io::Result<u32> {
        let bytes: [u8; 4] = self
            .take(4)?
            .try_into()
            .map_err(|_| io::Error::other("invalid u32 slice"))?;
        Ok(u32::from_le_bytes(bytes))
    }

    fn read_usize(&mut self) -> io::Result<usize> {
        usize::try_from(self.read_u32()?).map_err(io::Error::other)
    }

    fn verify_text_section(&mut self, source: &str, prev_source_end: &mut usize) -> io::Result<()> {
        let text_len = self.read_usize()?;
        let text_bytes = self.take(text_len)?;
        let text = std::str::from_utf8(text_bytes).map_err(io::Error::other)?;

        let sec_count = self.read_usize()?;
        let mut prev_sec_end = 0_usize;
        for _ in 0..sec_count {
            let start = self.read_usize()?;
            let end = self.read_usize()?;
            let _flags = self.read_u8()?;
            let _size = self.read_u8()?;
            if start < prev_sec_end
                || start >= end
                || end > text.len()
                || !text.is_char_boundary(start)
                || !text.is_char_boundary(end)
            {
                return Err(io::Error::other("invalid section range in wire packet"));
            }
            prev_sec_end = end;
        }

        let map_count = self.read_usize()?;
        let mut prev_disp_end = 0_usize;
        for _ in 0..map_count {
            let src_start = self.read_usize()?;
            let src_end = self.read_usize()?;
            let disp_start = self.read_usize()?;
            let disp_end = self.read_usize()?;
            let tag = self.read_u8()?;
            if src_start < *prev_source_end
                || src_start >= src_end
                || src_end > source.len()
                || !source.is_char_boundary(src_start)
                || !source.is_char_boundary(src_end)
            {
                return Err(io::Error::other("non-monotonic or invalid source range"));
            }
            if disp_start < prev_disp_end
                || disp_start >= disp_end
                || disp_end > text.len()
                || !text.is_char_boundary(disp_start)
                || !text.is_char_boundary(disp_end)
            {
                return Err(io::Error::other("non-monotonic or invalid display range"));
            }
            *prev_source_end = src_end;
            prev_disp_end = disp_end;

            match tag {
                0 => {}
                1 => {
                    if source.get(src_start..src_end) != text.get(disp_start..disp_end) {
                        return Err(io::Error::other("verbatim wire mapping mismatch"));
                    }
                }
                MATH_INLINE | MATH_DISPLAY => {
                    if text.get(disp_start..disp_end) != Some(MATH_OBJECT) {
                        return Err(io::Error::other(
                            "equation wire mapping missing MATH_OBJECT",
                        ));
                    }
                    let width = self.read_u16()?;
                    let height = self.read_u16()?;
                    let baseline = self.read_u16()?;
                    if !(1..=MAX_MATH_WIDTH).contains(&width)
                        || !(1..=MAX_MATH_HEIGHT).contains(&height)
                        || baseline > height
                    {
                        return Err(io::Error::other("invalid wire equation metrics"));
                    }
                    let count = usize::from(width) * usize::from(height);
                    self.math_pixels = self
                        .math_pixels
                        .checked_add(count)
                        .ok_or_else(|| io::Error::other("math pixel overflow"))?;
                    if self.math_pixels > MAX_MATH_PIXELS {
                        return Err(io::Error::other("math pixel budget exceeded"));
                    }
                    let alpha = self.take(count)?;
                    if !alpha.iter().any(|&a| a != 0) {
                        return Err(io::Error::other("blank wire equation alpha mask"));
                    }
                }
                _ => return Err(io::Error::other("unknown wire mapping tag")),
            }
        }
        Ok(())
    }
}

fn verify_wire_packet(packet: &[u8], source: &str) -> io::Result<()> {
    let mut reader = WireReader::new(packet);
    let magic = reader.take(4)?;
    let mut prev_source_end = 0_usize;
    if magic == MARKDOWN_TEXT_MAGIC {
        reader.verify_text_section(source, &mut prev_source_end)?;
    } else if magic == MARKDOWN_SEGMENTED_MAGIC {
        let seg_count = reader.read_usize()?;
        if seg_count == 0 {
            return Err(io::Error::other("empty BMD2 segment list"));
        }
        for _ in 0..seg_count {
            match reader.read_u8()? {
                SEGMENT_TEXT | SEGMENT_BLOCK_QUOTE => {
                    reader.verify_text_section(source, &mut prev_source_end)?;
                }
                SEGMENT_CODE_BLOCK => {
                    let lang_len = usize::from(reader.read_u8()?);
                    let lang = reader.take(lang_len)?;
                    if !lang.iter().copied().all(is_valid_language_byte) {
                        return Err(io::Error::other("invalid code block language tag"));
                    }
                    reader.verify_text_section(source, &mut prev_source_end)?;
                }
                SEGMENT_IMAGE => {
                    let src_start = reader.read_usize()?;
                    let src_end = reader.read_usize()?;
                    let width = f32::from_bits(reader.read_u32()?);
                    let height = f32::from_bits(reader.read_u32()?);
                    if src_start < prev_source_end
                        || src_start >= src_end
                        || src_end > source.len()
                        || !svg::valid_intrinsic_dimensions(width, height)
                    {
                        return Err(io::Error::other("invalid image segment in wire packet"));
                    }
                    prev_source_end = src_end;
                }
                _ => return Err(io::Error::other("unknown segment tag in BMD2 packet")),
            }
        }
    } else {
        return Err(io::Error::other("invalid markdown wire magic"));
    }
    if reader.pos != packet.len() {
        return Err(io::Error::other("trailing bytes in markdown wire packet"));
    }
    Ok(())
}

fn verify_layout_invariants(
    layout: &Layout,
    source: &str,
    prev_source_end: &mut usize,
) -> io::Result<()> {
    let mut prev_sec_end = 0_usize;
    for section in &layout.sections {
        if section.range.start < prev_sec_end
            || section.range.start >= section.range.end
            || section.range.end > layout.text.len()
            || !layout.text.is_char_boundary(section.range.start)
            || !layout.text.is_char_boundary(section.range.end)
        {
            return Err(io::Error::other("invalid layout section bounds"));
        }
        prev_sec_end = section.range.end;
    }

    let mut prev_disp_end = 0_usize;
    for mapping in &layout.mappings {
        if mapping.source.start < *prev_source_end
            || mapping.source.start >= mapping.source.end
            || mapping.source.end > source.len()
            || !source.is_char_boundary(mapping.source.start)
            || !source.is_char_boundary(mapping.source.end)
        {
            return Err(io::Error::other("non-monotonic layout source mapping"));
        }
        if mapping.display.start < prev_disp_end
            || mapping.display.start >= mapping.display.end
            || mapping.display.end > layout.text.len()
            || !layout.text.is_char_boundary(mapping.display.start)
            || !layout.text.is_char_boundary(mapping.display.end)
        {
            return Err(io::Error::other("non-monotonic layout display mapping"));
        }
        *prev_source_end = mapping.source.end;
        prev_disp_end = mapping.display.end;

        if mapping.verbatim
            && source.get(mapping.source.clone()) != layout.text.get(mapping.display.clone())
        {
            return Err(io::Error::other("verbatim mapping source mismatch"));
        }
        if let Some(eq) = &mapping.equation {
            if layout.text.get(mapping.display.clone()) != Some(MATH_OBJECT) {
                return Err(io::Error::other("equation mapping missing MATH_OBJECT"));
            }
            if eq.alpha.len() != usize::from(eq.width) * usize::from(eq.height)
                || !eq.alpha.iter().any(|&a| a != 0)
            {
                return Err(io::Error::other("invalid equation coverage mask"));
            }
        }
    }
    Ok(())
}

fn verify_document_invariants(doc: &DocumentLayout, source: &str) -> io::Result<()> {
    let mut prev_source_end = 0_usize;
    for segment in &doc.segments {
        match segment {
            Segment::Text(layout) | Segment::BlockQuote(layout) => {
                verify_layout_invariants(layout, source, &mut prev_source_end)?;
            }
            Segment::CodeBlock(code) => {
                verify_layout_invariants(&code.layout, source, &mut prev_source_end)?;
            }
            Segment::Image(img) => {
                if img.source.start < prev_source_end
                    || img.source.start >= img.source.end
                    || img.source.end > source.len()
                    || !svg::valid_intrinsic_dimensions(img.intrinsic_width, img.intrinsic_height)
                {
                    return Err(io::Error::other("invalid Image segment source bounds"));
                }
                prev_source_end = img.source.end;
            }
        }
    }
    Ok(())
}

fn assert_premultiplied_raster(packet: &[u8], expected_w: u32, expected_h: u32) -> io::Result<()> {
    if !packet.starts_with(svg::RASTER_MAGIC) || packet.get(4).copied() != Some(1) {
        return Err(io::Error::other("expected successful BMG1 raster packet"));
    }
    let width = u32::from_le_bytes(
        packet
            .get(5..9)
            .ok_or_else(|| io::Error::other("missing raster width"))?
            .try_into()
            .map_err(io::Error::other)?,
    );
    let height = u32::from_le_bytes(
        packet
            .get(9..13)
            .ok_or_else(|| io::Error::other("missing raster height"))?
            .try_into()
            .map_err(io::Error::other)?,
    );
    if (width, height) != (expected_w, expected_h) {
        return Err(io::Error::other("unexpected raster dimensions"));
    }
    let rgba = packet
        .get(svg::RASTER_HEADER_BYTES..)
        .ok_or_else(|| io::Error::other("missing raster pixel payload"))?;
    let expected_bytes = usize::try_from(
        width
            .checked_mul(height)
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or_else(|| io::Error::other("pixel byte overflow"))?,
    )
    .map_err(|_| io::Error::other("pixel byte overflow"))?;
    if rgba.len() != expected_bytes {
        return Err(io::Error::other("raster byte count mismatch"));
    }
    let (pixels, remainder) = rgba.as_chunks::<4>();
    if !remainder.is_empty() {
        return Err(io::Error::other("unaligned raster RGBA payload"));
    }
    let mut any_non_zero = false;
    for &[r, g, b, a] in pixels {
        if r > a || g > a || b > a {
            return Err(io::Error::other("non-premultiplied RGBA pixel"));
        }
        if [r, g, b, a] != [0, 0, 0, 0] {
            any_non_zero = true;
        }
    }
    if !any_non_zero {
        return Err(io::Error::other("rasterized SVG produced blank image"));
    }
    Ok(())
}

#[test]
fn fixed_document_covers_markdown_latex_svg_source_preservation_and_inert_refs() -> io::Result<()> {
    let source = format!(
        concat!(
            "# Heading One\n\n",
            "## Heading Two\n\n",
            "### Heading Three\n\n",
            "#### Heading Four\n\n",
            "##### Heading Five\n\n",
            "###### Heading Six\n\n",
            "Nested ***~~combo_style~~*** and **bold_part *italic_part `inline_code_part`* tail** plus `\\(code_not_math\\)`.\n\n",
            "- [x] Done task\n",
            "- [ ] Open task\n",
            "  1. Ordered nested one\n",
            "  2. Ordered nested two\n",
            "     - Unordered deeply nested\n\n",
            "| ColA | ColB |\n",
            "| --- | --- |\n",
            "| Val1 | Val2 |\n\n",
            "Inline $E=mc^2$ and \\(\\sum_{{i=1}}^n \\alpha_i\\) math.\n\n",
            "$$\n",
            "\\frac{{-b\\pm\\sqrt{{b^2-4ac}}}}{{2a}}\n",
            "$$\n\n",
            "\\[\n",
            "\\int_0^\\infty e^{{-x}}\\,dx\n",
            "\\]\n\n",
            "> Outer quote line\n",
            ">\n",
            ">> Nested quote line\n\n",
            "```rust\n",
            "fn answer() -> u32 {{ 42 }}\n",
            "```\n\n",
            "```svg\n",
            "{valid_svg}\n",
            "```\n\n",
            "```svg\n",
            "{script_svg}\n",
            "```\n\n",
            "```svg\n",
            "{external_svg}\n",
            "```\n\n",
            "Trailing export line.\n"
        ),
        valid_svg = VALID_SVG,
        script_svg = SCRIPT_SVG,
        external_svg = EXTERNAL_HREF_SVG,
    );

    let doc = parse_document(&source);
    verify_document_invariants(&doc, &source)?;
    let packet = parse(&source);
    assert!(packet.starts_with(MARKDOWN_SEGMENTED_MAGIC));
    verify_wire_packet(&packet, &source)?;

    assert_eq!(doc.segments.len(), 7);
    let Segment::Text(intro) = &doc.segments[0] else {
        return Err(io::Error::other("expected leading Text segment"));
    };

    // 1. All six heading levels have distinct monotonic sizes and bold flags.
    let mut heading_sizes = Vec::with_capacity(6);
    for needle in [
        "Heading One",
        "Heading Two",
        "Heading Three",
        "Heading Four",
        "Heading Five",
        "Heading Six",
    ] {
        let offset = intro
            .text
            .find(needle)
            .ok_or_else(|| io::Error::other("missing heading"))?;
        let style = intro
            .style_at_byte(offset)
            .ok_or_else(|| io::Error::other("missing heading style"))?;
        assert_ne!(style.flags & STYLE_STRONG, 0, "{needle} must be strong");
        heading_sizes.push(style.size);
    }
    assert_eq!(heading_sizes, [28, 24, 21, 19, 17, 16]);
    for pair in heading_sizes.windows(2) {
        assert!(pair[0] > pair[1]);
    }

    // 2. Nested bold/italic/strikethrough/inline-code flags.
    for (needle, required_flags, forbidden_flags) in [
        ("combo_style", STYLE_STRONG | STYLE_ITALIC | STYLE_STRIKE, 0),
        ("bold_part", STYLE_STRONG, STYLE_ITALIC | STYLE_CODE),
        (
            "italic_part",
            STYLE_STRONG | STYLE_ITALIC,
            STYLE_CODE | STYLE_STRIKE,
        ),
        (
            "inline_code_part",
            STYLE_STRONG | STYLE_CODE,
            STYLE_ITALIC | STYLE_CODE_BLOCK,
        ),
        (
            r"\(code_not_math\)",
            STYLE_CODE,
            STYLE_STRONG | STYLE_ITALIC | STYLE_CODE_BLOCK,
        ),
    ] {
        let offset = intro
            .text
            .find(needle)
            .ok_or_else(|| io::Error::other("missing inline style needle"))?;
        let style = intro
            .style_at_byte(offset)
            .ok_or_else(|| io::Error::other("missing inline style"))?;
        assert_eq!(
            style.flags & required_flags,
            required_flags,
            "{needle} missing flags"
        );
        assert_eq!(
            style.flags & forbidden_flags,
            0,
            "{needle} has forbidden flags"
        );
    }

    // 3. Task lists, nested ordered/unordered lists, and GFM table formatting.
    assert!(intro.text.contains("• ☑ Done task"));
    assert!(intro.text.contains("• ☐ Open task"));
    assert!(intro.text.contains("    1. Ordered nested one"));
    assert!(intro.text.contains("    2. Ordered nested two"));
    assert!(intro.text.contains("        • Unordered deeply nested"));
    assert!(intro.text.contains("ColA  │  ColB\nVal1  │  Val2"));
    let table_hdr_offset = intro
        .text
        .find("ColA")
        .ok_or_else(|| io::Error::other("missing table header"))?;
    let table_cell_offset = intro
        .text
        .find("Val1")
        .ok_or_else(|| io::Error::other("missing table cell"))?;
    assert_ne!(
        intro
            .style_at_byte(table_hdr_offset)
            .ok_or_else(|| io::Error::other("missing table hdr style"))?
            .flags
            & STYLE_STRONG,
        0
    );
    assert_eq!(
        intro
            .style_at_byte(table_cell_offset)
            .ok_or_else(|| io::Error::other("missing table cell style"))?
            .flags
            & STYLE_STRONG,
        0
    );

    // 4. Inline & display LaTeX equations map non-code MATH_OBJECT markers to exact source ranges.
    assert_eq!(intro.text.matches(MATH_OBJECT).count(), 4);
    let mut equation_records = Vec::new();
    for mapping in &intro.mappings {
        if let Some(eq) = &mapping.equation {
            let style = intro
                .style_at_byte(mapping.display.start)
                .ok_or_else(|| io::Error::other("missing equation style"))?;
            assert_eq!(style.flags & (STYLE_CODE | STYLE_CODE_BLOCK), 0);
            assert_eq!(&intro.text[mapping.display.clone()], MATH_OBJECT);
            equation_records.push((eq.display, &source[mapping.source.clone()]));
        }
    }
    assert_eq!(
        equation_records,
        [
            (false, "$E=mc^2$"),
            (false, r"\(\sum_{i=1}^n \alpha_i\)"),
            (true, "$$\n\\frac{-b\\pm\\sqrt{b^2-4ac}}{2a}\n$$\n"),
            (true, "\\[\n\\int_0^\\infty e^{-x}\\,dx\n\\]"),
        ]
    );

    // 5. Blockquote and Rust syntax-highlighted CodeBlock segments.
    let Segment::BlockQuote(quoted) = &doc.segments[1] else {
        return Err(io::Error::other("expected BlockQuote segment"));
    };
    assert_eq!(quoted.text, "Outer quote line\n\n│ Nested quote line");

    let Segment::CodeBlock(rust_code) = &doc.segments[2] else {
        return Err(io::Error::other("expected Rust CodeBlock segment"));
    };
    assert_eq!(rust_code.language, "rust");
    assert_eq!(rust_code.layout.text, "fn answer() -> u32 { 42 }");
    let fn_style = rust_code
        .layout
        .style_at_byte(0)
        .ok_or_else(|| io::Error::other("missing keyword style"))?;
    assert_eq!(
        fn_style.flags >> bonsai_markdown_wire::STYLE_SYNTAX_SHIFT,
        SyntaxToken::Keyword.to_u8()
    );

    // 6. Valid static SVG extraction + offline premultiplied RGBA8 rasterization.
    let Segment::Image(img) = &doc.segments[3] else {
        return Err(io::Error::other("expected Image segment"));
    };
    assert_eq!(source[img.source.clone()].trim(), VALID_SVG);
    assert!((img.intrinsic_width - 120.0).abs() < 0.01);
    assert!((img.intrinsic_height - 60.0).abs() < 0.01);
    let valid_raster = rasterize(source[img.source.clone()].trim(), 240, 120);
    assert_premultiplied_raster(&valid_raster, 240, 120)?;

    // 7. Rejected <script> and external-URL SVGs stay inert CodeBlocks and fail rasterization cleanly.
    let Segment::CodeBlock(script_cb) = &doc.segments[4] else {
        return Err(io::Error::other("expected <script> SVG CodeBlock fallback"));
    };
    assert_eq!(script_cb.language, "svg");
    assert_eq!(script_cb.layout.text, SCRIPT_SVG);
    assert!(svg::inspect(SCRIPT_SVG).is_none());

    let Segment::CodeBlock(external_cb) = &doc.segments[5] else {
        return Err(io::Error::other(
            "expected external-URL SVG CodeBlock fallback",
        ));
    };
    assert_eq!(external_cb.language, "svg");
    assert_eq!(external_cb.layout.text, EXTERNAL_HREF_SVG);
    assert!(svg::inspect(EXTERNAL_HREF_SVG).is_none());

    let Segment::Text(outro) = &doc.segments[6] else {
        return Err(io::Error::other("expected trailing Text segment"));
    };
    assert_eq!(outro.text, "Trailing export line.\n");

    // 8. Persistent worker framing (`serve`) serves the document and rejects hostile SVGs.
    let mut requests = markdown_frame(1, source.as_bytes())?;
    requests.extend(raster_frame(2, 240, 120, VALID_SVG.as_bytes())?);
    requests.extend(raster_frame(3, 64, 64, SCRIPT_SVG.as_bytes())?);
    requests.extend(raster_frame(4, 64, 64, EXTERNAL_HREF_SVG.as_bytes())?);
    let mut output = Vec::new();
    assert_eq!(
        serve(&mut Cursor::new(requests), &mut output)
            .err()
            .map(|error| error.kind()),
        Some(io::ErrorKind::UnexpectedEof)
    );
    let mut cursor = Cursor::new(output);
    for (ticket, expected_len, expect_ok_raster) in [
        (0_u64, 0_usize, None),
        (1, packet.len(), None),
        (2, valid_raster.len(), Some(1_u8)),
        (3, svg::RASTER_HEADER_BYTES, Some(0_u8)),
        (4, svg::RASTER_HEADER_BYTES, Some(0_u8)),
    ] {
        let mut header = [0_u8; 20];
        cursor.read_exact(&mut header)?;
        assert_eq!(&header[..8], b"BSMR0001");
        assert_eq!(&header[8..16], &ticket.to_le_bytes());
        let len = usize::try_from(u32::from_le_bytes(
            header[16..].try_into().map_err(io::Error::other)?,
        ))
        .map_err(io::Error::other)?;
        assert_eq!(len, expected_len);
        let mut payload = vec![0_u8; len];
        cursor.read_exact(&mut payload)?;
        if ticket == 1 {
            assert_eq!(payload, packet);
        } else if ticket == 2 {
            assert_eq!(payload, valid_raster);
        } else if let Some(ok_flag) = expect_ok_raster {
            assert_eq!(&payload[..4], svg::RASTER_MAGIC);
            assert_eq!(payload[4], ok_flag);
        }
    }
    Ok(())
}

#[test]
fn malformed_and_streamed_prefixes_preserve_source_and_fallback_cleanly() -> io::Result<()> {
    let deep_formula = format!("${}x{}$", "{".repeat(32), "}".repeat(32));
    let malformed_cases = [
        r"$\frac{1}{",
        "$$\nx^2 + \\frac{1}{2}",
        r"\(\frac{1}{",
        r"$\input{secret}$",
        r"$$\input{secret}$$",
        r"\[ \input{secret} \]",
        deep_formula.as_str(),
    ];
    for case in malformed_cases {
        let layout = parse_layout(case);
        assert_eq!(layout.text, case, "source text must be preserved: {case}");
        assert!(
            !layout.text.contains(MATH_OBJECT),
            "malformed math must not emit MATH_OBJECT: {case}"
        );
        let packet = parse(case);
        assert!(packet.starts_with(MARKDOWN_TEXT_MAGIC));
        verify_wire_packet(&packet, case)?;
    }

    let fenced_bad_math = "```math\n\\frac{1}{\n```";
    let bad_math_doc = parse_document(fenced_bad_math);
    assert!(matches!(
        bad_math_doc.segments.as_slice(),
        [Segment::CodeBlock(cb)] if cb.language == "math" && cb.layout.text == r"\frac{1}{"
    ));
    verify_wire_packet(&parse(fenced_bad_math), fenced_bad_math)?;

    let fenced_bad_svg = "```svg\n<svg><broken\n```";
    let bad_svg_doc = parse_document(fenced_bad_svg);
    assert!(matches!(
        bad_svg_doc.segments.as_slice(),
        [Segment::CodeBlock(cb)] if cb.language == "svg" && cb.layout.text == "<svg><broken"
    ));
    verify_wire_packet(&parse(fenced_bad_svg), fenced_bad_svg)?;

    let streamed_source = format!(
        "# Streamed Title\n\n\
         **Bold *界* text** and `inline`.\n\n\
         - [x] Checked\n\
         - [ ] Pending\n\n\
         | H1 | H2 |\n\
         | --- | --- |\n\
         | A | B |\n\n\
         Inline $x^2$ then\n\n\
         $$\n\
         \\frac{{1}}{{2}}\n\
         $$\n\n\
         then \\[\ny_1\n\\].\n\n\
         > Quoted *text*\n\n\
         ```rust\n\
         let n = 7;\n\
         ```\n\n\
         ```svg\n\
         {VALID_SVG}\n\
         ```\n\n\
         Tail $\\frac{{1}}{{"
    );

    let mut boundaries: Vec<usize> = streamed_source.char_indices().map(|(idx, _)| idx).collect();
    boundaries.push(streamed_source.len());

    let svg_fence_close = streamed_source
        .rfind("```\n\nTail")
        .ok_or_else(|| io::Error::other("missing svg fence close offset"))?;
    let unclosed_tail_start = streamed_source
        .rfind("$\\frac")
        .ok_or_else(|| io::Error::other("missing malformed tail offset"))?;

    for end in boundaries {
        let prefix = &streamed_source[..end];
        let doc = parse_document(prefix);
        verify_document_invariants(&doc, prefix)?;

        let packet = parse(prefix);
        verify_wire_packet(&packet, prefix)?;

        if end < svg_fence_close + 3 {
            assert!(
                !doc.segments
                    .iter()
                    .any(|seg| matches!(seg, Segment::Image(_))),
                "unclosed SVG fence at byte {end} must not become Segment::Image"
            );
        } else {
            assert!(
                doc.segments
                    .iter()
                    .any(|seg| matches!(seg, Segment::Image(_))),
                "closed SVG fence at byte {end} should extract Segment::Image"
            );
        }

        if end > unclosed_tail_start {
            let Some(Segment::Text(tail)) = doc.segments.last() else {
                return Err(io::Error::other("expected trailing Text segment for tail"));
            };
            let expected_tail = &streamed_source[unclosed_tail_start..end];
            assert!(
                tail.text.ends_with(expected_tail),
                "unclosed tail at byte {end} lost readable fallback: {:?} vs {:?}",
                tail.text,
                expected_tail
            );
        }
    }
    Ok(())
}
