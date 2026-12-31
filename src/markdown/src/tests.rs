use super::{
    MAX_MARKDOWN_BYTES, MAX_RASTER_DIMENSION, MAX_RASTER_PIXELS, MAX_SVG_IMAGES, Segment, parse,
    parse_document, parse_layout, rasterize, serve, svg,
};
use std::io::{self, Cursor, Read as _};

fn frame(ticket: u64, bytes: &[u8]) -> io::Result<Vec<u8>> {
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

fn raster_frame(ticket: u64, max_w: u32, max_h: u32, svg: &[u8]) -> io::Result<Vec<u8>> {
    let mut frame = b"BSMG0001".to_vec();
    frame.extend_from_slice(&ticket.to_le_bytes());
    let len = svg
        .len()
        .checked_add(8)
        .ok_or_else(|| io::Error::other("len overflow"))?;
    frame.extend_from_slice(&u32::try_from(len).map_err(io::Error::other)?.to_le_bytes());
    frame.extend_from_slice(&max_w.to_le_bytes());
    frame.extend_from_slice(&max_h.to_le_bytes());
    frame.extend_from_slice(svg);
    Ok(frame)
}

#[test]
fn persistent_worker_preserves_unicode_packet_and_request_identity() -> io::Result<()> {
    let mut requests = frame(7, "**界**".as_bytes())?;
    requests.extend(frame(19, "**界**".as_bytes())?);
    let mut output = Vec::new();
    assert_eq!(
        serve(&mut Cursor::new(requests), &mut output)
            .err()
            .map(|error| error.kind()),
        Some(io::ErrorKind::UnexpectedEof)
    );
    // Independently assemble the one strong span and its exact UTF-8 source map.
    let mut expected = b"BMD1".to_vec();
    expected.extend_from_slice(&3_u32.to_le_bytes());
    expected.extend_from_slice("界".as_bytes());
    for value in [1_u32, 0, 3] {
        expected.extend_from_slice(&value.to_le_bytes());
    }
    expected.extend_from_slice(&[4, 16]);
    for value in [1_u32, 2, 5, 0, 3] {
        expected.extend_from_slice(&value.to_le_bytes());
    }
    expected.push(1);
    assert_eq!(parse("**界**"), expected);
    let mut output = Cursor::new(output);
    for ticket in [0_u64, 7, 19] {
        let mut header = [0; 20];
        output.read_exact(&mut header)?;
        assert_eq!(&header[..8], b"BSMR0001");
        assert_eq!(&header[8..16], &ticket.to_le_bytes());
        let bytes = if ticket == 0 { &[][..] } else { &expected };
        assert_eq!(
            &header[16..],
            &u32::try_from(bytes.len())
                .map_err(io::Error::other)?
                .to_le_bytes()
        );
        let mut actual = vec![0; bytes.len()];
        output.read_exact(&mut actual)?;
        assert_eq!(actual, bytes);
    }
    assert_eq!(
        output.position(),
        u64::try_from(output.get_ref().len()).map_err(io::Error::other)?
    );
    Ok(())
}

#[test]
fn persistent_worker_reuses_and_bounds_frame_scratch_across_large_and_small_frames()
-> io::Result<()> {
    let small = b"small **frame**";
    let large = "x".repeat(96 * 1024);
    let mut requests = frame(1, small)?;
    requests.extend(frame(2, large.as_bytes())?);
    requests.extend(frame(3, small)?);
    let mut output = Vec::new();
    assert_eq!(
        serve(&mut Cursor::new(requests), &mut output)
            .err()
            .map(|error| error.kind()),
        Some(io::ErrorKind::UnexpectedEof)
    );
    let expected_small = parse("small **frame**");
    let expected_large = parse(&large);
    let mut cursor = Cursor::new(output);
    let expected_payloads: Vec<(u64, &[u8])> = vec![
        (0, &[]),
        (1, &expected_small),
        (2, &expected_large),
        (3, &expected_small),
    ];
    for (ticket, payload) in expected_payloads {
        let mut header = [0; 20];
        cursor.read_exact(&mut header)?;
        assert_eq!(&header[..8], b"BSMR0001");
        assert_eq!(&header[8..16], &ticket.to_le_bytes());
        let len = u32::from_le_bytes(header[16..].try_into().map_err(io::Error::other)?);
        assert_eq!(
            usize::try_from(len).map_err(io::Error::other)?,
            payload.len()
        );
        let mut actual = vec![0; payload.len()];
        cursor.read_exact(&mut actual)?;
        assert_eq!(actual, payload);
    }
    Ok(())
}

#[test]
fn worker_rejects_invalid_frames_before_emitting_any_rendered_response() -> io::Result<()> {
    let mut bad_magic = frame(1, b"text")?;
    bad_magic[0] = b'X';
    let mut oversized = frame(1, &[])?;
    oversized[16..].copy_from_slice(
        &u32::try_from(MAX_MARKDOWN_BYTES + 1)
            .map_err(io::Error::other)?
            .to_le_bytes(),
    );
    let mut truncated = frame(1, b"text")?;
    truncated.pop();
    let short_raster = frame(2, b"tiny")?;
    let mut bad_raster = short_raster.clone();
    bad_raster[..8].copy_from_slice(b"BSMG0001");
    for request in [
        bad_magic,
        oversized,
        truncated,
        bad_raster,
        frame(0, b"text")?,
        frame(1, &[0xff])?,
    ] {
        let mut output = Vec::new();
        assert!(serve(&mut Cursor::new(request), &mut output).is_err());
        assert_eq!(output.len(), 20);
        assert_eq!(&output[..8], b"BSMR0001");
        assert_eq!(&output[8..], &[0; 12]);
    }
    assert!(parse(&"x".repeat(MAX_MARKDOWN_BYTES + 1)).is_empty());
    Ok(())
}

#[test]
fn markdown_typography_preserves_six_heading_levels_and_inline_code_size() -> io::Result<()> {
    let source = "# One\n\n## Two\n\n### Three\n\n#### Four\n\n##### Five\n\n###### Six\n\n# `heading_code`\n\nBody `body_code`";
    let layout = parse_layout(source);
    for (needle, size) in [
        ("One", 28_u8),
        ("Two", 24),
        ("Three", 21),
        ("Four", 19),
        ("Five", 17),
        ("Six", 16),
        ("heading_code", 28),
        ("body_code", 16),
    ] {
        let offset = layout
            .text
            .find(needle)
            .ok_or_else(|| io::Error::other("Missing heading text"))?;
        let style = layout
            .style_at_byte(offset)
            .ok_or_else(|| io::Error::other("Missing heading style"))?;
        assert_eq!(style.size, size, "{needle}");
    }
    // All admitted heading sizes must survive the worker's closed wire format.
    assert!(!parse(source).is_empty());
    Ok(())
}

#[test]
fn markdown_typography_prefixes_quote_lines_and_indents_nested_lists() -> io::Result<()> {
    let source =
        "> First\n> second\n>\n> Third\n>\n>> Nested\n\n- Parent\n  - Child\n    - Grandchild";
    let doc = parse_document(source);
    assert_eq!(doc.segments.len(), 2);
    let Segment::BlockQuote(quoted) = &doc.segments[0] else {
        return Err(io::Error::other("Expected leading BlockQuote segment"));
    };
    assert_eq!(quoted.text, "First\nsecond\n\nThird\n\n│ Nested");
    for mapping in &quoted.mappings {
        assert!(mapping.verbatim);
        assert_eq!(
            source.get(mapping.source.clone()),
            quoted.text.get(mapping.display.clone())
        );
    }
    for pair in quoted.mappings.windows(2) {
        assert!(pair[0].source.end <= pair[1].source.start);
        assert!(pair[0].display.end <= pair[1].display.start);
    }
    let first = quoted
        .text
        .find("First")
        .ok_or_else(|| io::Error::other("Missing quote text"))?;
    let style = quoted
        .style_at_byte(first)
        .ok_or_else(|| io::Error::other("Missing quote style"))?;
    assert_eq!(style.flags & super::STYLE_ITALIC, 0);

    let Segment::Text(list) = &doc.segments[1] else {
        return Err(io::Error::other("Expected trailing Text list segment"));
    };
    assert_eq!(list.text, "• Parent\n    • Child\n        • Grandchild");
    assert!(!parse(source).is_empty());
    Ok(())
}

#[test]
fn markdown_typography_marks_code_blocks_separately_from_inline_code() -> io::Result<()> {
    let source = "```rust\nlet first = 1;\nlet second = 2;\n```\n\nUse `inline`.";
    let doc = parse_document(source);
    assert_eq!(doc.segments.len(), 2);
    let Segment::CodeBlock(code) = &doc.segments[0] else {
        return Err(io::Error::other("Expected CodeBlock segment"));
    };
    assert_eq!(code.language, "rust");
    assert_eq!(code.layout.text, "let first = 1;\nlet second = 2;");
    assert!(code.layout.sections.iter().all(|s| {
        s.style.flags & (super::STYLE_CODE | super::STYLE_CODE_BLOCK)
            == (super::STYLE_CODE | super::STYLE_CODE_BLOCK)
    }));
    let let_style = code
        .layout
        .style_at_byte(0)
        .ok_or_else(|| io::Error::other("Missing keyword style"))?;
    assert_eq!(
        let_style.flags >> bonsai_markdown_wire::STYLE_SYNTAX_SHIFT,
        bonsai_markdown_wire::SyntaxToken::Keyword.to_u8()
    );
    for mapping in &code.layout.mappings {
        assert_eq!(
            source.get(mapping.source.clone()),
            code.layout.text.get(mapping.display.clone())
        );
    }
    let Segment::Text(inline) = &doc.segments[1] else {
        return Err(io::Error::other("Expected Text segment"));
    };
    let inline_offset = inline
        .text
        .find("inline")
        .ok_or_else(|| io::Error::other("Missing inline code"))?;
    let inline_style = inline
        .style_at_byte(inline_offset)
        .ok_or_else(|| io::Error::other("Missing inline style"))?;
    assert_eq!(inline_style.flags, super::STYLE_CODE);
    assert!(parse(source).starts_with(b"BMD2"));
    Ok(())
}

const SAMPLE_SVG: &str = "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 200 100\"><rect width=\"200\" height=\"100\" fill=\"#204080\"/><circle cx=\"100\" cy=\"50\" r=\"35\" fill=\"#ffaa22\"/><text x=\"100\" y=\"55\" text-anchor=\"middle\" font-size=\"18\" fill=\"#ffffff\">Hi</text></svg>";

#[test]
fn segmented_markdown_extracts_top_level_svg_and_preserves_monotonic_source_maps() -> io::Result<()>
{
    let source = format!("Intro **text**:\n\n```svg\n{SAMPLE_SVG}\n```\n\nOutro note.\n");
    let doc = parse_document(&source);
    assert_eq!(doc.segments.len(), 3);
    let Segment::Text(before) = &doc.segments[0] else {
        return Err(io::Error::other("expected leading text segment"));
    };
    assert_eq!(before.text, "Intro text:");
    let Segment::Image(img) = &doc.segments[1] else {
        return Err(io::Error::other("expected image segment"));
    };
    assert_eq!(source[img.source.clone()].trim(), SAMPLE_SVG);
    assert!((img.intrinsic_width - 200.0).abs() < 0.01);
    assert!((img.intrinsic_height - 100.0).abs() < 0.01);
    let Segment::Text(after) = &doc.segments[2] else {
        return Err(io::Error::other("expected trailing text segment"));
    };
    assert_eq!(after.text, "Outro note.\n");
    let before_last = before
        .mappings
        .last()
        .ok_or_else(|| io::Error::other("missing leading source map"))?;
    let after_first = after
        .mappings
        .first()
        .ok_or_else(|| io::Error::other("missing trailing source map"))?;
    assert!(before_last.source.end <= img.source.start);
    assert!(img.source.end <= after_first.source.start);

    let packet = parse(&source);
    assert!(packet.starts_with(b"BMD2"));
    Ok(())
}

#[test]
fn svg_fallback_keeps_nested_unclosed_invalid_and_excess_blocks_as_code() {
    // Nested inside blockquote stays inside BlockQuote (never Segment::Image)
    let quoted = format!("> ```svg\n> {SAMPLE_SVG}\n> ```");
    let quoted_doc = parse_document(&quoted);
    assert_eq!(quoted_doc.segments.len(), 1);
    assert!(matches!(&quoted_doc.segments[0], Segment::BlockQuote(_)));
    assert!(parse(&quoted).starts_with(b"BMD2"));

    // Unclosed fence stays CodeBlock (never Segment::Image)
    let unclosed = format!("```svg\n{SAMPLE_SVG}");
    let unclosed_doc = parse_document(&unclosed);
    assert_eq!(unclosed_doc.segments.len(), 1);
    assert!(matches!(
        &unclosed_doc.segments[0],
        Segment::CodeBlock(cb) if cb.language == "svg"
    ));
    assert!(parse(&unclosed).starts_with(b"BMD2"));

    // Malformed XML stays CodeBlock (never Segment::Image)
    let broken = parse_document("```svg\n<svg><broken\n```");
    assert_eq!(broken.segments.len(), 1);
    assert!(matches!(&broken.segments[0], Segment::CodeBlock(_)));

    // Tagged xml stays CodeBlock (never Segment::Image)
    let xml = format!("```xml\n{SAMPLE_SVG}\n```");
    let xml_doc = parse_document(&xml);
    assert_eq!(xml_doc.segments.len(), 1);
    assert!(matches!(
        &xml_doc.segments[0],
        Segment::CodeBlock(cb) if cb.language == "xml"
    ));

    // At most MAX_SVG_IMAGES are extracted; a 9th becomes a CodeBlock
    let many = format!("```svg\n{SAMPLE_SVG}\n```\n\n").repeat(MAX_SVG_IMAGES + 1);
    let doc = parse_document(&many);
    let image_count = doc
        .segments
        .iter()
        .filter(|seg| matches!(seg, Segment::Image(_)))
        .count();
    assert_eq!(image_count, MAX_SVG_IMAGES);
    assert!(matches!(doc.segments.last(), Some(Segment::CodeBlock(_))));
}

#[test]
fn offline_svg_rasterizer_produces_valid_premultiplied_rgba_and_blocks_hrefs() -> io::Result<()> {
    let packet = rasterize(SAMPLE_SVG, 400, 400);
    assert!(packet.starts_with(svg::RASTER_MAGIC));
    assert_eq!(packet[4], 1);
    let width = u32::from_le_bytes(packet[5..9].try_into().map_err(io::Error::other)?);
    let height = u32::from_le_bytes(packet[9..13].try_into().map_err(io::Error::other)?);
    assert_eq!((width, height), (400, 200));
    let rgba = &packet[svg::RASTER_HEADER_BYTES..];
    assert_eq!(
        rgba.len(),
        usize::try_from(width * height * 4).map_err(io::Error::other)?
    );
    let mut any_non_zero = false;
    let (pixels, remainder) = rgba.as_chunks::<4>();
    assert!(remainder.is_empty());
    for &px in pixels {
        assert!(px[0] <= px[3] && px[1] <= px[3] && px[2] <= px[3]);
        if px != [0, 0, 0, 0] {
            any_non_zero = true;
        }
    }
    assert!(any_non_zero);

    // Pixel ceiling check (`MAX_RASTER_DIMENSION^2` > `MAX_RASTER_PIXELS`), verified at exact scale
    // without allocating a 16 MiB pixmap, plus end-to-end bounded rasterization under a 4,096-px cap.
    assert_eq!(
        svg::target_dimensions_for_test(
            100.0,
            100.0,
            MAX_RASTER_DIMENSION,
            MAX_RASTER_DIMENSION,
            MAX_RASTER_PIXELS
        ),
        Some((2048, 2048))
    );
    let square = "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 100 100\"><rect width=\"100\" height=\"100\" fill=\"red\"/></svg>";
    let capped = svg::rasterize_with_pixel_cap(square, 128, 128, 4096);
    assert_eq!(capped[4], 1);
    let cw = u32::from_le_bytes(capped[5..9].try_into().map_err(io::Error::other)?);
    let ch = u32::from_le_bytes(capped[9..13].try_into().map_err(io::Error::other)?);
    assert_eq!((cw, ch), (64, 64));
    assert!(usize::try_from(cw * ch).map_err(io::Error::other)? <= 4096);

    // `<image>` elements (including `data:` and external URLs) are rejected outright.
    let with_data_img = "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 64 64\"><image href=\"data:image/png;base64,iVBORw0KGgo=\" width=\"64\" height=\"64\"/><rect width=\"10\" height=\"10\" fill=\"#00ff00\"/></svg>";
    let data_packet = rasterize(with_data_img, 64, 64);
    assert_eq!(data_packet.len(), svg::RASTER_HEADER_BYTES);
    assert_eq!(data_packet[4], 0);
    assert!(svg::inspect(with_data_img).is_none());

    // Invalid SVG or zero dimension returns ok = 0 packet
    for bad in [rasterize("<not svg", 64, 64), rasterize(SAMPLE_SVG, 0, 64)] {
        assert_eq!(bad.len(), svg::RASTER_HEADER_BYTES);
        assert_eq!(bad[4], 0);
    }
    Ok(())
}

#[test]
fn svg_allowlists_are_strictly_sorted_and_exclude_active_constructs() {
    for pair in svg::ALLOWED_ELEMENTS.windows(2) {
        assert!(
            pair[0] < pair[1],
            "ALLOWED_ELEMENTS unsorted at {} >= {}",
            pair[0],
            pair[1]
        );
    }
    for pair in svg::ALLOWED_ATTRIBUTES.windows(2) {
        assert!(
            pair[0] < pair[1],
            "ALLOWED_ATTRIBUTES unsorted at {} >= {}",
            pair[0],
            pair[1]
        );
    }
    for forbidden_tag in [
        "a",
        "animate",
        "animateColor",
        "animateMotion",
        "animateTransform",
        "audio",
        "canvas",
        "cursor",
        "discard",
        "embed",
        "feImage",
        "foreignObject",
        "handler",
        "iframe",
        "image",
        "listener",
        "metadata",
        "mpath",
        "object",
        "script",
        "set",
        "tref",
        "video",
        "view",
    ] {
        assert!(
            svg::ALLOWED_ELEMENTS.binary_search(&forbidden_tag).is_err(),
            "forbidden tag {forbidden_tag} must not be in ALLOWED_ELEMENTS"
        );
    }
    for attr in svg::ALLOWED_ATTRIBUTES {
        assert!(
            !attr
                .as_bytes()
                .get(..2)
                .is_some_and(|prefix| prefix.eq_ignore_ascii_case(b"on")),
            "event attribute {attr} must not be in ALLOWED_ATTRIBUTES"
        );
    }
}

#[test]
fn untrusted_svg_policy_rejects_scripts_events_dtds_urls_css_escapes_and_use_bombs() {
    let mut use_bomb = String::from(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 100 100\"><defs><rect id=\"l0\" width=\"2\" height=\"2\" fill=\"red\"/>",
    );
    for level in 1..=5 {
        let prev = level - 1;
        use_bomb.push_str(&format!("<g id=\"l{level}\">"));
        for _ in 0..10 {
            use_bomb.push_str(&format!("<use href=\"#l{prev}\"/>"));
        }
        use_bomb.push_str("</g>");
    }
    use_bomb.push_str("</defs><use href=\"#l5\"/></svg>");

    let mut too_deep =
        String::from("<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 10 10\">");
    for _ in 0..36 {
        too_deep.push_str("<g>");
    }
    too_deep.push_str("<rect width=\"5\" height=\"5\"/>");
    for _ in 0..36 {
        too_deep.push_str("</g>");
    }
    too_deep.push_str("</svg>");

    let oversized_kernel = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 32 32\"><defs><filter id=\"f\"><feConvolveMatrix order=\"9 9\" kernelMatrix=\"{}\"/></filter></defs><rect width=\"32\" height=\"32\" filter=\"url(#f)\"/></svg>",
        "1 ".repeat(81)
    );

    let hostile_cases: &[(&str, &str)] = &[
        (
            "script tag",
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 32 32\"><script>alert(1)</script><rect width=\"32\" height=\"32\"/></svg>",
        ),
        (
            "event attribute",
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 32 32\" onload=\"alert(1)\"><rect width=\"32\" height=\"32\"/></svg>",
        ),
        (
            "uppercase event attribute",
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 32 32\"><rect width=\"32\" height=\"32\" ONCLICK=\"evil()\"/></svg>",
        ),
        (
            "foreignObject",
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 32 32\"><foreignObject width=\"32\" height=\"32\">body</foreignObject></svg>",
        ),
        (
            "foreign namespace",
            "<svg xmlns=\"http://www.w3.org/2000/svg\" xmlns:xhtml=\"http://www.w3.org/1999/xhtml\" viewBox=\"0 0 32 32\"><rect width=\"32\" height=\"32\"/></svg>",
        ),
        (
            "xml:base rewrite",
            "<svg xmlns=\"http://www.w3.org/2000/svg\" xml:base=\"https://evil.test/\" viewBox=\"0 0 32 32\"><rect width=\"32\" height=\"32\"/></svg>",
        ),
        (
            "xlink:actuate",
            "<svg xmlns=\"http://www.w3.org/2000/svg\" xmlns:xlink=\"http://www.w3.org/1999/xlink\" viewBox=\"0 0 32 32\"><defs><rect id=\"r\" width=\"10\" height=\"10\"/></defs><use xlink:href=\"#r\" xlink:actuate=\"onLoad\"/></svg>",
        ),
        (
            "anchor hyperlink",
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 32 32\"><a href=\"javascript:alert(1)\"><rect width=\"32\" height=\"32\"/></a></svg>",
        ),
        (
            "SMIL animate",
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 32 32\"><rect width=\"32\" height=\"32\"><animate attributeName=\"x\" from=\"0\" to=\"10\" dur=\"1s\"/></rect></svg>",
        ),
        (
            "SMIL set",
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 32 32\"><rect width=\"32\" height=\"32\"><set attributeName=\"fill\" to=\"red\"/></rect></svg>",
        ),
        (
            "DTD billion laughs",
            "<!DOCTYPE svg [<!ENTITY lol \"lol\"><!ENTITY lol2 \"&lol;&lol;\">]><svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 32 32\"><text x=\"0\" y=\"16\">&lol2;</text></svg>",
        ),
        (
            "external DOCTYPE",
            "<!DOCTYPE svg PUBLIC \"-//W3C//DTD SVG 1.1//EN\" \"http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd\"><svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 32 32\"><rect width=\"32\" height=\"32\"/></svg>",
        ),
        (
            "processing instruction",
            "<?xml-stylesheet type=\"text/xsl\" href=\"https://evil.test/x.xsl\"?><svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 32 32\"><rect width=\"32\" height=\"32\"/></svg>",
        ),
        (
            "external image",
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 32 32\"><image href=\"https://evil.test/p.png\" width=\"32\" height=\"32\"/></svg>",
        ),
        (
            "feImage",
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 32 32\"><defs><filter id=\"f\"><feImage href=\"#r\"/></filter></defs><rect id=\"r\" width=\"32\" height=\"32\" filter=\"url(#f)\"/></svg>",
        ),
        (
            "external use href",
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 32 32\"><use href=\"https://evil.test/icons.svg#a\"/></svg>",
        ),
        (
            "scheme-relative use href",
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 32 32\"><use href=\"//evil.test/icons.svg#a\"/></svg>",
        ),
        (
            "CSS @import",
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 32 32\"><style>@import url(\"https://evil.test/a.css\");</style><rect width=\"32\" height=\"32\"/></svg>",
        ),
        (
            "CSS @font-face",
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 32 32\"><style>@font-face { font-family: x; src: url(https://evil.test/x.ttf); }</style><rect width=\"32\" height=\"32\"/></svg>",
        ),
        (
            "CSS backslash escape",
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 32 32\"><style>\\40 import \"https://evil.test/a.css\";</style><rect width=\"32\" height=\"32\"/></svg>",
        ),
        (
            "external paint url",
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 32 32\"><rect width=\"32\" height=\"32\" fill=\"url(https://evil.test/p.svg#g)\"/></svg>",
        ),
        (
            "inline style external url",
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 32 32\"><rect width=\"32\" height=\"32\" style=\"fill: url(/*c*/ //evil.test/p.svg#g)\"/></svg>",
        ),
        (
            "cyclic use",
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 32 32\"><defs><g id=\"a\"><use href=\"#b\"/></g><g id=\"b\"><use href=\"#a\"/></g></defs><use href=\"#a\"/></svg>",
        ),
        (
            "cyclic gradient",
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 32 32\"><defs><linearGradient id=\"g1\" href=\"#g2\"/><linearGradient id=\"g2\" href=\"#g1\"/></defs><rect width=\"32\" height=\"32\" fill=\"url(#g1)\"/></svg>",
        ),
        ("use DAG amplification", &use_bomb),
        ("excessive nesting depth", &too_deep),
        ("oversized convolve kernel", &oversized_kernel),
    ];

    for (label, svg_source) in hostile_cases {
        assert!(
            svg::inspect(svg_source).is_none(),
            "{label} must fail svg::inspect"
        );
        let markdown = format!("```svg\n{svg_source}\n```");
        let doc = parse_document(&markdown);
        assert!(
            matches!(doc.segments.as_slice(), [Segment::CodeBlock(cb)] if cb.language == "svg"),
            "{label} must remain an inert CodeBlock segment"
        );
        assert!(
            parse(&markdown).starts_with(b"BMD2"),
            "{label} must encode as segmented CodeBlock without Image"
        );
        let raster = rasterize(svg_source, 64, 64);
        assert_eq!(raster.len(), svg::RASTER_HEADER_BYTES, "{label}");
        assert_eq!(raster[4], 0, "{label} must return ok = 0 raster header");
    }
}

#[test]
fn rich_static_svg_diagrams_with_defs_gradients_styles_use_and_filters_render() -> io::Result<()> {
    let diagram = r##"<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" version="1.1" role="img" aria-label="Pipeline diagram" viewBox="0 0 240 120">
  <title>Static Pipeline</title>
  <desc>Bounded offline vector diagram</desc>
  <defs>
    <linearGradient id="base-grad">
      <stop offset="0%" stop-color="#1d3557"/>
      <stop offset="100%" stop-color="#457b9d"/>
    </linearGradient>
    <linearGradient id="derived-grad" href="#base-grad" x1="0" y1="0" x2="1" y2="1"/>
    <clipPath id="card-clip">
      <rect x="8" y="8" width="224" height="104" rx="12"/>
    </clipPath>
    <filter id="soft-shadow">
      <feDropShadow dx="0" dy="2" stdDeviation="2" flood-color="#000000" flood-opacity="0.35"/>
    </filter>
    <g id="node-pill">
      <rect width="72" height="36" rx="8" class="pill"/>
    </g>
  </defs>
  <style type="text/css">
    /* Safe internal styles */
    .bg { fill: url(#derived-grad); }
    .pill { fill: #a8dadc; stroke: #f1faee; stroke-width: 2; }
  </style>
  <g clip-path="url(#card-clip)">
    <rect width="240" height="120" class="bg"/>
    <use href="#node-pill" x="24" y="42" filter="url(#soft-shadow)"/>
    <use xlink:href="#node-pill" x="144" y="42"/>
    <line x1="96" y1="60" x2="144" y2="60" stroke="#f1faee" stroke-width="3"/>
    <text x="60" y="65" text-anchor="middle" font-size="13" fill="#1d3557">MXC</text>
    <text x="180" y="65" text-anchor="middle" font-size="13" fill="#1d3557">UI</text>
  </g>
</svg>"##;

    let (w, h) = svg::inspect(diagram).ok_or_else(|| io::Error::other("expected valid SVG"))?;
    assert!((w - 240.0).abs() < 0.01 && (h - 120.0).abs() < 0.01);
    let packet = rasterize(diagram, 240, 120);
    assert_eq!(packet[4], 1);
    assert!(parse(&format!("```svg\n{diagram}\n```")).starts_with(b"BMD2"));
    Ok(())
}

#[test]
fn persistent_worker_serves_interleaved_markdown_and_svg_raster_requests() -> io::Result<()> {
    let mut requests = frame(1, "**界**".as_bytes())?;
    requests.extend(raster_frame(2, 160, 160, SAMPLE_SVG.as_bytes())?);
    let mut output = Vec::new();
    assert_eq!(
        serve(&mut Cursor::new(requests), &mut output)
            .err()
            .map(|error| error.kind()),
        Some(io::ErrorKind::UnexpectedEof)
    );
    let expected_raster = rasterize(SAMPLE_SVG, 160, 160);
    let mut cursor = Cursor::new(output);
    let expected_first = parse("**界**");
    let expected_payloads: Vec<(u64, &[u8])> =
        vec![(0, &[]), (1, &expected_first), (2, &expected_raster)];
    for (ticket, payload) in expected_payloads {
        let mut header = [0; 20];
        cursor.read_exact(&mut header)?;
        assert_eq!(&header[..8], b"BSMR0001");
        assert_eq!(&header[8..16], &ticket.to_le_bytes());
        let len = u32::from_le_bytes(header[16..].try_into().map_err(io::Error::other)?);
        assert_eq!(
            usize::try_from(len).map_err(io::Error::other)?,
            payload.len()
        );
        let mut actual = vec![0; payload.len()];
        cursor.read_exact(&mut actual)?;
        assert_eq!(actual, payload);
    }
    Ok(())
}

#[test]
fn svg_policy_rejects_duplicate_ids_and_unbounded_filters() {
    let too_many_filter_primitives = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 32 32\"><defs><filter id=\"chain\">{}</filter></defs><rect width=\"32\" height=\"32\" filter=\"url(#chain)\"/></svg>",
        "<feGaussianBlur stdDeviation=\"1\"/>".repeat(17)
    );
    let rejected_cases = [
        (
            "duplicate id shadowing gradient",
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 32 32\"><defs><linearGradient id=\"dup\"><stop offset=\"0%\" stop-color=\"#000\"/></linearGradient><linearGradient id=\"dup\"><stop offset=\"0%\" stop-color=\"#fff\"/></linearGradient></defs><rect width=\"32\" height=\"32\" fill=\"url(#dup)\"/></svg>",
        ),
        (
            "duplicate id across elements",
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 32 32\"><g id=\"same\"/><rect id=\"same\" width=\"16\" height=\"16\"/></svg>",
        ),
        ("excessive filter primitives", &too_many_filter_primitives),
        (
            "oversized unreferenced filter bbox scale",
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 32 32\"><defs><filter id=\"huge-raw\" width=\"5000\" height=\"5000\"><feGaussianBlur stdDeviation=\"1\"/></filter></defs><rect width=\"32\" height=\"32\"/></svg>",
        ),
        (
            "oversized userSpaceOnUse filter dimension",
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 32 32\"><defs><filter id=\"huge-user\" filterUnits=\"userSpaceOnUse\" width=\"25000\" height=\"32\"><feGaussianBlur stdDeviation=\"1\"/></filter></defs><rect width=\"32\" height=\"32\" filter=\"url(#huge-user)\"/></svg>",
        ),
        (
            "filter exceeding canvas extent",
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 32 32\"><defs><filter id=\"wide\" width=\"500%\" height=\"500%\"><feGaussianBlur stdDeviation=\"1\"/></filter></defs><rect width=\"32\" height=\"32\" filter=\"url(#wide)\"/></svg>",
        ),
        (
            "scaled group inflating filter beyond canvas extent",
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 32 32\"><defs><filter id=\"f\"><feGaussianBlur stdDeviation=\"1\"/></filter></defs><g transform=\"scale(100)\"><rect width=\"2\" height=\"2\" filter=\"url(#f)\"/></g></svg>",
        ),
    ];

    for (label, svg_source) in rejected_cases {
        assert!(
            svg::inspect(svg_source).is_none(),
            "{label} must fail svg::inspect"
        );
        let markdown = format!("```svg\n{svg_source}\n```");
        let doc = parse_document(&markdown);
        assert!(
            matches!(doc.segments.as_slice(), [Segment::CodeBlock(cb)] if cb.language == "svg"),
            "{label} must remain an inert CodeBlock segment"
        );
        assert!(
            parse(&markdown).starts_with(b"BMD2"),
            "{label} must encode as segmented CodeBlock without Image"
        );
        let packet = rasterize(svg_source, 64, 64);
        assert_eq!(packet.len(), svg::RASTER_HEADER_BYTES, "{label}");
        assert_eq!(packet[4], 0, "{label} must return ok = 0 raster header");
    }

    let bounded_scaled_filter = "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 64 64\"><defs><filter id=\"ok-filter\" width=\"150%\" height=\"150%\"><feGaussianBlur stdDeviation=\"1\"/></filter></defs><g transform=\"scale(0.1)\"><rect width=\"300\" height=\"300\" fill=\"#2a9d8f\" filter=\"url(#ok-filter)\"/></g></svg>";
    assert!(svg::inspect(bounded_scaled_filter).is_some());
    assert_eq!(rasterize(bounded_scaled_filter, 64, 64)[4], 1);
}

#[test]
fn svg_parse_tree_cache_reuses_valid_trees_and_evicts_lru_after_eight() -> io::Result<()> {
    use std::sync::Arc;

    let svg1 = "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 10 10\"><rect width=\"10\" height=\"10\" fill=\"#111\"/></svg>";
    let svg2 = "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 10 10\"><rect width=\"10\" height=\"10\" fill=\"#222\"/></svg>";
    let svg3 = "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 10 10\"><rect width=\"10\" height=\"10\" fill=\"#333\"/></svg>";
    let svg4 = "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 10 10\"><rect width=\"10\" height=\"10\" fill=\"#444\"/></svg>";
    let svg5 = "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 10 10\"><rect width=\"10\" height=\"10\" fill=\"#555\"/></svg>";
    let svg6 = "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 10 10\"><rect width=\"10\" height=\"10\" fill=\"#666\"/></svg>";
    let svg7 = "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 10 10\"><rect width=\"10\" height=\"10\" fill=\"#777\"/></svg>";
    let svg8 = "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 10 10\"><rect width=\"10\" height=\"10\" fill=\"#888\"/></svg>";
    let svg9 = "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 10 10\"><rect width=\"10\" height=\"10\" fill=\"#999\"/></svg>";
    let invalid = "<svg xmlns=\"http://www.w3.org/2000/svg\"><script>alert(1)</script></svg>";

    let results = svg::parse_tree_cache_for_test_roundtrip(&[
        svg1, svg1, svg2, svg3, svg4, svg5, svg6, svg7, svg8, svg2, invalid, svg9, svg3, svg2, svg1,
    ]);
    let t1_first = results[0]
        .as_ref()
        .ok_or_else(|| io::Error::other("svg1 valid"))?;
    let t1_hit = results[1]
        .as_ref()
        .ok_or_else(|| io::Error::other("svg1 hit"))?;
    assert!(Arc::ptr_eq(t1_first, t1_hit));

    let t2_first = results[2]
        .as_ref()
        .ok_or_else(|| io::Error::other("svg2 valid"))?;
    let t3_first = results[3]
        .as_ref()
        .ok_or_else(|| io::Error::other("svg3 valid"))?;
    let t2_promoted = results[9]
        .as_ref()
        .ok_or_else(|| io::Error::other("svg2 promoted"))?;
    assert!(Arc::ptr_eq(t2_first, t2_promoted));

    assert!(results[10].is_none());
    assert!(results[11].is_some());

    let t3_retained = results[12]
        .as_ref()
        .ok_or_else(|| io::Error::other("svg3 retained"))?;
    assert!(Arc::ptr_eq(t3_first, t3_retained));

    let t2_retained = results[13]
        .as_ref()
        .ok_or_else(|| io::Error::other("svg2 retained"))?;
    assert!(Arc::ptr_eq(t2_first, t2_retained));

    let t1_re_parsed = results[14]
        .as_ref()
        .ok_or_else(|| io::Error::other("svg1 re-parsed"))?;
    assert!(!Arc::ptr_eq(t1_first, t1_re_parsed));
    Ok(())
}

#[test]
fn nested_quotes_deep_ordered_lists_and_multiline_code_coalesce_sections() -> io::Result<()> {
    let quoted_doc = parse_document("> > one\n> > two");
    let [Segment::BlockQuote(quoted)] = quoted_doc.segments.as_slice() else {
        return Err(io::Error::other("Expected single BlockQuote segment"));
    };
    assert_eq!(quoted.text, "│ one\n│ two");

    let deep_doc = parse_document(&format!("{}deep quote", "> ".repeat(10)));
    let [Segment::BlockQuote(deep_quote)] = deep_doc.segments.as_slice() else {
        return Err(io::Error::other("Expected deep BlockQuote segment"));
    };
    assert_eq!(deep_quote.text, format!("{}deep quote", "│ ".repeat(9)));

    let ordered = parse_layout("12. top\n13. second\n14. third");
    assert_eq!(ordered.text, "12. top\n13. second\n14. third");

    let mut deep = String::new();
    for level in 1..=10 {
        deep.push_str(&"  ".repeat(level - 1));
        if level == 10 {
            deep.push_str("1. leaf\n");
        } else {
            deep.push_str("- branch\n");
        }
    }
    let list_layout = parse_layout(&deep);
    assert!(
        list_layout
            .text
            .contains(&format!("{}1. leaf", "    ".repeat(9))),
        "unexpected list text: {:?}",
        list_layout.text
    );

    let code_source = "```rust\nlet a = 1;\nlet b = 2;\nlet c = 3;\n```";
    let code_doc = parse_document(code_source);
    let [Segment::CodeBlock(code)] = code_doc.segments.as_slice() else {
        return Err(io::Error::other("Expected single CodeBlock segment"));
    };
    assert_eq!(code.language, "rust");
    assert_eq!(code.layout.text, "let a = 1;\nlet b = 2;\nlet c = 3;");
    assert_eq!(code.layout.mappings.len(), 3);
    for mapping in &code.layout.mappings {
        assert_eq!(
            code_source.get(mapping.source.clone()),
            code.layout.text.get(mapping.display.clone())
        );
    }
    assert!(parse(code_source).starts_with(b"BMD2"));
    Ok(())
}

#[test]
fn wire_bounds_svg_dimensions_span_budget_and_plain_fallback_align() {
    // 1. Rendered bytes stay within 4x source length and decode cleanly.
    let nested_lists = format!("{}1. x", "  ".repeat(12));
    let list_packet = parse(&nested_lists);
    assert!(list_packet.starts_with(b"BMD2"));
    let doc = parse_document(&nested_lists);
    assert_eq!(doc.segments.len(), 1);
    if let Segment::CodeBlock(cb) = &doc.segments[0] {
        assert!(cb.layout.text.len() <= nested_lists.len() * 4);
    }

    // 2. Out-of-range SVG dimensions (< 1.0e-3 or > 1.0e7) are rejected by inspect and stay CodeBlock.
    for (w, h) in [("0.0005", "10"), ("20000000", "10")] {
        let svg_src = format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\"><rect width=\"1\" height=\"1\"/></svg>"
        );
        assert!(svg::inspect(&svg_src).is_none());
        let md = format!("```svg\n{svg_src}\n```");
        let svg_doc = parse_document(&md);
        assert!(matches!(
            svg_doc.segments.as_slice(),
            [Segment::CodeBlock(cb)] if cb.language == "svg"
        ));
    }
    let min_ok = "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"0.001\" height=\"0.001\"><rect width=\"1\" height=\"1\"/></svg>";
    assert!(svg::inspect(min_ok).is_some());
    let max_ok = "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"10000000\" height=\"10000000\"><rect width=\"1\" height=\"1\"/></svg>";
    assert!(svg::inspect(max_ok).is_some());

    // 3. Segmented documents enforce sections.len() + mappings.len() <= MAX_STYLE_SPANS.
    let many_spans = format!(
        "```svg\n{SAMPLE_SVG}\n```\n\n{}",
        "*x* ".repeat(super::MAX_STYLE_SPANS / 2 + 10)
    );
    let spanned_doc = parse_document(&many_spans);
    assert_eq!(spanned_doc.segments.len(), 1);
    assert!(parse(&many_spans).starts_with(b"BMD1"));

    // 4. wire::encode falls back to encode_single(&plain(body)) instead of empty Vec::new(),
    // and handles empty body cleanly.
    let invalid_doc = super::DocumentLayout {
        segments: vec![Segment::Image(super::ImageBlock {
            source: 0..3,
            intrinsic_width: 0.0,
            intrinsic_height: 10.0,
        })],
    };
    assert_eq!(super::wire::encode("abc", &invalid_doc), parse("abc"));
    assert_eq!(super::wire::encode("", &invalid_doc), parse(""));

    // 5. Additional SVG intrinsic dimension bounds, multi-SVG span flushing, and wire::encode fallback.
    for (w, h) in [
        (f32::NAN, 10.0),
        (10.0, f32::NAN),
        (f32::INFINITY, 10.0),
        (10.0, f32::NEG_INFINITY),
        (0.0, 10.0),
        (-1.0, 10.0),
        (10.0, 0.0005),
        (10.0, 2.0e7),
    ] {
        assert!(!svg::valid_intrinsic_dimensions(w, h));
        assert!(svg::target_dimensions_for_test(w, h, 256, 256, MAX_RASTER_PIXELS).is_none());
    }

    let ok_chunk = "*a* ".repeat(super::MAX_STYLE_SPANS / 20);
    let multi_svg_ok = format!(
        "{ok_chunk}\n\n```svg\n{SAMPLE_SVG}\n```\n\n{ok_chunk}\n\n```svg\n{SAMPLE_SVG}\n```\n\n{ok_chunk}"
    );
    assert_eq!(parse_document(&multi_svg_ok).segments.len(), 5);
    assert!(parse(&multi_svg_ok).starts_with(b"BMD2"));

    let over_chunk = "*a* ".repeat(super::MAX_STYLE_SPANS / 10);
    let multi_svg_over = format!(
        "{over_chunk}\n\n```svg\n{SAMPLE_SVG}\n```\n\n{over_chunk}\n\n```svg\n{SAMPLE_SVG}\n```\n\n{over_chunk}"
    );
    assert_eq!(parse_document(&multi_svg_over).segments.len(), 1);
    assert!(parse(&multi_svg_over).starts_with(b"BMD1"));

    let too_long = "x".repeat(MAX_MARKDOWN_BYTES + 1);
    assert!(super::wire::encode(&too_long, &parse_document("x")).is_empty());

    let expanded_doc = parse_document("abcdef");
    assert_eq!(super::wire::encode("a", &expanded_doc), parse("a"));
}

#[test]
fn syntax_highlighter_consumes_long_runs_and_respects_delimiter_boundaries() {
    use super::syntax::{Language, LexerState, tokenize_line};
    use bonsai_markdown_wire::SyntaxToken::{self, Attribute, Comment, Number, Plain, Type};

    fn highlights(lang: Language, line: &str) -> Vec<(&str, SyntaxToken)> {
        let mut tokens = Vec::new();
        let mut covered = 0;
        tokenize_line(lang, &mut LexerState::default(), line, |range, token| {
            assert_eq!(range.start, covered);
            covered = range.end;
            if token != Plain {
                tokens.push((&line[range], token));
            }
        });
        assert_eq!(covered, line.len());
        tokens
    }

    for language in ["rs", "js", "cpp", "json", "css"] {
        assert_eq!(
            highlights(Language::from_info(Some(language)), "  /*界*/\t/**/ // end"),
            [("/*界*/", Comment), ("/**/", Comment), ("// end", Comment)],
            "{language}"
        );
    }
    assert_eq!(
        highlights(Language::Sql, "/*界*/ // -- end"),
        [("/*界*/", Comment), ("-- end", Comment)]
    );

    let word = "a".repeat(65_536);
    let mut calls = 0;
    tokenize_line(
        Language::Yaml,
        &mut LexerState::default(),
        &word,
        |range, token| {
            calls += 1;
            assert_eq!((range, token), (0..word.len(), Plain));
        },
    );
    assert_eq!(calls, 1);
    assert_eq!(
        highlights(Language::Yaml, "bad:key/界1_a.b-c d:\ttrue # note"),
        [("1_a.b-c d", Type), ("true", Number), ("# note", Comment)]
    );
    assert_eq!(highlights(Language::Yaml, "key:"), [("key", Type)]);
    assert_eq!(
        highlights(
            Language::Markup,
            "&;&bad!;&界;&12345678901;&123456789012;&&#42;"
        ),
        [("&12345678901;", Number), ("&#42;", Number)]
    );
    let directives = format!("{}# define{}", " ".repeat(65_536), "#".repeat(65_536));
    assert_eq!(
        highlights(Language::from_info(Some("cpp")), &directives),
        [("# define", Attribute)]
    );
}

#[test]
fn syntax_highlighter_covers_languages_multiline_state_unicode_and_span_budget() -> io::Result<()> {
    use super::syntax::{Language, LexerState, sanitize_language, tokenize_line};
    use bonsai_markdown_wire::SyntaxToken;

    assert_eq!(sanitize_language(Some("Rust workspace")), "rust");
    assert_eq!(sanitize_language(Some("C++")), "c++");
    assert_eq!(sanitize_language(Some("bad!lang")), "");
    assert_eq!(sanitize_language(Some(&"a".repeat(33))), "");
    assert_eq!(sanitize_language(None), "");

    let collect_tokens = |lang: Language, lines: &[&str]| -> Vec<Vec<(String, SyntaxToken)>> {
        let mut state = LexerState::default();
        lines
            .iter()
            .map(|line| {
                let mut out = Vec::new();
                let mut covered = 0_usize;
                tokenize_line(lang, &mut state, line, |range, token| {
                    assert_eq!(range.start, covered);
                    assert!(range.start < range.end);
                    assert!(line.is_char_boundary(range.start) && line.is_char_boundary(range.end));
                    covered = range.end;
                    out.push((line[range].to_owned(), token));
                });
                assert_eq!(covered, line.len());
                out
            })
            .collect()
    };

    let rust = collect_tokens(
        Language::Rust,
        &[
            "#[derive(Debug)] /* outer /* inner",
            "still comment */ */ fn greet<'a>(name: &str) -> Option<u32> {",
            "    let s = r#\"界 🌱\"#; // trailing",
            "    println!(\"{s}\");",
            "    Some(42)",
            "}",
        ],
    );
    assert!(
        rust[0]
            .iter()
            .any(|(s, t)| s == "#[derive(Debug)]" && *t == SyntaxToken::Attribute)
    );
    assert!(
        rust[0]
            .iter()
            .any(|(s, t)| s.contains("outer") && *t == SyntaxToken::Comment)
    );
    assert!(
        rust[1]
            .iter()
            .any(|(s, t)| s == "still comment */ */" && *t == SyntaxToken::Comment)
    );
    assert!(
        rust[1]
            .iter()
            .any(|(s, t)| s == "fn" && *t == SyntaxToken::Keyword)
    );
    assert!(
        rust[1]
            .iter()
            .any(|(s, t)| s == "'a" && *t == SyntaxToken::Attribute)
    );
    assert!(
        rust[1]
            .iter()
            .any(|(s, t)| s == "greet" && *t == SyntaxToken::Function)
    );
    assert!(
        rust[1]
            .iter()
            .any(|(s, t)| s == "Option" && *t == SyntaxToken::Type)
    );
    assert!(
        rust[2]
            .iter()
            .any(|(s, t)| s == "r#\"界 🌱\"#" && *t == SyntaxToken::String)
    );
    assert!(
        rust[2]
            .iter()
            .any(|(s, t)| s == "// trailing" && *t == SyntaxToken::Comment)
    );
    assert!(
        rust[3]
            .iter()
            .any(|(s, t)| s == "println!" && *t == SyntaxToken::Attribute)
    );
    assert!(
        rust[4]
            .iter()
            .any(|(s, t)| s == "Some" && *t == SyntaxToken::Number)
    );
    assert!(
        rust[4]
            .iter()
            .any(|(s, t)| s == "42" && *t == SyntaxToken::Number)
    );

    let py = collect_tokens(
        Language::Python,
        &[
            "@cache",
            "def f(x: int):",
            "    s = \"\"\"multi",
            "line\"\"\" # c",
        ],
    );
    assert!(
        py[0]
            .iter()
            .any(|(s, t)| s == "@cache" && *t == SyntaxToken::Attribute)
    );
    assert!(
        py[1]
            .iter()
            .any(|(s, t)| s == "def" && *t == SyntaxToken::Keyword)
    );
    assert!(
        py[2]
            .iter()
            .any(|(s, t)| s.contains("multi") && *t == SyntaxToken::String)
    );
    assert!(
        py[3]
            .iter()
            .any(|(s, t)| s == "line\"\"\"" && *t == SyntaxToken::String)
    );
    assert!(
        py[3]
            .iter()
            .any(|(s, t)| s == "# c" && *t == SyntaxToken::Comment)
    );

    for (lang, sample) in [
        (
            Language::from_info(Some("ts")),
            "const x: string = `hi`; // ok",
        ),
        (
            Language::from_info(Some("cpp")),
            "#include <vector>\nint main() { return 0; }",
        ),
        (
            Language::from_info(Some("pwsh")),
            "<# doc #>\nGet-ChildItem -Path $HOME",
        ),
        (
            Language::from_info(Some("bash")),
            "export FOO=\"bar\" --flag 10 # hi",
        ),
        (
            Language::from_info(Some("sql")),
            "SELECT COUNT(*) FROM users WHERE id = 1 -- q",
        ),
        (
            Language::from_info(Some("json")),
            "{\"key\": \"val\", \"n\": 123, \"ok\": true}",
        ),
        (
            Language::from_info(Some("toml")),
            "[package]\nname = \"bonsai\"\nver = 1",
        ),
        (
            Language::from_info(Some("yaml")),
            "---\nname: \"bonsai\"\ncount: 42",
        ),
        (
            Language::from_info(Some("html")),
            "<!-- c --><div class=\"a\">&amp;</div>",
        ),
        (
            Language::from_info(Some("css")),
            ".btn { color: #1a2b3c; width: 100%; }",
        ),
        (
            Language::from_info(Some("diff")),
            "--- a\n+++ b\n+added\n-removed",
        ),
    ] {
        let mut state = LexerState::default();
        for line in sample.lines() {
            let mut covered = 0_usize;
            tokenize_line(lang, &mut state, line, |range, _| {
                assert_eq!(range.start, covered);
                covered = range.end;
            });
            assert_eq!(covered, line.len());
        }
    }

    // Large code block gracefully degrades to Plain instead of overflowing MAX_STYLE_SPANS.
    let huge_body = "let x = 1 + 2 + 3 + 4 + 5 + 6 + 7 + 8 + 9;\n".repeat(1_500);
    let huge_md = format!("```rust\n{huge_body}```");
    assert!(huge_md.len() <= MAX_MARKDOWN_BYTES);
    let huge_doc = parse_document(&huge_md);
    let [Segment::CodeBlock(cb)] = huge_doc.segments.as_slice() else {
        return Err(io::Error::other(
            "Huge code block must stay CodeBlock, not plain fallback",
        ));
    };
    assert_eq!(cb.layout.mappings.len(), 1_500);
    assert!(!parse(&huge_md).is_empty());
    Ok(())
}
