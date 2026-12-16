//! Native layout/source correspondence, without model or graphics execution.
use super::*;

fn render(source: &str, matches: &[search::Match]) -> Layout {
    let parsed = parse_layout(source);
    layout_job(
        source,
        true,
        600.0,
        16.0,
        &egui::Visuals::dark(),
        matches,
        Some((&parsed, source.len())),
    )
}

fn render_doc_with_visuals(
    source: &str,
    size: f32,
    visuals: &egui::Visuals,
    matches: &[search::Match],
) -> DocumentLayout {
    let doc = wire::decode(source, &parse_wire(source))
        .map(Arc::new)
        .map(ParsedDocument::from_single)
        .map(Arc::new);
    layout_document(
        source,
        true,
        600.0,
        size,
        visuals,
        matches,
        doc.as_ref().map(|d| (d, source.len())),
        None,
        false,
        None,
        None,
    )
}

fn render_doc(source: &str, matches: &[search::Match]) -> DocumentLayout {
    render_doc_with_visuals(source, 16.0, &egui::Visuals::dark(), matches)
}

const fn segment_layout(segment: &BodySegment) -> Option<&Layout> {
    match segment {
        BodySegment::Text(layout)
        | BodySegment::CodeBlock { layout, .. }
        | BodySegment::BlockQuote(layout) => Some(layout),
        BodySegment::ReusedText(_)
        | BodySegment::ReusedCodeBlock { .. }
        | BodySegment::ReusedBlockQuote(_)
        | BodySegment::Image { .. } => None,
    }
}

fn format_at<'a>(job: &'a egui::text::LayoutJob, needle: &str) -> Option<&'a egui::TextFormat> {
    let offset = job.text.find(needle)?;
    job.sections
        .iter()
        .find(|section| section.byte_range.contains(&egui::text::ByteIndex(offset)))
        .map(|section| &section.format)
}

#[test]
fn markdown_renders_native_headings_emphasis_and_literal_code() -> Result<(), &'static str> {
    let source = "# Heading 界\n\nUse **bold** and *emphasis*, ~~obsolete~~ and `let 界 = 1;`.\n\n```rust\nfn main() {}\n```\n";
    let doc = render_doc(source, &[]);
    assert_eq!(doc.tail.len(), 2);
    let BodySegment::Text(text) = &doc.tail[0] else {
        return Err("Expected leading Text segment");
    };
    assert_eq!(
        text.job.text,
        "Heading 界\n\nUse bold and emphasis, obsolete and let 界 = 1;."
    );
    assert!(
        format_at(&text.job, "Heading")
            .is_some_and(|format| format.font_id.size.to_bits() == 28.0_f32.to_bits()
                && format.extra_letter_spacing < 0.0)
    );
    if crate::window::appearance::has_native_italics() {
        assert!(format_at(&text.job, "emphasis").is_some_and(|format| {
            format.font_id.family == egui::FontFamily::Name("Bonsai Italic".into())
                && !format.italics
        }));
    } else {
        assert!(format_at(&text.job, "emphasis").is_some_and(|format| format.italics));
    }
    assert!(
        format_at(&text.job, "obsolete").is_some_and(|format| format.strikethrough.width > 0.0)
    );
    assert!(format_at(&text.job, "let 界").is_some_and(|format| {
        format.font_id.family == egui::FontFamily::Monospace
            && format.background == egui::Visuals::dark().code.bg_color
    }));
    let BodySegment::CodeBlock { language, layout } = &doc.tail[1] else {
        return Err("Expected trailing CodeBlock segment");
    };
    assert_eq!(language.as_ref(), "rust");
    assert_eq!(layout.job.text, "fn main() {}");
    assert!(format_at(&layout.job, "fn").is_some_and(|format| {
        format.font_id.family == egui::FontFamily::Name(presentation::CODE_BLOCK.into())
            && format.background == egui::Color32::TRANSPARENT
            && format.color
                == presentation::syntax_color(
                    bonsai_markdown_wire::SyntaxToken::Keyword,
                    &egui::Visuals::dark(),
                )
    }));
    assert!(format_at(&layout.job, "main").is_some_and(|format| {
        format.color
            == presentation::syntax_color(
                bonsai_markdown_wire::SyntaxToken::Function,
                &egui::Visuals::dark(),
            )
    }));
    Ok(())
}

#[test]
fn markdown_reading_theme_preserves_weight_spacing_scaling_and_find_colors()
-> Result<(), &'static str> {
    let source = "## Heading\n\nBody **bold** and ***both*** with `code`.\n\n```\nblock\n```";
    for mut visuals in [egui::Visuals::light(), egui::Visuals::dark()] {
        // A contrast theme may deliberately give strong and normal text the
        // same ink. Font weight still has to distinguish bold and headings.
        visuals.override_text_color = Some(egui::Color32::YELLOW);
        for size in [14.0, 24.0] {
            let doc = render_doc_with_visuals(source, size, &visuals, &[]);
            let BodySegment::Text(layout) = &doc.tail[0] else {
                return Err("Expected Text segment");
            };
            let native_italics = crate::window::appearance::has_native_italics();
            for needle in ["Heading", "bold", "both"] {
                let format = format_at(&layout.job, needle).ok_or("Missing styled text")?;
                let expected_family = if needle == "both" && native_italics {
                    "Bonsai Strong Italic"
                } else {
                    "Bonsai Strong"
                };
                assert_eq!(
                    format.font_id.family,
                    egui::FontFamily::Name(expected_family.into())
                );
                assert_eq!(format.color, visuals.strong_text_color());
                assert!(format.coords.as_ref().iter().any(|(tag, val)| tag
                    == &egui::epaint::text::Tag::new_checked(b"opsz").unwrap_or_default()
                    && *val > 0.0));
            }
            assert!(
                format_at(&layout.job, "Heading")
                    .is_some_and(|format| format.extra_letter_spacing < 0.0)
            );
            assert!(
                format_at(&layout.job, "both")
                    .is_some_and(|format| format.italics == !native_italics)
            );
            assert_eq!(
                format_at(&layout.job, "Heading").map(|format| format.font_id.size),
                Some(size * 1.5)
            );
            assert_eq!(
                format_at(&layout.job, "Body").and_then(|format| format.line_height),
                Some(size * 1.55)
            );
            assert_eq!(
                format_at(&layout.job, "code").map(|format| format.background),
                Some(visuals.code.bg_color)
            );
            assert!(
                layout
                    .job
                    .sections
                    .iter()
                    .any(|section| section.format.line_height == Some(size * 0.65))
            );
            let BodySegment::CodeBlock { layout: code, .. } = &doc.tail[1] else {
                return Err("Expected CodeBlock segment");
            };
            assert_eq!(
                format_at(&code.job, "block").map(|format| format.background),
                Some(egui::Color32::TRANSPARENT)
            );
            assert_eq!(
                format_at(&code.job, "block").map(|format| format.color),
                Some(visuals.text_color())
            );
        }
        let start = source.find("bold").ok_or("Missing source match")?;
        let found = [search::Match {
            message: 1,
            range: start..start + 4,
        }];
        let doc = render_doc_with_visuals(source, 16.0, &visuals, &found);
        let BodySegment::Text(layout) = &doc.tail[0] else {
            return Err("Expected highlighted Text segment");
        };
        let bold = format_at(&layout.job, "bold").ok_or("Missing highlighted bold")?;
        assert_eq!(
            bold.font_id.family,
            egui::FontFamily::Name("Bonsai Strong".into())
        );
        assert_eq!(bold.color, visuals.selection.stroke.color);
        assert_eq!(bold.background, visuals.selection.bg_fill);
        assert_eq!(
            layout
                .job
                .text
                .get(layout.source_map.range(start..start + 4)),
            Some("bold")
        );
    }

    // Syntax colors stay distinct in Dark/Light and collapse to text_color() under override or high contrast.
    let rust = "```rust\nlet n: u32 = 42; // hi\n```";
    for visuals in [egui::Visuals::light(), egui::Visuals::dark()] {
        let doc = render_doc_with_visuals(rust, 16.0, &visuals, &[]);
        let BodySegment::CodeBlock { layout, .. } = &doc.tail[0] else {
            return Err("Expected Rust CodeBlock");
        };
        let kw = format_at(&layout.job, "let")
            .ok_or("missing keyword")?
            .color;
        let ty = format_at(&layout.job, "u32").ok_or("missing type")?.color;
        let num = format_at(&layout.job, "42").ok_or("missing number")?.color;
        let cmt = format_at(&layout.job, "// hi")
            .ok_or("missing comment")?
            .color;
        assert_ne!(kw, num);
        assert_ne!(ty, cmt);
    }
    Ok(())
}

#[test]
fn markdown_lists_tables_and_inert_content_preserve_readable_text() {
    let source = "- First\n- [x] **Done**\n  - Nested\n\n3. Third\n4. Fourth\n\n> A quote\n\n| Name | Value |\n| --- | --- |\n| 界 | `🌱` |\n\n[Label](https://example.com) ![alt](file:///secret)\n\n<script>alert(1)</script>\n\n$x$";
    let doc = render_doc(source, &[]);
    let combined: String = doc
        .tail
        .iter()
        .filter_map(segment_layout)
        .map(|layout| layout.job.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    for needle in [
        "• First",
        "☑ Done",
        "• Nested",
        "3. Third",
        "4. Fourth",
        "A quote",
        "Name  │  Value",
        "界  │  🌱",
        "Label alt",
        "<script>alert(1)</script>",
    ] {
        assert!(
            combined.contains(needle),
            "Missing {needle:?} in {combined:?}"
        );
    }
    assert!(doc.tail.iter().filter_map(segment_layout).any(|layout| {
        layout.job.text.contains(bonsai_markdown_wire::MATH_OBJECT)
            && layout.source_map.entries.iter().any(|entry| {
                entry
                    .equation
                    .as_deref()
                    .is_some_and(|eq| !eq.display && eq.source.as_ref() == "$x$")
            })
    }));
    assert!(
        doc.tail
            .iter()
            .any(|seg| matches!(seg, BodySegment::BlockQuote(q) if q.job.text == "A quote"))
    );
    assert!(!combined.contains("https://example.com"));
    assert!(!combined.contains("file:///secret"));
    for layout in doc.tail.iter().filter_map(segment_layout) {
        for pair in layout.source_map.entries.windows(2) {
            assert!(pair[0].source.end <= pair[1].source.start);
            assert!(pair[0].display.end <= pair[1].display.start);
        }
    }
}

#[test]
fn markdown_find_maps_unicode_styles_entities_and_code_lines() -> Result<(), &'static str> {
    let source =
        "# Find 界\n\n**🌱 target** and &amp; \\*escaped\\*\n\n> ```rust\n> let 界 = 1;\n> ```";
    for needle in ["界", "🌱 target", "&amp;", "escaped", "let 界 = 1;"] {
        let start = source.find(needle).unwrap_or_default();
        let range = start..start + needle.len();
        let matches = [search::Match {
            message: 1,
            range: range.clone(),
        }];
        let doc = render_doc(source, &matches);
        let layout = doc
            .tail
            .iter()
            .filter_map(segment_layout)
            .find(|layout| layout.source_map.covers_exact(&range))
            .ok_or("Missing segment covering Find match")?;
        let display = layout.source_map.range(range);
        let expected = if needle == "&amp;" { "&" } else { needle };
        assert_eq!(layout.job.text.get(display.clone()), Some(expected));
        assert!(
            layout
                .job
                .sections
                .iter()
                .filter(|section| {
                    section.byte_range.start.0 < display.end
                        && section.byte_range.end.0 > display.start
                })
                .all(|section| section.format.background == egui::Visuals::dark().selection.bg_fill)
        );
    }
    Ok(())
}

#[test]
fn markdown_find_hidden_syntax_reveals_complete_source() {
    let source = "**界** [label](https://example.com/hidden)\n```rust\n🌱\n```";
    for needle in ["**", "hidden", "```rust"] {
        let start = source.find(needle).unwrap_or_default();
        let range = start..start + needle.len();
        let layout = render(
            source,
            &[search::Match {
                message: 1,
                range: range.clone(),
            }],
        );
        assert_eq!(layout.job.text, source);
        assert_eq!(layout.source_map.range(range.clone()), range);
    }
    let source = "`first\nlast`";
    let start = source.find("last").unwrap_or_default();
    let layout = render(
        source,
        &[search::Match {
            message: 1,
            range: start..start + 4,
        }],
    );
    assert_eq!(layout.job.text, source);
}

#[test]
fn markdown_bounds_and_user_text_retain_complete_literal_source() {
    let source = "**界** `literal`\n# Heading\n";
    let plain = layout_job(
        source,
        false,
        400.0,
        16.0,
        &egui::Visuals::dark(),
        &[],
        None,
    );
    assert_eq!(plain.job.text, source);
    for source in [
        format!("**{}**", "x".repeat(MAX_MARKDOWN_BYTES)),
        "*x* ".repeat(MAX_STYLE_SPANS),
    ] {
        let layout = render(&source, &[]);
        assert_eq!(layout.job.text, source);
        assert_eq!(layout.source_map.entries.len(), 1);
        assert_eq!(layout.source_map.offset(source.len()), source.len());
    }
    let split_tab = " ```\n\tfoo\n\tfoo\n ```";
    assert_eq!(render(split_tab, &[]).job.text, split_tab);
}

#[test]
fn markdown_streaming_incomplete_and_normalized_spans_stay_readable() -> Result<(), &'static str> {
    for (source, expected) in [
        ("~~~rust\n界", "界"),
        ("````rust\n```\nstill code", "```\nstill code"),
        ("An unfinished `界", "An unfinished `界"),
        ("`界\n🌱`", "界 🌱"),
        ("\\*literal\\* &amp; &#x1f331;", "*literal* & 🌱"),
        ("<https://example.com>", "https://example.com"),
    ] {
        let doc = render_doc(source, &[]);
        let layout = doc
            .tail
            .first()
            .and_then(segment_layout)
            .ok_or("Expected layout segment")?;
        assert_eq!(layout.job.text, expected, "Source {source:?}");
        for entry in &layout.source_map.entries {
            assert!(
                source.is_char_boundary(entry.source.start)
                    && source.is_char_boundary(entry.source.end)
            );
            assert!(
                layout.job.text.is_char_boundary(entry.display.start)
                    && layout.job.text.is_char_boundary(entry.display.end)
            );
        }
    }
    Ok(())
}

#[test]
fn markdown_theme_changes_invalidate_only_assistant_layouts() {
    use super::super::{HighlightKey, Role, Transcript};
    use egui_kittest::Harness;

    let mut transcript = Transcript::default();
    transcript.push(Role::User, "`literal`".to_owned());
    transcript.push(Role::Assistant, "**bold** `code`".to_owned());
    let mut chat = Harness::builder()
        .with_theme(egui::Theme::Dark)
        .with_context_setup(|context| {
            crate::window::appearance::configure_fonts(context);
            context.add_font_provider(crate::window::test_font_provider());
        })
        .build_ui_state(
            |ui, transcript: &mut Transcript| {
                for message in &mut transcript.messages {
                    message.layout(
                        ui,
                        600.0,
                        &[],
                        HighlightKey {
                            query_revision: 0,
                            count: 0,
                        },
                        None,
                    );
                }
            },
            transcript,
        );
    chat.run();
    let before: Vec<_> = chat
        .state()
        .messages
        .iter()
        .map(|message| message.body_layouts)
        .collect();
    let mut visuals = chat.ctx.style_of(egui::Theme::Dark).visuals.clone();
    visuals.code.bg_color = egui::Color32::RED;
    visuals.widgets.active.fg_stroke.color = egui::Color32::GREEN;
    chat.ctx.set_visuals(visuals);
    chat.run();
    assert_eq!(chat.state().messages[0].body_layouts, before[0]);
    assert_eq!(chat.state().messages[1].body_layouts, before[1] + 1);
}

#[test]
fn markdown_streaming_prefix_retains_formatted_prefix_and_renders_plain_tail() {
    let prefix = "# Title\n\nUse **bold** ";
    let full = "# Title\n\nUse **bold** and *italic* tail";
    let parsed = parse_layout(prefix);
    let bold_start = full.find("bold").unwrap_or_default();
    let tail_start = full.find("tail").unwrap_or_default();
    let matches = [
        search::Match {
            message: 1,
            range: bold_start..bold_start + 4,
        },
        search::Match {
            message: 1,
            range: tail_start..tail_start + 4,
        },
    ];
    let layout = layout_job(
        full,
        true,
        600.0,
        16.0,
        &egui::Visuals::dark(),
        &matches,
        Some((&parsed, prefix.len())),
    );
    assert_eq!(layout.job.text, "Title\n\nUse bold and *italic* tail");
    let bold_display = layout.source_map.range(bold_start..bold_start + 4);
    let tail_display = layout.source_map.range(tail_start..tail_start + 4);
    assert_eq!(layout.job.text.get(bold_display), Some("bold"));
    assert_eq!(layout.job.text.get(tail_display), Some("tail"));
    for pair in layout.source_map.entries.windows(2) {
        assert!(pair[0].source.end <= pair[1].source.start);
        assert!(pair[0].display.end <= pair[1].display.start);
    }
}

#[test]
fn presentation_append_coalesces_single_newlines_and_splits_only_paragraph_gaps() {
    let visuals = egui::Visuals::dark();
    let format = presentation::body_format(16.0, &visuals);
    let mut job = egui::text::LayoutJob::default();
    presentation::append(
        &mut job,
        "line 1\nline 2\nline 3\n\npara 2\nline 4",
        format,
        16.0,
    );
    assert_eq!(job.text, "line 1\nline 2\nline 3\n\npara 2\nline 4");
    assert_eq!(job.sections.len(), 3);
    assert_eq!(
        &job.text[job.sections[0].byte_range.start.0..job.sections[0].byte_range.end.0],
        "line 1\nline 2\nline 3\n"
    );
    assert_eq!(
        &job.text[job.sections[1].byte_range.start.0..job.sections[1].byte_range.end.0],
        "\n"
    );
    assert_eq!(job.sections[1].format.line_height, Some(16.0 * 0.65));
    assert_eq!(
        &job.text[job.sections[2].byte_range.start.0..job.sections[2].byte_range.end.0],
        "para 2\nline 4"
    );
}

#[test]
fn markdown_worker_packets_align_with_trusted_wire_bounds_for_svg_and_expansions() {
    for source in [
        format!("{}1. x", "  ".repeat(12)),
        "```svg\n<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"0.0005\" height=\"10\"><rect width=\"1\" height=\"1\"/></svg>\n```".to_owned(),
        "```svg\n<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"20000000\" height=\"10\"><rect width=\"1\" height=\"1\"/></svg>\n```".to_owned(),
        "```svg\n<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"0.001\" height=\"10000000\"><rect width=\"1\" height=\"1\"/></svg>\n```".to_owned(),
        format!("```svg\n<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 10 10\"><rect width=\"10\" height=\"10\"/></svg>\n```\n\n{}", "*x* ".repeat(MAX_STYLE_SPANS / 2 + 10)),
        String::new(),
    ] {
        let packet = bonsai_markdown::parse(&source);
        assert!(
            wire::decode(&source, &packet).is_some(),
            "trusted wire decoder rejected worker packet for {source:?}"
        );
    }
}
