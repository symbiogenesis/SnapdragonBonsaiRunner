//! Native reading typography, independent of the offline parser's style hints.
use super::egui;
use crate::window::appearance;
use bonsai_markdown_wire::SyntaxToken;
use std::{
    ops::Range,
    sync::{Arc, LazyLock},
};

pub(super) const CODE_BLOCK: &str = "Bonsai Code Block";
static CODE_BLOCK_FAMILY: LazyLock<Arc<str>> = LazyLock::new(|| Arc::from(CODE_BLOCK));
static CODE_ITALIC_FAMILY: LazyLock<Arc<str>> = LazyLock::new(|| Arc::from("Bonsai Code Italic"));
static STRONG_FAMILY: LazyLock<Arc<str>> = LazyLock::new(|| Arc::from("Bonsai Strong"));
static ITALIC_FAMILY: LazyLock<Arc<str>> = LazyLock::new(|| Arc::from("Bonsai Italic"));
static STRONG_ITALIC_FAMILY: LazyLock<Arc<str>> =
    LazyLock::new(|| Arc::from("Bonsai Strong Italic"));

fn block_code(format: &egui::TextFormat) -> bool {
    matches!(&format.font_id.family, egui::FontFamily::Name(name) if name.as_ref() == CODE_BLOCK)
}

pub(super) fn gap_format(base: &egui::TextFormat, size: f32) -> egui::TextFormat {
    egui::TextFormat {
        font_id: egui::FontId::proportional(1.0),
        line_height: Some(size * 0.65),
        ..base.clone()
    }
}

pub(super) fn visit_runs(
    text: &str,
    prev_ended_with_newline: bool,
    format: &egui::TextFormat,
    mut visit: impl FnMut(Range<usize>, bool) -> bool,
) -> bool {
    if text.is_empty() {
        return true;
    }
    if block_code(format) || !text.contains('\n') {
        return visit(0..text.len(), false);
    }
    let bytes = text.as_bytes();
    let mut cursor = 0_usize;
    for pos in memchr::memchr_iter(b'\n', bytes) {
        let prev_is_newline = if pos > 0 {
            bytes[pos - 1] == b'\n'
        } else {
            prev_ended_with_newline
        };
        if prev_is_newline {
            if cursor < pos && !visit(cursor..pos, false) {
                return false;
            }
            if !visit(pos..pos + 1, true) {
                return false;
            }
            cursor = pos + 1;
        }
    }
    if cursor < text.len() {
        visit(cursor..text.len(), false)
    } else {
        true
    }
}

pub(super) fn body_format(size: f32, visuals: &egui::Visuals) -> egui::TextFormat {
    let mut format =
        egui::TextFormat::simple(egui::FontId::proportional(size), visuals.text_color());
    format.line_height = Some(size * 1.55);
    format.coords.push(b"opsz", size.clamp(8.0, 36.0));
    format
}

pub(crate) fn syntax_color(token: SyntaxToken, visuals: &egui::Visuals) -> egui::Color32 {
    if token == SyntaxToken::Plain
        || appearance::is_high_contrast(visuals)
        || visuals.override_text_color.is_some()
    {
        return visuals.text_color();
    }
    if visuals.dark_mode {
        match token {
            SyntaxToken::Plain => visuals.text_color(),
            SyntaxToken::Keyword => egui::Color32::from_rgb(199, 146, 234),
            SyntaxToken::String => egui::Color32::from_rgb(152, 214, 152),
            SyntaxToken::Comment => egui::Color32::from_rgb(148, 154, 162),
            SyntaxToken::Number => egui::Color32::from_rgb(240, 179, 118),
            SyntaxToken::Type => egui::Color32::from_rgb(122, 208, 220),
            SyntaxToken::Function => egui::Color32::from_rgb(130, 186, 250),
            SyntaxToken::Attribute => egui::Color32::from_rgb(238, 148, 158),
        }
    } else {
        match token {
            SyntaxToken::Plain => visuals.text_color(),
            SyntaxToken::Keyword => egui::Color32::from_rgb(130, 44, 156),
            SyntaxToken::String => egui::Color32::from_rgb(30, 108, 52),
            SyntaxToken::Comment => egui::Color32::from_rgb(92, 100, 110),
            SyntaxToken::Number => egui::Color32::from_rgb(154, 72, 16),
            SyntaxToken::Type => egui::Color32::from_rgb(14, 104, 118),
            SyntaxToken::Function => egui::Color32::from_rgb(24, 82, 168),
            SyntaxToken::Attribute => egui::Color32::from_rgb(164, 38, 66),
        }
    }
}

pub(super) fn text_format(
    span: super::wire::StyleSpan,
    size: f32,
    visuals: &egui::Visuals,
) -> egui::TextFormat {
    let strong = span.is_strong();
    let italic = span.is_italic();
    let code_block = span.is_code_block();
    let code = code_block || span.is_code();
    let font_size = f32::from(span.size()) * (size / 16.0);
    let native_italics = appearance::has_native_italics();
    let native_code_italic = appearance::has_native_code_italic();
    let (family, synthetic_italics) = if code_block {
        if italic && native_code_italic {
            (
                egui::FontFamily::Name(Arc::clone(&CODE_ITALIC_FAMILY)),
                false,
            )
        } else {
            (
                egui::FontFamily::Name(Arc::clone(&CODE_BLOCK_FAMILY)),
                italic,
            )
        }
    } else if code {
        if italic && native_code_italic {
            (
                egui::FontFamily::Name(Arc::clone(&CODE_ITALIC_FAMILY)),
                false,
            )
        } else {
            (egui::FontFamily::Monospace, italic)
        }
    } else if strong && italic {
        if native_italics {
            (
                egui::FontFamily::Name(Arc::clone(&STRONG_ITALIC_FAMILY)),
                false,
            )
        } else {
            (egui::FontFamily::Name(Arc::clone(&STRONG_FAMILY)), true)
        }
    } else if strong {
        (egui::FontFamily::Name(Arc::clone(&STRONG_FAMILY)), false)
    } else if italic {
        if native_italics {
            (egui::FontFamily::Name(Arc::clone(&ITALIC_FAMILY)), false)
        } else {
            (egui::FontFamily::Proportional, true)
        }
    } else {
        (egui::FontFamily::Proportional, false)
    };
    let color = if code_block {
        syntax_color(span.syntax_token(), visuals)
    } else if strong {
        visuals.strong_text_color()
    } else {
        visuals.text_color()
    };
    let mut format = egui::TextFormat::simple(egui::FontId::new(font_size, family), color);
    if !code {
        format.coords.push(b"opsz", font_size.clamp(8.0, 36.0));
        if span.size() >= 19 {
            let factor = if span.size() >= 28 {
                -0.02
            } else if span.size() >= 24 {
                -0.015
            } else if span.size() >= 21 {
                -0.01
            } else {
                -0.005
            };
            format.extra_letter_spacing = font_size * factor;
        }
    }
    format.background = if code && !code_block {
        visuals.code.bg_color
    } else {
        egui::Color32::TRANSPARENT
    };
    format.expand_bg = if code { 2.0 } else { 1.0 };
    format.line_height = Some(if span.size() > 16 {
        font_size * 1.3
    } else if code {
        size * 1.5
    } else {
        size * 1.55
    });
    format.italics = synthetic_italics;
    if span.is_strike() {
        format.strikethrough = egui::Stroke::new(1.0, color);
    }
    format
}

/// Paragraph gaps use less space than a full empty line of reading text. This
/// changes no displayed bytes, so source Find and selection retain their maps.
pub(super) fn append(
    job: &mut egui::text::LayoutJob,
    text: &str,
    format: egui::TextFormat,
    size: f32,
) {
    if text.is_empty() {
        return;
    }
    if block_code(&format) || !text.contains('\n') {
        job.append(text, 0.0, format);
        return;
    }
    let mut gap: Option<egui::TextFormat> = None;
    visit_runs(text, job.text.ends_with('\n'), &format, |sub, is_gap| {
        let sub_format = if is_gap {
            gap.get_or_insert_with(|| gap_format(&format, size)).clone()
        } else {
            format.clone()
        };
        job.append(&text[sub], 0.0, sub_format);
        true
    });
}

/// Cache full-width code surfaces with the galley. Walk rendered UTF-8 once;
/// reflow and Find rebuild these bounds with their owning text layout.
pub(super) fn code_panels(galley: &egui::Galley) -> Arc<[egui::Rect]> {
    if !galley
        .job
        .sections
        .iter()
        .any(|section| block_code(&section.format))
    {
        return Arc::default();
    }
    let mut panels: Vec<egui::Rect> = Vec::new();
    let mut byte = 0;
    let mut section_index = 0;
    let mut previous_code = false;
    for row in &galley.rows {
        let end = byte
            + row
                .glyphs
                .iter()
                .map(|glyph| glyph.chr.len_utf8())
                .sum::<usize>()
            + usize::from(row.ends_with_newline);
        while galley
            .job
            .sections
            .get(section_index)
            .is_some_and(|section| section.byte_range.end.0 <= byte)
        {
            section_index += 1;
        }
        let code = galley.job.sections[section_index..]
            .iter()
            .take_while(|section| section.byte_range.start.0 < end)
            .any(|section| block_code(&section.format));
        if code {
            let rect = egui::Rect::from_min_max(
                egui::pos2(0.0, row.rect().top()),
                egui::pos2(galley.job.wrap.max_width, row.rect().bottom()),
            );
            if previous_code && let Some(previous) = panels.last_mut() {
                *previous = previous.union(rect);
            } else {
                panels.push(rect);
            }
        }
        previous_code = code;
        byte = end;
    }
    Arc::from(panels)
}
