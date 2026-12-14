//! A formula occupies one unbreakable glyph in an otherwise selectable galley.
//! The offline worker owns typesetting. The UI owns scale, position and ink.
use super::{RenderStyle, SourceMap, egui, presentation, wire};
use bonsai_markdown_wire::{MATH_OBJECT, MATH_PIXELS_PER_EM};
use egui::epaint::text::{FontPriority, GlyphBitmap, GlyphRasterizer, RasterizedGlyph};
use std::{
    collections::VecDeque,
    ops::Range,
    sync::{
        Arc, Weak,
        atomic::{AtomicUsize, Ordering},
    },
};

pub(in crate::window) const FAMILY: &str = "Bonsai Math";
const MAX_RETAINED_PIXELS: usize = 64 * 1024 * 1024;
static RETAINED_PIXELS: AtomicUsize = AtomicUsize::new(0);

pub(super) struct Equation {
    pub(super) source: Box<str>,
    pub(super) display: bool,
    width: u16,
    height: u16,
    baseline: u16,
    alpha: Box<[u8]>,
}

impl Equation {
    pub(super) fn new(
        source: &str,
        display: bool,
        width: u16,
        height: u16,
        baseline: u16,
        alpha: &[u8],
    ) -> Option<Arc<Self>> {
        // Bound retained masks across all conversations and streaming suffixes,
        // including copies of source maps that still own the old snapshot.
        RETAINED_PIXELS
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                used.checked_add(alpha.len())
                    .filter(|&n| n <= MAX_RETAINED_PIXELS)
            })
            .ok()?;
        Some(Arc::new(Self {
            source: source.into(),
            display,
            width,
            height,
            baseline,
            alpha: alpha.into(),
        }))
    }

    fn offset(&self, scale: f32) -> f32 {
        if self.display {
            0.0
        } else {
            // Center the math axis on the surrounding text's x-height.
            scale
                * (0.5 * f32::from(self.height) - f32::from(self.baseline)
                    + 0.28 * f32::from(MATH_PIXELS_PER_EM))
        }
    }
}

impl Drop for Equation {
    fn drop(&mut self) {
        RETAINED_PIXELS.fetch_sub(self.alpha.len(), Ordering::Relaxed);
    }
}

// The spacer's advance is encoded by its font size. Use a small font size to
// keep font metrics reasonable even for an equation spanning the full row.
// The transparent color glyph also prevents DirectWrite substituting tofu.
const ADVANCE_FACTOR: f32 = 8.0;
const PAD: f32 = 2.0;

pub(in crate::window) fn spacer() -> GlyphRasterizer {
    GlyphRasterizer::new(FAMILY, |request| {
        if request.cluster != MATH_OBJECT
            || !matches!(request.family, egui::FontFamily::Name(name) if name.as_ref() == FAMILY)
        {
            return None;
        }
        Some(RasterizedGlyph {
            advance_px: request.font_size_px * ADVANCE_FACTOR,
            bitmap: GlyphBitmap {
                image: egui::ColorImage::filled([1, 1], egui::Color32::TRANSPARENT),
                offset_px: egui::Vec2::ZERO,
                is_color: true,
            },
        })
    })
    .with_priority(FontPriority::Highest)
}

pub(super) fn append(
    job: &mut egui::text::LayoutJob,
    parsed: &wire::TextSegment,
    run: Range<usize>,
    format: egui::TextFormat,
    style: RenderStyle<'_>,
) {
    let mut start = run.start;
    if parsed.text[run.clone()].contains(MATH_OBJECT) {
        let entries = &parsed.source_map.entries;
        let first = entries.partition_point(|entry| entry.display.end <= start);
        for entry in entries[first..]
            .iter()
            .take_while(|entry| entry.display.start < run.end)
        {
            let Some(eq) = &entry.equation else { continue };
            presentation::append(
                job,
                &parsed.text[start..entry.display.start],
                format.clone(),
                style.text_size,
            );
            let em = format.font_id.size * if eq.display { 1.35 } else { 1.15 };
            let scale = (em / f32::from(MATH_PIXELS_PER_EM))
                .min((style.width - 2.0 * PAD - 1.0).max(1.0) / f32::from(eq.width));
            let advance = f32::from(eq.width) * scale + 2.0 * PAD;
            let height = f32::from(eq.height) * scale + 2.0 * eq.offset(scale).abs();
            let mut spacer = egui::TextFormat::simple(
                egui::FontId::new(
                    advance / ADVANCE_FACTOR,
                    egui::FontFamily::Name(FAMILY.into()),
                ),
                format.color,
            );
            let margin = if eq.display { 0.6 * em } else { 2.0 * PAD };
            spacer.line_height = Some((height + margin).max(style.text_size * 1.55));
            let center = eq.display && (job.text.is_empty() || job.text.ends_with('\n'));
            let indent = if center {
                0.5 * (style.width - advance).max(0.0)
            } else {
                0.0
            };
            job.append(MATH_OBJECT, indent, spacer);
            start = entry.display.end;
        }
    }
    presentation::append(job, &parsed.text[start..run.end], format, style.text_size);
}

pub(in crate::window::transcript) struct Placed {
    equation: Arc<Equation>,
    rect: egui::Rect,
}

pub(in crate::window::transcript) fn place(
    galley: &egui::Galley,
    map: &SourceMap,
) -> Arc<[Placed]> {
    if !galley.job.text.contains(MATH_OBJECT) {
        return Arc::default();
    }
    let mut objects = map
        .entries
        .iter()
        .filter_map(|entry| Some((entry.display.start, entry.equation.as_ref()?)))
        .peekable();
    let mut byte = 0;
    let mut placed = Vec::new();
    for row in &galley.rows {
        for glyph in &row.glyphs {
            let Some(&(start, equation)) = objects.peek() else {
                return placed.into();
            };
            if start == byte {
                let width = (glyph.advance_width - 2.0 * PAD).max(1.0);
                let scale = width / f32::from(equation.width);
                let center = egui::pos2(
                    row.pos.x + glyph.pos.x + glyph.advance_width * 0.5,
                    row.rect().center().y + equation.offset(scale),
                );
                let size = egui::vec2(width, f32::from(equation.height) * scale);
                placed.push(Placed {
                    equation: Arc::clone(equation),
                    rect: egui::Rect::from_center_size(center, size),
                });
                objects.next();
            }
            byte += glyph.chr.len_utf8();
        }
        byte += usize::from(row.ends_with_newline);
    }
    placed.into()
}

// Only upload visible equations. Weak owners prevent a cached texture from
// retaining an evicted history or matching a subsequently reused address.
#[derive(Clone, Default)]
struct Textures {
    entries: VecDeque<(Weak<Equation>, egui::TextureHandle)>,
    pixels: usize,
}

fn texture(ctx: &egui::Context, eq: &Arc<Equation>) -> egui::TextureHandle {
    let id = egui::Id::unique("transcript-equations");
    let owner = Arc::downgrade(eq);
    if let Some(handle) = ctx.data_mut(|data| {
        let cache = data.get_temp_mut_or_default::<Textures>(id);
        let index = cache
            .entries
            .iter()
            .position(|(key, _)| key.ptr_eq(&owner))?;
        let entry = cache.entries.remove(index)?;
        let handle = entry.1.clone();
        cache.entries.push_back(entry);
        Some(handle)
    }) {
        return handle;
    }
    let size = [usize::from(eq.width), usize::from(eq.height)];
    let pixels = eq
        .alpha
        .iter()
        .copied()
        .map(egui::Color32::from_white_alpha)
        .collect();
    let image = egui::ColorImage::new(size, pixels);
    let handle = ctx.load_texture("equation", image, egui::TextureOptions::LINEAR);
    ctx.data_mut(|data| {
        let cache = data.get_temp_mut_or_default::<Textures>(id);
        while cache.entries.len() >= 128 || cache.pixels + eq.alpha.len() > 4 * 1024 * 1024 {
            let Some((_, old)) = cache.entries.pop_front() else {
                break;
            };
            cache.pixels -= old.resolution().into_iter().product::<usize>();
        }
        cache.pixels += eq.alpha.len();
        cache.entries.push_back((owner, handle.clone()));
    });
    handle
}

pub(in crate::window::transcript) fn paint(
    ui: &egui::Ui,
    response: &egui::Response,
    equations: &[Placed],
) {
    let uv = egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1.0, 1.0));
    for item in equations {
        let rect = item.rect.translate(response.rect.min.to_vec2());
        if ui.is_rect_visible(rect) {
            let handle = texture(ui.ctx(), &item.equation);
            ui.painter()
                .image(handle.id(), rect, uv, ui.visuals().text_color());
            if response.hover_pos().is_some_and(|pos| rect.contains(pos)) {
                response
                    .clone()
                    .on_hover_text(item.equation.source.as_ref());
            }
        }
    }
}

pub(in crate::window::transcript) fn copy_text(text: &str, map: &SourceMap) -> String {
    let mut output = String::with_capacity(text.len());
    let mut start = 0;
    for entry in &map.entries {
        if let Some(eq) = &entry.equation {
            output.push_str(&text[start..entry.display.start]);
            output.push_str(&eq.source);
            start = entry.display.end;
        }
    }
    output.push_str(&text[start..]);
    output
}

#[cfg(test)]
mod tests {
    use super::super::{layout_job, parse_layout, search};
    use super::*;
    use egui_kittest::Harness;

    #[test]
    fn latex_inline_wrap_display_reflow_and_source_recovery() {
        let source = "A $x^2$ and more.\n\n$$\\frac{a+b}{c}$$";
        let parsed = parse_layout(source);
        let mut harness = Harness::builder()
            .with_context_setup(crate::window::configure_test_context)
            .with_size([600.0, 640.0])
            .build_ui(|ui| {
                for (width, size) in [(420.0, 16.0), (120.0, 24.0)] {
                    let layout = layout_job(
                        source,
                        true,
                        width,
                        size,
                        ui.visuals(),
                        &[],
                        Some((&parsed, source.len())),
                    );
                    assert_eq!(copy_text(&layout.job.text, &layout.source_map), source);
                    let body = ui.fonts_mut(|fonts| fonts.layout_job(layout.job));
                    let placed = place(&body, &layout.source_map);
                    assert_eq!(placed.len(), 2);
                    let inline = &placed[0];
                    let display = &placed[1];
                    assert!(!inline.equation.display && display.equation.display);
                    assert!(inline.rect.width() > size * 0.5);
                    assert!(display.rect.height() > size);
                    assert!(inline.rect.bottom() < display.rect.top());
                    assert!((display.rect.center().x - width * 0.5).abs() < 1.5);
                    assert!(
                        placed
                            .iter()
                            .all(|p| p.rect.left() >= 0.0 && p.rect.right() <= width)
                    );
                    let response = ui.add(egui::Label::new(body).selectable(true));
                    paint(ui, &response, &placed);
                    assert_eq!(
                        texture(ui.ctx(), &inline.equation).id(),
                        texture(ui.ctx(), &inline.equation).id()
                    );
                }
                for (structured, matches) in [
                    (false, vec![]),
                    (
                        true,
                        vec![search::Match {
                            message: 0,
                            range: 3..4,
                        }],
                    ),
                    (
                        true,
                        vec![search::Match {
                            message: 0,
                            range: 2..7,
                        }],
                    ),
                ] {
                    let raw = layout_job(
                        source,
                        structured,
                        420.0,
                        16.0,
                        ui.visuals(),
                        &matches,
                        Some((&parsed, source.len())),
                    );
                    assert_eq!(raw.job.text, source);
                }
            });
        harness.step();
    }
}
