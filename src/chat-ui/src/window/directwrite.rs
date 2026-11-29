//! Native Windows DirectWrite, Direct2D color emoji, and ClearType GPU rendering.

mod dwrite;
mod emoji;
mod gpu;

use super::{appearance, egui};
use dwrite::{
    ClusterShape, DirectWriteEngine, FontSlot, ShapedRun, SubpixelBin, f32_to_i32_saturating,
    quantize_q8,
};
use eframe::{
    egui::{Color32, Pos2, Rect, Shape, epaint},
    egui_wgpu,
};
use gpu::{DirectWriteGpuResources, DirectWritePaintCallback, GlyphDrawRequest};
use raw_window_handle::{HasWindowHandle as _, RawWindowHandle};
use std::{
    collections::HashMap,
    ops::Range,
    sync::{Arc, Mutex, Weak},
};

pub(super) fn emoji_rasterizer() -> epaint::text::GlyphRasterizer {
    emoji::rasterizer()
}

/// Enables [`wgpu::Features::DUAL_SOURCE_BLENDING`] when the chosen adapter supports it,
/// while preserving upstream `WGPU_BACKEND`, limits, and adapter selection.
pub(super) fn configure_wgpu(wgpu_options: &mut egui_wgpu::WgpuConfiguration) {
    if let egui_wgpu::WgpuSetup::CreateNew(create_new) = &mut wgpu_options.wgpu_setup {
        let prev_descriptor = Arc::clone(&create_new.device_descriptor);
        create_new.device_descriptor = Arc::new(move |adapter| {
            let mut desc = prev_descriptor(adapter);
            if adapter
                .features()
                .contains(wgpu::Features::DUAL_SOURCE_BLENDING)
            {
                desc.required_features |= wgpu::Features::DUAL_SOURCE_BLENDING;
            }
            desc
        });
    }
}

/// Installs DirectWrite GPU resources and the per-frame text rewrite plugin.
pub(super) fn install(cc: &eframe::CreationContext<'_>) {
    let Some(render_state) = cc.wgpu_render_state.as_ref() else {
        return;
    };
    let hwnd = cc
        .window_handle()
        .ok()
        .and_then(|handle| match handle.as_raw() {
            RawWindowHandle::Win32(win32) => Some(win32.hwnd.get()),
            _ => None,
        });
    let Some(engine) = DirectWriteEngine::new(hwnd) else {
        return;
    };
    let engine = Arc::new(Mutex::new(engine));
    let resources = DirectWriteGpuResources::new(
        &render_state.device,
        &render_state.queue,
        render_state.target_format,
        1,
        None,
        engine,
        hwnd,
    );
    let plugin_engine = Arc::clone(resources.engine());
    render_state
        .renderer
        .write()
        .callback_resources
        .insert(resources);
    cc.egui_ctx
        .add_plugin(DirectWriteTextPlugin::new(plugin_engine));
}

const MAX_GALLEY_INDEX_ENTRIES: usize = 128;

#[derive(Default)]
struct GalleyRowIndexCache {
    entries: HashMap<usize, (u64, Weak<epaint::Galley>, Box<[usize]>)>,
    tick: u64,
}

impl GalleyRowIndexCache {
    fn row_byte_starts(&mut self, galley: &Arc<epaint::Galley>) -> &[usize] {
        let key = Arc::as_ptr(galley).addr();
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        let hit = self.entries.get_mut(&key).is_some_and(|(used, weak, _)| {
            let alive = weak
                .upgrade()
                .is_some_and(|strong| Arc::ptr_eq(&strong, galley));
            if alive {
                *used = tick;
            }
            alive
        });
        if !hit {
            if self.entries.len() >= MAX_GALLEY_INDEX_ENTRIES {
                self.entries
                    .retain(|_, (_, weak, _)| weak.strong_count() > 0);
                if self.entries.len() >= MAX_GALLEY_INDEX_ENTRIES {
                    let cutoff = self
                        .tick
                        .saturating_sub(u64::try_from(MAX_GALLEY_INDEX_ENTRIES / 2).unwrap_or(64));
                    self.entries.retain(|_, (used, _, _)| *used >= cutoff);
                    if self.entries.len() >= MAX_GALLEY_INDEX_ENTRIES {
                        self.entries.clear();
                    }
                }
            }
            let mut starts = Vec::with_capacity(galley.rows.len());
            let mut byte_offset = 0_usize;
            for placed_row in &galley.rows {
                starts.push(byte_offset);
                for glyph in &placed_row.glyphs {
                    byte_offset = byte_offset.saturating_add(glyph.chr.len_utf8());
                }
                if placed_row.ends_with_newline {
                    byte_offset = byte_offset.saturating_add(1);
                }
            }
            self.entries.insert(
                key,
                (tick, Arc::downgrade(galley), starts.into_boxed_slice()),
            );
        }
        self.entries
            .get(&key)
            .map_or(&[], |(_, _, starts)| starts.as_ref())
    }
}

#[derive(Default)]
struct RewriteScratch {
    row_section_indices: Vec<usize>,
    retained_glyph_vertices: Vec<bool>,
    glyph_colors: Vec<Color32>,
    run_text: String,
    byte_to_glyph: Vec<(usize, usize)>,
    bg_remap: Vec<Option<u32>>,
    fg_remap: Vec<Option<u32>>,
    galley_row_index: GalleyRowIndexCache,
}

struct DirectWriteTextPlugin {
    engine: Arc<Mutex<DirectWriteEngine>>,
    frame_id: u64,
    next_batch_id: u32,
    scratch: RewriteScratch,
}

impl DirectWriteTextPlugin {
    fn new(engine: Arc<Mutex<DirectWriteEngine>>) -> Self {
        Self {
            engine,
            frame_id: 0,
            next_batch_id: 0,
            scratch: RewriteScratch::default(),
        }
    }
}

impl egui::Plugin for DirectWriteTextPlugin {
    fn debug_name(&self) -> &'static str {
        "DirectWriteTextPlugin"
    }

    fn on_end_pass(&mut self, ui: &mut egui::Ui) {
        self.frame_id = self.frame_id.wrapping_add(1);
        self.next_batch_id = 0;

        let ctx = ui.ctx();
        let ppp = ctx.pixels_per_point();
        let font_tex_size = ctx.fonts(|fonts| fonts.font_image_size());
        let is_high_contrast = appearance::is_high_contrast(&ctx.global_style().visuals);

        let mut layer_ids: Vec<_> = ctx.memory(|mem| mem.layer_ids().collect());
        for extra in [
            egui::LayerId::background(),
            egui::LayerId::new(egui::Order::Foreground, egui::Id::NULL),
            egui::LayerId::debug(),
        ] {
            if !layer_ids.contains(&extra) {
                layer_ids.push(extra);
            }
        }

        let Ok(mut engine) = self.engine.lock() else {
            return;
        };
        let frame_id = self.frame_id;
        let next_batch_id = &mut self.next_batch_id;
        let scratch = &mut self.scratch;

        for layer_id in layer_ids {
            let to_global = ctx.layer_transform_to_global(layer_id).unwrap_or_default();
            if (to_global.scaling - 1.0).abs() > 1e-4 {
                continue;
            }
            let translation = to_global.translation;
            ctx.graphics_mut(|layers| {
                let Some(paint_list) = layers.get_mut(layer_id) else {
                    return;
                };
                let count = paint_list.next_idx().0;
                for idx in 0..count {
                    paint_list.mutate_shape(egui::layers::ShapeIdx(idx), |clipped| {
                        rewrite_shape_recursive(
                            &mut clipped.shape,
                            clipped.clip_rect,
                            ppp,
                            translation,
                            font_tex_size,
                            is_high_contrast,
                            frame_id,
                            next_batch_id,
                            scratch,
                            &mut engine,
                        );
                    });
                }
            });
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Recursive rewrite forwards immutable frame context cleanly without extra allocation."
)]
fn rewrite_shape_recursive(
    shape: &mut Shape,
    clip_rect: Rect,
    ppp: f32,
    layer_translation: egui::Vec2,
    font_tex_size: [usize; 2],
    is_high_contrast: bool,
    frame_id: u64,
    next_batch_id: &mut u32,
    scratch: &mut RewriteScratch,
    engine: &mut DirectWriteEngine,
) {
    match shape {
        Shape::Text(text_shape) => {
            if let Some(replacement) = rewrite_text_shape(
                text_shape,
                clip_rect,
                ppp,
                layer_translation,
                font_tex_size,
                is_high_contrast,
                frame_id,
                next_batch_id,
                scratch,
                |slot, text, em_size_px, weight, opsz, synthetic_oblique| {
                    engine.shape_run(slot, text, em_size_px, weight, opsz, synthetic_oblique)
                },
            ) {
                *shape = replacement;
            }
        }
        Shape::Vec(shapes) => {
            for inner in shapes {
                rewrite_shape_recursive(
                    inner,
                    clip_rect,
                    ppp,
                    layer_translation,
                    font_tex_size,
                    is_high_contrast,
                    frame_id,
                    next_batch_id,
                    scratch,
                    engine,
                );
            }
        }
        _ => {}
    }
}

struct RewrittenTextOutput {
    bg_mesh: epaint::Mesh,
    callback_rect: Rect,
    callback: DirectWritePaintCallback,
    fg_mesh: epaint::Mesh,
    underlines: Vec<Shape>,
}

#[allow(
    clippy::too_many_arguments,
    reason = "Pure rewrite helper isolates shape transformation from GPU resource locking."
)]
fn rewrite_text_shape(
    text_shape: &epaint::TextShape,
    clip_rect: Rect,
    ppp: f32,
    layer_translation: egui::Vec2,
    font_tex_size: [usize; 2],
    is_high_contrast: bool,
    frame_id: u64,
    next_batch_id: &mut u32,
    scratch: &mut RewriteScratch,
    shape_fn: impl FnMut(FontSlot, &str, f32, f32, f32, bool) -> Arc<ShapedRun>,
) -> Option<Shape> {
    let batch_id = *next_batch_id;
    let rewritten = build_rewritten_text(
        text_shape,
        clip_rect,
        ppp,
        layer_translation,
        font_tex_size,
        is_high_contrast,
        frame_id,
        batch_id,
        scratch,
        shape_fn,
    )?;
    *next_batch_id = batch_id.wrapping_add(1);

    let mut out = Vec::with_capacity(3 + rewritten.underlines.len());
    if !rewritten.bg_mesh.is_empty() {
        out.push(Shape::mesh(rewritten.bg_mesh));
    }
    out.push(Shape::Callback(egui_wgpu::Callback::new_paint_callback(
        rewritten.callback_rect,
        rewritten.callback,
    )));
    if !rewritten.fg_mesh.is_empty() {
        out.push(Shape::mesh(rewritten.fg_mesh));
    }
    out.extend(rewritten.underlines);
    Some(Shape::Vec(out))
}

#[allow(
    clippy::too_many_arguments,
    reason = "Pure text decomposition helper captures all immutable frame inputs cleanly."
)]
fn build_rewritten_text(
    text_shape: &epaint::TextShape,
    clip_rect: Rect,
    ppp: f32,
    layer_translation: egui::Vec2,
    font_tex_size: [usize; 2],
    is_high_contrast: bool,
    frame_id: u64,
    batch_id: u32,
    scratch: &mut RewriteScratch,
    mut shape_fn: impl FnMut(FontSlot, &str, f32, f32, f32, bool) -> Arc<ShapedRun>,
) -> Option<RewrittenTextOutput> {
    let galley = &text_shape.galley;
    if text_shape.angle != 0.0
        || galley.rows.is_empty()
        || galley.job.sections.is_empty()
        || font_tex_size[0] == 0
        || font_tex_size[1] == 0
    {
        return None;
    }

    let bounds = text_shape.visual_bounding_rect();
    if !bounds.intersect(clip_rect).is_positive() {
        return None;
    }
    let callback_rect = bounds.expand(2.0).intersect(clip_rect);
    if !callback_rect.is_positive() {
        return None;
    }

    let galley_pos = galley_round_pos(text_shape.pos, ppp);
    let tex_w = usize_to_f32(font_tex_size[0].max(1));
    let tex_h = usize_to_f32(font_tex_size[1].max(1));
    let uv_normalizer = egui::vec2(1.0 / tex_w, 1.0 / tex_h);
    let font_set = appearance::loaded_font_set();

    let mut requests: Vec<GlyphDrawRequest> = Vec::new();
    let mut bg_mesh = epaint::Mesh::default();
    let mut fg_mesh = epaint::Mesh::default();
    let mut underlines: Vec<Shape> = Vec::new();

    let sections = &galley.job.sections;
    let single_section = sections.len() == 1;
    let min_row_y = clip_rect.min.y - galley_pos.y - 32.0;
    let (start_row, mut byte_offset, mut section_cursor) = if single_section {
        let start = galley
            .rows
            .partition_point(|row| row.pos.y + row.row.size.y < min_row_y);
        (start, 0_usize, 0_usize)
    } else if galley.rows.len() >= 32 {
        let starts = scratch.galley_row_index.row_byte_starts(galley);
        let start = galley
            .rows
            .partition_point(|row| row.pos.y + row.row.size.y < min_row_y);
        let byte_start = starts.get(start).copied().unwrap_or(0);
        let sec_start = sections
            .partition_point(|section| usize::from(section.byte_range.end) <= byte_start)
            .min(sections.len() - 1);
        (start, byte_start, sec_start)
    } else {
        (0_usize, 0_usize, 0_usize)
    };

    for placed_row in &galley.rows[start_row..] {
        let final_row_pos = galley_pos + placed_row.pos.to_vec2();
        if final_row_pos.y > clip_rect.max.y + 64.0 {
            break;
        }
        let row_rect = placed_row
            .visuals
            .mesh_bounds
            .translate(final_row_pos.to_vec2());
        if placed_row.visuals.mesh.is_empty() || !clip_rect.intersects(row_rect) {
            if !single_section {
                for glyph in &placed_row.glyphs {
                    byte_offset = byte_offset.saturating_add(glyph.chr.len_utf8());
                }
                if placed_row.ends_with_newline {
                    byte_offset = byte_offset.saturating_add(1);
                }
            }
            continue;
        }

        scratch.row_section_indices.clear();
        if single_section {
            scratch
                .row_section_indices
                .resize(placed_row.glyphs.len(), 0);
        } else {
            scratch.row_section_indices.reserve(placed_row.glyphs.len());
            for glyph in &placed_row.glyphs {
                while section_cursor + 1 < sections.len()
                    && byte_offset >= usize::from(sections[section_cursor].byte_range.end)
                {
                    section_cursor += 1;
                }
                scratch.row_section_indices.push(section_cursor);
                byte_offset = byte_offset.saturating_add(glyph.chr.len_utf8());
            }
            if placed_row.ends_with_newline {
                byte_offset = byte_offset.saturating_add(1);
            }
        }

        let mesh = &placed_row.visuals.mesh;
        let glyph_range = placed_row.visuals.glyph_vertex_range.clone();
        scratch.retained_glyph_vertices.clear();
        scratch
            .retained_glyph_vertices
            .resize(glyph_range.len(), false);
        let mut any_retained = false;

        // Resolve effective per-glyph colors (matching epaint's selection, placeholder,
        // override_text_color, and opacity_factor rules).
        scratch.glyph_colors.clear();
        scratch.glyph_colors.extend(
            placed_row
                .glyphs
                .iter()
                .zip(scratch.row_section_indices.iter().copied())
                .map(|(glyph, sec_idx)| {
                    resolve_glyph_color(glyph, sections[sec_idx].format.color, mesh, text_shape)
                }),
        );

        // Walk homogeneous runs within the row (same section, non-color, same baseline Y).
        let glyphs = &placed_row.glyphs;
        let mut idx = 0_usize;
        while idx < glyphs.len() {
            let g0 = &glyphs[idx];
            if g0.is_color {
                any_retained |= mark_glyph_vertices_retained(
                    g0,
                    glyphs.get(idx + 1),
                    &glyph_range,
                    &mut scratch.retained_glyph_vertices,
                );
                idx += 1;
                continue;
            }

            let sec_idx = scratch.row_section_indices[idx];
            let baseline_y = g0.pos.y;
            let mut end = idx + 1;
            while end < glyphs.len()
                && !glyphs[end].is_color
                && scratch.row_section_indices[end] == sec_idx
                && (glyphs[end].pos.y - baseline_y).abs() <= 1e-3
            {
                end += 1;
            }

            any_retained |= process_homogeneous_run(
                &sections[sec_idx].format,
                font_set,
                ppp,
                layer_translation,
                final_row_pos,
                glyphs,
                &scratch.glyph_colors,
                idx..end,
                &glyph_range,
                &mut scratch.retained_glyph_vertices,
                &mut scratch.run_text,
                &mut scratch.byte_to_glyph,
                &mut requests,
                &mut shape_fn,
            );
            idx = end;
        }

        if any_retained || mesh.vertices.len() != glyph_range.len() {
            split_row_mesh_into_bg_fg(
                placed_row,
                final_row_pos,
                uv_normalizer,
                text_shape,
                &scratch.retained_glyph_vertices,
                &mut scratch.bg_remap,
                &mut scratch.fg_remap,
                &mut bg_mesh,
                &mut fg_mesh,
            );
        }

        if text_shape.underline != epaint::Stroke::NONE {
            underlines.push(Shape::line_segment(
                [row_rect.left_bottom(), row_rect.right_bottom()],
                text_shape.underline,
            ));
        }
    }

    if requests.is_empty() {
        return None;
    }

    Some(RewrittenTextOutput {
        bg_mesh,
        callback_rect,
        callback: DirectWritePaintCallback {
            frame_id,
            batch_id,
            is_high_contrast,
            glyphs: Arc::from(requests),
        },
        fg_mesh,
        underlines,
    })
}

#[allow(
    clippy::too_many_arguments,
    reason = "Shapes a single homogeneous run and populates DirectWrite draw requests or retention mask."
)]
fn process_homogeneous_run(
    format: &epaint::text::TextFormat,
    font_set: &appearance::LoadedFontSet,
    ppp: f32,
    layer_translation: egui::Vec2,
    final_row_pos: Pos2,
    row_glyphs: &[epaint::text::Glyph],
    glyph_colors: &[Color32],
    run_range: Range<usize>,
    glyph_vertex_range: &Range<usize>,
    retained_glyph_vertices: &mut [bool],
    run_text: &mut String,
    byte_to_glyph: &mut Vec<(usize, usize)>,
    requests: &mut Vec<GlyphDrawRequest>,
    shape_fn: &mut impl FnMut(FontSlot, &str, f32, f32, f32, bool) -> Arc<ShapedRun>,
) -> bool {
    let run_count = run_range.len();
    run_text.clear();
    run_text.reserve(run_count * 2);
    byte_to_glyph.clear();
    byte_to_glyph.reserve(run_count);

    for g in &row_glyphs[run_range.clone()] {
        let b0 = run_text.len();
        run_text.push(g.chr);
        let b1 = run_text.len();
        byte_to_glyph.push((b0, b1));
    }

    let (slot, tweak_scale, default_weight, face_is_italic) =
        resolve_font_slot(&format.font_id.family, font_set);
    let em_size_px = (format.font_id.size * tweak_scale * ppp).max(1.0);
    let opsz = format.font_id.size.clamp(8.0, 36.0);
    let synthetic_oblique = format.italics && !face_is_italic;

    let shaped = shape_fn(
        slot,
        run_text,
        em_size_px,
        default_weight,
        opsz,
        synthetic_oblique,
    );

    let mut any_retained = false;
    for cluster in shaped.clusters.iter() {
        let Some((rel_start, rel_end)) =
            map_bytes_to_run_glyphs(byte_to_glyph, cluster.byte_start, cluster.byte_end)
        else {
            continue;
        };
        let g_start = run_range.start + rel_start;
        let g_end = run_range.start + rel_end;

        let uniform_color =
            cluster_uniform_color(&row_glyphs[g_start..g_end], &glyph_colors[g_start..g_end]);
        match (cluster.shape, uniform_color) {
            (
                ClusterShape::Glyphs {
                    face_id,
                    em_size_px: shaped_em,
                    glyph_start,
                    glyph_end,
                },
                Some(color),
            ) => {
                let cluster_slice = run_text
                    .get(cluster.byte_start..cluster.byte_end)
                    .unwrap_or("");
                if cluster_slice.chars().all(char::is_whitespace) {
                    continue;
                }
                let anchor = &row_glyphs[g_start];
                let mut cursor_x_px = (layer_translation.x + final_row_pos.x + anchor.pos.x) * ppp;
                let baseline_y_px = (layer_translation.y + final_row_pos.y + anchor.pos.y) * ppp;
                let em_size_q8 = quantize_q8(shaped_em);

                for item in shaped.cluster_glyphs(glyph_start, glyph_end) {
                    let (x_int_px, bin) = SubpixelBin::from_pos(cursor_x_px + item.x_offset_px);
                    let y_int_px =
                        f32_to_i32_saturating((baseline_y_px - item.y_offset_px).round());
                    requests.push(GlyphDrawRequest {
                        face_id,
                        glyph_id: item.glyph_id,
                        em_size_q8,
                        bin,
                        x_int_px,
                        y_int_px,
                        color,
                    });
                    cursor_x_px += item.advance_px;
                }
            }
            _ => {
                for gi in g_start..g_end {
                    any_retained |= mark_glyph_vertices_retained(
                        &row_glyphs[gi],
                        row_glyphs.get(gi + 1),
                        glyph_vertex_range,
                        retained_glyph_vertices,
                    );
                }
            }
        }
    }
    any_retained
}

fn resolve_font_slot(
    family: &egui::FontFamily,
    font_set: &appearance::LoadedFontSet,
) -> (FontSlot, f32, f32, bool) {
    let (slot, face) = match family {
        egui::FontFamily::Monospace => (FontSlot::Monospace, font_set.monospace.as_ref()),
        egui::FontFamily::Name(name) if name.as_ref() == appearance::fonts::SEMIBOLD_FAMILY => {
            (FontSlot::Semibold, font_set.semibold.as_ref())
        }
        egui::FontFamily::Name(name) if name.as_ref() == appearance::fonts::STRONG_FAMILY => {
            (FontSlot::Strong, font_set.strong.as_ref())
        }
        egui::FontFamily::Name(name) if name.as_ref() == appearance::fonts::ITALIC_FAMILY => {
            (FontSlot::Italic, font_set.italic.as_ref())
        }
        egui::FontFamily::Name(name)
            if name.as_ref() == appearance::fonts::STRONG_ITALIC_FAMILY =>
        {
            (FontSlot::StrongItalic, font_set.strong_italic.as_ref())
        }
        egui::FontFamily::Name(name) if name.as_ref() == appearance::fonts::CODE_BLOCK_FAMILY => {
            (FontSlot::CodeBlock, font_set.code_block.as_ref())
        }
        egui::FontFamily::Name(name) if name.as_ref() == appearance::fonts::CODE_ITALIC_FAMILY => {
            (FontSlot::CodeItalic, font_set.code_italic.as_ref())
        }
        egui::FontFamily::Proportional | egui::FontFamily::Name(_) => {
            (FontSlot::Proportional, font_set.reading.as_ref())
        }
    };
    let default_weight = match slot {
        FontSlot::Semibold => 600.0,
        FontSlot::Strong | FontSlot::StrongItalic => 650.0,
        _ => 400.0,
    };
    match face {
        Some(spec) => (slot, spec.tweak_scale, spec.default_weight, spec.italic),
        None => (
            slot,
            1.0,
            default_weight,
            matches!(
                slot,
                FontSlot::Italic | FontSlot::StrongItalic | FontSlot::CodeItalic
            ),
        ),
    }
}

fn resolve_glyph_color(
    glyph: &epaint::text::Glyph,
    section_color: Color32,
    mesh: &epaint::Mesh,
    text_shape: &epaint::TextShape,
) -> Color32 {
    let mut color = if !glyph.uv_rect.is_nothing() {
        mesh.vertices
            .get(usize::try_from(glyph.first_vertex).unwrap_or(usize::MAX))
            .map_or(section_color, |v| v.color)
    } else {
        section_color
    };

    if let Some(override_color) = text_shape.override_text_color {
        color = override_color;
    } else if color == Color32::PLACEHOLDER {
        color = text_shape.fallback_color;
    }

    if text_shape.opacity_factor < 1.0 {
        color = color.gamma_multiply(text_shape.opacity_factor);
    }
    color
}

fn cluster_uniform_color(glyphs: &[epaint::text::Glyph], colors: &[Color32]) -> Option<Color32> {
    let mut chosen: Option<Color32> = None;
    for (g, &c) in glyphs.iter().zip(colors.iter()) {
        if g.uv_rect.is_nothing() {
            continue;
        }
        match chosen {
            None => chosen = Some(c),
            Some(prev) if prev == c => {}
            Some(_) => return None,
        }
    }
    Some(chosen.unwrap_or_else(|| colors.first().copied().unwrap_or(Color32::TRANSPARENT)))
}

fn map_bytes_to_run_glyphs(
    byte_to_glyph: &[(usize, usize)],
    byte_start: usize,
    byte_end: usize,
) -> Option<(usize, usize)> {
    let start_idx = byte_to_glyph.partition_point(|&(_, b1)| b1 <= byte_start);
    let end_idx = byte_to_glyph.partition_point(|&(b0, _)| b0 < byte_end);
    (start_idx < end_idx && start_idx < byte_to_glyph.len()).then_some((start_idx, end_idx))
}

fn mark_glyph_vertices_retained(
    glyph: &epaint::text::Glyph,
    next_glyph: Option<&epaint::text::Glyph>,
    glyph_range: &Range<usize>,
    retained: &mut [bool],
) -> bool {
    let v_start = usize::try_from(glyph.first_vertex).unwrap_or(glyph_range.end);
    let v_end = next_glyph.map_or(glyph_range.end, |next| {
        usize::try_from(next.first_vertex).unwrap_or(glyph_range.end)
    });
    let mut marked = false;
    for vi in v_start.max(glyph_range.start)..v_end.min(glyph_range.end) {
        if let Some(flag) = retained.get_mut(vi - glyph_range.start) {
            *flag = true;
            marked = true;
        }
    }
    marked
}

#[allow(
    clippy::too_many_arguments,
    reason = "Mesh splitter reuses scratch remap buffers across rows to avoid per-row allocations."
)]
fn split_row_mesh_into_bg_fg(
    placed_row: &epaint::text::PlacedRow,
    final_row_pos: Pos2,
    uv_normalizer: egui::Vec2,
    text_shape: &epaint::TextShape,
    retained_glyph_vertices: &[bool],
    bg_remap: &mut Vec<Option<u32>>,
    fg_remap: &mut Vec<Option<u32>>,
    bg_mesh: &mut epaint::Mesh,
    fg_mesh: &mut epaint::Mesh,
) {
    let src = &placed_row.visuals.mesh;
    let glyph_range = &placed_row.visuals.glyph_vertex_range;
    let row_has_color = placed_row.glyphs.iter().any(|g| g.is_color);

    bg_remap.clear();
    bg_remap.resize(src.vertices.len(), None);
    fg_remap.clear();
    fg_remap.resize(src.vertices.len(), None);
    let mut seen_glyph_tri = false;

    for tri in src.indices.chunks_exact(3) {
        let [i0, i1, i2] = [tri[0], tri[1], tri[2]];
        let i0_usize = usize::try_from(i0).unwrap_or(usize::MAX);
        if glyph_range.contains(&i0_usize) {
            seen_glyph_tri = true;
            let rel = i0_usize - glyph_range.start;
            if retained_glyph_vertices.get(rel).copied().unwrap_or(false) {
                push_remapped_triangle(
                    fg_mesh,
                    fg_remap,
                    src,
                    placed_row,
                    row_has_color,
                    [i0, i1, i2],
                    final_row_pos,
                    uv_normalizer,
                    text_shape,
                );
            }
        } else if !seen_glyph_tri {
            push_remapped_triangle(
                bg_mesh,
                bg_remap,
                src,
                placed_row,
                row_has_color,
                [i0, i1, i2],
                final_row_pos,
                uv_normalizer,
                text_shape,
            );
        } else {
            push_remapped_triangle(
                fg_mesh,
                fg_remap,
                src,
                placed_row,
                row_has_color,
                [i0, i1, i2],
                final_row_pos,
                uv_normalizer,
                text_shape,
            );
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Copies and remaps one triangle while preserving epaint color and UV transformations."
)]
fn push_remapped_triangle(
    dst: &mut epaint::Mesh,
    remap: &mut [Option<u32>],
    src: &epaint::Mesh,
    placed_row: &epaint::text::PlacedRow,
    row_has_color: bool,
    tri: [u32; 3],
    final_row_pos: Pos2,
    uv_normalizer: egui::Vec2,
    text_shape: &epaint::TextShape,
) {
    let mut mapped = [0_u32; 3];
    for (slot_out, &src_idx) in mapped.iter_mut().zip(tri.iter()) {
        let src_usize = usize::try_from(src_idx).unwrap_or(usize::MAX);
        let Some(existing_slot) = remap.get_mut(src_usize) else {
            return;
        };
        if let Some(new_idx) = *existing_slot {
            *slot_out = new_idx;
            continue;
        }
        let Some(src_v) = src.vertices.get(src_usize) else {
            return;
        };
        let Ok(next_idx) = u32::try_from(dst.vertices.len()) else {
            return;
        };
        let color = transform_mesh_vertex_color(
            src_v.color,
            src_usize,
            placed_row,
            row_has_color,
            text_shape,
        );
        dst.vertices.push(epaint::Vertex {
            pos: final_row_pos + src_v.pos.to_vec2(),
            uv: (src_v.uv.to_vec2() * uv_normalizer).to_pos2(),
            color,
        });
        *existing_slot = Some(next_idx);
        *slot_out = next_idx;
    }
    dst.indices.extend_from_slice(&mapped);
}

fn transform_mesh_vertex_color(
    mut color: Color32,
    vertex_index: usize,
    placed_row: &epaint::text::PlacedRow,
    row_has_color: bool,
    text_shape: &epaint::TextShape,
) -> Color32 {
    let glyph_range = &placed_row.visuals.glyph_vertex_range;
    if let Some(override_color) = text_shape.override_text_color {
        if glyph_range.contains(&vertex_index) {
            color = override_color;
        }
    } else if color == Color32::PLACEHOLDER {
        color = text_shape.fallback_color;
    }

    if row_has_color && glyph_range.contains(&vertex_index) {
        let glyph_idx = placed_row
            .glyphs
            .partition_point(|g| usize::try_from(g.first_vertex).unwrap_or(0) <= vertex_index);
        let is_color_vert = glyph_idx
            .checked_sub(1)
            .and_then(|idx| placed_row.glyphs.get(idx))
            .is_some_and(|g| g.is_color && !g.uv_rect.is_nothing());
        if is_color_vert {
            color = Color32::from_white_alpha(color.a());
        }
    }

    if text_shape.opacity_factor < 1.0 {
        color = color.gamma_multiply(text_shape.opacity_factor);
    }
    color
}

fn galley_round_pos(pos: Pos2, ppp: f32) -> Pos2 {
    if !ppp.is_finite() || ppp <= 0.0 {
        return pos;
    }
    Pos2::new((pos.x * ppp).round() / ppp, (pos.y * ppp).round() / ppp)
}

fn usize_to_f32(value: usize) -> f32 {
    let small = u32::try_from(value).unwrap_or(u32::MAX);
    if let Ok(v16) = u16::try_from(small) {
        return f32::from(v16);
    }
    let hi = u16::try_from((small >> 16) & 0xFFFF).unwrap_or(0);
    let lo = u16::try_from(small & 0xFFFF).unwrap_or(0);
    f32::from(hi) * 65536.0 + f32::from(lo)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::window::directwrite::dwrite::{ShapedCluster, ShapedGlyphItem};
    use egui::{FontId, text::LayoutJob};

    fn fake_shape_clusters(
        _slot: FontSlot,
        text: &str,
        em_size_px: f32,
        _weight: f32,
        _opsz: f32,
        _synthetic_oblique: bool,
    ) -> Arc<ShapedRun> {
        let mut clusters = Vec::new();
        let mut glyphs = Vec::new();
        for (byte_start, ch) in text.char_indices() {
            let shape = if ch == '\u{FFFD}' {
                ClusterShape::FallbackToEpaint
            } else {
                let start = u32::try_from(glyphs.len()).unwrap_or(0);
                glyphs.push(ShapedGlyphItem {
                    glyph_id: u16::try_from(u32::from(ch)).unwrap_or(1),
                    x_offset_px: 0.0,
                    y_offset_px: 0.0,
                    advance_px: em_size_px * 0.5,
                });
                ClusterShape::Glyphs {
                    face_id: 0,
                    em_size_px,
                    glyph_start: start,
                    glyph_end: start + 1,
                }
            };
            clusters.push(ShapedCluster {
                byte_start,
                byte_end: byte_start + ch.len_utf8(),
                is_cjk: false,
                shape,
            });
        }
        Arc::new(ShapedRun {
            clusters: clusters.into_boxed_slice(),
            glyphs: glyphs.into_boxed_slice(),
        })
    }

    fn layout_test_galley(
        ctx: &egui::Context,
        text: &str,
        color: Color32,
        background: Color32,
        strikethrough: epaint::Stroke,
    ) -> Arc<epaint::Galley> {
        let mut job = LayoutJob::default();
        let mut fmt = epaint::text::TextFormat::simple(FontId::proportional(16.0), color);
        fmt.background = background;
        fmt.strikethrough = strikethrough;
        job.append(text, 0.0, fmt);
        ctx.fonts_mut(|fonts| fonts.layout_job(job))
    }

    fn run_test_pass(ctx: &egui::Context) {
        let mut out = ctx.run_ui(egui::RawInput::default(), |_| {});
        out.textures_delta.clear();
    }

    #[test]
    fn rewrites_text_shape_into_directwrite_callback_and_preserves_bg_and_fg() {
        let ctx = egui::Context::default();
        run_test_pass(&ctx);
        let galley = layout_test_galley(
            &ctx,
            "Hello",
            Color32::from_rgb(30, 40, 50),
            Color32::from_rgb(220, 230, 240),
            epaint::Stroke::new(1.0, Color32::RED),
        );
        let mut text_shape = epaint::TextShape::new(Pos2::new(12.0, 24.0), galley, Color32::BLACK);
        text_shape.underline = epaint::Stroke::new(1.0, Color32::BLUE);

        let clip = Rect::from_min_max(Pos2::ZERO, Pos2::new(800.0, 600.0));
        let mut scratch = RewriteScratch::default();
        let out = build_rewritten_text(
            &text_shape,
            clip,
            2.0,
            egui::Vec2::ZERO,
            [1024, 512],
            false,
            7,
            3,
            &mut scratch,
            fake_shape_clusters,
        );
        let Some(out) = out else {
            assert!(out.is_some(), "Expected rewritten text output");
            return;
        };
        assert_eq!(out.callback.frame_id, 7);
        assert_eq!(out.callback.batch_id, 3);
        assert!(!out.callback.is_high_contrast);
        assert_eq!(out.callback.glyphs.len(), 5);
        assert!(
            out.callback
                .glyphs
                .iter()
                .all(|g| g.color == Color32::from_rgb(30, 40, 50))
        );
        assert!(
            !out.bg_mesh.is_empty(),
            "Expected background rect in bg_mesh"
        );
        assert!(!out.fg_mesh.is_empty(), "Expected strikethrough in fg_mesh");
        assert_eq!(out.underlines.len(), 1);
    }

    #[test]
    fn preserves_label_selection_quad_and_selected_glyph_colors() {
        let ctx = egui::Context::default();
        run_test_pass(&ctx);
        let mut galley = layout_test_galley(
            &ctx,
            "Select",
            Color32::PLACEHOLDER,
            Color32::TRANSPARENT,
            epaint::Stroke::NONE,
        );
        let galley_mut = Arc::make_mut(&mut galley);
        let row_mut = &mut galley_mut.rows[0].row;
        let row_mut = Arc::make_mut(row_mut);

        // Simulate `LabelSelectionState::paint_text_selection`: recolor first 2 glyphs
        // and splice a 6-index selection rect at `glyph_index_start`.
        let sel_fg = Color32::WHITE;
        let sel_bg = Color32::from_rgb(46, 102, 58);
        let g2_first = usize::try_from(row_mut.glyphs[2].first_vertex).unwrap_or(0);
        let g0_first = usize::try_from(row_mut.glyphs[0].first_vertex).unwrap_or(0);
        for v in &mut row_mut.visuals.mesh.vertices[g0_first..g2_first] {
            v.color = sel_fg;
        }
        let g_start = row_mut.visuals.glyph_index_start;
        let before = row_mut.visuals.mesh.indices.len();
        row_mut.visuals.mesh.add_colored_rect(
            Rect::from_min_max(Pos2::ZERO, Pos2::new(20.0, 16.0)),
            sel_bg,
        );
        let inserted = [
            row_mut.visuals.mesh.indices[before],
            row_mut.visuals.mesh.indices[before + 1],
            row_mut.visuals.mesh.indices[before + 2],
            row_mut.visuals.mesh.indices[before + 3],
            row_mut.visuals.mesh.indices[before + 4],
            row_mut.visuals.mesh.indices[before + 5],
        ];
        for i in (g_start..before).rev() {
            row_mut.visuals.mesh.indices.swap(i, i + 6);
        }
        row_mut.visuals.mesh.indices[g_start..g_start + 6].copy_from_slice(&inserted);

        let fallback = Color32::from_rgb(20, 30, 25);
        let text_shape = epaint::TextShape::new(Pos2::new(10.0, 10.0), galley, fallback);
        let clip = Rect::from_min_max(Pos2::ZERO, Pos2::new(500.0, 500.0));
        let mut scratch = RewriteScratch::default();
        let out = build_rewritten_text(
            &text_shape,
            clip,
            1.0,
            egui::Vec2::ZERO,
            [1024, 512],
            false,
            1,
            0,
            &mut scratch,
            fake_shape_clusters,
        );
        let Some(out) = out else {
            assert!(out.is_some());
            return;
        };
        assert_eq!(out.callback.glyphs.len(), 6);
        assert_eq!(out.callback.glyphs[0].color, sel_fg);
        assert_eq!(out.callback.glyphs[1].color, sel_fg);
        assert_eq!(out.callback.glyphs[2].color, fallback);
        assert_eq!(out.bg_mesh.indices.len(), 6);
        assert!(out.fg_mesh.is_empty());
    }

    #[test]
    fn applies_override_text_color_opacity_and_bypasses_rotated_text() {
        let ctx = egui::Context::default();
        run_test_pass(&ctx);
        let galley = layout_test_galley(
            &ctx,
            "Abc",
            Color32::BLACK,
            Color32::TRANSPARENT,
            epaint::Stroke::NONE,
        );
        let override_c = Color32::from_rgb(120, 160, 200);
        let mut text_shape = epaint::TextShape::new(Pos2::ZERO, Arc::clone(&galley), Color32::RED);
        text_shape.override_text_color = Some(override_c);
        text_shape.opacity_factor = 0.5;

        let clip = Rect::from_min_max(Pos2::ZERO, Pos2::new(500.0, 500.0));
        let mut scratch = RewriteScratch::default();
        let out = build_rewritten_text(
            &text_shape,
            clip,
            1.0,
            egui::Vec2::ZERO,
            [1024, 512],
            false,
            1,
            0,
            &mut scratch,
            fake_shape_clusters,
        );
        let Some(out) = out else {
            assert!(out.is_some());
            return;
        };
        assert_eq!(out.callback.glyphs[0].color, override_c.gamma_multiply(0.5));

        let mut rotated = epaint::TextShape::new(Pos2::ZERO, galley, Color32::BLACK);
        rotated.angle = 0.25;
        let mut batch_id = 0_u32;
        assert!(
            rewrite_text_shape(
                &rotated,
                clip,
                1.0,
                egui::Vec2::ZERO,
                [1024, 512],
                false,
                1,
                &mut batch_id,
                &mut scratch,
                fake_shape_clusters,
            )
            .is_none()
        );
    }

    #[test]
    fn keeps_color_and_fallback_glyphs_in_fg_mesh() {
        let ctx = egui::Context::default();
        run_test_pass(&ctx);
        let mut galley = layout_test_galley(
            &ctx,
            "A\u{FFFD}B",
            Color32::from_rgb(10, 20, 30),
            Color32::TRANSPARENT,
            epaint::Stroke::NONE,
        );
        let galley_mut = Arc::make_mut(&mut galley);
        let row_mut = Arc::make_mut(&mut galley_mut.rows[0].row);
        row_mut.glyphs[2].is_color = true;

        let text_shape = epaint::TextShape::new(Pos2::new(5.0, 5.0), galley, Color32::BLACK);
        let clip = Rect::from_min_max(Pos2::ZERO, Pos2::new(500.0, 500.0));
        let mut scratch = RewriteScratch::default();
        let out = build_rewritten_text(
            &text_shape,
            clip,
            1.0,
            egui::Vec2::ZERO,
            [1024, 512],
            false,
            1,
            0,
            &mut scratch,
            fake_shape_clusters,
        );
        let Some(out) = out else {
            assert!(out.is_some());
            return;
        };
        // Only 'A' should be sent to DirectWrite; '\u{FFFD}' fell back and 'B' was marked `is_color`.
        assert_eq!(out.callback.glyphs.len(), 1);
        assert!(
            !out.fg_mesh.is_empty(),
            "Expected fallback and color glyphs retained in fg_mesh"
        );
    }

    #[test]
    fn culls_offscreen_rows_and_skips_mesh_split_for_plain_prose() {
        let ctx = egui::Context::default();
        run_test_pass(&ctx);
        let mut job = LayoutJob::default();
        let plain_fmt =
            epaint::text::TextFormat::simple(FontId::proportional(16.0), Color32::WHITE);
        let accent_fmt =
            epaint::text::TextFormat::simple(FontId::proportional(16.0), Color32::LIGHT_BLUE);
        for row in 0..80 {
            let line = format!("Row{row:02}abcd\n");
            let fmt = if row % 2 == 0 {
                plain_fmt.clone()
            } else {
                accent_fmt.clone()
            };
            job.append(&line, 0.0, fmt);
        }
        let galley = ctx.fonts_mut(|fonts| fonts.layout_job(job));
        assert!(galley.rows.len() >= 80);

        let mid_row = &galley.rows[40];
        let mid_top = mid_row.pos.y;
        let mid_bottom = mid_top + mid_row.row.size.y;
        let clip = Rect::from_min_max(Pos2::new(0.0, mid_top), Pos2::new(500.0, mid_bottom));
        let text_shape = epaint::TextShape::new(Pos2::ZERO, Arc::clone(&galley), Color32::WHITE);
        let mut scratch = RewriteScratch::default();
        let mut shaped_texts = Vec::new();
        let out = build_rewritten_text(
            &text_shape,
            clip,
            1.0,
            egui::Vec2::ZERO,
            [1024, 512],
            false,
            1,
            0,
            &mut scratch,
            |slot, text, em_size_px, weight, opsz, synthetic_oblique| {
                shaped_texts.push(text.to_owned());
                fake_shape_clusters(slot, text, em_size_px, weight, opsz, synthetic_oblique)
            },
        );
        let Some(out) = out else {
            assert!(out.is_some());
            return;
        };
        assert!(shaped_texts.iter().any(|text| text == "Row40abcd"));
        assert!(!shaped_texts.iter().any(|text| text == "Row00abcd"));
        assert!(!shaped_texts.iter().any(|text| text == "Row79abcd"));
        assert!(out.bg_mesh.is_empty());
        assert!(out.fg_mesh.is_empty());
        assert_eq!(out.callback.glyphs.len(), 9);
        assert!(
            out.callback
                .glyphs
                .iter()
                .all(|g| g.color == Color32::WHITE)
        );
    }
}
