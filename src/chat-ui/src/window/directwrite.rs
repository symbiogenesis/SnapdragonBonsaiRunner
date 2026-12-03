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
    borrow::Borrow,
    collections::HashMap,
    ops::Range,
    sync::{Arc, Mutex, Weak},
};

// Painting consumes each run before requesting the next. Fixture shapers can supply owned runs.
trait RunShaper {
    type Run<'a>: Borrow<ShapedRun>
    where
        Self: 'a;

    fn shape(
        &mut self,
        slot: FontSlot,
        text: &str,
        em_size_px: f32,
        weight: f32,
        opsz: f32,
        synthetic_oblique: bool,
    ) -> Self::Run<'_>;
}

impl RunShaper for DirectWriteEngine {
    type Run<'a> = &'a ShapedRun;

    fn shape(
        &mut self,
        slot: FontSlot,
        text: &str,
        em_size_px: f32,
        weight: f32,
        opsz: f32,
        synthetic_oblique: bool,
    ) -> Self::Run<'_> {
        self.shape_run(slot, text, em_size_px, weight, opsz, synthetic_oblique)
    }
}

#[cfg(test)]
impl<F> RunShaper for F
where
    F: FnMut(FontSlot, &str, f32, f32, f32, bool) -> ShapedRun,
{
    type Run<'a>
        = ShapedRun
    where
        Self: 'a;

    fn shape(
        &mut self,
        slot: FontSlot,
        text: &str,
        em_size_px: f32,
        weight: f32,
        opsz: f32,
        synthetic_oblique: bool,
    ) -> Self::Run<'_> {
        self(slot, text, em_size_px, weight, opsz, synthetic_oblique)
    }
}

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
const MAX_GALLEY_LAYOUT_ENTRIES: usize = 256;

fn prune_weak_cache<K, V>(
    entries: &mut HashMap<K, V>,
    max_entries: usize,
    tick: u64,
    mut is_alive: impl FnMut(&V) -> bool,
    mut last_used: impl FnMut(&V) -> u64,
) {
    if entries.len() < max_entries {
        return;
    }
    entries.retain(|_, v| is_alive(v));
    if entries.len() < max_entries {
        return;
    }
    let half = u64::try_from(max_entries / 2).unwrap_or(64);
    let cutoff = tick.saturating_sub(half);
    entries.retain(|_, v| last_used(v) >= cutoff);
    if entries.len() >= max_entries {
        entries.clear();
    }
}

#[derive(Default)]
struct GalleyRowIndexCache {
    entries: HashMap<usize, (u64, Weak<epaint::Galley>, Box<[usize]>)>,
    tick: u64,
}

fn compute_row_byte_starts(galley: &epaint::Galley) -> Box<[usize]> {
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
    starts.into_boxed_slice()
}

impl GalleyRowIndexCache {
    fn row_byte_starts(&mut self, galley: &Arc<epaint::Galley>) -> &[usize] {
        let key = Arc::as_ptr(galley).addr();
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        // Polonius lends a matching or refreshed row index while allowing pruning
        // and insertion on a cold miss.
        if let Some((used, weak, starts)) = self.entries.get_mut(&key) {
            *used = tick;
            if !weak
                .upgrade()
                .is_some_and(|strong| Arc::ptr_eq(&strong, galley))
            {
                *weak = Arc::downgrade(galley);
                *starts = compute_row_byte_starts(galley);
            }
            return starts;
        }

        prune_weak_cache(
            &mut self.entries,
            MAX_GALLEY_INDEX_ENTRIES,
            tick,
            |(_, weak, _)| weak.strong_count() > 0,
            |(used, _, _)| *used,
        );
        let (_, _, starts) = self
            .entries
            .entry(key)
            .insert_entry((
                tick,
                Arc::downgrade(galley),
                compute_row_byte_starts(galley),
            ))
            .into_mut();
        starts
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct GalleyLayoutKey {
    galley_ptr: usize,
    ppp_bits: u32,
    override_color: Option<Color32>,
    fallback_color: Color32,
    opacity_bits: u32,
    is_high_contrast: bool,
}

#[derive(Clone, Copy, Debug)]
struct CachedGlyphPos {
    face_id: u32,
    glyph_id: u16,
    em_size_q8: u16,
    rel_x_px: f32,
    rel_y_px: f32,
    color: Color32,
}

struct CachedRowLayout {
    glyphs: Box<[CachedGlyphPos]>,
    retained_glyph_vertices: Box<[bool]>,
    needs_mesh_split: bool,
}

struct CachedGalleyLayout {
    rows: Box<[Option<CachedRowLayout>]>,
}

struct GalleyLayoutEntry {
    last_used_tick: u64,
    galley: Weak<epaint::Galley>,
    layout: CachedGalleyLayout,
}

#[derive(Default)]
struct GalleyLayoutCache {
    entries: HashMap<GalleyLayoutKey, GalleyLayoutEntry>,
    tick: u64,
}

impl GalleyLayoutCache {
    fn get_or_insert_mut(
        &mut self,
        galley: &Arc<epaint::Galley>,
        key: GalleyLayoutKey,
    ) -> &mut CachedGalleyLayout {
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        // Polonius lends a matching or refreshed entry while allowing pruning and insertion on a cold miss.
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.last_used_tick = tick;
            if !entry
                .galley
                .upgrade()
                .is_some_and(|strong| Arc::ptr_eq(&strong, galley))
            {
                let rows: Vec<Option<CachedRowLayout>> =
                    (0..galley.rows.len()).map(|_| None).collect();
                entry.galley = Arc::downgrade(galley);
                entry.layout = CachedGalleyLayout {
                    rows: rows.into_boxed_slice(),
                };
            }
            return &mut entry.layout;
        }

        prune_weak_cache(
            &mut self.entries,
            MAX_GALLEY_LAYOUT_ENTRIES,
            tick,
            |entry| entry.galley.strong_count() > 0,
            |entry| entry.last_used_tick,
        );
        let rows: Vec<Option<CachedRowLayout>> = (0..galley.rows.len()).map(|_| None).collect();
        &mut self
            .entries
            .entry(key)
            .insert_entry(GalleyLayoutEntry {
                last_used_tick: tick,
                galley: Arc::downgrade(galley),
                layout: CachedGalleyLayout {
                    rows: rows.into_boxed_slice(),
                },
            })
            .into_mut()
            .layout
    }
}

#[derive(Default)]
struct RewriteScratchBuffers {
    row_section_indices: Vec<usize>,
    retained_glyph_vertices: Vec<bool>,
    glyph_colors: Vec<Color32>,
    run_text: String,
    byte_to_glyph: Vec<(usize, usize)>,
    bg_remap: Vec<Option<u32>>,
    fg_remap: Vec<Option<u32>>,
}

#[derive(Default)]
struct RewriteScratch {
    buffers: RewriteScratchBuffers,
    galley_row_index: GalleyRowIndexCache,
    galley_layout: GalleyLayoutCache,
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
        let font_tex_size = ctx.fonts(|fonts| fonts.font_image_resolution());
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
                rewrite_and_coalesce_paint_list(
                    paint_list,
                    ppp,
                    translation,
                    font_tex_size,
                    is_high_contrast,
                    frame_id,
                    next_batch_id,
                    scratch,
                    &mut *engine,
                );
            });
        }
    }
}

struct PendingTextBatch {
    anchor_idx: usize,
    clip_rect: Rect,
    bg_mesh: Option<epaint::Mesh>,
    callback_rect: Rect,
    batch_id: u32,
    glyphs: Vec<GlyphDrawRequest>,
}

impl PendingTextBatch {
    fn into_shape(
        self,
        frame_id: u64,
        is_high_contrast: bool,
        on_emit: &mut (impl FnMut(u32, Rect, &[GlyphDrawRequest]) + ?Sized),
    ) -> Shape {
        build_callback_shape(
            frame_id,
            self.batch_id,
            is_high_contrast,
            self.callback_rect,
            self.glyphs,
            self.bg_mesh,
            on_emit,
        )
    }
}

fn build_callback_shape(
    frame_id: u64,
    batch_id: u32,
    is_high_contrast: bool,
    callback_rect: Rect,
    glyphs: Vec<GlyphDrawRequest>,
    bg_mesh: Option<epaint::Mesh>,
    on_emit: &mut (impl FnMut(u32, Rect, &[GlyphDrawRequest]) + ?Sized),
) -> Shape {
    on_emit(batch_id, callback_rect, &glyphs);
    let cb = Shape::Callback(egui_wgpu::Callback::new_paint_callback(
        callback_rect,
        DirectWritePaintCallback {
            frame_id,
            batch_id,
            is_high_contrast,
            glyphs: Arc::from(glyphs),
        },
    ));
    match bg_mesh {
        Some(bg) if !bg.is_empty() => Shape::Vec(vec![Shape::mesh(bg), cb]),
        _ => cb,
    }
}

fn build_fg_underlines_shape(fg_mesh: epaint::Mesh, underlines: Vec<Shape>) -> Shape {
    let fg_count = usize::from(!fg_mesh.is_empty());
    let mut out = Vec::with_capacity(fg_count + underlines.len());
    if !fg_mesh.is_empty() {
        out.push(Shape::mesh(fg_mesh));
    }
    out.extend(underlines);
    if out.len() == 1 {
        out.pop().unwrap_or(Shape::Noop)
    } else if out.is_empty() {
        Shape::Noop
    } else {
        Shape::Vec(out)
    }
}

fn is_shape_noop_tree(shape: &Shape) -> bool {
    match shape {
        Shape::Noop => true,
        Shape::Vec(inner) => inner.iter().all(is_shape_noop_tree),
        _ => false,
    }
}

fn flush_pending(
    pending: &mut Option<PendingTextBatch>,
    frame_id: u64,
    is_high_contrast: bool,
    on_emit: &mut (impl FnMut(u32, Rect, &[GlyphDrawRequest]) + ?Sized),
) -> Option<(usize, Shape)> {
    pending.take().map(|b| {
        (
            b.anchor_idx,
            b.into_shape(frame_id, is_high_contrast, on_emit),
        )
    })
}

#[allow(
    clippy::too_many_arguments,
    reason = "Processes one shape in painter's order while maintaining an active coalescing batch."
)]
fn process_shape_for_batch(
    shape: &mut Shape,
    clip_rect: Rect,
    idx: usize,
    pending: &mut Option<PendingTextBatch>,
    ppp: f32,
    layer_translation: egui::Vec2,
    font_tex_size: [usize; 2],
    is_high_contrast: bool,
    frame_id: u64,
    next_batch_id: &mut u32,
    scratch: &mut RewriteScratch,
    shaper: &mut (impl RunShaper + ?Sized),
    on_emit: &mut (impl FnMut(u32, Rect, &[GlyphDrawRequest]) + ?Sized),
) -> Option<(usize, Shape)> {
    match shape {
        Shape::Noop => None,
        Shape::Text(text_shape) => {
            let Some(parts) = build_rewritten_text_into(
                text_shape,
                clip_rect,
                ppp,
                layer_translation,
                font_tex_size,
                is_high_contrast,
                scratch,
                shaper,
            ) else {
                // Non-rewritten Shape::Text (e.g. rotated or emoji-only) remains non-Noop;
                // flush any preceding batch to preserve exact painter's z-order.
                return flush_pending(pending, frame_id, is_high_contrast, on_emit);
            };

            let can_merge = pending
                .as_ref()
                .is_some_and(|p| p.clip_rect == clip_rect && parts.bg_mesh.is_empty());

            if can_merge {
                if let Some(batch) = pending.as_mut() {
                    batch.glyphs.extend(parts.glyphs);
                    batch.callback_rect = batch.callback_rect.union(parts.callback_rect);
                }
                if parts.fg_mesh.is_empty() && parts.underlines.is_empty() {
                    *shape = Shape::Noop;
                    None
                } else {
                    *shape = build_fg_underlines_shape(parts.fg_mesh, parts.underlines);
                    flush_pending(pending, frame_id, is_high_contrast, on_emit)
                }
            } else {
                let flushed = flush_pending(pending, frame_id, is_high_contrast, on_emit);
                let batch_id = *next_batch_id;
                *next_batch_id = batch_id.wrapping_add(1);
                if parts.fg_mesh.is_empty() && parts.underlines.is_empty() {
                    *shape = Shape::Noop;
                    *pending = Some(PendingTextBatch {
                        anchor_idx: idx,
                        clip_rect,
                        bg_mesh: (!parts.bg_mesh.is_empty()).then_some(parts.bg_mesh),
                        callback_rect: parts.callback_rect,
                        batch_id,
                        glyphs: parts.glyphs,
                    });
                } else {
                    let has_bg = !parts.bg_mesh.is_empty();
                    let has_fg = !parts.fg_mesh.is_empty();
                    let mut out = Vec::with_capacity(
                        usize::from(has_bg) + 1 + usize::from(has_fg) + parts.underlines.len(),
                    );
                    if has_bg {
                        out.push(Shape::mesh(parts.bg_mesh));
                    }
                    out.push(build_callback_shape(
                        frame_id,
                        batch_id,
                        is_high_contrast,
                        parts.callback_rect,
                        parts.glyphs,
                        None,
                        on_emit,
                    ));
                    if has_fg {
                        out.push(Shape::mesh(parts.fg_mesh));
                    }
                    out.extend(parts.underlines);
                    *shape = Shape::Vec(out);
                }
                flushed
            }
        }
        Shape::Vec(shapes) => {
            if shapes.iter().all(is_shape_noop_tree) {
                *shape = Shape::Noop;
                return None;
            }
            let flushed = flush_pending(pending, frame_id, is_high_contrast, on_emit);
            coalesce_shape_vec(
                shapes,
                clip_rect,
                ppp,
                layer_translation,
                font_tex_size,
                is_high_contrast,
                frame_id,
                next_batch_id,
                scratch,
                shaper,
                on_emit,
            );
            flushed
        }
        _ => flush_pending(pending, frame_id, is_high_contrast, on_emit),
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Coalesces contiguous text callbacks within a Shape::Vec using the same state machine."
)]
fn coalesce_shape_vec(
    shapes: &mut [Shape],
    clip_rect: Rect,
    ppp: f32,
    layer_translation: egui::Vec2,
    font_tex_size: [usize; 2],
    is_high_contrast: bool,
    frame_id: u64,
    next_batch_id: &mut u32,
    scratch: &mut RewriteScratch,
    shaper: &mut (impl RunShaper + ?Sized),
    on_emit: &mut (impl FnMut(u32, Rect, &[GlyphDrawRequest]) + ?Sized),
) {
    let mut pending: Option<PendingTextBatch> = None;
    for idx in 0..shapes.len() {
        let flush_slot = process_shape_for_batch(
            &mut shapes[idx],
            clip_rect,
            idx,
            &mut pending,
            ppp,
            layer_translation,
            font_tex_size,
            is_high_contrast,
            frame_id,
            next_batch_id,
            scratch,
            shaper,
            on_emit,
        );
        if let Some((anchor_idx, flushed_shape)) = flush_slot {
            shapes[anchor_idx] = flushed_shape;
        }
    }
    if let Some(batch) = pending.take() {
        let anchor_idx = batch.anchor_idx;
        shapes[anchor_idx] = batch.into_shape(frame_id, is_high_contrast, on_emit);
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Rewrites and coalesces contiguous same-clip text shapes across a PaintList."
)]
fn rewrite_and_coalesce_paint_list(
    paint_list: &mut egui::layers::PaintList,
    ppp: f32,
    layer_translation: egui::Vec2,
    font_tex_size: [usize; 2],
    is_high_contrast: bool,
    frame_id: u64,
    next_batch_id: &mut u32,
    scratch: &mut RewriteScratch,
    shaper: &mut (impl RunShaper + ?Sized),
) {
    rewrite_and_coalesce_paint_list_observed(
        paint_list,
        ppp,
        layer_translation,
        font_tex_size,
        is_high_contrast,
        frame_id,
        next_batch_id,
        scratch,
        shaper,
        |_, _, _| {},
    );
}

#[allow(
    clippy::too_many_arguments,
    reason = "Shared implementation allows unit tests to observe emitted callback batches directly."
)]
fn rewrite_and_coalesce_paint_list_observed(
    paint_list: &mut egui::layers::PaintList,
    ppp: f32,
    layer_translation: egui::Vec2,
    font_tex_size: [usize; 2],
    is_high_contrast: bool,
    frame_id: u64,
    next_batch_id: &mut u32,
    scratch: &mut RewriteScratch,
    shaper: &mut (impl RunShaper + ?Sized),
    mut on_emit: impl FnMut(u32, Rect, &[GlyphDrawRequest]),
) {
    let count = paint_list.next_idx().0;
    let mut pending: Option<PendingTextBatch> = None;
    for idx in 0..count {
        let mut flush_slot: Option<(usize, Shape)> = None;
        paint_list.mutate_shape(egui::layers::ShapeIdx(idx), |clipped| {
            flush_slot = process_shape_for_batch(
                &mut clipped.shape,
                clipped.clip_rect,
                idx,
                &mut pending,
                ppp,
                layer_translation,
                font_tex_size,
                is_high_contrast,
                frame_id,
                next_batch_id,
                scratch,
                shaper,
                &mut on_emit,
            );
        });
        if let Some((anchor_idx, flushed_shape)) = flush_slot {
            paint_list.mutate_shape(egui::layers::ShapeIdx(anchor_idx), |anchor| {
                anchor.shape = flushed_shape;
            });
        }
    }
    if let Some(batch) = pending.take() {
        let anchor_idx = batch.anchor_idx;
        let flushed_shape = batch.into_shape(frame_id, is_high_contrast, &mut on_emit);
        paint_list.mutate_shape(egui::layers::ShapeIdx(anchor_idx), |anchor| {
            anchor.shape = flushed_shape;
        });
    }
}

struct RewrittenTextParts {
    bg_mesh: epaint::Mesh,
    callback_rect: Rect,
    glyphs: Vec<GlyphDrawRequest>,
    fg_mesh: epaint::Mesh,
    underlines: Vec<Shape>,
}

#[cfg(test)]
struct RewrittenTextOutput {
    bg_mesh: epaint::Mesh,
    callback_rect: Rect,
    callback: DirectWritePaintCallback,
    fg_mesh: epaint::Mesh,
    underlines: Vec<Shape>,
}

#[cfg(test)]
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
    shape_fn: impl FnMut(FontSlot, &str, f32, f32, f32, bool) -> ShapedRun,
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

#[cfg(test)]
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
    mut shape_fn: impl FnMut(FontSlot, &str, f32, f32, f32, bool) -> ShapedRun,
) -> Option<RewrittenTextOutput> {
    let parts = build_rewritten_text_into(
        text_shape,
        clip_rect,
        ppp,
        layer_translation,
        font_tex_size,
        is_high_contrast,
        scratch,
        &mut shape_fn,
    )?;
    Some(RewrittenTextOutput {
        bg_mesh: parts.bg_mesh,
        callback_rect: parts.callback_rect,
        callback: DirectWritePaintCallback {
            frame_id,
            batch_id,
            is_high_contrast,
            glyphs: Arc::from(parts.glyphs),
        },
        fg_mesh: parts.fg_mesh,
        underlines: parts.underlines,
    })
}

fn row_start_byte_offset(
    galley: &Arc<epaint::Galley>,
    row_idx: usize,
    row_index_cache: &mut GalleyRowIndexCache,
) -> usize {
    if galley.rows.len() >= 32 {
        return row_index_cache
            .row_byte_starts(galley)
            .get(row_idx)
            .copied()
            .unwrap_or(0);
    }
    let mut byte_offset = 0_usize;
    for placed_row in &galley.rows[..row_idx] {
        for glyph in &placed_row.glyphs {
            byte_offset = byte_offset.saturating_add(glyph.chr.len_utf8());
        }
        if placed_row.ends_with_newline {
            byte_offset = byte_offset.saturating_add(1);
        }
    }
    byte_offset
}

#[allow(
    clippy::too_many_arguments,
    reason = "Pure text decomposition helper captures all immutable frame inputs cleanly."
)]
fn build_rewritten_text_into(
    text_shape: &epaint::TextShape,
    clip_rect: Rect,
    ppp: f32,
    layer_translation: egui::Vec2,
    font_tex_size: [usize; 2],
    is_high_contrast: bool,
    scratch: &mut RewriteScratch,
    shaper: &mut (impl RunShaper + ?Sized),
) -> Option<RewrittenTextParts> {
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
    let origin_x_px = (layer_translation.x + galley_pos.x) * ppp;
    let origin_y_px = (layer_translation.y + galley_pos.y) * ppp;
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
    let start_row = galley
        .rows
        .partition_point(|row| row.pos.y + row.row.size.y < min_row_y);

    let layout_key = GalleyLayoutKey {
        galley_ptr: Arc::as_ptr(galley).addr(),
        ppp_bits: ppp.to_bits(),
        override_color: text_shape.override_text_color,
        fallback_color: text_shape.fallback_color,
        opacity_bits: text_shape.opacity_factor.to_bits(),
        is_high_contrast,
    };
    let buffers = &mut scratch.buffers;
    let row_index_cache = &mut scratch.galley_row_index;
    let cached_layout = scratch.galley_layout.get_or_insert_mut(galley, layout_key);

    for row_idx in start_row..galley.rows.len() {
        let placed_row = &galley.rows[row_idx];
        let final_row_pos = galley_pos + placed_row.pos.to_vec2();
        if final_row_pos.y > clip_rect.max.y + 64.0 {
            break;
        }
        let row_rect = placed_row
            .visuals
            .mesh_bounds
            .translate(final_row_pos.to_vec2());
        if placed_row.visuals.mesh.is_empty() || !clip_rect.intersects(row_rect) {
            continue;
        }

        let row_slot = &mut cached_layout.rows[row_idx];
        let row_layout = if let Some(cached_row) = row_slot.as_ref() {
            cached_row
        } else {
            let (byte_start, section_cursor) = if single_section {
                (0_usize, 0_usize)
            } else {
                let byte_start = row_start_byte_offset(galley, row_idx, row_index_cache);
                let sec_start = sections
                    .partition_point(|section| usize::from(section.byte_range.end) <= byte_start)
                    .min(sections.len() - 1);
                (byte_start, sec_start)
            };
            let computed = compute_cached_row_layout(
                placed_row,
                sections,
                single_section,
                byte_start,
                section_cursor,
                text_shape,
                font_set,
                ppp,
                buffers,
                shaper,
            );
            row_slot.insert(computed)
        };

        requests.reserve(row_layout.glyphs.len());
        for g in &row_layout.glyphs {
            let (x_int_px, bin) = SubpixelBin::from_pos(origin_x_px + g.rel_x_px);
            let y_int_px = f32_to_i32_saturating((origin_y_px + g.rel_y_px).round());
            requests.push(GlyphDrawRequest {
                face_id: g.face_id,
                glyph_id: g.glyph_id,
                em_size_q8: g.em_size_q8,
                bin,
                x_int_px,
                y_int_px,
                color: g.color,
            });
        }

        if row_layout.needs_mesh_split {
            split_row_mesh_into_bg_fg(
                placed_row,
                final_row_pos,
                uv_normalizer,
                text_shape,
                &row_layout.retained_glyph_vertices,
                &mut buffers.bg_remap,
                &mut buffers.fg_remap,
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

    Some(RewrittenTextParts {
        bg_mesh,
        callback_rect,
        glyphs: requests,
        fg_mesh,
        underlines,
    })
}

#[allow(
    clippy::too_many_arguments,
    reason = "Shapes one visible row into galley-relative cached glyph positions and retention metadata."
)]
fn compute_cached_row_layout(
    placed_row: &epaint::text::PlacedRow,
    sections: &[epaint::text::LayoutSection],
    single_section: bool,
    mut byte_offset: usize,
    mut section_cursor: usize,
    text_shape: &epaint::TextShape,
    font_set: &appearance::LoadedFontSet,
    ppp: f32,
    buffers: &mut RewriteScratchBuffers,
    shaper: &mut (impl RunShaper + ?Sized),
) -> CachedRowLayout {
    buffers.row_section_indices.clear();
    if single_section {
        buffers
            .row_section_indices
            .resize(placed_row.glyphs.len(), 0);
    } else {
        buffers.row_section_indices.reserve(placed_row.glyphs.len());
        for glyph in &placed_row.glyphs {
            while section_cursor + 1 < sections.len()
                && byte_offset >= usize::from(sections[section_cursor].byte_range.end)
            {
                section_cursor += 1;
            }
            buffers.row_section_indices.push(section_cursor);
            byte_offset = byte_offset.saturating_add(glyph.chr.len_utf8());
        }
    }

    let mesh = &placed_row.visuals.mesh;
    let glyph_range = placed_row.visuals.glyph_vertex_range.clone();
    buffers.retained_glyph_vertices.clear();
    buffers
        .retained_glyph_vertices
        .resize(glyph_range.len(), false);
    let mut any_retained = false;

    // Resolve effective per-glyph colors (matching epaint's selection, placeholder,
    // override_text_color, and opacity_factor rules).
    buffers.glyph_colors.clear();
    buffers.glyph_colors.extend(
        placed_row
            .glyphs
            .iter()
            .zip(buffers.row_section_indices.iter().copied())
            .map(|(glyph, sec_idx)| {
                resolve_glyph_color(glyph, sections[sec_idx].format.color, mesh, text_shape)
            }),
    );

    let mut cached_glyphs = Vec::with_capacity(placed_row.glyphs.len());
    let glyphs = &placed_row.glyphs;
    let mut idx = 0_usize;
    while idx < glyphs.len() {
        let g0 = &glyphs[idx];
        if g0.is_color {
            any_retained |= mark_glyph_vertices_retained(
                g0,
                glyphs.get(idx + 1),
                &glyph_range,
                &mut buffers.retained_glyph_vertices,
            );
            idx += 1;
            continue;
        }

        let sec_idx = buffers.row_section_indices[idx];
        let baseline_y = g0.pos.y;
        let mut end = idx + 1;
        while end < glyphs.len()
            && !glyphs[end].is_color
            && buffers.row_section_indices[end] == sec_idx
            && (glyphs[end].pos.y - baseline_y).abs() <= 1e-3
        {
            end += 1;
        }

        any_retained |= process_homogeneous_run(
            &sections[sec_idx].format,
            font_set,
            ppp,
            placed_row.pos,
            glyphs,
            &buffers.glyph_colors,
            idx..end,
            &glyph_range,
            &mut buffers.retained_glyph_vertices,
            &mut buffers.run_text,
            &mut buffers.byte_to_glyph,
            &mut cached_glyphs,
            shaper,
        );
        idx = end;
    }

    let needs_mesh_split = any_retained || mesh.vertices.len() != glyph_range.len();
    let retained_glyph_vertices = if any_retained {
        buffers.retained_glyph_vertices.as_slice().into()
    } else {
        Box::default()
    };

    CachedRowLayout {
        glyphs: cached_glyphs.into_boxed_slice(),
        retained_glyph_vertices,
        needs_mesh_split,
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Shapes a single homogeneous run into galley-relative glyph positions or retention mask."
)]
fn process_homogeneous_run(
    format: &epaint::text::TextFormat,
    font_set: &appearance::LoadedFontSet,
    ppp: f32,
    placed_row_pos: Pos2,
    row_glyphs: &[epaint::text::Glyph],
    glyph_colors: &[Color32],
    run_range: Range<usize>,
    glyph_vertex_range: &Range<usize>,
    retained_glyph_vertices: &mut [bool],
    run_text: &mut String,
    byte_to_glyph: &mut Vec<(usize, usize)>,
    cached_glyphs: &mut Vec<CachedGlyphPos>,
    shaper: &mut (impl RunShaper + ?Sized),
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

    let run = shaper.shape(
        slot,
        run_text,
        em_size_px,
        default_weight,
        opsz,
        synthetic_oblique,
    );
    let shaped: &ShapedRun = run.borrow();

    let mut any_retained = false;
    let mut glyph_cursor = 0_usize;
    for cluster in shaped.clusters.iter() {
        let Some((rel_start, rel_end)) = map_bytes_to_run_glyphs_cursor(
            byte_to_glyph,
            &mut glyph_cursor,
            cluster.byte_start,
            cluster.byte_end,
        ) else {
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
                let mut rel_cursor_x_px = (placed_row_pos.x + anchor.pos.x) * ppp;
                let rel_baseline_y_px = (placed_row_pos.y + anchor.pos.y) * ppp;
                let em_size_q8 = quantize_q8(shaped_em);

                for item in shaped.cluster_glyphs(glyph_start, glyph_end) {
                    cached_glyphs.push(CachedGlyphPos {
                        face_id,
                        glyph_id: item.glyph_id,
                        em_size_q8,
                        rel_x_px: rel_cursor_x_px + item.x_offset_px,
                        rel_y_px: rel_baseline_y_px - item.y_offset_px,
                        color,
                    });
                    rel_cursor_x_px += item.advance_px;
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

fn map_bytes_to_run_glyphs_cursor(
    byte_to_glyph: &[(usize, usize)],
    cursor: &mut usize,
    byte_start: usize,
    byte_end: usize,
) -> Option<(usize, usize)> {
    if byte_to_glyph.is_empty() {
        return None;
    }
    let can_advance_monotonically = byte_start <= byte_end
        && *cursor < byte_to_glyph.len()
        && (*cursor == 0
            || byte_to_glyph
                .get(*cursor - 1)
                .is_some_and(|&(_, b1)| b1 <= byte_start));
    let (start_idx, end_idx) = if can_advance_monotonically {
        let mut s = *cursor;
        while s < byte_to_glyph.len() && byte_to_glyph[s].1 <= byte_start {
            s += 1;
        }
        let mut e = s;
        while e < byte_to_glyph.len() && byte_to_glyph[e].0 < byte_end {
            e += 1;
        }
        (s, e)
    } else {
        let s = byte_to_glyph.partition_point(|&(_, b1)| b1 <= byte_start);
        let e = byte_to_glyph.partition_point(|&(b0, _)| b0 < byte_end);
        (s, e)
    };
    *cursor = end_idx;
    (start_idx < end_idx && start_idx < byte_to_glyph.len()).then_some((start_idx, end_idx))
}

#[cfg(test)]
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
    ) -> ShapedRun {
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
                shape,
            });
        }
        ShapedRun {
            clusters: clusters.into_boxed_slice(),
            glyphs: glyphs.into_boxed_slice(),
        }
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

    #[test]
    fn galley_layout_cache_hit_matches_miss_across_scroll_clip_and_invalidation() {
        let ctx = egui::Context::default();
        run_test_pass(&ctx);
        let mut job = LayoutJob::default();
        let mut fmt1 = epaint::text::TextFormat::simple(FontId::proportional(16.0), Color32::WHITE);
        fmt1.background = Color32::from_rgb(20, 30, 40);
        let mut fmt2 =
            epaint::text::TextFormat::simple(FontId::proportional(16.0), Color32::LIGHT_BLUE);
        fmt2.strikethrough = epaint::Stroke::new(1.0, Color32::RED);
        for row in 0..48 {
            let line = format!("Line{row:02}alpha ");
            job.append(&line, 0.0, fmt1.clone());
            job.append("beta\n", 0.0, fmt2.clone());
        }
        let galley = ctx.fonts_mut(|fonts| fonts.layout_job(job));
        assert!(galley.rows.len() >= 48);

        let full_clip = Rect::from_min_max(Pos2::ZERO, Pos2::new(800.0, 400.0));
        let mut cached_scratch = RewriteScratch::default();
        let mut shape_calls = 0_usize;

        // Frame 1: warm cache at pos1 with partial clip.
        let pos1 = Pos2::new(12.3, 20.7);
        let mut shape1 = epaint::TextShape::new(pos1, Arc::clone(&galley), Color32::BLACK);
        shape1.underline = epaint::Stroke::new(1.0, Color32::GREEN);
        let first_out = build_rewritten_text(
            &shape1,
            full_clip,
            1.5,
            egui::vec2(4.0, -6.0),
            [1024, 512],
            false,
            1,
            0,
            &mut cached_scratch,
            |slot, text, em_size_px, weight, opsz, synthetic_oblique| {
                shape_calls += 1;
                fake_shape_clusters(slot, text, em_size_px, weight, opsz, synthetic_oblique)
            },
        );
        assert!(first_out.is_some());
        assert!(shape_calls > 0);

        // Frame 2: exact same visible rows at translated pos (scroll down slightly -> same rows visible).
        // Verify zero shaping calls on cache hit and bit-for-bit match against fresh miss.
        let pos2 = Pos2::new(12.3, 22.1);
        let shape2 = epaint::TextShape::new(pos2, Arc::clone(&galley), Color32::BLACK);
        let mut shape2 = shape2;
        shape2.underline = epaint::Stroke::new(1.0, Color32::GREEN);
        let mut hit_shape_calls = 0_usize;
        let hit_out = build_rewritten_text(
            &shape2,
            full_clip,
            1.5,
            egui::vec2(4.0, -6.0),
            [1024, 512],
            false,
            2,
            0,
            &mut cached_scratch,
            |slot, text, em_size_px, weight, opsz, synthetic_oblique| {
                hit_shape_calls += 1;
                fake_shape_clusters(slot, text, em_size_px, weight, opsz, synthetic_oblique)
            },
        );
        let mut fresh_scratch = RewriteScratch::default();
        let miss_out = build_rewritten_text(
            &shape2,
            full_clip,
            1.5,
            egui::vec2(4.0, -6.0),
            [1024, 512],
            false,
            2,
            0,
            &mut fresh_scratch,
            fake_shape_clusters,
        );
        let (Some(hit_out), Some(miss_out)) = (hit_out, miss_out) else {
            assert!(false, "Expected both hit and miss outputs");
            return;
        };
        assert_eq!(hit_shape_calls, 0);
        assert_eq!(hit_out.callback.glyphs, miss_out.callback.glyphs);
        assert_eq!(hit_out.callback_rect, miss_out.callback_rect);
        assert_eq!(
            hit_out.bg_mesh.vertices.len(),
            miss_out.bg_mesh.vertices.len()
        );
        assert_eq!(
            hit_out.fg_mesh.vertices.len(),
            miss_out.fg_mesh.vertices.len()
        );
        assert_eq!(hit_out.underlines.len(), miss_out.underlines.len());

        // Frame 3: scroll far enough to expose previously uncached bottom rows + sub-clipping.
        let pos3 = Pos2::new(12.3, -450.0);
        let sub_clip = Rect::from_min_max(Pos2::new(0.0, 20.0), Pos2::new(600.0, 220.0));
        let shape3 = epaint::TextShape::new(pos3, Arc::clone(&galley), Color32::BLACK);
        let hit_scrolled = build_rewritten_text(
            &shape3,
            sub_clip,
            1.5,
            egui::vec2(4.0, -6.0),
            [1024, 512],
            false,
            3,
            0,
            &mut cached_scratch,
            fake_shape_clusters,
        );
        let mut fresh_scrolled_scratch = RewriteScratch::default();
        let miss_scrolled = build_rewritten_text(
            &shape3,
            sub_clip,
            1.5,
            egui::vec2(4.0, -6.0),
            [1024, 512],
            false,
            3,
            0,
            &mut fresh_scrolled_scratch,
            fake_shape_clusters,
        );
        let (Some(hit_scrolled), Some(miss_scrolled)) = (hit_scrolled, miss_scrolled) else {
            assert!(false, "Expected scrolled hit and miss outputs");
            return;
        };
        assert_eq!(hit_scrolled.callback.glyphs, miss_scrolled.callback.glyphs);

        // Invalidation checks: override_text_color, fallback_color, opacity_factor, ppp, high_contrast.
        let mut override_shape = epaint::TextShape::new(pos2, Arc::clone(&galley), Color32::BLACK);
        override_shape.override_text_color = Some(Color32::YELLOW);
        let mut inv_calls = 0_usize;
        let override_out = build_rewritten_text(
            &override_shape,
            full_clip,
            1.5,
            egui::Vec2::ZERO,
            [1024, 512],
            false,
            4,
            0,
            &mut cached_scratch,
            |slot, text, em_size_px, weight, opsz, synthetic_oblique| {
                inv_calls += 1;
                fake_shape_clusters(slot, text, em_size_px, weight, opsz, synthetic_oblique)
            },
        );
        assert!(inv_calls > 0);
        let Some(override_out) = override_out else {
            assert!(false, "Expected override output");
            return;
        };
        assert!(
            override_out
                .callback
                .glyphs
                .iter()
                .all(|g| g.color == Color32::YELLOW)
        );

        let mut opacity_shape = epaint::TextShape::new(pos2, Arc::clone(&galley), Color32::BLACK);
        opacity_shape.opacity_factor = 0.5;
        let mut opacity_calls = 0_usize;
        let _ = build_rewritten_text(
            &opacity_shape,
            full_clip,
            1.5,
            egui::Vec2::ZERO,
            [1024, 512],
            false,
            5,
            0,
            &mut cached_scratch,
            |slot, text, em_size_px, weight, opsz, synthetic_oblique| {
                opacity_calls += 1;
                fake_shape_clusters(slot, text, em_size_px, weight, opsz, synthetic_oblique)
            },
        );
        assert!(opacity_calls > 0);

        let mut ppp_calls = 0_usize;
        let _ = build_rewritten_text(
            &shape2,
            full_clip,
            2.0,
            egui::Vec2::ZERO,
            [1024, 512],
            false,
            6,
            0,
            &mut cached_scratch,
            |slot, text, em_size_px, weight, opsz, synthetic_oblique| {
                ppp_calls += 1;
                fake_shape_clusters(slot, text, em_size_px, weight, opsz, synthetic_oblique)
            },
        );
        assert!(ppp_calls > 0);

        let mut hc_calls = 0_usize;
        let _ = build_rewritten_text(
            &shape2,
            full_clip,
            1.5,
            egui::Vec2::ZERO,
            [1024, 512],
            true,
            7,
            0,
            &mut cached_scratch,
            |slot, text, em_size_px, weight, opsz, synthetic_oblique| {
                hc_calls += 1;
                fake_shape_clusters(slot, text, em_size_px, weight, opsz, synthetic_oblique)
            },
        );
        assert!(hc_calls > 0);
    }

    #[test]
    fn galley_layout_cache_prunes_dead_weak_entries_and_caps_capacity() {
        let ctx = egui::Context::default();
        run_test_pass(&ctx);
        let mut scratch = RewriteScratch::default();
        let clip = Rect::from_min_max(Pos2::ZERO, Pos2::new(400.0, 200.0));

        // Fill more than MAX_GALLEY_LAYOUT_ENTRIES transient galleys that go out of scope.
        for i in 0..(MAX_GALLEY_LAYOUT_ENTRIES + 32) {
            let g = layout_test_galley(
                &ctx,
                &format!("Transient {i}"),
                Color32::WHITE,
                Color32::TRANSPARENT,
                epaint::Stroke::NONE,
            );
            let shape = epaint::TextShape::new(Pos2::ZERO, g, Color32::WHITE);
            let _ = build_rewritten_text(
                &shape,
                clip,
                1.0,
                egui::Vec2::ZERO,
                [1024, 512],
                false,
                u64::try_from(i).unwrap_or(0),
                0,
                &mut scratch,
                fake_shape_clusters,
            );
        }
        assert!(scratch.galley_layout.entries.len() <= MAX_GALLEY_LAYOUT_ENTRIES);

        // Now keep MAX_GALLEY_LAYOUT_ENTRIES + 32 live galleys to exercise LRU cutoff cap.
        let mut live = Vec::with_capacity(MAX_GALLEY_LAYOUT_ENTRIES + 32);
        for i in 0..(MAX_GALLEY_LAYOUT_ENTRIES + 32) {
            let g = layout_test_galley(
                &ctx,
                &format!("Live {i}"),
                Color32::WHITE,
                Color32::TRANSPARENT,
                epaint::Stroke::NONE,
            );
            let shape = epaint::TextShape::new(Pos2::ZERO, Arc::clone(&g), Color32::WHITE);
            live.push(g);
            let _ = build_rewritten_text(
                &shape,
                clip,
                1.0,
                egui::Vec2::ZERO,
                [1024, 512],
                false,
                u64::try_from(i).unwrap_or(0),
                0,
                &mut scratch,
                fake_shape_clusters,
            );
        }
        assert!(scratch.galley_layout.entries.len() <= MAX_GALLEY_LAYOUT_ENTRIES);
    }

    #[test]
    fn monotonic_cluster_cursor_matches_partition_point_across_complex_runs() {
        // 1. ASCII monotonic
        let ascii: Vec<(usize, usize)> = (0..10).map(|i| (i, i + 1)).collect();
        let ascii_clusters = [
            (0, 1),
            (1, 3), // ligature spanning 2 chars
            (3, 3), // zero-width empty cluster
            (3, 4),
            (4, 10),
        ];
        let mut cursor = 0_usize;
        for (bs, be) in ascii_clusters {
            assert_eq!(
                map_bytes_to_run_glyphs_cursor(&ascii, &mut cursor, bs, be),
                map_bytes_to_run_glyphs(&ascii, bs, be)
            );
        }

        // 2. Multibyte UTF-8 (2-, 3-, 4-byte chars) monotonic + sub-char clusters
        let utf8 = [(0, 2), (2, 5), (5, 9), (9, 10), (10, 14)];
        let utf8_clusters = [
            (0, 2),
            (2, 5),
            (5, 7),
            (7, 9), // two clusters inside one 4-byte char
            (9, 14),
        ];
        cursor = 0;
        for (bs, be) in utf8_clusters {
            assert_eq!(
                map_bytes_to_run_glyphs_cursor(&utf8, &mut cursor, bs, be),
                map_bytes_to_run_glyphs(&utf8, bs, be)
            );
        }

        // 3. RTL / out-of-order / mixed bidirectional clusters
        let rtl_clusters = [
            (10, 14),
            (9, 10),
            (5, 9),
            (2, 5),
            (0, 2),
            (5, 9), // jump forward again
            (14, 14),
        ];
        cursor = 0;
        for (bs, be) in rtl_clusters {
            assert_eq!(
                map_bytes_to_run_glyphs_cursor(&utf8, &mut cursor, bs, be),
                map_bytes_to_run_glyphs(&utf8, bs, be)
            );
        }

        // 4. Empty slice
        cursor = 0;
        assert_eq!(
            map_bytes_to_run_glyphs_cursor(&[], &mut cursor, 0, 1),
            map_bytes_to_run_glyphs(&[], 0, 1)
        );
    }

    #[test]
    fn coalesces_contiguous_same_clip_callbacks_and_preserves_z_order_boundaries() {
        let ctx = egui::Context::default();
        run_test_pass(&ctx);
        let plain = |text: &str| {
            layout_test_galley(
                &ctx,
                text,
                Color32::WHITE,
                Color32::TRANSPARENT,
                epaint::Stroke::NONE,
            )
        };
        let with_bg = |text: &str| {
            layout_test_galley(
                &ctx,
                text,
                Color32::WHITE,
                Color32::from_rgb(40, 50, 60),
                epaint::Stroke::NONE,
            )
        };
        let with_strike = |text: &str| {
            layout_test_galley(
                &ctx,
                text,
                Color32::WHITE,
                Color32::TRANSPARENT,
                epaint::Stroke::new(1.0, Color32::RED),
            )
        };

        let clip_a = Rect::from_min_max(Pos2::ZERO, Pos2::new(600.0, 600.0));
        let clip_b = Rect::from_min_max(Pos2::new(0.0, 50.0), Pos2::new(600.0, 600.0));

        let g1 = plain("Ab");
        let g2 = plain("Cd");
        let g3 = with_strike("Ef");
        let g4 = plain("Gh");
        let g5 = with_bg("Ij");
        let g6 = plain("Kl");
        let g7 = plain("Mn");
        let mut g8_ul = epaint::TextShape::new(Pos2::new(10.0, 240.0), plain("Op"), Color32::WHITE);
        g8_ul.underline = epaint::Stroke::new(1.0, Color32::BLUE);

        let s1 = epaint::TextShape::new(Pos2::new(10.0, 10.0), g1, Color32::WHITE);
        let s2 = epaint::TextShape::new(Pos2::new(10.0, 40.0), g2, Color32::WHITE);
        let s3 = epaint::TextShape::new(Pos2::new(10.0, 70.0), g3, Color32::WHITE);
        let s4 = epaint::TextShape::new(Pos2::new(10.0, 100.0), g4, Color32::WHITE);
        let s5 = epaint::TextShape::new(Pos2::new(10.0, 130.0), g5, Color32::WHITE);
        let s6 = epaint::TextShape::new(Pos2::new(10.0, 160.0), g6, Color32::WHITE);
        let s7 = epaint::TextShape::new(Pos2::new(10.0, 200.0), g7, Color32::WHITE);

        let r1 = s1.visual_bounding_rect().expand(2.0).intersect(clip_a);
        let r2 = s2.visual_bounding_rect().expand(2.0).intersect(clip_a);
        let r3 = s3.visual_bounding_rect().expand(2.0).intersect(clip_a);
        let r5 = s5.visual_bounding_rect().expand(2.0).intersect(clip_a);
        let r6 = s6.visual_bounding_rect().expand(2.0).intersect(clip_a);
        let expected_batch0_rect = r1.union(r2).union(r3);
        let expected_batch2_rect = r5.union(r6);

        let mut paint_list = egui::layers::PaintList::default();
        paint_list.add(clip_a, Shape::Text(s1)); // 0: anchor of batch 0
        paint_list.add(clip_a, Shape::Noop); // 1: noop does not break batch 0
        paint_list.add(clip_a, Shape::Text(s2)); // 2: merges into batch 0 -> Noop
        paint_list.add(clip_a, Shape::Text(s3)); // 3: merges glyphs into batch 0, flushes batch 0, emits fg_mesh here
        paint_list.add(
            clip_a,
            Shape::rect_filled(
                Rect::from_min_max(Pos2::new(0.0, 90.0), Pos2::new(100.0, 95.0)),
                0.0,
                Color32::GRAY,
            ),
        ); // 4: intervening non-Noop rect
        paint_list.add(clip_a, Shape::Text(s4)); // 5: batch 1 ("Gh")
        paint_list.add(clip_a, Shape::Text(s5)); // 6: has bg_mesh -> flushes batch 1, starts batch 2 (bg + cb)
        paint_list.add(clip_a, Shape::Text(s6)); // 7: no bg_mesh -> merges into batch 2 -> Noop
        paint_list.add(clip_b, Shape::Text(s7)); // 8: different clip_rect -> flushes batch 2, starts batch 3
        paint_list.add(clip_b, Shape::Text(g8_ul)); // 9: same clip_b, has underline -> merges glyphs into batch 3, flushes batch 3, emits underline

        let mut scratch = RewriteScratch::default();
        let mut next_batch_id = 0_u32;
        let mut emitted: Vec<(u32, Rect, usize)> = Vec::new();
        rewrite_and_coalesce_paint_list_observed(
            &mut paint_list,
            1.0,
            egui::Vec2::ZERO,
            [1024, 512],
            false,
            1,
            &mut next_batch_id,
            &mut scratch,
            &mut fake_shape_clusters,
            |batch_id, rect, glyphs| {
                emitted.push((batch_id, rect, glyphs.len()));
            },
        );

        assert_eq!(emitted.len(), 4);
        assert_eq!(emitted[0], (0, expected_batch0_rect, 6)); // "Ab" + "Cd" + "Ef"
        assert_eq!(emitted[1].0, 1);
        assert_eq!(emitted[1].2, 2); // "Gh"
        assert_eq!(emitted[2], (2, expected_batch2_rect, 4)); // "Ij" + "Kl"
        assert_eq!(emitted[3].0, 3);
        assert_eq!(emitted[3].2, 4); // "Mn" + "Op"

        let entries: Vec<&epaint::ClippedShape> = paint_list.all_entries().collect();
        assert_eq!(entries.len(), 10);
        assert!(matches!(
            &entries[0].shape,
            Shape::Callback(cb) if cb.rect == expected_batch0_rect
        ));
        assert!(matches!(entries[1].shape, Shape::Noop));
        assert!(matches!(entries[2].shape, Shape::Noop));
        assert!(matches!(entries[3].shape, Shape::Mesh(_))); // fg_mesh of "Ef"
        assert!(matches!(entries[4].shape, Shape::Rect(_)));
        assert!(matches!(entries[5].shape, Shape::Callback(_)));
        assert!(matches!(
            &entries[6].shape,
            Shape::Vec(v) if v.len() == 2
                && matches!(v[0], Shape::Mesh(_))
                && matches!(&v[1], Shape::Callback(cb) if cb.rect == expected_batch2_rect)
        ));
        assert!(matches!(entries[7].shape, Shape::Noop));
        assert!(matches!(entries[8].shape, Shape::Callback(_)));
        assert!(matches!(entries[9].shape, Shape::LineSegment { .. }));
    }
}
