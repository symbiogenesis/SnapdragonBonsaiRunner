//! Native Windows Direct2D + DirectWrite COLRv1 color emoji rasterizer.
//!
//! Renders color emoji clusters via Windows' native `Segoe UI Emoji` COLRv1/SVG
//! pipeline into `epaint`'s glyph atlas, preserving crisp Fluent color glyphs
//! across every size and DPI without touching ASCII or non-emoji text shaping.

#![allow(
    unsafe_code,
    reason = "Audited Windows Direct2D/DirectWrite/WIC COM boundary for native COLRv1 color emoji rasterization."
)]

use crate::com_dialog::Apartment;
use eframe::egui::{
    self, Color32, ColorImage,
    epaint::text::{
        FontPriority, GlyphBitmap, GlyphRasterizer, GlyphRasterizerRequest, MAX_GLYPH_SIZE,
        RasterizedGlyph, has_emoji_presentation,
    },
};
use std::{
    ptr,
    sync::{Mutex, OnceLock},
};
use windows::{
    Win32::{
        Graphics::{
            Direct2D::{
                Common::{D2D1_ALPHA_MODE_PREMULTIPLIED, D2D1_COLOR_F, D2D1_PIXEL_FORMAT},
                D2D1_DRAW_TEXT_OPTIONS_ENABLE_COLOR_FONT, D2D1_FACTORY_TYPE_MULTI_THREADED,
                D2D1_FEATURE_LEVEL_DEFAULT, D2D1_RENDER_TARGET_PROPERTIES,
                D2D1_RENDER_TARGET_TYPE_DEFAULT, D2D1_RENDER_TARGET_USAGE_NONE, D2D1CreateFactory,
                ID2D1Factory,
            },
            DirectWrite::{
                DWRITE_FACTORY_TYPE_SHARED, DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL,
                DWRITE_FONT_WEIGHT_NORMAL, DWRITE_LINE_METRICS, DWRITE_PARAGRAPH_ALIGNMENT_CENTER,
                DWRITE_TEXT_ALIGNMENT_CENTER, DWRITE_TEXT_METRICS, DWriteCreateFactory,
                IDWriteFactory,
            },
            Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM,
            Imaging::{
                CLSID_WICImagingFactory, GUID_WICPixelFormat32bppPBGRA, IWICImagingFactory,
                WICBitmapCacheOnLoad,
            },
        },
        System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance},
    },
    core::w,
};

const RASTERIZER_KEY: &str = "bonsai_chat::direct2d_color_emoji";

struct EmojiFactories {
    d2d: ID2D1Factory,
    dwrite: IDWriteFactory,
}

// SAFETY: `d2d` is created with `D2D1_FACTORY_TYPE_MULTI_THREADED`, `dwrite` is
// created with `DWRITE_FACTORY_TYPE_SHARED`, and access to both is serialized
// by a process-wide `Mutex`. Apartment-owned WIC interfaces stay in each call.
unsafe impl Send for EmojiFactories {}

static GLOBAL_EMOJI: OnceLock<Mutex<Option<EmojiFactories>>> = OnceLock::new();

impl EmojiFactories {
    fn create() -> Option<Self> {
        // SAFETY: Thread-safe Direct2D factory with no custom options.
        let d2d: ID2D1Factory =
            unsafe { D2D1CreateFactory(D2D1_FACTORY_TYPE_MULTI_THREADED, None) }.ok()?;
        // SAFETY: Shared DirectWrite factory with no caller-retained pointers.
        let dwrite: IDWriteFactory =
            unsafe { DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED) }.ok()?;
        Some(Self { d2d, dwrite })
    }

    fn render_cluster(&self, cluster: &str, font_size_px: f32) -> Option<RasterizedGlyph> {
        if cluster.is_empty() || !font_size_px.is_finite() || font_size_px <= 0.5 {
            return None;
        }

        let size_px = font_size_px.clamp(4.0, 256.0);
        let max_canvas = f32::from(u16::try_from(MAX_GLYPH_SIZE).unwrap_or(1024));
        let canvas_f = (size_px * 3.0).ceil().clamp(8.0, max_canvas);
        let canvas_u32 = u32::try_from(f32_to_usize(canvas_f)?).ok()?;
        let canvas_usize = usize::try_from(canvas_u32).ok()?;

        let utf16: Vec<u16> = cluster.encode_utf16().collect();
        if utf16.is_empty() {
            return None;
        }

        // SAFETY: All pointers passed to `CreateTextFormat` are static NUL-terminated UTF-16 literals.
        let text_format = unsafe {
            self.dwrite.CreateTextFormat(
                w!("Segoe UI Emoji"),
                None,
                DWRITE_FONT_WEIGHT_NORMAL,
                DWRITE_FONT_STYLE_NORMAL,
                DWRITE_FONT_STRETCH_NORMAL,
                size_px,
                w!("en-US"),
            )
        }
        .ok()?;
        // SAFETY: `text_format` is a valid `IDWriteTextFormat` COM interface.
        unsafe { text_format.SetTextAlignment(DWRITE_TEXT_ALIGNMENT_CENTER) }.ok()?;
        // SAFETY: `text_format` is a valid `IDWriteTextFormat` COM interface.
        unsafe { text_format.SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_CENTER) }.ok()?;

        // SAFETY: `utf16` slice outlives the `CreateTextLayout` call and `text_format` is valid.
        let text_layout = unsafe {
            self.dwrite
                .CreateTextLayout(&utf16, &text_format, canvas_f, canvas_f)
        }
        .ok()?;

        let mut text_metrics = DWRITE_TEXT_METRICS::default();
        // SAFETY: `text_metrics` is a valid stack-allocated output struct.
        unsafe { text_layout.GetMetrics(&raw mut text_metrics) }.ok()?;

        let mut line_metrics = [DWRITE_LINE_METRICS::default(); 4];
        let mut line_count = 0_u32;
        // SAFETY: `line_metrics` buffer and `line_count` pointer are valid stack storage.
        unsafe { text_layout.GetLineMetrics(Some(&mut line_metrics), &raw mut line_count) }.ok()?;
        if line_count == 0 {
            return None;
        }
        let baseline_in_layout = line_metrics[0].baseline;
        let advance_px = text_metrics.widthIncludingTrailingWhitespace.max(0.0);
        if advance_px <= 0.0 || !advance_px.is_finite() {
            return None;
        }

        // SAFETY: The caller holds a COM apartment guard through this call.
        // WIC and its bitmap and render target are released inside the guard's lifetime.
        let wic: IWICImagingFactory =
            unsafe { CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER) }
                .ok()?;
        let pixel_format = GUID_WICPixelFormat32bppPBGRA;
        // SAFETY: `pixel_format` is a valid stack GUID for 32bppPBGRA.
        let wic_bitmap = unsafe {
            wic.CreateBitmap(
                canvas_u32,
                canvas_u32,
                &raw const pixel_format,
                WICBitmapCacheOnLoad,
            )
        }
        .ok()?;

        let rt_props = D2D1_RENDER_TARGET_PROPERTIES {
            r#type: D2D1_RENDER_TARGET_TYPE_DEFAULT,
            pixelFormat: D2D1_PIXEL_FORMAT {
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED,
            },
            dpiX: 96.0,
            dpiY: 96.0,
            usage: D2D1_RENDER_TARGET_USAGE_NONE,
            minLevel: D2D1_FEATURE_LEVEL_DEFAULT,
        };
        // SAFETY: `wic_bitmap` is valid 32bppPBGRA and `rt_props` is a valid stack descriptor.
        let render_target = unsafe {
            self.d2d
                .CreateWicBitmapRenderTarget(&wic_bitmap, &raw const rt_props)
        }
        .ok()?;

        let white = D2D1_COLOR_F {
            r: 1.0,
            g: 1.0,
            b: 1.0,
            a: 1.0,
        };
        // SAFETY: `white` is a valid stack `D2D1_COLOR_F` and `render_target` is valid.
        let brush = unsafe { render_target.CreateSolidColorBrush(&raw const white, None) }.ok()?;
        let clear = D2D1_COLOR_F {
            r: 0.0,
            g: 0.0,
            b: 0.0,
            a: 0.0,
        };

        // SAFETY: Paired with `EndDraw` below on `render_target`.
        unsafe { render_target.BeginDraw() };
        // SAFETY: `clear` is a valid stack color inside an active `BeginDraw` bracket.
        unsafe { render_target.Clear(Some(&raw const clear)) };
        // SAFETY: `text_layout` and `brush` are valid COM objects owned by this call.
        unsafe {
            render_target.DrawTextLayout(
                Default::default(),
                &text_layout,
                &brush,
                D2D1_DRAW_TEXT_OPTIONS_ENABLE_COLOR_FONT,
            );
        }
        // SAFETY: Ends the matching `BeginDraw` on `render_target`.
        unsafe { render_target.EndDraw(None, None) }.ok()?;

        let stride = canvas_u32.checked_mul(4)?;
        let byte_len = canvas_usize.checked_mul(canvas_usize)?.checked_mul(4)?;
        let mut bgra = vec![0_u8; byte_len];
        // SAFETY: `ptr::null()` copies the full bitmap into `bgra`, which has `stride * height` bytes.
        unsafe { wic_bitmap.CopyPixels(ptr::null(), stride, &mut bgra) }.ok()?;

        let mut min_x = canvas_usize;
        let mut min_y = canvas_usize;
        let mut max_x = 0_usize;
        let mut max_y = 0_usize;
        for y in 0..canvas_usize {
            let row_offset = y * canvas_usize * 4;
            for x in 0..canvas_usize {
                let alpha = bgra[row_offset + x * 4 + 3];
                if alpha != 0 {
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max(x + 1);
                    max_y = max_y.max(y + 1);
                }
            }
        }
        if max_x <= min_x || max_y <= min_y {
            return None;
        }

        let crop_w = max_x - min_x;
        let crop_h = max_y - min_y;
        let mut pixels = Vec::with_capacity(crop_w * crop_h);
        for y in min_y..max_y {
            let row_offset = y * canvas_usize * 4;
            for x in min_x..max_x {
                let idx = row_offset + x * 4;
                // 32bppPBGRA -> premultiplied RGBA8 for epaint's atlas.
                pixels.push(Color32::from_rgba_premultiplied(
                    bgra[idx + 2],
                    bgra[idx + 1],
                    bgra[idx],
                    bgra[idx + 3],
                ));
            }
        }

        let origin_x = text_metrics.left;
        let baseline_y = text_metrics.top + baseline_in_layout;
        let min_x_f = f32::from(u16::try_from(min_x).ok()?);
        let min_y_f = f32::from(u16::try_from(min_y).ok()?);
        let offset_px = egui::vec2(min_x_f - origin_x, min_y_f - baseline_y);

        Some(RasterizedGlyph {
            bitmap: GlyphBitmap {
                image: ColorImage::new([crop_w, crop_h], pixels),
                offset_px,
                is_color: true,
            },
            advance_px,
        })
    }
}

fn f32_to_usize(value: f32) -> Option<usize> {
    if !value.is_finite() || value < 0.0 || value > f32::from(u16::MAX) {
        return None;
    }
    let rounded = value.trunc();
    // SAFETY-FREE: `rounded` is non-negative and <= u16::MAX, so iterating or
    // clamping via `u16` requires a small exact binary search without `as`.
    let mut lo = 0_u16;
    let mut hi = u16::MAX;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if f32::from(mid) <= rounded {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    Some(usize::from(lo))
}

fn rasterize_emoji(request: &GlyphRasterizerRequest<'_>) -> Option<RasterizedGlyph> {
    if !has_emoji_presentation(request.cluster) {
        return None;
    }
    let _apartment = Apartment::com_mta_or_existing().ok()?;
    let cell = GLOBAL_EMOJI.get_or_init(|| Mutex::new(EmojiFactories::create()));
    let guard = cell.lock().ok()?;
    let factories = guard.as_ref()?;
    factories.render_cluster(request.cluster, request.font_size_px)
}

/// Returns a priority `GlyphRasterizer` that renders Unicode emoji clusters via
/// Windows Direct2D (`Segoe UI Emoji` COLRv1) while leaving non-emoji clusters untouched.
pub(super) fn rasterizer() -> GlyphRasterizer {
    GlyphRasterizer::new(RASTERIZER_KEY, rasterize_emoji).with_priority(FontPriority::Highest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eframe::egui::FontFamily;

    #[test]
    fn non_emoji_clusters_are_skipped_immediately() {
        for cluster in ["a", "1", "→", "✓", "界", ""] {
            let req = GlyphRasterizerRequest {
                cluster,
                family: &FontFamily::Proportional,
                font_size_px: 20.0,
                subpixel_offset_px: 0.0,
            };
            assert!(
                rasterize_emoji(&req).is_none(),
                "Unexpected hit for {cluster:?}"
            );
        }
    }

    #[test]
    fn direct2d_renders_fluent_color_emoji_clusters() {
        for cluster in ["🌱", "🚀", "👨\u{200D}👩\u{200D}👧"] {
            let req = GlyphRasterizerRequest {
                cluster,
                family: &FontFamily::Proportional,
                font_size_px: 24.0,
                subpixel_offset_px: 0.0,
            };
            let glyph = rasterize_emoji(&req);
            assert!(glyph.is_some(), "Expected Direct2D emoji for {cluster:?}");
            if let Some(glyph) = glyph {
                assert!(glyph.bitmap.is_color);
                assert!(glyph.advance_px > 8.0);
                assert!(glyph.bitmap.image.width() > 4);
                assert!(glyph.bitmap.image.height() > 4);
                assert!(
                    glyph
                        .bitmap
                        .image
                        .pixels()
                        .iter()
                        .any(|px| px.a() > 0 && (px.r() != px.g() || px.g() != px.b())),
                    "Expected colored pixels for {cluster:?}"
                );
            }
        }
    }

    #[test]
    fn emoji_rendering_leaves_a_fresh_thread_free_to_enter_sta() -> Result<(), String> {
        std::thread::spawn(|| {
            let request = GlyphRasterizerRequest {
                cluster: "🌱",
                family: &FontFamily::Proportional,
                font_size_px: 24.0,
                subpixel_offset_px: 0.0,
            };
            assert!(rasterize_emoji(&request).is_some());
            let _sta = Apartment::sta().map_err(|error| error.to_string())?;
            assert!(rasterize_emoji(&request).is_some());
            Ok(())
        })
        .join()
        .map_err(|_| "Direct2D emoji test thread panicked".to_owned())?
    }
}
