//! Native Windows DirectWrite, Direct2D color emoji, and ClearType GPU rendering.

#[allow(
    dead_code,
    reason = "Consumed by Step 5 GPU ClearType pipeline and Step 6 plugin."
)]
mod dwrite;
mod emoji;
#[allow(dead_code, reason = "Consumed by Step 6 DirectWriteTextPlugin.")]
mod gpu;

use super::egui;

pub(super) fn emoji_rasterizer() -> egui::epaint::text::GlyphRasterizer {
    emoji::rasterizer()
}
