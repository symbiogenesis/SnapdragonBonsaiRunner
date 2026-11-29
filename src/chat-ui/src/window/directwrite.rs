//! Native Windows DirectWrite, Direct2D color emoji, and ClearType GPU rendering.

mod emoji;

use super::egui;

pub(super) fn emoji_rasterizer() -> egui::epaint::text::GlyphRasterizer {
    emoji::rasterizer()
}
