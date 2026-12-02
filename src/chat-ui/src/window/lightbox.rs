//! Full-window lightbox modal for inspecting generated SVG artwork and attached media.
#![forbid(unsafe_code)]

use std::sync::Arc;

use super::{
    controls,
    egui::{self, Color32, RichText, Vec2},
    image_cache::{ImageCache, PrehashedSvg, RasterSlot},
    transcript::{aspect_fit_rect, paint_fitted_texture},
};
use crate::attachment_import::Attachment;

const HEADER_HEIGHT: f32 = 36.0;
const MODAL_PADDING: f32 = 16.0;
const CANVAS_PADDING: f32 = 8.0;

enum Content {
    Svg {
        svg: PrehashedSvg,
        suggested_stem: String,
    },
    Media {
        title: String,
        frames: Vec<(String, Arc<str>, u64)>,
        current: usize,
    },
}

/// Active full-window lightbox modal state for one generated image or media attachment.
pub(super) struct Lightbox {
    intrinsic_size: Vec2,
    content: Content,
}

/// User action emitted by the lightbox modal during a frame.
pub(super) enum LightboxAction {
    /// Dismiss the modal and return focus/input to the main workspace.
    Close,
    /// Start exporting the viewed SVG via the native Save dialog.
    Save {
        svg: PrehashedSvg,
        suggested_stem: String,
    },
}

impl Lightbox {
    /// Creates a lightbox viewer for the selected inline SVG image.
    pub(super) fn new(svg: PrehashedSvg, intrinsic_size: Vec2, suggested_stem: String) -> Self {
        Self {
            intrinsic_size,
            content: Content::Svg {
                svg,
                suggested_stem,
            },
        }
    }

    /// Creates a lightbox viewer for an attached image or multi-keyframe video.
    pub(super) fn from_attachment(attachment: &Attachment) -> Option<Self> {
        let urls = attachment.image_data_urls();
        let total = attachment.frame_count();
        match attachment {
            Attachment::Text { .. } => None,
            Attachment::Image {
                name,
                width,
                height,
                ..
            } => {
                let url = urls.into_iter().next()?;
                let hash = super::fnv1a64(url.as_bytes());
                Some(Self {
                    intrinsic_size: dimension_vec(*width, *height),
                    content: Content::Media {
                        title: name.clone(),
                        frames: vec![(String::new(), url, hash)],
                        current: 0,
                    },
                })
            }
            Attachment::Video {
                name,
                width,
                height,
                frames,
                ..
            } => {
                let entries: Vec<(String, Arc<str>, u64)> = frames
                    .iter()
                    .zip(urls)
                    .enumerate()
                    .map(|(index, (frame, url))| {
                        let label = format!(
                            "Frame {} / {} · {}.{}s",
                            index + 1,
                            total,
                            frame.timestamp_ms / 1000,
                            (frame.timestamp_ms % 1000) / 100
                        );
                        let hash = super::fnv1a64(url.as_bytes());
                        (label, url, hash)
                    })
                    .collect();
                if entries.is_empty() {
                    return None;
                }
                Some(Self {
                    intrinsic_size: dimension_vec(*width, *height),
                    content: Content::Media {
                        title: name.clone(),
                        frames: entries,
                        current: 0,
                    },
                })
            }
            Attachment::CommittedImages { .. } => {
                if urls.is_empty() {
                    return None;
                }
                let frames = urls
                    .into_iter()
                    .enumerate()
                    .map(|(index, url)| {
                        let label = format!("Image {} / {total}", index + 1);
                        let hash = super::fnv1a64(url.as_bytes());
                        (label, url, hash)
                    })
                    .collect();
                Some(Self {
                    intrinsic_size: Vec2::ZERO,
                    content: Content::Media {
                        title: attachment.name().to_owned(),
                        frames,
                        current: 0,
                    },
                })
            }
        }
    }

    /// Renders the near-full-window lightbox overlay and returns any requested user action.
    pub(super) fn show(
        &mut self,
        ctx: &egui::Context,
        image_cache: &mut ImageCache,
        export_busy: bool,
    ) -> Option<LightboxAction> {
        let viewport = ctx.content_rect();
        if !viewport.is_positive() {
            return None;
        }
        let modal_width =
            (viewport.width() * 0.94).clamp(viewport.width().min(280.0), viewport.width());
        let modal_height =
            (viewport.height() * 0.92).clamp(viewport.height().min(240.0), viewport.height());
        let inner_width = (modal_width - 2.0 * MODAL_PADDING).max(16.0);
        let inner_height = (modal_height - 2.0 * MODAL_PADDING).max(16.0);
        let (panel_fill, border_stroke, extreme_bg_color, weak_text_color) = {
            let visuals = &ctx.global_style().visuals;
            (
                visuals.panel_fill,
                visuals.widgets.noninteractive.bg_stroke,
                visuals.extreme_bg_color,
                visuals.weak_text_color(),
            )
        };
        let frame = egui::Frame::new()
            .fill(panel_fill)
            .stroke(border_stroke)
            .corner_radius(12)
            .inner_margin(MODAL_PADDING);
        let dialog_label = match &self.content {
            Content::Svg { .. } => "Expanded generated image",
            Content::Media { .. } => "Attachment preview",
        };
        let mut action = None;

        let modal = egui::Modal::new(egui::Id::unique("image-lightbox"))
            .frame(frame)
            .backdrop_color(Color32::from_black_alpha(196))
            .show(ctx, |modal_ui| {
                let inner_size = egui::vec2(inner_width, inner_height);
                modal_ui.set_min_size(inner_size);
                modal_ui.set_max_size(inner_size);

                self.header(modal_ui, image_cache, export_busy, &mut action);
                modal_ui.separator();
                modal_ui.add_space(CANVAS_PADDING);

                let canvas_rect = modal_ui.available_rect_before_wrap();
                let (_, canvas_rect) = modal_ui.allocate_space(canvas_rect.size());
                modal_ui
                    .painter()
                    .rect_filled(canvas_rect, 8.0, extreme_bg_color);
                if canvas_rect.width() <= 16.0 || canvas_rect.height() <= 16.0 {
                    return;
                }
                let target_rect =
                    aspect_fit_rect(canvas_rect.shrink(CANVAS_PADDING), self.intrinsic_size);
                let bounds = canvas_rect.shrink(CANVAS_PADDING);
                match &self.content {
                    Content::Svg { svg, .. } => {
                        show_svg_canvas(
                            ctx,
                            modal_ui,
                            weak_text_color,
                            image_cache,
                            svg,
                            target_rect,
                            bounds,
                            canvas_rect,
                        );
                    }
                    Content::Media {
                        frames, current, ..
                    } => {
                        if let Some((_, url, hash)) = frames.get(*current)
                            && let Some(tex) =
                                image_cache.prehashed_data_url_texture(ctx, url, *hash)
                        {
                            paint_fitted_texture(modal_ui, bounds, &tex);
                        } else {
                            let mut unavailable_ui =
                                modal_ui.new_child(egui::UiBuilder::new().max_rect(bounds).layout(
                                    egui::Layout::centered_and_justified(egui::Direction::TopDown),
                                ));
                            unavailable_ui.label(
                                RichText::new("Attachment preview unavailable.")
                                    .small()
                                    .weak(),
                            );
                        }
                    }
                }
            });
        modal
            .response
            .widget_info(|| egui::WidgetInfo::labeled(egui::Role::Dialog, true, dialog_label));
        if action.is_none() && modal.should_close() {
            action = Some(LightboxAction::Close);
        }

        action
    }

    fn header(
        &mut self,
        modal_ui: &mut egui::Ui,
        image_cache: &ImageCache,
        export_busy: bool,
        action: &mut Option<LightboxAction>,
    ) {
        let mut frame_step: isize = 0;
        egui::Sides::new()
            .height(HEADER_HEIGHT)
            .shrink_left()
            .truncate()
            .show(
                modal_ui,
                |left| match &self.content {
                    Content::Svg { .. } => {
                        left.heading("Generated image");
                    }
                    Content::Media {
                        title,
                        frames,
                        current,
                    } => {
                        left.add(egui::Label::new(RichText::new(title).heading()).truncate());
                        if let Some((frame_label, _, _)) = frames.get(*current)
                            && !frame_label.is_empty()
                        {
                            left.label(RichText::new(frame_label).small().weak());
                        }
                    }
                },
                |buttons| {
                    if buttons.add(controls::action_button("Close")).clicked() {
                        *action = Some(LightboxAction::Close);
                    }
                    match &self.content {
                        Content::Svg {
                            svg,
                            suggested_stem,
                        } => {
                            let save_enabled = !export_busy && !image_cache.is_rejected(svg);
                            let save = buttons
                                .add_enabled(save_enabled, controls::quiet_button("Save image…"))
                                .on_hover_text("Save image as PNG or SVG")
                                .on_disabled_hover_text(if export_busy {
                                    "Image export is currently in progress."
                                } else {
                                    "SVG preview is unavailable for export."
                                });
                            if save.clicked() {
                                *action = Some(LightboxAction::Save {
                                    svg: svg.clone(),
                                    suggested_stem: suggested_stem.clone(),
                                });
                            }
                        }
                        Content::Media { frames, .. } if frames.len() > 1 => {
                            if buttons.add(controls::quiet_button("Next frame")).clicked() {
                                frame_step = 1;
                            }
                            if buttons
                                .add(controls::quiet_button("Previous frame"))
                                .clicked()
                            {
                                frame_step = -1;
                            }
                        }
                        Content::Media { .. } => {}
                    }
                },
            );
        if frame_step != 0
            && let Content::Media {
                frames, current, ..
            } = &mut self.content
            && !frames.is_empty()
        {
            *current = if frame_step > 0 {
                (*current + 1) % frames.len()
            } else {
                current.checked_sub(1).unwrap_or(frames.len() - 1)
            };
        }
    }
}

fn dimension_vec(width: u32, height: u32) -> Vec2 {
    let clamped_w = u16::try_from(width).unwrap_or(u16::MAX).max(1);
    let clamped_h = u16::try_from(height).unwrap_or(u16::MAX).max(1);
    egui::vec2(f32::from(clamped_w), f32::from(clamped_h))
}

#[expect(
    clippy::too_many_arguments,
    reason = "SVG canvas helper isolates fallback scrolling from modal framing."
)]
fn show_svg_canvas(
    ctx: &egui::Context,
    modal_ui: &mut egui::Ui,
    weak_text_color: Color32,
    image_cache: &mut ImageCache,
    svg: &PrehashedSvg,
    target_rect: egui::Rect,
    bounds: egui::Rect,
    canvas_rect: egui::Rect,
) {
    match image_cache.get_or_request(ctx, svg, target_rect.size()) {
        RasterSlot::Ready(tex) => paint_fitted_texture(modal_ui, bounds, &tex),
        RasterSlot::Loading {
            fallback: Some(tex),
        } => {
            paint_fitted_texture(modal_ui, bounds, &tex);
            let badge = egui::Rect::from_min_size(
                canvas_rect.max - egui::vec2(28.0, 28.0),
                Vec2::splat(20.0),
            );
            controls::ThrottledSpinner::new().paint_at(modal_ui, badge);
        }
        RasterSlot::Loading { fallback: None } => {
            controls::ThrottledSpinner::new().paint_at(
                modal_ui,
                egui::Rect::from_center_size(canvas_rect.center(), Vec2::splat(28.0)),
            );
        }
        RasterSlot::FallbackSource => {
            let text_rect = canvas_rect.shrink(12.0);
            let mut fallback_ui = modal_ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(text_rect)
                    .layout(egui::Layout::top_down(egui::Align::Min)),
            );
            fallback_ui.set_clip_rect(text_rect.intersect(modal_ui.clip_rect()));
            fallback_ui.label(
                RichText::new("SVG preview unavailable — source:")
                    .small()
                    .weak(),
            );
            fallback_ui.add_space(4.0);
            egui::ScrollArea::vertical()
                .id_salt("lightbox-svg-source")
                .show(&mut fallback_ui, |ui| {
                    ui.add(
                        egui::Label::new(
                            RichText::new(&**svg)
                                .monospace()
                                .small()
                                .color(weak_text_color),
                        )
                        .selectable(true)
                        .wrap(),
                    );
                });
        }
    }
}
