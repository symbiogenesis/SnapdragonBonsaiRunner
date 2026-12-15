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
const MIN_ZOOM: f32 = 0.25;
const MAX_ZOOM: f32 = 4.0;
const ZOOM_STEP: f32 = 1.25;

#[derive(Clone, Copy, Debug, PartialEq)]
enum ZoomMode {
    Fit,
    Scale(f32),
}

impl ZoomMode {
    const fn factor(self) -> f32 {
        match self {
            Self::Fit => 1.0,
            Self::Scale(scale) => scale,
        }
    }

    const fn is_fit(self) -> bool {
        matches!(self, Self::Fit)
    }

    fn zoomed_in(self) -> Self {
        let next = (self.factor() * ZOOM_STEP).min(MAX_ZOOM);
        if (next - 1.0).abs() < 0.01 {
            Self::Fit
        } else {
            Self::Scale(next)
        }
    }

    fn zoomed_out(self) -> Self {
        let next = (self.factor() / ZOOM_STEP).max(MIN_ZOOM);
        if (next - 1.0).abs() < 0.01 {
            Self::Fit
        } else {
            Self::Scale(next)
        }
    }
}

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
    zoom: ZoomMode,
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
            zoom: ZoomMode::Fit,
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
                    zoom: ZoomMode::Fit,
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
                    zoom: ZoomMode::Fit,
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
                    zoom: ZoomMode::Fit,
                    content: Content::Media {
                        title: attachment.name().to_owned(),
                        frames,
                        current: 0,
                    },
                })
            }
        }
    }

    #[cfg(test)]
    pub(super) const fn zoom_factor(&self) -> f32 {
        self.zoom.factor()
    }

    #[cfg(test)]
    pub(super) const fn is_fit(&self) -> bool {
        self.zoom.is_fit()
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
                let bounds = canvas_rect.shrink(CANVAS_PADDING);
                let zoom_factor = self.zoom.factor();
                match &self.content {
                    Content::Svg { svg, .. } => {
                        let fit_size = aspect_fit_rect(bounds, self.intrinsic_size).size();
                        let request_size = fit_size * zoom_factor;
                        show_svg_canvas(
                            ctx,
                            modal_ui,
                            weak_text_color,
                            image_cache,
                            svg,
                            self.intrinsic_size,
                            request_size,
                            zoom_factor,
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
                            paint_zoomed_texture(
                                modal_ui,
                                bounds,
                                self.intrinsic_size,
                                zoom_factor,
                                &tex,
                            );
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
        let zoom_available = match &self.content {
            Content::Svg { svg, .. } => !image_cache.is_rejected(svg),
            Content::Media { .. } => true,
        };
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
                    let can_zoom_in = zoom_available && self.zoom.factor() < MAX_ZOOM - 0.01;
                    if buttons
                        .add_enabled(
                            can_zoom_in,
                            controls::quiet_button("+").min_size(Vec2::splat(28.0)),
                        )
                        .accessible_name("Zoom in")
                        .on_hover_text("Zoom in")
                        .clicked()
                    {
                        self.zoom = self.zoom.zoomed_in();
                    }
                    let can_fit = zoom_available && !self.zoom.is_fit();
                    if buttons
                        .add_enabled(
                            can_fit,
                            controls::quiet_button("Fit").min_size(egui::vec2(0.0, 28.0)),
                        )
                        .on_hover_text("Fit image to window")
                        .clicked()
                    {
                        self.zoom = ZoomMode::Fit;
                    }
                    let can_zoom_out = zoom_available && self.zoom.factor() > MIN_ZOOM + 0.01;
                    if buttons
                        .add_enabled(
                            can_zoom_out,
                            controls::quiet_button("−").min_size(Vec2::splat(28.0)),
                        )
                        .accessible_name("Zoom out")
                        .on_hover_text("Zoom out")
                        .clicked()
                    {
                        self.zoom = self.zoom.zoomed_out();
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

fn show_zoomed_canvas(
    modal_ui: &mut egui::Ui,
    bounds: egui::Rect,
    base_size: Vec2,
    zoom_factor: f32,
    paint: impl FnOnce(&mut egui::Ui, egui::Rect),
) {
    let fit_size = aspect_fit_rect(bounds, base_size).size();
    let display_size = fit_size * zoom_factor;
    if display_size.x <= bounds.width() + 0.5 && display_size.y <= bounds.height() + 0.5 {
        let target = egui::Rect::from_center_size(bounds.center(), display_size);
        paint(modal_ui, target);
        return;
    }
    let mut scroll_ui = modal_ui.new_child(
        egui::UiBuilder::new()
            .id_salt("lightbox-canvas-wrap")
            .max_rect(bounds)
            .layout(egui::Layout::top_down(egui::Align::Min)),
    );
    scroll_ui.set_clip_rect(bounds.intersect(modal_ui.clip_rect()));
    egui::ScrollArea::both()
        .id_salt("lightbox-zoom-scroll")
        .auto_shrink([false, false])
        .show(&mut scroll_ui, |ui| {
            let canvas_size = egui::vec2(
                display_size.x.max(bounds.width()),
                display_size.y.max(bounds.height()),
            );
            let (_, content_rect) = ui.allocate_space(canvas_size);
            let target = egui::Rect::from_center_size(content_rect.center(), display_size);
            paint(ui, target);
        });
}

fn paint_zoomed_texture(
    modal_ui: &mut egui::Ui,
    bounds: egui::Rect,
    intrinsic_size: Vec2,
    zoom_factor: f32,
    tex: &egui::TextureHandle,
) {
    let base_size = if intrinsic_size.x > 0.0 && intrinsic_size.y > 0.0 {
        intrinsic_size
    } else {
        tex.resolution_vec2()
    };
    show_zoomed_canvas(modal_ui, bounds, base_size, zoom_factor, |ui, target| {
        paint_fitted_texture(ui, target, tex);
    });
}

#[expect(
    clippy::too_many_arguments,
    reason = "SVG canvas helper isolates zoom scrolling and fallback scrolling from modal framing."
)]
fn show_svg_canvas(
    ctx: &egui::Context,
    modal_ui: &mut egui::Ui,
    weak_text_color: Color32,
    image_cache: &mut ImageCache,
    svg: &PrehashedSvg,
    intrinsic_size: Vec2,
    request_size: Vec2,
    zoom_factor: f32,
    bounds: egui::Rect,
    canvas_rect: egui::Rect,
) {
    match image_cache.get_or_request(ctx, svg, request_size) {
        RasterSlot::Ready(tex) => {
            paint_zoomed_texture(modal_ui, bounds, intrinsic_size, zoom_factor, &tex);
        }
        RasterSlot::Loading {
            fallback: Some(tex),
        } => {
            paint_zoomed_texture(modal_ui, bounds, intrinsic_size, zoom_factor, &tex);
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

#[cfg(test)]
mod tests {
    use super::*;
    use egui_kittest::{
        Harness,
        kittest::{NodeT as _, Queryable as _},
    };

    struct LightboxFixture {
        lightbox: Lightbox,
        cache: ImageCache,
        export_busy: bool,
        actions: Vec<LightboxAction>,
    }

    fn lightbox_harness(
        size: [f32; 2],
        svg: &str,
        intrinsic: Vec2,
    ) -> Harness<'static, LightboxFixture> {
        let lightbox = Lightbox::new(
            PrehashedSvg::from_str(svg),
            intrinsic,
            "bonsai-image-1".to_owned(),
        );
        Harness::builder()
            .with_size(size)
            .with_max_steps(8)
            .with_context_setup(super::super::configure_test_context)
            .build_ui_state(
                |ui, fixture: &mut LightboxFixture| {
                    fixture.cache.poll(ui.ctx());
                    if let Some(action) =
                        fixture
                            .lightbox
                            .show(ui.ctx(), &mut fixture.cache, fixture.export_busy)
                    {
                        fixture.actions.push(action);
                    }
                },
                LightboxFixture {
                    lightbox,
                    cache: ImageCache::default(),
                    export_busy: false,
                    actions: Vec::new(),
                },
            )
    }

    fn collect_image_meshes(shape: &egui::Shape, out: &mut Vec<(egui::TextureId, egui::Rect)>) {
        match shape {
            egui::Shape::Vec(children) => {
                for child in children {
                    collect_image_meshes(child, out);
                }
            }
            egui::Shape::Mesh(mesh) if mesh.texture_id != egui::TextureId::default() => {
                let mut iter = mesh.vertices.iter().map(|vertex| vertex.pos);
                if let Some(first) = iter.next() {
                    let mut rect = egui::Rect::from_min_max(first, first);
                    for pos in iter {
                        rect.extend_with(pos);
                    }
                    out.push((mesh.texture_id, rect));
                }
            }
            _ => {}
        }
    }

    fn painted_lightbox_image<T>(harness: &Harness<'_, T>) -> (egui::TextureId, egui::Rect) {
        let mut meshes = Vec::new();
        for clipped in &harness.output().shapes {
            collect_image_meshes(&clipped.shape, &mut meshes);
        }
        assert_eq!(
            meshes.len(),
            1,
            "expected exactly one painted lightbox image"
        );
        meshes[0]
    }

    #[test]
    fn lightbox_zoom_fit_and_header_export_controls_work_at_desktop_and_minimum_widths() {
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" width="240" height="160"><rect width="240" height="160" fill="#2a9d8f"/></svg>"##;
        for size in [[1080.0, 780.0], [480.0, 480.0]] {
            let mut chat = lightbox_harness(size, svg, egui::vec2(240.0, 160.0));
            chat.run();

            assert!(chat.state().lightbox.is_fit());
            assert!(
                chat.get_by_role_and_label(egui::Role::Button, "Fit")
                    .accesskit_node()
                    .is_disabled()
            );
            let (fit_tex, fit_rect) = painted_lightbox_image(&chat);

            chat.get_by_role_and_label(egui::Role::Button, "Zoom in")
                .click();
            chat.run();
            assert!(!chat.state().lightbox.is_fit());
            assert!(chat.state().lightbox.zoom_factor() > 1.0);
            assert!(
                !chat
                    .get_by_role_and_label(egui::Role::Button, "Fit")
                    .accesskit_node()
                    .is_disabled()
            );
            let (_, zoomed_in_rect) = painted_lightbox_image(&chat);
            assert!(zoomed_in_rect.width() > fit_rect.width() + 10.0);
            assert!(zoomed_in_rect.height() > fit_rect.height() + 10.0);

            chat.get_by_role_and_label(egui::Role::Button, "Zoom out")
                .click();
            chat.run();
            assert!(chat.state().lightbox.is_fit());
            chat.get_by_role_and_label(egui::Role::Button, "Zoom out")
                .click();
            chat.run();
            assert!(chat.state().lightbox.zoom_factor() < 1.0);
            let (_, zoomed_out_rect) = painted_lightbox_image(&chat);
            assert!(zoomed_out_rect.width() < fit_rect.width() - 10.0);
            assert!(zoomed_out_rect.height() < fit_rect.height() - 10.0);

            chat.get_by_role_and_label(egui::Role::Button, "Fit")
                .click();
            chat.run();
            assert!(chat.state().lightbox.is_fit());
            let (restored_tex, restored_rect) = painted_lightbox_image(&chat);
            assert_eq!(restored_tex, fit_tex);
            assert!((restored_rect.width() - fit_rect.width()).abs() < 1.0);
            assert!((restored_rect.height() - fit_rect.height()).abs() < 1.0);

            // Header Save image… emits LightboxAction::Save and disables while export_busy is true.
            chat.get_by_role_and_label(egui::Role::Button, "Save image…")
                .click();
            chat.run();
            assert_eq!(chat.state().actions.len(), 1);
            assert!(matches!(
                &chat.state().actions[0],
                LightboxAction::Save { svg: saved_svg, suggested_stem }
                    if &**saved_svg == svg && suggested_stem == "bonsai-image-1"
            ));

            chat.state_mut().export_busy = true;
            chat.run();
            assert!(
                chat.get_by_role_and_label(egui::Role::Button, "Save image…")
                    .accesskit_node()
                    .is_disabled()
            );
            chat.state_mut().export_busy = false;
            chat.run();

            chat.get_by_role_and_label(egui::Role::Button, "Close")
                .click();
            chat.run();
            assert!(matches!(
                chat.state().actions.last(),
                Some(LightboxAction::Close)
            ));
        }
    }

    #[test]
    fn lightbox_disables_export_and_zoom_when_svg_is_rejected() {
        let hostile = r#"<svg xmlns="http://www.w3.org/2000/svg" width="120" height="80"><script>alert(1)</script></svg>"#;
        let mut chat = lightbox_harness([800.0, 600.0], hostile, egui::vec2(120.0, 80.0));
        chat.run();

        assert!(
            chat.get_by_label("SVG preview unavailable — source:")
                .rect()
                .is_positive()
        );
        for disabled_label in ["Save image…", "Zoom in", "Zoom out", "Fit"] {
            assert!(
                chat.get_by_role_and_label(egui::Role::Button, disabled_label)
                    .accesskit_node()
                    .is_disabled(),
                "{disabled_label} must be disabled when SVG is rejected"
            );
        }
    }

    #[test]
    fn lightbox_reuses_inline_card_texture_and_bounds_zoom_levels() {
        struct ReuseFixture {
            svg: PrehashedSvg,
            cache: ImageCache,
            lightbox: Option<Lightbox>,
            inline_tex: Option<egui::TextureId>,
        }

        let raw_svg = r##"<svg xmlns="http://www.w3.org/2000/svg" width="240" height="160"><rect width="240" height="160" fill="#2a9d8f"/></svg>"##;
        let svg = PrehashedSvg::from_str(raw_svg);
        let mut chat = Harness::builder()
            .with_size([480.0, 480.0])
            .with_max_steps(8)
            .with_context_setup(super::super::configure_test_context)
            .build_ui_state(
                |ui, fixture: &mut ReuseFixture| {
                    fixture.cache.poll(ui.ctx());
                    if let Some(lightbox) = fixture.lightbox.as_mut() {
                        let _ = lightbox.show(ui.ctx(), &mut fixture.cache, false);
                    } else if let RasterSlot::Ready(tex) = fixture.cache.get_or_request(
                        ui.ctx(),
                        &fixture.svg,
                        egui::vec2(420.0, 280.0),
                    ) {
                        fixture.inline_tex = Some(tex.id());
                    }
                },
                ReuseFixture {
                    svg: svg.clone(),
                    cache: ImageCache::default(),
                    lightbox: None,
                    inline_tex: None,
                },
            );
        chat.run();
        let inline_tex = chat.state().inline_tex;
        assert!(inline_tex.is_some());

        chat.state_mut().lightbox = Some(Lightbox::new(
            svg,
            egui::vec2(240.0, 160.0),
            "bonsai-image-1".to_owned(),
        ));
        chat.run();

        let (fit_tex, _) = painted_lightbox_image(&chat);
        assert_eq!(Some(fit_tex), inline_tex);

        for _ in 0..8 {
            if chat
                .get_by_role_and_label(egui::Role::Button, "Zoom in")
                .accesskit_node()
                .is_disabled()
            {
                break;
            }
            chat.get_by_role_and_label(egui::Role::Button, "Zoom in")
                .click();
            chat.run();
        }
        assert!(
            chat.get_by_role_and_label(egui::Role::Button, "Zoom in")
                .accesskit_node()
                .is_disabled()
        );
        let zoom_in_factor = chat
            .state()
            .lightbox
            .as_ref()
            .map_or(0.0, Lightbox::zoom_factor);
        assert!(zoom_in_factor <= MAX_ZOOM + f32::EPSILON);

        chat.get_by_role_and_label(egui::Role::Button, "Fit")
            .click();
        chat.run();
        assert_eq!(Some(painted_lightbox_image(&chat).0), inline_tex);

        for _ in 0..8 {
            if chat
                .get_by_role_and_label(egui::Role::Button, "Zoom out")
                .accesskit_node()
                .is_disabled()
            {
                break;
            }
            chat.get_by_role_and_label(egui::Role::Button, "Zoom out")
                .click();
            chat.run();
        }
        assert!(
            chat.get_by_role_and_label(egui::Role::Button, "Zoom out")
                .accesskit_node()
                .is_disabled()
        );
        let zoom_out_factor = chat
            .state()
            .lightbox
            .as_ref()
            .map_or(0.0, Lightbox::zoom_factor);
        assert!(zoom_out_factor >= MIN_ZOOM - f32::EPSILON);

        chat.get_by_role_and_label(egui::Role::Button, "Fit")
            .click();
        chat.run();
        assert_eq!(Some(painted_lightbox_image(&chat).0), inline_tex);
    }
}
