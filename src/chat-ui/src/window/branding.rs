//! Compact sidebar identity with the README-inspired native vector seedling.
use super::egui;
use egui::{Color32, Pos2, Stroke, Vec2, epaint::CubicBezierShape};
use std::sync::{Arc, LazyLock};

const BRAND_NAME: &str = "Snapdragon Bonsai";
const BRAND_TAGLINE: &str = "Your private, local AI companion";
const BRAND_TOOLTIP: &str = concat!(
    "Snapdragon Bonsai",
    " - ",
    "Your private, local AI companion"
);

#[derive(Clone)]
struct BrandingGalleys {
    text_color: Color32,
    weak_color: Color32,
    pixels_per_point_bits: u32,
    inline: Arc<egui::Galley>,
    stacked: Arc<egui::Galley>,
}

fn cached_galleys(ui: &egui::Ui) -> BrandingGalleys {
    let text_color = ui.visuals().text_color();
    let weak_color = ui.visuals().weak_text_color();
    let pixels_per_point_bits = ui.ctx().pixels_per_point().to_bits();
    let cache_id = egui::Id::unique("branding-logo-galleys");
    if let Some(cached) = ui
        .ctx()
        .data(|data| data.get_temp::<BrandingGalleys>(cache_id))
        && cached.text_color == text_color
        && cached.weak_color == weak_color
        && cached.pixels_per_point_bits == pixels_per_point_bits
    {
        return cached;
    }
    let inline_job = wording(ui, " - ");
    let stacked_job = wording(ui, "\n");
    let (inline, stacked) =
        ui.fonts_mut(|fonts| (fonts.layout_job(inline_job), fonts.layout_job(stacked_job)));
    let created = BrandingGalleys {
        text_color,
        weak_color,
        pixels_per_point_bits,
        inline,
        stacked,
    };
    let result = created.clone();
    ui.ctx()
        .data_mut(|data| data.insert_temp(cache_id, created));
    result
}

pub(super) fn logo(ui: &mut egui::Ui) {
    super::navigation::bounded_width(ui, |ui| {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 9.0;
            mark(ui);
            let galleys = cached_galleys(ui);
            let galley = if galleys.inline.size().x <= ui.available_width() {
                galleys.inline
            } else {
                galleys.stacked
            };
            // Keep both lines beside the seedling, using text line spacing only.
            ui.add(egui::Label::new(galley).extend())
                .on_hover_text(BRAND_TOOLTIP);
        });
    });
}

pub(super) fn logo_mark(ui: &mut egui::Ui) {
    super::navigation::bounded_width(ui, |ui| {
        ui.allocate_ui_with_layout(
            egui::vec2(ui.available_width(), ui.spacing().interact_size.y.max(24.0)),
            egui::Layout::left_to_right(egui::Align::Center).with_main_wrap(false),
            |ui| {
                ui.spacing_mut().item_spacing.x = 0.0;
                let inset = ((ui.available_width() - 24.0) * 0.5).max(0.0);
                ui.add_space(inset);
                mark(ui).on_hover_text(BRAND_TOOLTIP);
            },
        );
    });
}

fn wording(ui: &egui::Ui, separator: &str) -> egui::text::LayoutJob {
    let mut text = egui::text::LayoutJob::default();
    for span in [
        super::controls::strong_text(ui, BRAND_NAME, 13.5),
        egui::RichText::new(format!("{separator}{BRAND_TAGLINE}"))
            .size(11.5)
            .weak(),
    ] {
        span.append_to(
            &mut text,
            ui.style(),
            egui::FontSelection::Default,
            egui::Align::Center,
        );
    }
    text
}

static UNIT_LEAVES: LazyLock<[Vec<Vec2>; 2]> = LazyLock::new(|| {
    let flatten = |points: [(f32, f32); 6]| {
        let [base, first, second, tip, third, fourth] = points.map(|(x, y)| Pos2::new(x, y));
        let curve = |segment| {
            CubicBezierShape::from_points_stroke(segment, false, Color32::TRANSPARENT, Stroke::NONE)
                .flatten(Some(0.1))
        };
        let mut outline = curve([base, first, second, tip]);
        outline.extend(curve([tip, third, fourth, base]).into_iter().skip(1));
        // The polygon closes itself; duplicate endpoints interrupt edge feathering.
        let _closing_point = outline.pop();
        outline.into_iter().map(|pos| pos.to_vec2()).collect()
    };
    [
        flatten([
            (11.8, 13.5),
            (6.5, 14.0),
            (3.0, 11.5),
            (2.5, 6.0),
            (8.0, 5.5),
            (11.8, 8.0),
        ]),
        flatten([
            (12.0, 12.0),
            (11.5, 6.5),
            (15.5, 2.5),
            (21.5, 2.5),
            (22.0, 8.5),
            (18.0, 12.5),
        ]),
    ]
});

pub(super) fn paint_seedling_badge(ui: &egui::Ui, rect: egui::Rect, corner_radius: f32) {
    let painter = ui.painter_at(rect);
    let visuals = ui.visuals();
    let border = if super::appearance::is_high_contrast(visuals) {
        visuals.selection.stroke
    } else {
        Stroke::new(1.0, visuals.selection.stroke.color.gamma_multiply(0.18))
    };
    painter.rect(
        rect,
        corner_radius,
        visuals.selection.bg_fill,
        border,
        egui::StrokeKind::Inside,
    );
    let inner = rect.shrink(rect.width() * 0.16);
    let ink = visuals.selection.stroke.color;
    let scale = inner.width() / 24.0;
    let point = |x, y| inner.min + egui::vec2(x, y) * scale;
    painter.add(CubicBezierShape::from_points_stroke(
        [
            point(12.0, 21.0),
            point(12.0, 16.5),
            point(11.0, 13.0),
            point(15.5, 8.5),
        ],
        false,
        Color32::TRANSPARENT,
        Stroke::new((scale * 1.9).clamp(1.2, 3.2), ink),
    ));
    for unit_outline in UNIT_LEAVES.iter() {
        let outline: Vec<Pos2> = unit_outline
            .iter()
            .map(|offset| inner.min + *offset * scale)
            .collect();
        painter.add(egui::Shape::convex_polygon(outline, ink, Stroke::NONE));
    }
}

fn mark(ui: &mut egui::Ui) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(24.0), egui::Sense::hover());
    response
        .widget_info(|| egui::WidgetInfo::labeled(egui::Role::Image, ui.is_enabled(), BRAND_NAME));
    if ui.is_rect_visible(rect) {
        paint_seedling_badge(ui, rect, 12.0);
    }
    response
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui_kittest::{
        Harness,
        kittest::{NodeT as _, Queryable as _},
    };

    #[test]
    fn sidebar_logo_displays_snapdragon_bonsai_label_and_mark() {
        let mut harness = Harness::builder()
            .with_size([240.0, 80.0])
            .with_context_setup(super::super::configure_test_context)
            .build_ui(|ui| {
                logo(ui);
            });
        harness.run();
        let _ = harness.get_by_role_and_label(egui::Role::Image, "Snapdragon Bonsai");
        assert!(harness.query_all_by_role(egui::Role::Label).any(|node| {
            node.accesskit_node()
                .value()
                .or_else(|| node.accesskit_node().label())
                .is_some_and(|text| {
                    text.contains("Snapdragon Bonsai")
                        && text.contains("Your private, local AI companion")
                })
        }));
    }

    #[test]
    fn collapsed_logo_mark_displays_seedling_image_in_narrow_rail() {
        let mut harness = Harness::builder()
            .with_size([36.0, 60.0])
            .with_context_setup(super::super::configure_test_context)
            .build_ui(|ui| {
                logo_mark(ui);
            });
        harness.run();
        let image = harness.get_by_role_and_label(egui::Role::Image, "Snapdragon Bonsai");
        let rect = image.rect();
        assert!((rect.width() - 24.0).abs() < 0.5);
        assert!((rect.height() - 24.0).abs() < 0.5);
        assert!(rect.right() <= 36.5);
    }
}
