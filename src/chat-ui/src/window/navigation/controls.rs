//! Navigation chrome returns responses without changing application state.
use crate::window::{appearance, controls, egui};

pub(super) fn navigation_toggle(ui: &mut egui::Ui, label: &str) -> egui::Response {
    let response = ui
        .add(
            controls::quiet_button("")
                .min_size(egui::Vec2::splat(36.0))
                .corner_radius(8),
        )
        .accessible_name(label)
        .on_hover_text(format!("{label} · Ctrl+Shift+B"))
        .on_hover_cursor(egui::CursorIcon::PointingHand);
    let rect = egui::Rect::from_center_size(response.rect.center(), egui::vec2(18.0, 16.0));
    let mut stroke = ui.style().interact(&response).fg_stroke;
    stroke.width = 1.35;
    let divider = rect.left() + 6.0;
    let painter = ui.painter_at(response.rect);
    if !appearance::is_high_contrast(ui.visuals()) {
        let pane_rect = egui::Rect::from_min_max(rect.min, egui::pos2(divider, rect.bottom()));
        painter.rect_filled(
            pane_rect,
            egui::CornerRadius {
                nw: 3,
                sw: 3,
                ne: 0,
                se: 0,
            },
            stroke.color.gamma_multiply(0.16),
        );
    }
    painter.rect_stroke(rect, 3.5, stroke, egui::StrokeKind::Middle);
    painter.line_segment(
        [
            egui::pos2(divider, rect.top()),
            egui::pos2(divider, rect.bottom()),
        ],
        stroke,
    );
    response
}

pub(super) fn drawer_header(ui: &mut egui::Ui) -> egui::Response {
    ui.horizontal(|ui| {
        ui.label(controls::strong_text(ui, "Conversations", 18.0));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let response = ui
                .add(controls::quiet_button("").min_size(egui::Vec2::splat(36.0)))
                .accessible_name("Close conversations")
                .on_hover_text("Close conversations · Escape")
                .on_hover_cursor(egui::CursorIcon::PointingHand);
            let color = ui.style().interact(&response).fg_stroke.color;
            controls::paint_close_icon(ui, response.rect, color);
            response
        })
        .inner
    })
    .inner
}
