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
    let stroke = ui.style().interact(&response).fg_stroke;
    crate::window::icons::paint_sidebar_toggle(
        ui,
        response.rect,
        stroke.color,
        appearance::is_high_contrast(ui.visuals()),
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
