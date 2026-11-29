//! Navigation chrome returns responses without changing application state.
use crate::window::{appearance, controls, egui};

pub(super) const NAV_BUTTON_SIZE: f32 = 36.0;

pub(super) fn navigation_toggle(ui: &mut egui::Ui, label: &str) -> egui::Response {
    let response = ui
        .add(
            controls::quiet_button("")
                .min_size(egui::Vec2::splat(NAV_BUTTON_SIZE))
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

pub(super) fn settings_icon_button(ui: &mut egui::Ui, pending: bool) -> egui::Response {
    let response = ui
        .add(
            controls::quiet_button("")
                .min_size(egui::Vec2::splat(NAV_BUTTON_SIZE))
                .corner_radius(8),
        )
        .accessible_name(if pending {
            "Settings, update pending"
        } else {
            "Settings"
        });
    let stroke = ui.style().interact(&response).fg_stroke;
    crate::window::icons::paint_settings_gear(ui, response.rect, stroke.color);
    if pending {
        let center = egui::pos2(response.rect.right() - 8.0, response.rect.top() + 8.0);
        if !appearance::is_high_contrast(ui.visuals()) {
            ui.painter()
                .circle_filled(center, 5.0, ui.visuals().window_fill);
        }
        ui.painter()
            .circle_filled(center, 3.5, appearance::accent_dot_color(ui.visuals()));
    }
    response
        .on_hover_text(if pending {
            "Settings · update pending"
        } else {
            "Settings"
        })
        .on_hover_cursor(egui::CursorIcon::PointingHand)
}

pub(super) fn new_conversation_icon_button(ui: &mut egui::Ui, enabled: bool) -> egui::Response {
    ui.add_enabled_ui(enabled, |ui| {
        let response = ui
            .add(
                controls::quiet_button("")
                    .min_size(egui::Vec2::splat(NAV_BUTTON_SIZE))
                    .corner_radius(8),
            )
            .accessible_name("+ New conversation")
            .on_hover_text("New conversation · Ctrl+N")
            .on_hover_cursor(egui::CursorIcon::PointingHand);
        let stroke = ui.style().interact(&response).fg_stroke;
        crate::window::icons::paint_plus(ui, response.rect, stroke.color);
        response
    })
    .inner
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
