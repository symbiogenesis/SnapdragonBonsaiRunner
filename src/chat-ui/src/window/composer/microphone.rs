//! Microphone presentation has no access to capture or application state.
use super::{controls, egui};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Phase {
    Idle,
    Preparing,
    Recording,
    Finishing,
}

pub(super) fn button(ui: &mut egui::Ui, phase: Phase, enabled: bool) -> egui::Response {
    let active = matches!(phase, Phase::Recording | Phase::Finishing);
    let hover_text = match phase {
        Phase::Finishing => "Cancel voice message · Escape",
        Phase::Recording => "Finish recording and transcribe · Escape cancels",
        Phase::Preparing => "Preparing speech automatically.",
        Phase::Idle => "Record a voice message · Qwen3-ASR 1.7B",
    };
    let response = ui
        .scope(|ui| {
            ui.spacing_mut().interact_size = egui::Vec2::splat(34.0);
            ui.spacing_mut().button_padding = egui::Vec2::ZERO;
            ui.add_enabled(
                enabled,
                controls::quiet_button(())
                    .min_size(egui::Vec2::splat(34.0))
                    .corner_radius(17)
                    .frame_when_inactive(active)
                    .selected(active),
            )
        })
        .inner
        .accessible_name("Microphone")
        .on_hover_text(hover_text)
        .on_disabled_hover_text(hover_text)
        .on_hover_cursor(egui::CursorIcon::PointingHand);
    let center = response.rect.center();
    let mut stroke = if active && response.enabled() {
        ui.visuals().selection.stroke
    } else {
        ui.style().interact(&response).fg_stroke
    };
    stroke.width = 1.5;
    if matches!(phase, Phase::Preparing | Phase::Finishing) {
        controls::ThrottledSpinner::new()
            .color(stroke.color)
            .paint_at(
                ui,
                egui::Rect::from_center_size(center, egui::Vec2::splat(20.0)),
            );
    } else if phase == Phase::Recording {
        super::super::icons::paint_stop_square(
            ui,
            egui::Rect::from_center_size(center, egui::Vec2::splat(16.0)),
            stroke.color,
        );
    } else {
        super::super::icons::paint_microphone(ui, response.rect, stroke.color);
    }
    response
}
