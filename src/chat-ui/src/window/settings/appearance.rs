//! Device appearance editing; persistence remains with the window.
use super::super::appearance;
use super::{RichText, State, controls, egui, settings_card};

impl State {
    pub(super) fn appearance_preferences(&mut self, ui: &mut egui::Ui) {
        if appearance_preferences(ui, &mut self.appearance) {
            self.appearance_changed(ui.ctx());
        }
    }
}

fn appearance_preferences(ui: &mut egui::Ui, preferences: &mut appearance::Preferences) -> bool {
    let before = *preferences;
    settings_card(ui, |ui| {
        ui.label(controls::strong_text(ui, "Theme", 15.0));
        ui.add_space(8.0);
        let trough_fill = if appearance::is_high_contrast(ui.visuals()) {
            ui.visuals().panel_fill
        } else if ui.visuals().dark_mode {
            ui.visuals().window_fill
        } else {
            ui.visuals().faint_bg_color
        };
        egui::Frame::new()
            .fill(trough_fill)
            .stroke(ui.visuals().widgets.noninteractive.bg_stroke)
            .corner_radius(10)
            .inner_margin(egui::Margin::same(3))
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                ui.horizontal_wrapped(|ui| {
                    for theme in appearance::Theme::ALL {
                        let selected = preferences.theme == theme;
                        let high_contrast = appearance::is_high_contrast(ui.visuals());
                        if ui
                            .add(
                                controls::choice_button(ui, theme.label(), selected)
                                    .frame_when_inactive(selected || high_contrast)
                                    .min_size(egui::vec2(78.0, 34.0)),
                            )
                            .on_hover_cursor(egui::CursorIcon::PointingHand)
                            .clicked()
                        {
                            preferences.theme = theme;
                        }
                    }
                });
            });
        ui.add_space(8.0);
        ui.label(
            RichText::new("System follows Windows. High contrast always takes priority.")
                .small()
                .weak(),
        );
    });
    ui.add_space(8.0);
    settings_card(ui, |ui| {
        ui.label(controls::strong_text(ui, "Reading comfort", 15.0));
        ui.add_space(12.0);
        ui.label("Text size");
        ui.add(
            egui::Slider::new(&mut preferences.text_size, 14..=24)
                .step_by(1.0)
                .suffix(" pt")
                .text("Reading text size"),
        );
        ui.add_space(12.0);
        ui.label("Reading width");
        ui.add(
            egui::Slider::new(&mut preferences.reading_width, 640..=1_040)
                .step_by(40.0)
                .suffix(" pt")
                .text("Reading column width"),
        );
        ui.label(RichText::new("The conversation and composer fit the space available. Controls keep their usual size.").small().weak());
        ui.add_space(16.0);
        let preview = egui::Frame::new()
            .fill(ui.visuals().extreme_bg_color)
            .stroke(ui.visuals().widgets.noninteractive.bg_stroke)
            .corner_radius(10)
            .inner_margin(egui::Margin {
                left: 18,
                right: 14,
                top: 14,
                bottom: 14,
            })
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(controls::strong_text(
                    ui,
                    "A little space to think.",
                    f32::from(preferences.text_size),
                ));
                ui.add_space(8.0);
                ui.label(
                    RichText::new(
                        "Follow an idea at your own pace. Find the words, take a breath, and leave room for what comes next.",
                    )
                    .size(f32::from(preferences.text_size)),
                );
            });
        if !appearance::is_high_contrast(ui.visuals()) {
            let rect = preview.response.rect;
            let bar = egui::Rect::from_min_max(
                egui::pos2(rect.left() + 6.0, rect.top() + 10.0),
                egui::pos2(rect.left() + 9.0, rect.bottom() - 10.0),
            );
            ui.painter_at(rect).rect_filled(
                bar,
                1.5,
                appearance::accent_color(ui.visuals()).gamma_multiply(0.55),
            );
        }
    });
    ui.add_space(12.0);
    ui.label(
        RichText::new(
            "Appearance is saved on this device, including when conversation saving is off.",
        )
        .small()
        .weak(),
    );
    if ui
        .button("Reset appearance")
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .clicked()
    {
        let defaults = appearance::Preferences::default();
        preferences.theme = defaults.theme;
        preferences.text_size = defaults.text_size;
        preferences.reading_width = defaults.reading_width;
    }
    *preferences != before
}
