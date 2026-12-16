//! Voice and application Settings pages.
use super::super::VOICE_LIMIT;
use super::{RichText, State, controls, egui, settings_card};

impl State {
    pub(super) fn voice_preferences(&mut self, ui: &mut egui::Ui) {
        ui.label(
            RichText::new("One voice profile for read aloud across your conversations. Saved on this device with Windows user encryption, even when conversation saving is off.")
                .small()
                .weak(),
        );
        ui.add_space(12.0);
        settings_card(ui, |ui| {
            self.recovery_dirty |= voice_profile(ui, &mut self.voice_profile, self.speaking);
        });
        if !self.preview && self.setup.request.is_some() {
            ui.add_space(8.0);
            settings_card(ui, |ui| self.speech_model_preferences(ui));
        }
        ui.add_space(8.0);
        settings_card(ui, |ui| {
            ui.label(controls::strong_text(
                ui,
                if self.speech_output {
                    "Read aloud is available"
                } else {
                    "Read aloud becomes available after speech preparation."
                },
                15.0,
            ));
            if ui.button("Read aloud setup").clicked() {
                self.settings_view.voice_help = !self.settings_view.voice_help;
            }
            if self.settings_view.voice_help {
                ui.add_space(8.0);
                ui.label(self.read_aloud_help());
            }
        });
        if self.setup.speech_error.is_some() {
            ui.add_space(8.0);
            settings_card(ui, |ui| {
                ui.label(controls::strong_text(
                    ui,
                    "Speech setup needs attention",
                    15.0,
                ));
                if let Some(error) = self.setup.speech_error.as_deref() {
                    super::super::error_ui::summary(ui, error);
                }
                ui.horizontal_wrapped(|ui| {
                    if let Some(error) = self.setup.speech_error.as_deref() {
                        super::super::error_ui::copy_button(ui, "Copy error", error);
                    }
                    self.speech_setup_current_error_actions(ui);
                });
                if let Some(error) = self.setup.speech_error.as_deref() {
                    ui.collapsing("Details", |ui| super::super::error_ui::details(ui, error));
                }
            });
        }
        ui.add_space(12.0);
        if ui
            .add_enabled(!self.speaking, egui::Button::new("Reset voice settings"))
            .on_disabled_hover_text("Finish or stop speech before resetting voice settings.")
            .on_hover_cursor(egui::CursorIcon::PointingHand)
            .clicked()
        {
            self.reset_voice_settings(ui.ctx());
        }
    }

    fn speech_model_preferences(&mut self, ui: &mut egui::Ui) {
        let Some(request) = &self.setup.request else {
            return;
        };
        ui.label(controls::strong_text(ui, "Speech models", 15.0));
        if self.startup.is_some() && self.setup.broker.is_some() {
            ui.label("Preparing speech models… You can keep chatting.");
        }
        for selection in self.speech_models.into_iter().flatten() {
            ui.label(selection);
        }
        let asr = request.asr_edit_preference.is_some();
        let tts = request.tts_edit_preference.is_some();
        if asr || tts {
            ui.add_space(6.0);
            let mut changed = false;
            if asr {
                changed |= speech_edit(
                    ui,
                    "Use smaller transcription model with recovery",
                    &mut self.appearance.original_asr,
                );
            }
            if tts {
                changed |= speech_edit(
                    ui,
                    "Use VoiceDesign edit for read aloud",
                    &mut self.appearance.original_tts,
                );
            }
            if changed {
                self.appearance_changed(ui.ctx());
            }
            ui.label(RichText::new(
                "Apply changes now or at the next launch. Turn off either edit to restore the original model. Quality evaluation is pending.",
            ).small().weak());
        } else {
            ui.label("Launch options control the speech models for this session.");
        }
        if let Some(label) = self.speech_edit_action()
            && ui
                .add_enabled(self.can_retry_speech_setup(), egui::Button::new(label))
                .on_disabled_hover_text("Wait for speech, setup or updates to finish.")
                .clicked()
        {
            self.retry_speech_setup();
        }
    }

    pub(super) fn application_preferences(&mut self, ui: &mut egui::Ui) {
        settings_card(ui, |ui| self.update_controls(ui));
        ui.add_space(8.0);
        settings_card(ui, |ui| self.runtime_controls(ui));
        ui.add_space(8.0);
        settings_card(ui, |ui| self.reset_settings_controls(ui));
        ui.add_space(8.0);
        settings_card(ui, |ui| {
            egui::CollapsingHeader::new("Diagnostics")
                .id_salt("settings-diagnostics")
                .show(ui, |ui| self.diagnostics_contents(ui));
        });
    }

    fn reset_settings_controls(&mut self, ui: &mut egui::Ui) {
        ui.label(controls::strong_text(ui, "Reset settings", 15.0));
        ui.add_space(6.0);
        ui.label(
            RichText::new(
                "Restore appearance, sidebar layout, voice, memory options, vision projector, and response controls for all conversations to their defaults. Conversations, drafts, persistent instructions, context cards, and conversation saving are kept.",
            )
            .small()
            .weak(),
        );
        ui.add_space(8.0);
        let can_reset = self.can_reset_all_settings();
        if ui
            .add_enabled(
                can_reset,
                controls::action_button("Reset all settings to defaults"),
            )
            .on_disabled_hover_text(
                "Finish the active response and speech before resetting all settings.",
            )
            .on_hover_cursor(egui::CursorIcon::PointingHand)
            .clicked()
        {
            self.settings_view.confirm_reset = true;
            self.settings_view.reset_notice = false;
        }
        if !can_reset {
            ui.add_space(4.0);
            ui.label(
                RichText::new(
                    "Finish the active response and speech before resetting all settings.",
                )
                .small()
                .weak(),
            );
        }
        if self.settings_view.reset_notice {
            ui.add_space(4.0);
            ui.label(RichText::new("Settings were reset to defaults.").small());
        }
    }

    pub(in crate::window) fn diagnostics_contents(&self, ui: &mut egui::Ui) {
        ui.label("Recent application messages");
        ui.label(
            RichText::new("Kept in memory for this session. Review paths before sharing.")
                .small()
                .weak(),
        );
        let copied = ui.make_persistent_id("diagnostics-copy");
        controls::CopyButton::new("Copy diagnostics", copied)
            .source(egui::Id::unique((
                "diagnostics-copy-source",
                self.diagnostics_revision,
            )))
            .show(ui, || {
                self.diagnostics
                    .iter()
                    .map(String::as_str)
                    .collect::<Vec<_>>()
                    .join("\n\n")
            })
            .on_hover_text(
                "Copy recent application messages, including details beyond the preview.",
            );
        ui.label(
            RichText::new("Recent previews only. Use Copy error on a notice for its full message.")
                .small()
                .weak(),
        );
        egui::ScrollArea::vertical()
            .id_salt("diagnostic-messages")
            .max_height(240.0)
            .min_scrolled_height(0.0)
            .auto_shrink([false, true])
            .show(ui, |ui| {
                super::super::navigation::bounded_width(ui, |ui| {
                    for message in &self.diagnostics {
                        ui.add(egui::Label::new(message).selectable(true).wrap());
                        ui.separator();
                    }
                });
            });
    }
}

fn speech_edit(ui: &mut egui::Ui, label: &str, original: &mut bool) -> bool {
    let mut enabled = !*original;
    let changed = ui.checkbox(&mut enabled, label).changed();
    *original = !enabled;
    changed
}

fn voice_profile(ui: &mut egui::Ui, profile: &mut String, speaking: bool) -> bool {
    let label = ui.label(controls::strong_text(ui, "Voice profile", 15.0));
    ui.add_space(8.0);
    let changed = ui
        .add_enabled(
            !speaking,
            egui::TextEdit::multiline(profile)
                .desired_rows(4)
                .desired_width(f32::INFINITY)
                .char_limit(VOICE_LIMIT),
        )
        .labelled_by(label.id)
        .changed();
    ui.label(
        RichText::new("Describe the voice you want to hear. Applies to your next read aloud.")
            .small()
            .weak(),
    );
    if speaking {
        ui.label("Finish or stop speech before changing the voice profile.");
    }
    changed
}
