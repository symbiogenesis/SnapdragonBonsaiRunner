//! Explicit iteration actions stay separate from selectable model text.
use super::{
    MESSAGE_ACTION_SIZE, Message, MessageControls, RichText, Role, TranscriptAction, egui,
};
use crate::window::{appearance, controls, iteration::MessageAction};

impl Message {
    pub(super) fn retry_controls(
        &self,
        ui: &mut egui::Ui,
        controls: &MessageControls<'_>,
    ) -> Option<MessageAction> {
        let has_retry = self.retry_prefix(controls.history).is_some();
        let has_continue = self.can_continue(controls.history);
        if !has_retry && !has_continue {
            return None;
        }
        let mut action = None;
        ui.horizontal(|ui| {
            if has_continue
                && ui
                    .add_enabled(
                        controls.can_send,
                        egui::Button::new("Continue response")
                            .min_size(egui::vec2(0.0, MESSAGE_ACTION_SIZE))
                            .corner_radius(8),
                    )
                    .on_hover_text(
                        "Ask Swift to continue from where this response stopped. Keeps your unsent draft.",
                    )
                    .on_disabled_hover_text(if controls.can_reload {
                        "Reload the model first, then select Continue response here."
                    } else {
                        "Wait for the model to finish preparing or stopping before continuing."
                    })
                    .clicked()
            {
                action = Some(MessageAction::Continue(self.id));
            }
            if has_retry {
                let (label, help) = if controls.can_reload {
                    (
                        "Reload model",
                        if has_continue {
                            "Reload the model, then select Continue response or Retry response here. Your message will not be sent automatically."
                        } else {
                            "Reload the model, then select Retry response here. Your message will not be sent automatically."
                        },
                    )
                } else {
                    (
                        "Retry response",
                        if self.role == Role::User {
                            "Try this message again without adding another copy to the conversation. Keeps your unsent draft."
                        } else if self.token_limit && !self.interrupted {
                            "Try the original prompt in a new branch. Keeps this response and your unsent draft."
                        } else {
                            "Try the original prompt in a new branch. Keeps this partial response and your unsent draft."
                        },
                    )
                };
                let retry_enabled = controls.can_reload
                    || (controls.can_send && (self.role == Role::User || controls.can_branch));
                if ui
                    .add_enabled(
                        retry_enabled,
                        egui::Button::new(label)
                            .min_size(egui::vec2(0.0, MESSAGE_ACTION_SIZE))
                            .corner_radius(8),
                    )
                    .on_hover_text(help)
                    .on_disabled_hover_text(
                        "Wait for the model to finish preparing or stopping before retrying.",
                    )
                    .clicked()
                {
                    action = Some(MessageAction::Retry(self.id));
                }
            }
        });
        action
    }

    pub(super) fn header(
        &self,
        ui: &mut egui::Ui,
        controls: Option<&MessageControls<'_>>,
        speaking_message: Option<u64>,
        speech_enabled: bool,
        row_hovered: bool,
    ) -> Option<TranscriptAction> {
        let mut action = None;
        ui.horizontal(|ui| {
            ui.set_min_height(MESSAGE_ACTION_SIZE);
            if self.role == Role::Assistant {
                let (avatar_rect, _) =
                    ui.allocate_exact_size(egui::Vec2::splat(20.0), egui::Sense::hover());
                if ui.is_rect_visible(avatar_rect) {
                    crate::window::branding::paint_seedling_badge(ui, avatar_rect, 10.0);
                }
                ui.label(
                    RichText::new("Swift Bonsai")
                        .font(appearance::semibold_font(ui.ctx(), 13.0))
                        .color(ui.visuals().weak_text_color()),
                );
            } else {
                ui.label(
                    RichText::new("You")
                        .font(appearance::semibold_font(ui.ctx(), 12.5))
                        .color(ui.visuals().weak_text_color()),
                );
            }
            if self.interrupted {
                status_pill(
                    ui,
                    "Interrupted",
                    "This partial response is included in the conversation context.",
                    true,
                );
            } else if self.token_limit {
                status_pill(
                    ui,
                    "Max length",
                    "This response reached the selected reply length limit and is included in the conversation context.",
                    false,
                );
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                ui.spacing_mut().button_padding = egui::Vec2::ZERO;
                if let Some(controls) = controls {
                    action = self
                        .message_controls(ui, controls, row_hovered)
                        .map(TranscriptAction::Message);
                }
                let copy_id = ui.make_persistent_id(("message-copy", self.id));
                controls::CopyButton::new("Copy", copy_id)
                    .source(egui::Id::unique((
                        "message-copy-src",
                        self.id,
                        self.body_revision,
                    )))
                    .quiet(true)
                    .icon_only(true)
                    .muted_color(quiet_rest_color(ui, row_hovered))
                    .min_size(egui::Vec2::splat(MESSAGE_ACTION_SIZE))
                    .corner_radius(8)
                    .tooltip("Copy message")
                    .show(ui, || self.body.as_str().to_owned());
                if self.role == Role::Assistant
                    && self.speaker(
                        ui,
                        speaking_message,
                        speech_enabled,
                        controls.is_some_and(|controls| {
                            (controls.speech_loading == Some(self.id))
                                || (!speech_enabled
                                    && self.can_speak()
                                    && controls.speech_preparing)
                        }),
                        row_hovered,
                    )
                {
                    action = Some(TranscriptAction::ReadAloud(self.id));
                }
            });
        });
        action
    }

    pub(super) fn message_controls(
        &self,
        ui: &mut egui::Ui,
        controls: &MessageControls<'_>,
        row_hovered: bool,
    ) -> Option<MessageAction> {
        let (response, menu) = egui::containers::menu::MenuButton::from_button(
            controls::quiet_button(()).min_size(egui::Vec2::splat(MESSAGE_ACTION_SIZE)),
        )
        .ui(ui, |ui| self.iteration_menu(ui, controls));
        let dot_color = action_icon_color(ui, &response, row_hovered, false);
        controls::paint_more_icon(ui, response.rect, dot_color);
        response.ctx.accesskit_node_builder(response.id, |builder| {
            builder.set_label(format!("Actions for message {}", self.id));
        });
        response
            .on_hover_text("Message actions")
            .on_hover_cursor(egui::CursorIcon::PointingHand);
        menu.and_then(|response| response.inner)
    }

    fn iteration_menu(
        &self,
        ui: &mut egui::Ui,
        controls: &MessageControls<'_>,
    ) -> Option<MessageAction> {
        ui.set_min_width(176.0);
        ui.spacing_mut().button_padding = egui::vec2(8.0, 4.0);
        let mut action = None;
        let options =
            self.iteration_options(controls.history, controls.can_send, controls.can_branch);
        let mut item = |enabled, label, help, selected| {
            if ui
                .add_enabled(
                    enabled,
                    egui::Button::selectable(false, label)
                        .min_size(egui::vec2(0.0, 30.0))
                        .corner_radius(6),
                )
                .on_hover_text(help)
                .clicked()
            {
                action = Some(selected);
                ui.close();
            }
        };
        if self.role == Role::User {
            item(
                options.edit,
                "Edit and resend",
                "Edit this prompt in a new branch. Keeps the original conversation and draft.",
                MessageAction::Edit(self.id),
            );
        } else {
            item(
                options.regenerate,
                "Regenerate",
                "Generate another answer in a new branch using the original prompt.",
                MessageAction::Regenerate(self.id),
            );
            item(
                options.continue_response,
                "Continue response",
                "Ask Swift to continue the latest answer. Keeps your unsent draft.",
                MessageAction::Continue(self.id),
            );
        }
        item(
            options.branch,
            "Branch from here",
            "Create a conversation from this point without sending a message.",
            MessageAction::Branch(self.id),
        );
        let disabled_note = if !controls.can_branch {
            Some("Branching needs a free conversation slot and an available workspace.")
        } else if !controls.can_send {
            Some("Sending is available when the model is ready.")
        } else if !options.edit
            && !options.regenerate
            && !options.branch
            && !options.continue_response
        {
            Some("These actions require a message included in Swift's conversation context.")
        } else {
            None
        };
        if let Some(note) = disabled_note {
            ui.separator();
            ui.scope(|ui| {
                ui.set_max_width(220.0);
                ui.add(egui::Label::new(note).wrap());
            });
        }
        action
    }
}

pub(super) fn action_icon_color(
    ui: &egui::Ui,
    response: &egui::Response,
    row_hovered: bool,
    active: bool,
) -> egui::Color32 {
    if appearance::is_high_contrast(ui.visuals()) {
        ui.style().interact(response).fg_stroke.color
    } else if active {
        appearance::accent_color(ui.visuals())
    } else if !response.enabled() {
        ui.visuals().weak_text_color().gamma_multiply(0.35)
    } else if response.hovered() || response.has_focus() {
        ui.visuals().text_color()
    } else {
        quiet_rest_color(ui, row_hovered)
    }
}

fn quiet_rest_color(ui: &egui::Ui, row_hovered: bool) -> egui::Color32 {
    if row_hovered {
        ui.visuals().weak_text_color()
    } else {
        ui.visuals().weak_text_color().gamma_multiply(0.55)
    }
}

fn status_pill(ui: &mut egui::Ui, label: &str, hover_text: &str, warn: bool) {
    let high_contrast = appearance::is_high_contrast(ui.visuals());
    let (fill, stroke, text_color) = if warn && !high_contrast {
        let color = ui.visuals().warn_fg_color;
        (color.gamma_multiply(0.14), egui::Stroke::NONE, color)
    } else if high_contrast {
        (
            ui.visuals().widgets.inactive.weak_bg_fill,
            ui.visuals().widgets.noninteractive.bg_stroke,
            ui.visuals().weak_text_color(),
        )
    } else {
        (
            ui.visuals().faint_bg_color,
            egui::Stroke::NONE,
            ui.visuals().weak_text_color(),
        )
    };
    egui::Frame::new()
        .fill(fill)
        .stroke(stroke)
        .corner_radius(10)
        .inner_margin(egui::Margin::symmetric(8, 2))
        .show(ui, |ui| {
            ui.label(RichText::new(label).small().color(text_color))
                .on_hover_text(hover_text);
        });
}
