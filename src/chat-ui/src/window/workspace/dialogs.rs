//! Conversation dialog views emit decisions; the controller applies mutations.
use super::State;
use crate::window::egui;

enum Decision {
    Pending,
    Confirm,
    Cancel,
}

impl State {
    pub(in crate::window) fn conversation_dialogs(&mut self, ctx: &egui::Context) {
        self.rename_dialog(ctx);
        self.delete_dialog(ctx);
    }

    fn rename_dialog(&mut self, ctx: &egui::Context) {
        let Some((id, title)) = self.rename_conversation.as_mut() else {
            return;
        };
        let id = *id;
        match rename_prompt(ctx, title) {
            Decision::Confirm => {
                if let Some(conversation) =
                    self.conversations.iter_mut().find(|value| value.id == id)
                {
                    title.trim().clone_into(&mut conversation.title);
                    conversation.renamed = true;
                    conversation.invalidate_json_cache();
                    self.touch_conversation(id);
                    self.recovery_flush_now = true;
                }
                self.rename_conversation = None;
                self.focus_composer = true;
                ctx.request_repaint();
            }
            Decision::Cancel => {
                self.rename_conversation = None;
                self.focus_composer = true;
                ctx.request_repaint();
            }
            Decision::Pending => {}
        }
    }

    fn delete_dialog(&mut self, ctx: &egui::Context) {
        let Some(id) = self.delete_conversation else {
            return;
        };
        let Some(conversation) = self.conversations.iter().find(|value| value.id == id) else {
            self.delete_conversation = None;
            return;
        };
        match delete_prompt(ctx, &conversation.title, self.can_remove_conversation(id)) {
            Decision::Confirm => {
                self.remove_conversation(id);
                crate::window::draft_buffer::evict_state(
                    ctx,
                    egui::Id::unique(("composer-text", id)),
                );
                self.delete_conversation = None;
                self.focus_composer = true;
                ctx.request_repaint();
            }
            Decision::Cancel => {
                self.delete_conversation = None;
                self.focus_composer = true;
                ctx.request_repaint();
            }
            Decision::Pending => {}
        }
    }
}

fn rename_prompt(ctx: &egui::Context, title: &mut String) -> Decision {
    let mut decision = Decision::Pending;
    let width = (ctx.content_rect().width() - 80.0).clamp(240.0, 340.0);
    let modal = egui::Modal::new(egui::Id::unique("rename-conversation"))
        .frame(crate::window::controls::dialog_frame(ctx))
        .backdrop_color(crate::window::controls::MODAL_BACKDROP)
        .show(ctx, |ui| {
            ui.set_width(width);
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Wrap);
            ui.heading("Rename conversation");
            ui.add_space(12.0);
            let label = ui.label("Conversation name");
            let field = ui
                .add(
                    egui::TextEdit::singleline(title)
                        .id(egui::Id::unique("conversation-name"))
                        .char_limit(64)
                        .desired_width(f32::INFINITY),
                )
                .labelled_by(label.id);
            if field.lost_focus()
                && ui.input(|input| input.key_pressed(egui::Key::Enter))
                && !title.trim().is_empty()
            {
                decision = Decision::Confirm;
            }
            ui.add_space(12.0);
            ui.separator();
            ui.add_space(8.0);
            ui.with_layout(
                egui::Layout::right_to_left(egui::Align::Center).with_main_wrap(true),
                |ui| {
                    if ui
                        .add_enabled(
                            !title.trim().is_empty(),
                            crate::window::controls::primary_button(ui, "Save name")
                                .min_size(egui::vec2(0.0, 34.0)),
                        )
                        .clicked()
                    {
                        decision = Decision::Confirm;
                    }
                    if ui
                        .add(
                            crate::window::controls::action_button("Cancel")
                                .min_size(egui::vec2(0.0, 34.0)),
                        )
                        .clicked()
                    {
                        decision = Decision::Cancel;
                    }
                },
            );
        });
    if matches!(decision, Decision::Pending) && modal.should_close() {
        Decision::Cancel
    } else {
        decision
    }
}

fn delete_prompt(ctx: &egui::Context, title: &str, can_remove: bool) -> Decision {
    let mut decision = Decision::Pending;
    let width = (ctx.content_rect().width() - 80.0).clamp(240.0, 340.0);
    let modal = egui::Modal::new(egui::Id::unique("delete-conversation"))
        .frame(crate::window::controls::dialog_frame(ctx))
        .backdrop_color(crate::window::controls::MODAL_BACKDROP)
        .show(ctx, |ui| {
            ui.set_width(width);
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Wrap);
            ui.heading("Delete conversation?");
            ui.add_space(12.0);
            ui.label(crate::window::controls::strong_text(ui, title, 14.5));
            ui.label("This conversation and its unsent draft will be removed. You can undo the most recent deletion during this session.");
            ui.add_space(12.0);
            ui.separator();
            ui.add_space(8.0);
            ui.with_layout(
                egui::Layout::right_to_left(egui::Align::Center).with_main_wrap(true),
                |ui| {
                    let delete_stroke = if crate::window::appearance::is_high_contrast(ui.visuals()) {
                        ui.visuals().widgets.noninteractive.bg_stroke
                    } else {
                        egui::Stroke::new(1.0, ui.visuals().error_fg_color.gamma_multiply(0.55))
                    };
                    if ui
                        .add_enabled(
                            can_remove,
                            egui::Button::new(
                                crate::window::controls::strong_text(ui, "Delete conversation", 14.0)
                                    .color(ui.visuals().error_fg_color),
                            )
                            .min_size(egui::vec2(0.0, 34.0))
                            .corner_radius(8)
                            .stroke(delete_stroke),
                        )
                        .clicked()
                    {
                        decision = Decision::Confirm;
                    }
                    if ui
                        .add(
                            crate::window::controls::action_button("Keep conversation")
                                .min_size(egui::vec2(0.0, 34.0)),
                        )
                        .clicked()
                    {
                        decision = Decision::Cancel;
                    }
                },
            );
        });
    if matches!(decision, Decision::Pending) && modal.should_close() {
        Decision::Cancel
    } else {
        decision
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{client, window::mpsc};
    use egui_kittest::{Harness, kittest::Queryable as _};

    #[test]
    fn rename_dialog_confirms_on_enter_and_restores_composer_focus() {
        let (commands, _incoming) = mpsc::channel();
        let (_events, incoming_events) = client::event_channel();
        let mut app = State::create(commands, incoming_events, None, None);
        let id = app.active_conversation;
        app.rename_conversation = Some((id, "Updated title".to_owned()));

        let mut harness = Harness::builder()
            .with_size([640.0, 480.0])
            .with_context_setup(crate::window::configure)
            .build_ui_state(
                |ui, state: &mut State| state.conversation_dialogs(ui.ctx()),
                app,
            );
        harness.step();
        harness
            .get_by_role_and_label(egui::Role::TextInput, "Conversation name")
            .focus();
        harness.step();
        harness.key_press(egui::Key::Enter);
        harness.run();

        assert!(harness.state().rename_conversation.is_none());
        assert_eq!(harness.state().conversations[0].title, "Updated title");
        assert!(harness.state().focus_composer);
    }
}
