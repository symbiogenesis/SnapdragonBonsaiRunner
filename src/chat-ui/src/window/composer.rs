//! Composer layout, draft editing and action dispatch.
use super::{INPUT_LIMIT, RichText, State, controls, draft_buffer, egui, error_ui};

mod microphone;
mod queue;

impl State {
    fn microphone_button(&mut self, ui: &mut egui::Ui) {
        let preparing = !self.speech_input && self.canary_configured && !self.speech_checked;
        let mic_active = self.dictation_requested && !self.file_transcription_active();
        let phase = if mic_active && self.dictation_finishing {
            microphone::Phase::Finishing
        } else if mic_active {
            microphone::Phase::Recording
        } else if preparing {
            microphone::Phase::Preparing
        } else {
            microphone::Phase::Idle
        };
        let enabled = mic_active
            || (!preparing
                && !self.file_transcription_active()
                && !self.model.is_generating()
                && !self.speaking);
        if microphone::button(ui, phase, enabled).clicked() {
            self.toggle_dictation();
        }
    }
    fn composer_send_controls(&mut self, ui: &mut egui::Ui) {
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            let recovery_action = if self.model == super::ModelLifecycle::Stopped {
                Some("Reload model")
            } else if self.model.can_retry() && !self.model_alert_active() {
                Some("Retry model")
            } else {
                None
            };
            if let Some(label) = recovery_action {
                let can_recover = !self.preview && !self.updates_installing();
                if ui
                    .add_enabled(
                        can_recover,
                        controls::primary_button(ui, label)
                            .corner_radius(18)
                            .min_size(egui::vec2(0.0, 36.0)),
                    )
                    .clicked()
                {
                    self.retry();
                }
            } else if self.model.is_generating() {
                let has_content =
                    !self.input.trim().is_empty() || !self.draft_attachments.is_empty();
                let vision_ok = !self.has_unsent_or_history_media() || self.vision_available;
                let queue_full = self.queued_messages.len() >= super::MAX_QUEUED_MESSAGES;
                let can_queue = !self.preview
                    && !self.updates_installing()
                    && has_content
                    && vision_ok
                    && !queue_full;
                let response = ui
                    .add_enabled(
                        can_queue,
                        controls::primary_icon_button(ui, "Queue", super::icons::paint_arrow_up)
                            .min_size(egui::vec2(0.0, 36.0)),
                    )
                    .accessible_name("Queue  ↑")
                    .on_hover_text("Queue message · Enter");
                let response = if queue_full && has_content {
                    response.on_disabled_hover_ui(|ui| {
                        ui.set_max_width(ui.spacing().tooltip_width);
                        ui.label(format!(
                            "Up to {} messages can be queued at once.",
                            super::MAX_QUEUED_MESSAGES
                        ));
                    })
                } else if has_content && !vision_ok {
                    response.on_disabled_hover_text(
                        "Images and videos require the vision projector (mmproj). Remove media attachments or relaunch without --no-mmproj.",
                    )
                } else {
                    response
                };
                if response.clicked() {
                    self.queue_draft();
                }
                if self.active_conversation_busy()
                    && controls::primary_circle_icon_button(
                        ui,
                        true,
                        36.0,
                        18,
                        super::icons::paint_stop_square,
                    )
                    .accessible_name("Stop")
                    .on_hover_text("Stop response · Escape")
                    .clicked()
                {
                    self.stop_generation();
                }
            } else {
                let has_content =
                    !self.input.trim().is_empty() || !self.draft_attachments.is_empty();
                let vision_ok = !self.has_unsent_or_history_media() || self.vision_available;
                let can_send =
                    self.model == super::ModelLifecycle::Ready && has_content && vision_ok;
                let response = controls::primary_circle_icon_button(
                    ui,
                    can_send,
                    36.0,
                    18,
                    super::icons::paint_arrow_up,
                )
                .accessible_name("Send  ↑")
                .on_hover_text("Send message · Enter");
                let response =
                    if self.model == super::ModelLifecycle::Ready && has_content && !vision_ok {
                        response.on_disabled_hover_text(
                            "Images and videos require the vision projector (mmproj). Remove media attachments or relaunch without --no-mmproj.",
                        )
                    } else {
                        response
                    };
                if response.clicked() {
                    self.submit();
                }
            }
            self.microphone_button(ui);
        });
    }

    fn composer_queued_messages(&mut self, ui: &mut egui::Ui) {
        let active = self.active_conversation;
        let items: Vec<queue::ItemView<'_>> = self
            .queued_messages
            .iter()
            .filter(|item| item.conversation_id == active)
            .map(|item| queue::ItemView {
                id: item.id,
                text: item.text.as_str(),
                attachment_count: item.attachments.len(),
                first_attachment_name: item
                    .attachments
                    .first()
                    .map(crate::attachment_import::Attachment::name),
            })
            .collect();
        let can_send_next = !self.preview
            && self.model == super::ModelLifecycle::Ready
            && !self.updates_installing();
        let can_edit = self.input.is_empty() && self.draft_attachments.is_empty();
        let generating = self.model.is_generating();
        let action = queue::panel(
            ui,
            active,
            &items,
            generating,
            self.queue_paused,
            can_send_next,
            can_edit,
        );
        match action {
            Some(queue::Action::SendNext) => self.send_next_queued_for_active(),
            Some(queue::Action::ClearAll) => self.clear_queued_messages_for_active(),
            Some(queue::Action::Edit(id)) => self.edit_queued_message(id),
            Some(queue::Action::Remove(id)) => self.remove_queued_message(id),
            None => {}
        }
    }

    pub(super) fn composer(&mut self, ui: &mut egui::Ui) {
        let width = ui.available_width().min(self.appearance.column_width());
        let margin = ((ui.available_width() - width) * 0.5).max(0.0);
        ui.horizontal(|ui| {
            ui.add_space(margin);
            ui.vertical(|ui| {
                ui.set_width(width);
                if !self.audio_file_error {
                    self.audio_file_status(ui);
                }
                self.composer_queued_messages(ui);
                let fill = if ui.visuals().dark_mode
                    || super::appearance::is_high_contrast(ui.visuals())
                {
                    ui.visuals().faint_bg_color
                } else {
                    ui.visuals().extreme_bg_color
                };
                let frame_response = egui::Frame::new()
                    .fill(fill)
                    .shadow(ui.visuals().popup_shadow)
                    .corner_radius(22)
                    .inner_margin(egui::Margin {
                        left: 14,
                        right: 14,
                        top: 14,
                        bottom: 8,
                    })
                    .show(ui, |ui| {
                        self.composer_attachments(ui);
                        let response = self.composer_editor(ui);
                        self.composer_enter(ui, &response);
                        self.context_guidance_if_needed(ui);
                        ui.add_space(4.0);
                        self.composer_actions(ui);
                        response.has_focus()
                    });
                #[cfg(test)]
                ui.ctx().data_mut(|data| {
                    data.insert_temp(
                        egui::Id::unique("composer-frame"),
                        frame_response.response.rect,
                    );
                });
                let focused = frame_response.inner;
                let border = if focused {
                    let mut stroke = ui.visuals().widgets.active.bg_stroke;
                    if !super::appearance::is_high_contrast(ui.visuals()) {
                        stroke.width = 1.5;
                    }
                    stroke
                } else {
                    ui.visuals().widgets.noninteractive.bg_stroke
                };
                ui.painter().rect_stroke(
                    frame_response.response.rect,
                    22.0,
                    border,
                    egui::StrokeKind::Inside,
                );
                self.composer_feedback(ui);
            });
        });
    }
    fn composer_editor(&mut self, ui: &mut egui::Ui) -> egui::Response {
        // A pasted manuscript must not push the transcript and
        // Send/Stop controls outside the window. TextEdit keeps
        // the caret visible within this native scroll area.
        let editor = egui::ScrollArea::vertical()
            .id_salt(("composer-scroll", self.active_conversation))
            .max_height((ui.ctx().content_rect().height() * 0.24).clamp(64.0, 160.0))
            .show(ui, |ui| {
                let output = self.composer_text_edit(ui);
                self.track_composer_editor(ui, output)
            });
        #[cfg(test)]
        ui.ctx().data_mut(|data| {
            data.insert_temp(
                egui::Id::unique("composer-viewport"),
                (
                    editor.inner.1,
                    editor.inner_rect,
                    editor.state.clamped_offset(),
                ),
            );
        });
        editor.inner.0
    }

    fn composer_text_edit(&mut self, ui: &mut egui::Ui) -> egui::text_edit::TextEditOutput {
        let hint = self.composer_hint();
        let id = egui::Id::unique(("composer-text", self.active_conversation));
        let mut buffer = draft_buffer::Buffer::new(&mut self.input, ui.ctx(), id, INPUT_LIMIT);
        let mut output = egui::TextEdit::multiline(&mut buffer)
            .font(egui::FontId::proportional(f32::from(
                self.appearance.text_size,
            )))
            .id(id)
            .hint_text(hint)
            .desired_rows(2)
            .desired_width(f32::INFINITY)
            .frame(egui::Frame::NONE.inner_margin(egui::Margin {
                left: 4,
                right: 4,
                top: 2,
                bottom: 0,
            }))
            .return_key(Some(egui::KeyboardShortcut::new(
                egui::Modifiers::SHIFT,
                egui::Key::Enter,
            )))
            .show(ui);
        let mutated = buffer.was_mutated();
        let rejected = buffer.finish(&mut output);
        if rejected {
            self.set_status(draft_buffer::LIMIT_MESSAGE, true);
        }
        if mutated || (!rejected && output.response.changed()) {
            self.input_revision = self.input_revision.wrapping_add(1);
            self.touch_conversation(self.active_conversation);
        }
        output
    }

    const fn composer_hint(&self) -> &'static str {
        if self.model.is_generating() {
            "Queue your next message…"
        } else if self.model.is_ready() {
            "Ask anything…"
        } else if matches!(self.model, super::ModelLifecycle::Stopped) {
            "Reload the model to continue…"
        } else if self.model.can_retry() {
            "Retry the model to continue…"
        } else if matches!(self.model, super::ModelLifecycle::StoppingGeneration) {
            "Write while the response stops…"
        } else if self.model.is_stopping() {
            "Write while the model stops…"
        } else if self.model.is_transitioning() {
            "Write while your local model prepares…"
        } else {
            "Model unavailable"
        }
    }

    fn track_composer_editor(
        &mut self,
        ui: &egui::Ui,
        mut output: egui::text_edit::TextEditOutput,
    ) -> (egui::Response, Option<egui::Rect>) {
        let response = output.response.response.accessible_name("Message");
        self.composer_id = Some(response.id);
        let pending_cursor = self.pending_cursor.take();
        let cursor = pending_cursor.or(output.cursor_range);
        if let Some(cursor) = pending_cursor {
            output.state.cursor.set_char_range(Some(cursor));
            output.state.store(ui.ctx(), response.id);
            ui.ctx().request_repaint();
        } else if let Some(cursor) = output.cursor_range {
            self.composer_cursor = Some(cursor);
        } else if response.changed() {
            // A programmatic edit can change the text while the editor is unfocused.
            self.composer_cursor = output.state.cursor.range(&output.galley);
        }
        let focus_requested = self.focus_composer && !self.has_blocking_overlay(ui.ctx());
        if focus_requested {
            response.request_focus();
            self.focus_composer = false;
        }
        let caret = cursor.map(|cursor| {
            output
                .galley
                .pos_from_cursor(cursor.primary)
                .translate(output.galley_pos.to_vec2())
        });
        // Recovered drafts can already have their cursor at the end, so egui
        // sees no cursor change and does not request its usual automatic scroll.
        if (response.has_focus() || focus_requested)
            && (response.gained_focus()
                || focus_requested
                || pending_cursor.is_some()
                || ui.input(|input| {
                    input.key_pressed(egui::Key::End) || input.key_pressed(egui::Key::Home)
                }))
            && let Some(caret) = caret
        {
            ui.scroll_to_rect(caret, None);
        }
        (response, caret)
    }

    fn composer_enter(&mut self, ui: &egui::Ui, response: &egui::Response) {
        if !self.has_blocking_overlay(ui.ctx())
            && ui.is_enabled()
            && response.has_focus()
            && !self.composing
        {
            let submit = ui.input_mut(|input| {
                if input.events.is_empty() {
                    return false;
                }
                let has_ime = input
                    .events
                    .iter()
                    .any(|event| matches!(event, egui::Event::Ime(_)));
                if has_ime {
                    return false;
                }
                let plain_enter = input.events.iter().any(|event| {
                    matches!(
                        event,
                        egui::Event::Key {
                            key: egui::Key::Enter,
                            pressed: true,
                            modifiers,
                            ..
                        } if *modifiers == egui::Modifiers::NONE
                    )
                });
                plain_enter && input.consume_key(egui::Modifiers::NONE, egui::Key::Enter)
            });
            if submit {
                self.submit();
            }
        }
    }

    fn composer_actions(&mut self, ui: &mut egui::Ui) {
        let available = ui.available_width();
        let right_width: f32 = if self.model == super::ModelLifecycle::Stopped {
            156.0
        } else if self.active_conversation_busy() {
            174.0
        } else if self.model.is_generating() {
            132.0
        } else {
            76.0
        };
        let left_other_width: f32 = if self.attachment_import.is_some() {
            108.0
        } else {
            34.0
        } + 32.0
            + 96.0
            + if self.speaking { 100.0 + 16.0 } else { 12.0 };
        let compact_thinking =
            available < (left_other_width + 96.0 + right_width + 24.0).max(440.0);
        let thinking_width = if compact_thinking { 32.0 } else { 96.0 };
        // Keep the send group out of a narrow remainder beside
        // the audio controls, including with the collapsed rail.
        let separate_send_row = available < left_other_width + thinking_width + right_width + 20.0;
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            self.attachment_menu_button(ui);
            self.context_ring_button(ui);
            self.thinking_button(ui, compact_thinking);
            self.read_aloud_controls(ui);
            if !separate_send_row {
                self.composer_send_controls(ui);
            }
        });
        if separate_send_row {
            self.composer_send_controls(ui);
        }
    }

    fn composer_feedback(&self, ui: &mut egui::Ui) {
        // Text-only status should grow with its contents, without
        // reserving the horizontal helper's button-height row.
        let show_dictation = self.dictation_requested
            && (self.audio_file_notice.is_none() || !self.transcription_active())
            && !self.speech_notice
            && self.help.is_none();
        let show_generating = self.model.is_generating();
        let show_status = !show_generating
            && !self.model.is_ready()
            && !self.warning
            && self.setup.error.is_none();
        if show_dictation || show_generating || show_status || self.transcript.history_limited {
            ui.add_space(4.0);
        }
        if show_dictation {
            error_ui::summary(ui, &self.speech_status);
        }
        if show_generating {
            let status = self.generation_status();
            let preview = truncate_chars(&status, 320);
            ui.add(egui::Label::new(RichText::new(preview).small().weak()).truncate());
        } else if show_status {
            let preview = truncate_chars(&self.status, 320);
            ui.add(egui::Label::new(RichText::new(preview).small().weak()).truncate());
        }
        if self.transcript.history_limited {
            ui.label(
                RichText::new("Recent turns were used to fit the model’s input limits.")
                    .small()
                    .weak(),
            );
        }
    }
}

fn truncate_chars(text: &str, max_chars: usize) -> &str {
    match text.char_indices().nth(max_chars) {
        Some((end, _)) => &text[..end],
        None => text,
    }
}
