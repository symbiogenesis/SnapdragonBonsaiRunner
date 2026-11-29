//! Native audio attachments reuse the microphone transcription and prompt path.

use super::{
    State,
    controls::{action_button, dialog_frame, notice_frame},
    egui, speech,
};
use crate::{
    audio_import::{self, Source},
    audio_stream::{AudioSource, InputKind},
};
use raw_window_handle::{HasWindowHandle as _, RawWindowHandle};
use std::time::Duration;

impl State {
    pub(super) fn file_transcription_active(&self) -> bool {
        self.transcription_source == Some(InputKind::File)
    }

    pub(super) fn transcription_active(&self) -> bool {
        self.transcription_source.is_some()
    }
    pub(super) fn prepare_audio_paste(&mut self, frame: &eframe::Frame) {
        if self.native_owner.is_none()
            && let Ok(handle) = frame.window_handle()
            && let RawWindowHandle::Win32(handle) = handle.as_raw()
        {
            self.native_owner = Some(handle.hwnd.get());
        }
        if self.preview || self.audio_paste.is_some() || self.audio_paste_checked {
            return;
        }
        let Some(owner) = self.native_owner else {
            return;
        };
        self.audio_paste_checked = true;
        match audio_import::PasteHook::new(owner) {
            Ok(hook) => self.audio_paste = Some(hook),
            Err(_) => {
                self.record(
                    "Audio file paste is unavailable. Use the plus button to select audio.",
                );
            }
        }
    }

    pub(super) fn handle_audio_paste(&mut self, ctx: &egui::Context) {
        if !self
            .audio_paste
            .as_ref()
            .is_some_and(audio_import::PasteHook::poll)
            || self.composing
            || self.has_conversation_dialog()
            || self.show_settings
            || self.show_audio_transcript
            || self.lightbox.is_some()
            || self.alerts.details.is_some()
            || self.help.is_some()
            || self.update_confirmation_visible()
            || !ctx.memory(|memory| {
                memory
                    .focused()
                    .is_some_and(|id| Some(id) == self.composer_id)
            })
        {
            return;
        }
        // Explorer can advertise text alongside its file list. Only an explicit
        // native file-paste gesture suppresses that text; ordinary paste is egui's.
        ctx.input_mut(|input| {
            input
                .events
                .retain(|event| !matches!(event, egui::Event::Paste(_)));
        });
        self.start_audio_import(Source::Clipboard);
    }

    pub(super) fn start_audio_import(&mut self, source: Source) {
        // A repeated paste must never replace live progress or a retained result.
        if self.model.busy()
            || self.speaking
            || self.dictation_requested
            || self.audio_import.is_some()
            || self.attachment_import.is_some()
        {
            return;
        }
        self.speech_notice = false;
        if self.preview {
            "Audio files are unavailable in the model-free preview."
                .clone_into(&mut self.speech_status);
        } else if !self.audio_file_input {
            if self.speech_checked || !self.canary_configured {
                let message = "Launch bonsai-tools chat with its default speech settings to prepare Qwen3-ASR 1.7B. Then select an audio file with the plus button or paste a file copied from Explorer. Microphone permission is not required.";
                message.clone_into(&mut self.speech_status);
                self.help = Some(("Audio file setup", message));
            } else {
                "Audio files will be available after speech preparation completes."
                    .clone_into(&mut self.speech_status);
            }
        } else if let Ok(import) = audio_import::Session::start(source) {
            // Disjoint from microphone generations and speech's NO_INPUT
            // sentinel, even after the counter wraps.
            self.audio_file_generation =
                self.audio_file_generation.wrapping_add(1) & ((1_u64 << 62) - 1);
            let generation = (1_u64 << 63) | self.audio_file_generation;
            if let Some(session) = &self.speech {
                session.set_input_generation(Some(generation));
            }
            self.audio_import = Some(import);
            self.transcription_source = Some(InputKind::File);
            self.transcription_has_parts = false;
            self.audio_file_error = false;
            self.audio_file_progress = None;
            self.microphone_generation = Some(generation);
            self.dictation_requested = true;
            self.dictation_finishing = true;
            "Choosing audio file…".clone_into(&mut self.speech_status);
            self.focus_composer = true;
        } else {
            self.audio_file_error = true;
            "Could not open audio input. Your draft was kept.".clone_into(&mut self.speech_status);
        }
        if self.file_transcription_active()
            || (self.audio_file_input && self.audio_file_error)
            || self.audio_file_notice.is_none()
        {
            self.audio_file_notice = Some(self.speech_status.clone());
        }
        self.record_speech_status();
    }

    pub(super) fn poll_audio_import(&mut self) {
        let result = self
            .audio_import
            .as_mut()
            .and_then(audio_import::Session::poll);
        if let Some(result) = result {
            self.audio_import_result(result);
        }
    }

    fn audio_import_result(&mut self, result: Result<Option<audio_import::Chunk>, &'static str>) {
        if !self.file_transcription_active() || !self.dictation_requested {
            self.audio_import.take();
            return;
        }
        match result {
            Ok(Some(first)) => {
                let Some(generation) = self.microphone_generation else {
                    self.fail_audio_file(
                        "The audio request is no longer available. Try selecting the file again.",
                    );
                    return;
                };
                let Some(import) = self.audio_import.take() else {
                    self.fail_audio_file(
                        "The audio reader is no longer available. Try selecting the file again.",
                    );
                    return;
                };
                if !self.speech_command(speech::Command::Transcribe {
                    generation,
                    source: AudioSource::File {
                        first: Some(first),
                        session: import,
                    },
                }) {
                    if self.file_transcription_active() {
                        let failure = self.speech_status.clone();
                        self.fail_audio_file(&failure);
                    }
                    return;
                }
                // Keep the previous result through picker cancellation,
                // decoding rejection and failed speech-worker handoff.
                self.audio_file_transcript.clear();
                self.transcription_copy_revision = self.transcription_copy_revision.wrapping_add(1);
                self.show_audio_transcript = false;
                "Transcribing audio".clone_into(&mut self.speech_status);
            }
            Ok(None) => {
                self.cancel_audio_file();
                self.audio_import.take();
                "No audio file selected. Your draft was kept.".clone_into(&mut self.speech_status);
            }
            Err(message) => {
                self.cancel_microphone();
                self.audio_import.take();
                message.clone_into(&mut self.speech_status);
                self.audio_file_error = true;
            }
        }
        if self.file_transcription_active() || self.audio_file_error {
            self.audio_file_notice = Some(self.speech_status.clone());
        }
        self.record_speech_status();
    }

    pub(super) fn cancel_transcription(&mut self) {
        self.cancel_audio_file();
    }

    pub(super) fn cancel_audio_file(&mut self) {
        let preserve = self.file_transcription_active() || self.transcription_has_parts;
        self.cancel_microphone();
        self.audio_file_notice = (preserve && !self.audio_file_transcript.is_empty()).then(|| {
            "Transcription cancelled. Partial transcript kept to view or copy.".to_owned()
        });
    }

    pub(super) fn clear_audio_file_status(&mut self) {
        self.audio_file_notice = None;
        self.audio_file_transcript.clear();
        self.transcription_copy_revision = self.transcription_copy_revision.wrapping_add(1);
        self.audio_file_progress = None;
        self.audio_file_error = false;
        self.show_audio_transcript = false;
    }

    pub(super) fn fail_audio_file(&mut self, message: &str) {
        let has_partial = (self.file_transcription_active() || self.transcription_has_parts)
            && !self.audio_file_transcript.is_empty();
        self.cancel_microphone();
        self.speech_notice = false;
        self.audio_file_error = true;
        self.audio_file_notice = Some(format!(
            "{message} No message was sent. Your draft was kept.{}",
            if has_partial {
                " The retained full or partial transcript is available to view or copy."
            } else {
                ""
            },
        ));
    }

    pub(super) fn audio_file_part(&mut self, generation: u64, text: &str) {
        let Some(kind) = self.transcription_source else {
            return;
        };
        if self.microphone_generation != Some(generation) {
            return;
        }
        let text = text.trim();
        if text.is_empty() {
            return;
        }
        if !self.transcription_has_parts {
            if kind == InputKind::Microphone {
                self.audio_file_transcript.clear();
                self.show_audio_transcript = false;
                self.audio_file_error = false;
            }
            self.transcription_has_parts = true;
        }
        if self
            .audio_file_transcript
            .try_reserve_exact(text.len().saturating_add(1))
            .is_err()
        {
            self.cancel_microphone();
            self.speech_notice = false;
            self.audio_file_error = true;
            self.audio_file_notice = Some("Not enough memory to retain more transcript. Close other apps and try again. Your draft was kept; any partial transcript is available to view or copy.".to_owned());
            return;
        }
        if !self.audio_file_transcript.is_empty() {
            let separator = match kind {
                InputKind::File => '\n',
                InputKind::Microphone => ' ',
            };
            self.audio_file_transcript.push(separator);
        }
        self.audio_file_transcript.push_str(text);
        self.transcription_copy_revision = self.transcription_copy_revision.wrapping_add(1);
        if kind == InputKind::Microphone && !self.dictation_finishing {
            self.transcription_card_active_session = true;
            self.audio_file_notice = Some("Recording voice".to_owned());
        }
    }

    pub(super) fn finish_audio_file(&mut self, generation: u64) {
        let Some(kind) = self.transcription_source else {
            return;
        };
        if !self.dictation_requested
            || !self.dictation_finishing
            || self.microphone_generation != Some(generation)
        {
            return;
        }
        if kind == InputKind::Microphone && !self.transcription_has_parts {
            self.pending_voice_transcript = Some((generation, String::new()));
            return;
        }
        if self.audio_file_fits_composer(&self.audio_file_transcript) {
            // Use the existing deferred insertion path so same-frame Escape,
            // conversation changes and composer input settle before draft insertion.
            self.pending_voice_transcript = Some((generation, self.audio_file_transcript.clone()));
        } else {
            self.release_completed_input();
            self.audio_file_notice = Some(
                "Transcript exceeds prompt limit. View or copy the full transcript below. Your draft was kept."
                    .to_owned(),
            );
        }
    }

    pub(super) fn audio_file_fits_composer(&self, text: &str) -> bool {
        self.transcript_insertion(text.trim()).is_some()
    }

    pub(super) fn audio_file_error_actions(&mut self, ui: &mut egui::Ui) {
        if !self.audio_file_transcript.is_empty() {
            if ui.button("View transcript").clicked() {
                self.show_audio_transcript = true;
                self.focus_composer = false;
            }
            self.copy_audio_transcript(ui, "Copy transcript", false);
        }
    }

    pub(super) fn audio_file_status(&mut self, ui: &mut egui::Ui) {
        if self.audio_file_error {
            return;
        }
        let Some(message) = self.audio_file_notice.as_deref() else {
            return;
        };
        enum StatusAction {
            None,
            Finish,
            ViewTranscript,
            Cancel,
            Dismiss,
        }
        let mut status_action = StatusAction::None;
        let has_transcript = !self.audio_file_transcript.is_empty();
        let active = self.transcription_active();
        let live_mic =
            self.transcription_source == Some(InputKind::Microphone) && !self.dictation_finishing;
        let progress_info = self.transcription_source.and_then(|kind| {
            self.audio_file_progress.map(|progress| {
                let final_total = self
                    .live_metrics
                    .as_ref()
                    .and_then(crate::audio_stream::LiveMetrics::final_duration);
                transcription_progress_text(kind, progress, self.dictation_finishing, final_total)
            })
        });
        let high_contrast = super::appearance::is_high_contrast(ui.visuals());
        let border = if high_contrast {
            ui.visuals().widgets.noninteractive.bg_stroke
        } else {
            egui::Stroke::new(
                1.0,
                ui.visuals()
                    .widgets
                    .noninteractive
                    .bg_stroke
                    .color
                    .gamma_multiply(0.75),
            )
        };
        egui::Frame::new()
            .fill(ui.visuals().faint_bg_color)
            .stroke(border)
            .corner_radius(12)
            .inner_margin(egui::Margin::symmetric(12, 8))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.spacing_mut().item_spacing = egui::vec2(8.0, 6.0);
                ui.horizontal(|ui| {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if live_mic {
                            if ui
                                .add(
                                    super::controls::primary_button(ui, "Done")
                                        .min_size(egui::vec2(0.0, 28.0)),
                                )
                                .accessible_name("Finish recording")
                                .on_hover_text("Finish recording and transcribe")
                                .clicked()
                            {
                                status_action = StatusAction::Finish;
                            }
                            if compact_close_button(ui, "Cancel transcription", "Cancel · Escape")
                                .clicked()
                            {
                                status_action = StatusAction::Cancel;
                            }
                            if has_transcript
                                && ui
                                    .add(
                                        super::controls::quiet_button("View")
                                            .min_size(egui::vec2(0.0, 28.0)),
                                    )
                                    .accessible_name("View transcript")
                                    .on_hover_text("View live transcript")
                                    .clicked()
                            {
                                status_action = StatusAction::ViewTranscript;
                            }
                        } else if active {
                            if compact_close_button(ui, "Cancel transcription", "Cancel · Escape")
                                .clicked()
                            {
                                status_action = StatusAction::Cancel;
                            }
                            if has_transcript
                                && ui
                                    .add(
                                        super::controls::quiet_button("View")
                                            .min_size(egui::vec2(0.0, 28.0)),
                                    )
                                    .accessible_name("View transcript")
                                    .on_hover_text("View transcript")
                                    .clicked()
                            {
                                status_action = StatusAction::ViewTranscript;
                            }
                        } else {
                            if compact_close_button(ui, "Dismiss audio status", "Dismiss").clicked()
                            {
                                status_action = StatusAction::Dismiss;
                            }
                            if has_transcript {
                                self.copy_audio_transcript_with(
                                    ui,
                                    "Copy",
                                    "Copy transcript",
                                    false,
                                    28.0,
                                    true,
                                );
                                if ui
                                    .add(
                                        super::controls::quiet_button("View")
                                            .min_size(egui::vec2(0.0, 28.0)),
                                    )
                                    .accessible_name("View transcript")
                                    .on_hover_text("View full transcript")
                                    .clicked()
                                {
                                    status_action = StatusAction::ViewTranscript;
                                }
                            }
                        }
                        ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                            if live_mic {
                                let (dot_rect, _) = ui.allocate_exact_size(
                                    egui::vec2(10.0, 10.0),
                                    egui::Sense::hover(),
                                );
                                ui.painter().circle_filled(
                                    dot_rect.center(),
                                    4.5,
                                    ui.visuals().error_fg_color,
                                );
                                if let Some(metrics) = &self.live_metrics {
                                    ui.label(
                                        egui::RichText::new(audio_time(
                                            metrics.captured_duration(),
                                        ))
                                        .small()
                                        .monospace(),
                                    );
                                    paint_audio_level_meter(ui, metrics.level());
                                }
                                ui.add(
                                    egui::Label::new(super::controls::strong_text(
                                        ui,
                                        "Recording voice",
                                        14.0,
                                    ))
                                    .truncate(),
                                );
                                if let Some((range, _)) = &progress_info {
                                    ui.add(
                                        egui::Label::new(egui::RichText::new(range).small().weak())
                                            .truncate(),
                                    );
                                }
                            } else if active {
                                ui.add(super::controls::ThrottledSpinner::new().size(14.0));
                                let label = if self.audio_import.is_some() {
                                    "Choosing audio…"
                                } else if self.file_transcription_active() {
                                    "Transcribing audio"
                                } else {
                                    "Transcribing voice"
                                };
                                ui.add(
                                    egui::Label::new(super::controls::strong_text(
                                        ui, label, 14.0,
                                    ))
                                    .truncate(),
                                );
                                if let Some((range, _)) = &progress_info {
                                    ui.add(
                                        egui::Label::new(
                                            egui::RichText::new(format!("· {range}"))
                                                .small()
                                                .weak(),
                                        )
                                        .truncate(),
                                    );
                                }
                            } else {
                                ui.add(egui::Label::new(message).truncate())
                                    .on_hover_text(message);
                            }
                        });
                    });
                });
                if active && let Some((_, Some((fraction, hover)))) = progress_info {
                    ui.add(
                        egui::ProgressBar::new(fraction)
                            .desired_height(3.0)
                            .animate(false),
                    )
                    .on_hover_text(hover);
                }
            });
        ui.add_space(8.0);
        match status_action {
            StatusAction::None => {}
            StatusAction::Finish => self.finish_dictation(),
            StatusAction::ViewTranscript => {
                self.show_audio_transcript = true;
                self.focus_composer = false;
            }
            StatusAction::Cancel => self.cancel_transcription(),
            StatusAction::Dismiss => self.clear_audio_file_status(),
        }
    }

    fn copy_audio_transcript(&self, ui: &mut egui::Ui, label: &str, primary: bool) {
        self.copy_audio_transcript_with(ui, label, label, primary, 36.0, false);
    }

    fn copy_audio_transcript_with(
        &self,
        ui: &mut egui::Ui,
        label: &str,
        accessible_label: &str,
        primary: bool,
        height: f32,
        quiet: bool,
    ) {
        let id = ui.make_persistent_id(("audio-transcript-copied", label));
        super::controls::CopyButton::new(label, id)
            .source(egui::Id::unique((
                "audio-transcript-copy",
                self.transcription_copy_revision,
            )))
            .min_size(egui::vec2(0.0, height))
            .corner_radius(8)
            .primary(primary)
            .quiet(quiet)
            .confirmation_duration(Duration::from_secs(2))
            .show(ui, || self.audio_file_transcript.clone())
            .accessible_name(accessible_label)
            .on_hover_text(accessible_label);
    }

    pub(super) fn audio_transcript_dialog(&mut self, ctx: &egui::Context) {
        if !self.show_audio_transcript {
            return;
        }
        let modal = egui::Modal::new(egui::Id::unique("audio-transcript-modal"))
            .frame(dialog_frame(ctx))
            .backdrop_color(egui::Color32::from_black_alpha(150))
            .show(ctx, |ui| self.audio_transcript_contents(ui));
        #[cfg(test)]
        ctx.data_mut(|data| {
            data.insert_temp(
                egui::Id::unique("audio-transcript-bounds"),
                modal.response.rect,
            );
        });
        if modal.inner || modal.should_close() {
            self.show_audio_transcript = false;
            self.focus_composer = true;
            ctx.data_mut(|data| {
                data.remove::<egui::text_edit::TextEditState>(egui::Id::unique(
                    "audio-transcript-text",
                ));
            });
            ctx.request_repaint();
        }
    }

    fn audio_transcript_contents(&mut self, ui: &mut egui::Ui) -> bool {
        ui.set_width((ui.ctx().content_rect().width() - 80.0).clamp(240.0, 680.0));
        ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Wrap);
        ui.spacing_mut().item_spacing = egui::vec2(8.0, 8.0);
        let content_top = ui.cursor().top();
        ui.label(super::controls::strong_text(ui, "Audio transcript", 22.0));
        ui.label(egui::RichText::new("Session only. Copy the text to keep it.").weak());
        if self.transcription_active() {
            notice_frame(ui).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label("Still transcribing. When finished, review the draft before sending.");
            });
        }
        ui.add_space(4.0);
        let label = ui.label(super::controls::strong_text(
            ui,
            "Transcript text (read only)",
            12.0,
        ));
        // Header wrapping and text scaling consume real space. Reserve both
        // possible footer rows, document/frame insets and screen margins.
        let header_height = ui.cursor().top() - content_top;
        let height = (ui.ctx().content_rect().height() - header_height - 184.0).clamp(40.0, 480.0);
        self.audio_transcript_text(ui, label.id, height);
        ui.add_space(4.0);
        ui.separator();
        ui.add_space(4.0);
        let mut close = false;
        ui.horizontal_wrapped(|ui| {
            self.copy_audio_transcript(ui, "Copy full transcript", true);
            if self.transcription_active()
                && ui
                    .add(action_button("Cancel"))
                    .accessible_name("Cancel transcription in viewer")
                    .on_hover_text("Cancel transcription · Escape closes the viewer")
                    .clicked()
            {
                self.cancel_audio_file();
            }
            close = ui
                .add(action_button("Close").frame_when_inactive(false))
                .accessible_name("Close transcript")
                .on_hover_text("Close transcript · Escape")
                .clicked();
        });
        close
    }

    fn audio_transcript_text(&self, ui: &mut egui::Ui, label: egui::Id, height: f32) {
        let scroll = egui::Frame::new()
            .fill(ui.visuals().extreme_bg_color)
            .stroke(ui.visuals().widgets.noninteractive.bg_stroke)
            .corner_radius(10)
            .inner_margin(12)
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                egui::ScrollArea::vertical()
                    .id_salt("audio-transcript-scroll")
                    .auto_shrink([false, false])
                    .stick_to_bottom(self.transcription_active())
                    // Reserve the admitted height so transcript growth cannot
                    // resize the modal or move its footer.
                    .min_scrolled_height(height)
                    .max_height(height)
                    .show(ui, |ui| {
                        let text_id = egui::Id::unique("audio-transcript-text");
                        if ui
                            .ctx()
                            .data(|data| data.get_temp::<egui::text_edit::TextEditState>(text_id))
                            .is_none()
                        {
                            let mut state = egui::text_edit::TextEditState::default();
                            state.set_undoer(egui::util::undoer::Undoer::with_settings(
                                egui::util::undoer::Settings {
                                    max_undos: 0,
                                    ..Default::default()
                                },
                            ));
                            state.store(ui.ctx(), text_id);
                        }
                        // Borrowed &str keeps selection/copy without editing.
                        ui.add(
                            egui::TextEdit::multiline(&mut self.audio_file_transcript.as_str())
                                .id(text_id)
                                .frame(egui::Frame::NONE)
                                .font(egui::FontId::proportional(f32::from(
                                    self.appearance.text_size,
                                )))
                                .hint_text("Recognized speech will appear here.")
                                .desired_width(ui.available_width())
                                .desired_rows(4),
                        )
                        .labelled_by(label);
                    })
            })
            .inner;
        #[cfg(test)]
        ui.ctx().data_mut(|data| {
            data.insert_temp(
                egui::Id::unique("audio-transcript-viewport"),
                scroll.inner_rect,
            );
        });
        #[cfg(not(test))]
        let _ = scroll;
    }
}

fn compact_close_button(
    ui: &mut egui::Ui,
    accessible_name: &str,
    hover_text: &str,
) -> egui::Response {
    let response = ui
        .add(super::controls::quiet_button("").min_size(egui::Vec2::splat(28.0)))
        .accessible_name(accessible_name)
        .on_hover_text(hover_text)
        .on_hover_cursor(egui::CursorIcon::PointingHand);
    let icon_color = ui.style().interact(&response).fg_stroke.color;
    super::controls::paint_close_icon(ui, response.rect, icon_color);
    response
}

fn paint_audio_level_meter(ui: &mut egui::Ui, level: f32) {
    let (rect, response) = ui.allocate_exact_size(egui::vec2(24.0, 14.0), egui::Sense::hover());
    let active_color = if super::appearance::is_high_contrast(ui.visuals()) {
        ui.visuals().selection.stroke.color
    } else {
        super::appearance::accent_color(ui.visuals())
    };
    let inactive_color = ui
        .visuals()
        .widgets
        .noninteractive
        .bg_stroke
        .color
        .gamma_multiply(0.45);
    let heights = [5.0_f32, 8.0, 11.0, 13.0, 10.0];
    let thresholds = [0.03_f32, 0.12, 0.28, 0.52, 0.78];
    let bar_width = 3.0_f32;
    let gap = 2.0_f32;
    let painter = ui.painter_at(rect);
    let mut x = rect.left();
    for (height, threshold) in heights.into_iter().zip(thresholds) {
        let top = rect.center().y - height * 0.5;
        let bar = egui::Rect::from_min_size(egui::pos2(x, top), egui::vec2(bar_width, height));
        let color = if level >= threshold {
            active_color
        } else {
            inactive_color
        };
        painter.rect_filled(bar, 1.5, color);
        x += bar_width + gap;
    }
    response.on_hover_text("Live microphone input activity");
}

fn transcription_progress_text(
    kind: InputKind,
    progress: speech::TranscriptProgress,
    finishing: bool,
    final_total: Option<Duration>,
) -> (String, Option<(f32, &'static str)>) {
    let range = format!(
        "{}-{}",
        audio_time(progress.start),
        audio_time(progress.end),
    );
    match kind {
        InputKind::File => {
            if !progress.total.is_zero() && progress.end <= progress.total {
                (
                    format!("{range} / {}", audio_time(progress.total)),
                    Some((
                        progress.start.as_secs_f32() / progress.total.as_secs_f32(),
                        "Completed audio before the current segment (length estimated from file metadata).",
                    )),
                )
            } else {
                (range, None)
            }
        }
        InputKind::Microphone => {
            if finishing {
                let total = if !progress.total.is_zero() {
                    progress.total
                } else {
                    final_total.unwrap_or(Duration::ZERO)
                };
                if !total.is_zero() && progress.end <= total {
                    return (
                        format!("{range} / {}", audio_time(total)),
                        Some((
                            progress.start.as_secs_f32() / total.as_secs_f32(),
                            "Completed audio before the current segment out of the recorded length.",
                        )),
                    );
                }
            }
            (range, None)
        }
    }
}

fn audio_time(duration: Duration) -> String {
    let seconds = duration.as_secs();
    if seconds >= 3600 {
        format!(
            "{}:{:02}:{:02}",
            seconds / 3600,
            seconds / 60 % 60,
            seconds % 60
        )
    } else {
        format!("{}:{:02}", seconds / 60, seconds % 60)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{client, window::ModelLifecycle};
    use std::{io, sync::mpsc};

    type Fixture = (
        State,
        mpsc::Receiver<speech::Command>,
        mpsc::Receiver<client::Command>,
    );

    fn fixture() -> io::Result<Fixture> {
        let (commands, requests) = mpsc::channel();
        let (_events, incoming) = client::event_channel();
        let mut state = State::create(commands, incoming, None, None);
        let (session, speech_commands) = speech::Session::fixture()?;
        state.speech = Some(session);
        state.preview = false;
        state.model = ModelLifecycle::Preparing;
        state.speech_event(speech::Event::Capabilities {
            input: true,
            output: false,
        });
        state.transcription_source = Some(InputKind::File);
        state.dictation_requested = true;
        state.dictation_finishing = true;
        state.microphone_generation = Some(1_u64 << 63);
        Ok((state, speech_commands, requests))
    }

    fn chunk(wav: Vec<u8>) -> audio_import::Chunk {
        audio_import::Chunk {
            wav,
            start: Duration::ZERO,
            end: Duration::from_secs(1),
            total: Duration::from_secs(1),
            last: true,
        }
    }

    #[test]
    fn audio_file_without_microphone_transcribes_into_editable_draft_before_send() -> io::Result<()>
    {
        let (mut state, speech_commands, requests) = fixture()?;
        assert!(state.audio_file_input && !state.speech_input && state.microphone.is_none());
        state.model = ModelLifecycle::Ready;
        let wave = b"normalized test clip".to_vec();
        state.audio_import = Some(audio_import::Session::fixture(vec![])?);
        state.audio_import_result(Ok(Some(chunk(wave.clone()))));
        assert!(
            matches!(speech_commands.recv_timeout(Duration::from_secs(2)), Ok(speech::Command::Transcribe { generation, source: AudioSource::File { first: Some(first), .. } }) if generation == 1_u64 << 63 && first.wav == wave)
        );
        state.speech_event(speech::Event::TranscriptPart {
            generation: 1_u64 << 63,
            text: "Explain this recording".into(),
        });
        state.speech_event(speech::Event::TranscriptFinished {
            generation: 1_u64 << 63,
        });
        state.flush_voice_transcript(&egui::Context::default());
        assert!(requests.try_recv().is_err());
        assert_eq!(state.input, "Explain this recording");
        assert!(!state.file_transcription_active());
        assert!(state.focus_composer);
        assert_eq!(
            state.speech_status,
            "Audio file transcribed. Review the draft, then select Send."
        );
        assert!(state.audio_file_notice.is_none());
        state.accept_transcript(1_u64 << 63, "Late duplicate");
        assert_eq!(state.input, "Explain this recording");
        assert!(requests.try_recv().is_err());
        state.input.push_str(" briefly");
        state.submit();
        assert!(
            matches!(requests.try_recv(), Ok(client::Command::Send { text, .. }) if text == "Explain this recording briefly")
        );
        Ok(())
    }

    #[test]
    fn audio_file_loading_draft_survives_readiness_without_deferred_send() -> io::Result<()> {
        let (mut state, _speech_commands, requests) = fixture()?;
        state.accept_transcript(1_u64 << 63, "Keep this transcript");
        assert_eq!(state.input, "Keep this transcript");
        assert!(!state.file_transcription_active());
        assert!(state.speech_status.starts_with("Audio file transcribed."));
        state.model_event(client::Event::Ready);
        assert!(requests.try_recv().is_err());
        Ok(())
    }

    #[test]
    fn completed_input_submission_keeps_asr_until_explicit_cancellation() -> io::Result<()> {
        for from_file in [false, true] {
            let (mut state, commands, requests) = fixture()?;
            state.transcription_source = Some(if from_file {
                InputKind::File
            } else {
                InputKind::Microphone
            });
            state.model = ModelLifecycle::Ready;
            state.accept_transcript(1_u64 << 63, "Next question");
            assert_eq!(state.input, "Next question");
            assert!(requests.try_recv().is_err());
            assert!(commands.try_recv().is_err());
            state.submit();
            assert!(matches!(
                requests.try_recv(),
                Ok(client::Command::Send { text, .. }) if text == "Next question"
            ));
            assert!(!state.dictation_requested && state.microphone_generation.is_none());
            assert!(matches!(
                commands.recv_timeout(Duration::from_secs(2)),
                Ok(speech::Command::StopSpeaking)
            ));
            state.cancel_microphone();
            assert!(matches!(
                commands.recv_timeout(Duration::from_secs(2)),
                Ok(speech::Command::StopListening)
            ));
        }
        Ok(())
    }

    #[test]
    fn completed_input_draft_and_oversized_file_keep_asr_until_switch() -> io::Result<()> {
        for oversized in [false, true] {
            let (mut state, commands, requests) = fixture()?;
            if oversized {
                state.audio_file_transcript = "x".repeat(super::super::INPUT_LIMIT + 1);
                state.finish_audio_file(1_u64 << 63);
            } else {
                state.accept_transcript(1_u64 << 63, "Keep as draft");
                assert_eq!(state.input, "Keep as draft");
            }
            assert!(!state.dictation_requested && !state.file_transcription_active());
            assert!(requests.try_recv().is_err());
            state.new_chat();
            assert!(matches!(
                commands.recv_timeout(Duration::from_secs(2)),
                Ok(speech::Command::StopListening)
            ));
            assert!(matches!(
                commands.recv_timeout(Duration::from_secs(2)),
                Ok(speech::Command::StopSpeaking)
            ));
        }
        Ok(())
    }

    #[test]
    fn audio_file_failure_cancellation_and_switch_preserve_drafts_and_ignore_late_results()
    -> io::Result<()> {
        for action in 0..4 {
            let (mut state, _speech_commands, requests) = fixture()?;
            state.model = ModelLifecycle::Ready;
            state.input = "Existing draft".into();
            state.audio_file_notice = Some("Choose an audio file.".into());
            match action {
                0 => state
                    .audio_import_result(Err("Unsupported or corrupt audio. Your draft was kept.")),
                1 => state.audio_import_result(Ok(None)),
                2 => state.cancel_audio_file(),
                _ => state.new_chat(),
            }
            state.audio_import_result(Ok(Some(chunk(vec![1, 2]))));
            state.accept_transcript(1_u64 << 63, "Late audio transcript");
            assert!(!state.file_transcription_active());
            assert_eq!(state.audio_file_notice.is_some(), action == 0);
            if action < 3 {
                assert_eq!(state.input, "Existing draft");
            } else {
                assert_eq!(state.input, "");
                assert!(matches!(requests.try_recv(), Ok(client::Command::NewChat)));
            }
            assert!(requests.try_recv().is_err());
        }
        Ok(())
    }

    #[test]
    fn audio_file_errors_and_progress_survive_microphone_cleanup_events() -> io::Result<()> {
        let (mut state, _speech_commands, requests) = fixture()?;
        state.audio_file_notice = Some("Preparing audio".to_owned());
        state.speech_status = "Preparing audio".to_owned();
        state.speech_event(speech::Event::Listening(false));
        assert_eq!(state.audio_file_notice.as_deref(), Some("Preparing audio"));
        assert_eq!(state.speech_status, "Preparing audio");
        state.input = "Keep draft".to_owned();
        let error = "The audio file is damaged or uses an unsupported codec. Try exporting it as WAV or MP3. Your draft was kept.";
        state.audio_import_result(Err(error));
        state.speech_event(speech::Event::Listening(false));
        state.speech_event(speech::Event::Capabilities {
            input: true,
            output: false,
        });
        assert_eq!(state.audio_file_notice.as_deref(), Some(error));
        assert!(state.audio_file_error && !state.file_transcription_active());
        assert_eq!(state.input, "Keep draft");
        assert!(requests.try_recv().is_err());
        Ok(())
    }

    #[test]
    fn audio_file_long_transcript_is_complete_without_prompt_truncation_or_submission()
    -> io::Result<()> {
        let (mut state, _speech_commands, requests) = fixture()?;
        state.model = ModelLifecycle::Ready;
        state.input = "Keep draft".to_owned();
        let first = "界".repeat(super::super::INPUT_LIMIT);
        let generation = 1_u64 << 63;
        state.audio_file_part(generation, &first);
        state.audio_file_part(generation, "Final segment");
        state.finish_audio_file(generation);
        state.flush_voice_transcript(&egui::Context::default());
        assert_eq!(
            state.audio_file_transcript,
            format!("{first}\nFinal segment")
        );
        assert_eq!(state.input, "Keep draft");
        assert!(!state.file_transcription_active());
        assert!(
            state
                .audio_file_notice
                .as_deref()
                .is_some_and(|message| message.contains("full transcript"))
        );
        assert!(requests.try_recv().is_err());
        Ok(())
    }

    #[test]
    fn audio_file_failure_preserves_partial_transcript_and_ignores_late_parts() -> io::Result<()> {
        let (mut state, _speech_commands, requests) = fixture()?;
        let generation = 1_u64 << 63;
        state.audio_file_part(generation, "First segment");
        state.speech_event(speech::Event::InputFailed {
            generation,
            message: "Not enough available memory.",
        });
        state.audio_file_part(generation, "Late segment");
        state.finish_audio_file(generation);
        state.speech_event(speech::Event::Listening(false));
        assert_eq!(state.audio_file_transcript, "First segment");
        assert!(
            state
                .audio_file_notice
                .as_deref()
                .is_some_and(|message| message.contains("partial transcript"))
        );
        assert!(state.audio_file_error && !state.file_transcription_active());
        assert!(requests.try_recv().is_err());
        Ok(())
    }

    #[test]
    fn audio_file_notice_does_not_replace_later_microphone_recording_feedback() -> io::Result<()> {
        let (mut state, _speech_commands, _requests) = fixture()?;
        state.audio_file_notice = Some("Recognizing speech".to_owned());
        state.cancel_audio_file();
        assert!(state.audio_file_notice.is_none());

        state.transcription_source = Some(InputKind::File);
        state.dictation_requested = true;
        state.microphone_generation = Some(1_u64 << 63);
        state.audio_file_part(1_u64 << 63, "First segment");
        state.cancel_audio_file();
        state.dictation_requested = true;
        state.speech_event(speech::Event::Listening(true));
        assert!(state.speech_status.starts_with("Recording."));
        assert!(
            state
                .audio_file_notice
                .as_deref()
                .is_some_and(|message| message.contains("cancelled"))
        );
        Ok(())
    }

    #[test]
    fn audio_file_acceptance_rechecks_the_changed_draft_before_inserting() -> io::Result<()> {
        let (mut state, _speech_commands, requests) = fixture()?;
        state.input = "雨".repeat(super::super::INPUT_LIMIT - 2);
        let generation = 1_u64 << 63;
        state.audio_file_part(generation, "語");
        state.finish_audio_file(generation);
        assert!(state.pending_voice_transcript.is_some());
        // Editing while the result is staged consumes its previously available space.
        state.input.push('雪');
        state.flush_voice_transcript(&egui::Context::default());
        assert_eq!(state.input.chars().count(), super::super::INPUT_LIMIT - 1);
        assert!(state.input.ends_with('雪'));
        assert_eq!(state.audio_file_transcript, "語");
        assert!(
            state
                .audio_file_notice
                .as_deref()
                .is_some_and(|message| message.contains("full transcript"))
        );
        assert!(requests.try_recv().is_err());
        Ok(())
    }

    #[test]
    fn audio_file_replaces_a_full_draft_selection_without_truncating_the_transcript()
    -> io::Result<()> {
        let (mut state, _speech_commands, requests) = fixture()?;
        state.input = "界".repeat(super::super::INPUT_LIMIT);
        state.composer_cursor = Some(egui::text::CCursorRange::two(
            egui::text::CCursor::new(0),
            egui::text::CCursor::new(super::super::INPUT_LIMIT),
        ));
        let generation = 1_u64 << 63;
        state.audio_file_part(generation, "Replacement transcript");
        state.finish_audio_file(generation);
        state.flush_voice_transcript(&egui::Context::default());
        assert_eq!(state.input, "Replacement transcript");
        assert_eq!(state.audio_file_transcript, "Replacement transcript");
        assert!(requests.try_recv().is_err());
        Ok(())
    }

    #[test]
    fn audio_file_replacement_preserves_retained_text_until_successful_handoff() -> io::Result<()> {
        for rejected in [false, true] {
            let (mut state, _speech_commands, requests) = fixture()?;
            state.audio_file_transcript = "Previous transcript".to_owned();
            state.input = "Keep draft".to_owned();
            state.audio_import_result(if rejected {
                Err("Unsupported audio. Choose a WAV or MP3 file.")
            } else {
                Ok(None)
            });
            assert_eq!(state.audio_file_transcript, "Previous transcript");
            assert_eq!(state.input, "Keep draft");
            assert!(!state.file_transcription_active());
            assert_eq!(state.audio_file_error, rejected);
            assert!(state.audio_file_notice.is_some());
            assert!(requests.try_recv().is_err());
        }
        let (mut state, speech_commands, requests) = fixture()?;
        state.audio_file_transcript = "Previous transcript".to_owned();
        state.audio_file_notice = Some("Current progress".to_owned());
        state.start_audio_import(Source::Clipboard);
        assert_eq!(state.audio_file_notice.as_deref(), Some("Current progress"));
        assert_eq!(state.audio_file_transcript, "Previous transcript");
        state.audio_import = Some(audio_import::Session::fixture(vec![])?);
        state.audio_import_result(Ok(Some(chunk(vec![1, 2]))));
        assert!(matches!(
            speech_commands.recv_timeout(Duration::from_secs(2)),
            Ok(speech::Command::Transcribe {
                source: AudioSource::File { .. },
                ..
            })
        ));
        assert_eq!(state.audio_file_transcript, "");
        state.audio_file_part(1_u64 << 63, "New transcript");
        assert_eq!(state.audio_file_transcript, "New transcript");
        assert!(requests.try_recv().is_err());
        Ok(())
    }

    #[test]
    fn audio_file_failed_handoff_keeps_previous_transcript_and_actionable_notice() -> io::Result<()>
    {
        let (mut state, speech_commands, requests) = fixture()?;
        drop(speech_commands);
        // Dropping the observation channel alone leaves the fixture command
        // worker alive. Join it before exercising an unavailable-worker handoff.
        drop(state.speech.take());
        state.audio_file_transcript = "Previous transcript".to_owned();
        state.audio_import = Some(audio_import::Session::fixture(vec![])?);
        state.audio_import_result(Ok(Some(chunk(vec![1, 2]))));
        assert_eq!(state.audio_file_transcript, "Previous transcript");
        assert!(state.audio_file_error && !state.file_transcription_active());
        assert!(
            state
                .audio_file_notice
                .as_deref()
                .is_some_and(|notice| notice.contains("transcript"))
        );
        assert!(requests.try_recv().is_err());
        Ok(())
    }

    #[test]
    fn microphone_multi_segment_streaming_inserts_into_draft_and_clears_live_card() -> io::Result<()>
    {
        let (mut state, _speech_commands, requests) = fixture()?;
        state.model = ModelLifecycle::Ready;
        state.transcription_source = Some(InputKind::Microphone);
        state.dictation_requested = true;
        state.dictation_finishing = false;
        state.microphone_generation = Some(7);

        state.speech_event(speech::Event::TranscriptProgress {
            generation: 7,
            progress: Some(speech::TranscriptProgress {
                start: Duration::ZERO,
                end: Duration::from_secs(28),
                total: Duration::ZERO,
            }),
        });
        state.speech_event(speech::Event::TranscriptPart {
            generation: 7,
            text: "First thirty seconds".into(),
        });
        assert!(state.audio_file_notice.is_some());
        state.speech_event(speech::Event::TranscriptProgress {
            generation: 7,
            progress: Some(speech::TranscriptProgress {
                start: Duration::from_secs(28),
                end: Duration::from_secs(57),
                total: Duration::ZERO,
            }),
        });
        state.speech_event(speech::Event::TranscriptPart {
            generation: 7,
            text: "next thirty seconds".into(),
        });
        state.dictation_finishing = true;
        state.speech_event(speech::Event::TranscriptPart {
            generation: 7,
            text: "and final tail.".into(),
        });
        state.speech_event(speech::Event::TranscriptFinished { generation: 7 });
        state.flush_voice_transcript(&egui::Context::default());
        assert_eq!(
            state.input,
            "First thirty seconds next thirty seconds and final tail."
        );
        assert!(state.audio_file_notice.is_none());
        assert!(!state.transcription_active());
        assert!(requests.try_recv().is_err());
        Ok(())
    }

    #[test]
    fn microphone_partial_transcript_survives_failure_cancellation_and_oversized_viewer()
    -> io::Result<()> {
        // Mid-recording failure preserves partial microphone transcript for View/Copy.
        let (mut state, _speech_commands, requests) = fixture()?;
        state.transcription_source = Some(InputKind::Microphone);
        state.dictation_requested = true;
        state.dictation_finishing = false;
        state.microphone_generation = Some(7);
        state.speech_event(speech::Event::TranscriptPart {
            generation: 7,
            text: "Completed first part".into(),
        });
        state.speech_event(speech::Event::InputFailed {
            generation: 7,
            message: "The microphone disconnected.",
        });
        assert_eq!(state.audio_file_transcript, "Completed first part");
        assert!(state.audio_file_error);
        assert!(
            state
                .audio_file_notice
                .as_deref()
                .is_some_and(|notice| notice.contains("partial transcript"))
        );

        // Oversized >1-minute microphone transcript falls back to the full viewer without
        // modifying the existing composer draft.
        let (mut state, _speech_commands, _requests) = fixture()?;
        state.input = "Existing draft".to_owned();
        state.transcription_source = Some(InputKind::Microphone);
        state.dictation_requested = true;
        state.dictation_finishing = true;
        state.microphone_generation = Some(8);
        let oversized = "界".repeat(super::super::INPUT_LIMIT);
        state.speech_event(speech::Event::TranscriptPart {
            generation: 8,
            text: oversized.clone(),
        });
        state.speech_event(speech::Event::TranscriptPart {
            generation: 8,
            text: "extra words".into(),
        });
        state.speech_event(speech::Event::TranscriptFinished { generation: 8 });
        state.flush_voice_transcript(&egui::Context::default());
        assert_eq!(state.input, "Existing draft");
        assert_eq!(
            state.audio_file_transcript,
            format!("{oversized} extra words")
        );
        assert!(
            state
                .audio_file_notice
                .as_deref()
                .is_some_and(|notice| notice.contains("full transcript"))
        );
        assert!(requests.try_recv().is_err());
        Ok(())
    }

    #[test]
    fn transcription_progress_text_separates_file_estimate_from_recorded_length() {
        let with_total = speech::TranscriptProgress {
            start: Duration::from_secs(30),
            end: Duration::from_secs(60),
            total: Duration::from_secs(120),
        };
        let (label, bar) = transcription_progress_text(InputKind::File, with_total, true, None);
        assert_eq!(label, "0:30-1:00 / 2:00");
        assert!(bar.is_some_and(
            |(frac, hover)| (frac - 0.25).abs() < 0.001 && hover.contains("file metadata")
        ));

        let without_total = speech::TranscriptProgress {
            start: Duration::from_secs(30),
            end: Duration::from_secs(60),
            total: Duration::ZERO,
        };
        let (label, bar) = transcription_progress_text(InputKind::File, without_total, true, None);
        assert_eq!(label, "0:30-1:00");
        assert!(bar.is_none());

        // Live microphone recording hides any total progress bar.
        let (label, bar) = transcription_progress_text(
            InputKind::Microphone,
            without_total,
            false,
            Some(Duration::from_secs(90)),
        );
        assert_eq!(label, "0:30-1:00");
        assert!(bar.is_none());

        // Finishing microphone uses recorded length (from progress.total or final_duration fallback).
        let (label, bar) = transcription_progress_text(
            InputKind::Microphone,
            without_total,
            true,
            Some(Duration::from_secs(120)),
        );
        assert_eq!(label, "0:30-1:00 / 2:00");
        assert!(bar.is_some_and(|(frac, hover)| (frac - 0.25).abs() < 0.001
            && hover.contains("recorded length")
            && !hover.contains("file metadata")));
    }

    #[test]
    fn silent_multi_segment_microphone_clears_live_card_on_completion() -> io::Result<()> {
        let (mut state, _speech_commands, requests) = fixture()?;
        state.model = ModelLifecycle::Ready;
        let (tx, stream) = crate::audio_stream::live_channel();
        state.transcription_source = None;
        state.dictation_requested = true;
        state.dictation_finishing = false;
        state.microphone_generation = Some(9);
        state.microphone_event(super::super::microphone::Event::Recording {
            generation: 9,
            stream,
            metrics: tx.metrics(),
        });
        assert!(state.audio_file_notice.is_some());
        state.speech_event(speech::Event::TranscriptProgress {
            generation: 9,
            progress: Some(speech::TranscriptProgress {
                start: Duration::ZERO,
                end: Duration::from_secs(30),
                total: Duration::ZERO,
            }),
        });
        state.dictation_finishing = true;
        state.speech_event(speech::Event::TranscriptFinished { generation: 9 });
        state.flush_voice_transcript(&egui::Context::default());
        assert!(state.audio_file_notice.is_none());
        assert!(!state.audio_file_error);
        assert!(!state.transcription_active());
        assert_eq!(
            state.speech_status,
            "No speech recognized. Your draft was kept."
        );
        assert!(requests.try_recv().is_err());
        Ok(())
    }

    #[test]
    fn multi_segment_microphone_failure_raises_single_audio_alert_without_duplicate_speech_alert()
    -> io::Result<()> {
        let (mut state, _speech_commands, _requests) = fixture()?;
        state.transcription_source = Some(InputKind::Microphone);
        state.dictation_requested = true;
        state.dictation_finishing = false;
        state.microphone_generation = Some(11);
        state.speech_event(speech::Event::TranscriptPart {
            generation: 11,
            text: "First spoken segment".into(),
        });
        state.speech_event(speech::Event::InputFailed {
            generation: 11,
            message: "The microphone disconnected.",
        });
        assert_eq!(
            state.active_alerts(),
            vec![super::super::error_ui::AlertKind::AudioFile]
        );
        assert!(!state.speech_notice);
        assert_eq!(state.audio_file_transcript, "First spoken segment");
        Ok(())
    }

    #[test]
    fn second_click_finish_dictation_preserves_partial_transcript_like_escape_and_cancel()
    -> io::Result<()> {
        let (mut state, _speech_commands, _requests) = fixture()?;
        state.transcription_source = Some(InputKind::Microphone);
        state.dictation_requested = true;
        state.dictation_finishing = true;
        state.microphone_generation = Some(12);
        state.speech_event(speech::Event::TranscriptPart {
            generation: 12,
            text: "Partial mic words".into(),
        });
        state.finish_dictation();
        assert!(!state.dictation_requested);
        assert!(!state.transcription_active());
        assert_eq!(state.audio_file_transcript, "Partial mic words");
        assert!(
            state
                .audio_file_notice
                .as_deref()
                .is_some_and(|notice| notice.contains("Partial transcript"))
        );
        Ok(())
    }

    #[test]
    fn failed_audio_file_handoff_when_payload_too_large_cleans_up_active_state() -> io::Result<()> {
        let (mut state, _requests, _events) = {
            let (commands, requests) = mpsc::channel();
            let (_events, incoming) = client::event_channel();
            (State::create(commands, incoming, None, None), requests, ())
        };
        let (session, hold) = speech::Session::fixture_bounded();
        state.speech = Some(session);
        state.preview = false;
        state.audio_file_input = true;
        state.transcription_source = Some(InputKind::File);
        state.dictation_requested = true;
        state.dictation_finishing = true;
        state.microphone_generation = Some(1_u64 << 63);
        state.audio_import = Some(audio_import::Session::fixture(vec![])?);
        state.audio_import_result(Ok(Some(chunk(vec![0; 1024 * 1024 + 1]))));
        assert!(!state.file_transcription_active());
        assert!(!state.dictation_requested);
        assert!(state.audio_file_error);
        assert!(state.audio_file_notice.is_some());
        hold.close();
        Ok(())
    }

    #[test]
    fn copy_revision_advances_for_microphone_and_file_transcript_updates() -> io::Result<()> {
        let (mut state, _speech_commands, _requests) = fixture()?;
        let initial = state.transcription_copy_revision;
        state.transcription_source = Some(InputKind::Microphone);
        state.dictation_requested = true;
        state.microphone_generation = Some(7);
        state.audio_file_part(7, "One");
        let after_first = state.transcription_copy_revision;
        assert_ne!(after_first, initial);
        state.audio_file_part(7, "Two");
        let after_second = state.transcription_copy_revision;
        assert_ne!(after_second, after_first);
        state.clear_audio_file_status();
        assert_ne!(state.transcription_copy_revision, after_second);
        Ok(())
    }
}
