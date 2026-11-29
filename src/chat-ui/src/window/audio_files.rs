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
            "Choose an audio file. Its transcript is inserted at the cursor for review before sending. Cancel or Escape stops import."
                .clone_into(&mut self.speech_status);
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
                    // speech_command already published the actionable failure.
                    return;
                }
                // Keep the previous result through picker cancellation,
                // decoding rejection and failed speech-worker handoff.
                self.audio_file_transcript.clear();
                self.show_audio_transcript = false;
                "Loading the speech model and transcribing audio. When finished, the transcript is inserted at the cursor for review before sending. Cancel or Escape stops transcription."
                    .clone_into(&mut self.speech_status);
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

    pub(super) fn cancel_audio_file(&mut self) {
        let preserve = self.file_transcription_active() || self.transcription_has_parts;
        self.cancel_microphone();
        self.audio_file_notice = (preserve && !self.audio_file_transcript.is_empty()).then(|| {
            "Audio transcription cancelled. No message was sent. Your draft was kept. The retained transcript is available to view or copy.".to_owned()
        });
    }

    pub(super) fn clear_audio_file_status(&mut self) {
        self.audio_file_notice = None;
        self.audio_file_transcript.clear();
        self.audio_file_progress = None;
        self.audio_file_error = false;
        self.show_audio_transcript = false;
    }

    pub(super) fn fail_audio_file(&mut self, message: &str) {
        let has_partial = (self.file_transcription_active() || self.transcription_has_parts)
            && !self.audio_file_transcript.is_empty();
        self.cancel_microphone();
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
        if kind == InputKind::Microphone && !self.dictation_finishing {
            self.audio_file_notice = Some(
                "Recording and transcribing live. Click the microphone to finish; Escape cancels."
                    .to_owned(),
            );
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
            self.audio_file_notice = Some("Transcription complete. View or copy the full transcript below. It exceeds the chat prompt size, so no message was sent. Your draft was kept.".to_owned());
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
            ViewTranscript,
            Cancel,
            Dismiss,
        }
        let mut status_action = StatusAction::None;
        notice_frame(ui).show(ui, |ui| {
            // Frame margins belong inside the available composer column.
            ui.set_width(ui.available_width());
            ui.spacing_mut().item_spacing = egui::vec2(8.0, 8.0);
            ui.horizontal_wrapped(|ui| {
                if self.transcription_active() {
                    ui.add(super::controls::ThrottledSpinner::new());
                }
                let title = if self.file_transcription_active() {
                    egui::RichText::new("Audio transcription in progress")
                } else if self.transcription_source == Some(InputKind::Microphone) {
                    egui::RichText::new("Voice transcription in progress")
                } else {
                    egui::RichText::new("Audio transcription")
                };
                ui.label(title.strong());
            });
            if self.transcription_active()
                && let Some(progress) = self.audio_file_progress
            {
                let range = format!(
                    "Processing {}-{}",
                    audio_time(progress.start),
                    audio_time(progress.end),
                );
                if !progress.total.is_zero() && progress.end <= progress.total {
                    ui.label(
                        egui::RichText::new(format!(
                            "{range} · estimated length {}",
                            audio_time(progress.total),
                        ))
                        .small()
                        .weak(),
                    );
                    // Only earlier segments have completed. Container duration
                    // is an estimate, so never present a percentage or an ETA.
                    ui.add(
                        egui::ProgressBar::new(
                            progress.start.as_secs_f32() / progress.total.as_secs_f32(),
                        )
                        .desired_height(6.0)
                        .animate(false),
                    )
                    .on_hover_text(
                        "Completed audio before the current segment. The recording length is estimated from file metadata.",
                    );
                } else if self.transcription_source == Some(InputKind::Microphone) {
                    let phase = if self.dictation_finishing {
                        "finishing"
                    } else {
                        "recording live"
                    };
                    ui.label(
                        egui::RichText::new(format!("{range} · {phase}"))
                            .small()
                            .weak(),
                    );
                } else {
                    ui.label(
                        egui::RichText::new(format!("{range} · recording length unknown"))
                            .small()
                            .weak(),
                    );
                }
            }
            egui::ScrollArea::vertical()
                .id_salt("audio-status-message")
                .max_height(64.0)
                .show(ui, |ui| {
                    ui.add(egui::Label::new(message).wrap());
                });
            let has_transcript = !self.audio_file_transcript.is_empty();
            if has_transcript && self.audio_import.is_some() {
                ui.weak("Your previous transcript is kept until another file is accepted.");
            }
            ui.horizontal_wrapped(|ui| {
                if has_transcript {
                    if ui.add(action_button("View transcript")).clicked() {
                        status_action = StatusAction::ViewTranscript;
                    }
                    self.copy_audio_transcript(ui, "Copy transcript", false);
                }
                if self.transcription_active() {
                    if ui
                        .add(action_button("Cancel"))
                        .accessible_name("Cancel transcription")
                        .on_hover_text("Cancel transcription · Escape")
                        .clicked()
                    {
                        status_action = StatusAction::Cancel;
                    }
                } else if ui
                    .add(action_button("Dismiss").frame_when_inactive(false))
                    .accessible_name("Dismiss audio status")
                    .clicked()
                {
                    status_action = StatusAction::Dismiss;
                }
            });
        });
        ui.add_space(8.0);
        match status_action {
            StatusAction::None => {}
            StatusAction::ViewTranscript => {
                self.show_audio_transcript = true;
                self.focus_composer = false;
            }
            StatusAction::Cancel => self.cancel_audio_file(),
            StatusAction::Dismiss => self.clear_audio_file_status(),
        }
    }

    fn copy_audio_transcript(&self, ui: &mut egui::Ui, label: &str, primary: bool) {
        let id = ui.make_persistent_id(("audio-transcript-copied", label));
        super::controls::CopyButton::new(label, id)
            .source(egui::Id::unique((
                "audio-transcript-copy",
                self.audio_file_generation,
            )))
            .min_size(egui::vec2(0.0, 36.0))
            .corner_radius(8)
            .primary(primary)
            .confirmation_duration(Duration::from_secs(2))
            .show(ui, || self.audio_file_transcript.clone());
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
        ui.label(egui::RichText::new("Audio transcript").strong().size(22.0));
        ui.label(egui::RichText::new("Session only. Copy the text to keep it.").weak());
        if self.transcription_active() {
            notice_frame(ui).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label("Still transcribing. When finished, review the draft before sending.");
            });
        }
        ui.add_space(4.0);
        let label = ui.label(
            egui::RichText::new("Transcript text (read only)")
                .small()
                .strong(),
        );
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
        assert_eq!(
            state.audio_file_notice.as_deref(),
            Some("Audio file transcribed. Review the draft, then select Send.")
        );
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
}
