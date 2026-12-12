//! First-run preparation and recovery without shell commands.
use super::{ModelLifecycle, RichText, State, egui};
use crate::startup::{SetupActivity, SetupKind, SetupStatus};
use std::{io, path::PathBuf};
use windows::Win32::Foundation::{ERROR_ACCESS_DENIED, ERROR_DISK_FULL};

#[derive(Default)]
pub(super) struct Setup {
    pub(super) request: Option<crate::startup::Request>,
    pub(super) broker: Option<PathBuf>,
    pub(super) progress: Option<SetupStatus>,
    pub(super) error: Option<String>,
    pub(super) speech_error: Option<String>,
    pub(super) asr_fallback: bool,
    pub(super) pausing: bool,
}

fn cleanup_known(error: &str) -> bool {
    !error.contains(crate::startup::CLEANUP_UNCONFIRMED)
}

impl Setup {
    pub(super) fn speech_cleanup_known(&self) -> bool {
        self.speech_error.as_deref().is_none_or(cleanup_known)
    }

    pub(super) fn recognizer_label(&mut self, model: Option<&str>) -> Option<&'static str> {
        self.asr_fallback = model == Some("Qwen3-ASR-1.7B-Q8_0.gguf")
            && self
                .request
                .as_ref()
                .is_some_and(crate::startup::Request::expects_asr_edit);
        match model? {
            "Qwen3-ASR-1.7B-Q8_0.gguf" if self.asr_fallback => Some(
                "The smaller transcription model was unavailable. Using the original Q8_0 recognizer.",
            ),
            "Qwen3-ASR-1.7B-Q8_0.gguf" => {
                Some("Transcription selected the original Q8_0 recognizer.")
            }
            "asr-decoder-mixed-q0-r1.gguf" => {
                Some("Transcription selected the mixed decoder with its rank-one recovery edit.")
            }
            _ => None,
        }
    }
}

fn preparation_title(progress: Option<&SetupStatus>, pausing: bool) -> &'static str {
    if pausing {
        "Pausing setup"
    } else {
        match progress.map(|progress| progress.activity) {
            Some(SetupActivity::Downloading) => "Downloading Bonsai",
            Some(SetupActivity::Ready) => "Starting Bonsai",
            _ if progress.is_some_and(|progress| progress.kind == Some(SetupKind::FirstRun)) => {
                "Setting up Bonsai"
            }
            _ => "Preparing Bonsai",
        }
    }
}

fn download_progress(progress: &SetupStatus) -> Option<(f32, String)> {
    if progress.activity != SetupActivity::Downloading {
        return None;
    }
    let (downloaded, expected) = (progress.downloaded?, progress.expected?);
    if expected == 0 {
        return None;
    }
    let downloaded = downloaded.min(expected);
    #[expect(
        clippy::cast_precision_loss,
        clippy::as_conversions,
        reason = "Approximate display only; provisioning verifies exact integer lengths and SHA-256."
    )]
    let fraction = downloaded as f32 / expected as f32;
    Some((
        fraction,
        format!("{} / {}", byte_count(downloaded), byte_count(expected)),
    ))
}

fn byte_count(bytes: u64) -> String {
    #[expect(
        clippy::cast_precision_loss,
        clippy::as_conversions,
        reason = "Rounded display units only; artifact verification uses exact byte counts."
    )]
    let bytes = bytes as f64;
    if bytes >= 1024.0 * 1024.0 * 1024.0 {
        format!("{:.2} GiB", bytes / (1024.0 * 1024.0 * 1024.0))
    } else {
        format!("{:.1} MiB", bytes / (1024.0 * 1024.0))
    }
}

pub(super) fn failure_message(error: &io::Error) -> &'static str {
    let message = error.to_string();
    if !cleanup_known(&message) {
        return "Setup could not confirm that its processes stopped. Close Bonsai before trying again.";
    }
    if error.kind() == io::ErrorKind::Interrupted {
        return "Setup paused. Select Retry setup to continue. Your draft is safe.";
    }
    let text = message.to_ascii_lowercase();
    if text.contains("windows sandbox") && text.contains("restart is pending") {
        return "Windows Update has a pending restart required for Bonsai's Windows sandbox. Restart Windows, then reopen Bonsai. Your draft is safe.";
    }
    if text.contains("windows sandbox")
        && (text.contains("unavailable") || text.contains("windows update"))
    {
        return "This Windows build lacks Bonsai's required Windows sandbox (PSEC 1.1). Install the latest Windows updates, restart Windows, and reopen Bonsai. Your draft is safe.";
    }
    if text.contains("windows sandbox") && text.contains("inherited service credentials") {
        return "Bonsai's Windows sandbox rejected inherited service credentials. Close Bonsai and reopen it from a clean app or terminal session. Your draft is safe.";
    }
    if error.kind() == io::ErrorKind::StorageFull
        || error.raw_os_error() == Some(ERROR_DISK_FULL.0.cast_signed())
        || text.contains("not enough free disk space")
        || text.contains("not enough disk space")
        || text.contains("disk full")
        || text.contains("not enough space on the disk")
        || text.contains("os error 112")
        || text.contains("free storage") && text.contains("is available")
    {
        "Setup needs more free storage. Free some space, then select Retry setup. Your draft is safe."
    } else if error.kind() == io::ErrorKind::PermissionDenied
        || error.raw_os_error() == Some(ERROR_ACCESS_DENIED.0.cast_signed())
        || text.contains("access is denied")
        || text.contains("permissiondenied")
        || text.contains("permission denied")
        || text.contains("os error 5")
        || text.contains("unsafe")
        || text.contains("artifact storage could not be opened safely")
    {
        "Setup cannot use its data folder. Check its permissions and use a local folder, then select Retry setup."
    } else if text.contains("download") || text.contains("connect") || text.contains("resolve host")
    {
        "A setup download could not finish. Check your internet connection and free storage, then select Retry setup."
    } else {
        "Setup could not finish. Select Retry setup to try again. Your draft is safe; details are available below."
    }
}

impl State {
    pub(super) fn setup_stopped_for_update(&self) -> bool {
        self.setup.request.is_some()
            && self.setup.error.as_deref().is_some_and(cleanup_known)
            && self.worker.is_none()
            && self.startup.is_none()
            && self.startup_request.is_none()
            && self.model == ModelLifecycle::Unavailable
    }

    fn can_retry_setup(&self) -> bool {
        self.setup_stopped_for_update()
            && !self
                .updates
                .as_ref()
                .is_some_and(super::updates::Updates::installing)
    }

    pub(super) fn retry_setup(&mut self) {
        if !self.can_retry_setup() {
            return;
        }
        let mut request = self.setup.request.clone();
        if let Some(req) = &mut request
            && !self.vision_projector_cli_override
        {
            req.vision_projector_override = self.resolved_preferred_vision_projector();
            self.setup.request = Some(req.clone());
        }
        self.startup_request = request;
        self.setup.error = None;
        self.alerts
            .clear_dismissed(super::error_ui::AlertKind::Setup);
        self.setup.progress = None;
        self.setup.pausing = false;
        if let Some(failure) = &self.startup_failure
            && let Ok(mut failure) = failure.lock()
        {
            *failure = None;
        }
        self.model = ModelLifecycle::Preparing;
        self.speech_checked = !self.canary_configured && !self.tts_configured;
        self.set_status(
            "Continuing setup… Verified downloads are reused. You can keep drafting.",
            false,
        );
    }

    pub(super) fn speech_edit_action(&self) -> Option<&'static str> {
        let request = self.setup.request.as_ref()?;
        if self.setup.speech_error.is_some() || self.setup.broker.is_none() {
            return None;
        }
        // The request tracks enabled edits, while saved choices are opt-outs.
        // An explicit launch override has no preference and stays fixed.
        if request.asr_edit_preference == Some(self.appearance.original_asr)
            || request.tts_edit_preference == Some(self.appearance.original_tts)
        {
            return Some("Apply speech changes");
        }
        self.setup.asr_fallback.then_some("Retry smaller model")
    }

    pub(super) fn can_retry_speech_setup(&self) -> bool {
        self.startup.is_none()
            && self.startup_request.is_none()
            && !self.speaking
            && !self.streaming_active
            && !self.listening
            && !self.dictation_requested
            && !self.transcription_active()
            && self.audio_import.is_none()
            && self.pending_voice_transcript.is_none()
            && !self
                .updates
                .as_ref()
                .is_some_and(super::updates::Updates::installing)
            && (self.setup.speech_error.is_some() || self.speech_edit_action().is_some())
            && self.setup.speech_cleanup_known()
            && self.setup.request.is_some()
            && self.setup.broker.is_some()
    }

    pub(super) fn retry_speech_setup(&mut self) {
        self.retry_speech_setup_with(crate::startup::Session::start_speech);
    }

    fn retry_speech_setup_with(
        &mut self,
        start: impl FnOnce(
            crate::startup::Request,
            PathBuf,
            Option<crate::speech::Session>,
        ) -> io::Result<crate::startup::Session>,
    ) {
        if !self.can_retry_speech_setup() {
            return;
        }
        let (Some(mut request), Some(broker)) =
            (self.setup.request.clone(), self.setup.broker.clone())
        else {
            return;
        };
        request.select_speech_edits(!self.appearance.original_asr, !self.appearance.original_tts);
        self.setup.request = Some(request.clone());
        // Neither an old capability event nor a new recording can race the
        // replacement. Text and the current conversation remain attached.
        self.speech_input = false;
        self.audio_file_input = false;
        self.speech_output = false;
        self.streaming_suppressed = true;
        self.speech_models = [None; 2];
        self.setup.asr_fallback = false;
        match start(request, broker, self.speech.take()) {
            Ok(session) => {
                self.startup = Some(session);
                self.setup.speech_error = None;
                self.alerts
                    .clear_dismissed(super::error_ui::AlertKind::SpeechSetup);
                self.speech_notice = false;
                self.speech_checked = false;
                "Preparing speech services… Text chat stays available."
                    .clone_into(&mut self.speech_status);
            }
            Err(error) => self.fail_speech_preparation(&error),
        }
    }

    fn preparation_card(&mut self, ui: &mut egui::Ui) -> egui::Response {
        egui::Frame::new()
            .fill(ui.visuals().faint_bg_color)
            .stroke(ui.visuals().widgets.noninteractive.bg_stroke)
            .corner_radius(12)
            .inner_margin(10)
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.spacing_mut().item_spacing = egui::vec2(8.0, 4.0);
                ui.horizontal(|ui| {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if let Some(startup) = &self.startup
                            && ui.add_enabled(!self.setup.pausing, egui::Button::new("Pause setup"))
                                .on_hover_text("Stop setup safely and keep partial downloads for later.")
                                .on_hover_cursor(egui::CursorIcon::PointingHand)
                                .clicked()
                        {
                            startup.cancel();
                            self.setup.pausing = true;
                        }
                        ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                            ui.add(super::controls::ThrottledSpinner::new().size(16.0));
                            ui.add(egui::Label::new(super::controls::strong_text(
                                ui,
                                preparation_title(
                                    self.setup.progress.as_ref(),
                                    self.setup.pausing,
                                ),
                                14.0,
                            )).wrap());
                        });
                    });
                });
                if self.setup.pausing {
                    ui.label("Stopping setup safely…");
                } else if let Some(progress) = &self.setup.progress {
                    ui.add(egui::Label::new(&progress.message).wrap());
                    if let Some((fraction, bytes)) = download_progress(progress) {
                        let label = ui.label(RichText::new(format!("{:.0}% · {bytes}", fraction * 100.0)).small());
                        ui.add(egui::ProgressBar::new(fraction).desired_height(6.0).animate(false))
                            .labelled_by(label.id)
                            .on_hover_text("Downloaded bytes for the current file. Verification follows the download.");
                    }
                } else {
                    ui.label("Checking runtime and local files…");
                }
                let details = match self.setup.progress.as_ref().and_then(|progress| progress.kind) {
                    Some(SetupKind::FirstRun) => "First-time model setup",
                    Some(SetupKind::Existing) => "Saved model found",
                    None => "Setup details",
                };
                egui::CollapsingHeader::new(details)
                    .id_salt("setup-preparation-details")
                    .show(ui, |ui| {
                    ui.label("You can keep drafting while Bonsai prepares.");
                    match self.setup.progress.as_ref().and_then(|progress| progress.kind) {
                        Some(SetupKind::FirstRun) => {
                            ui.label("This setup started without a saved model. Completed downloads are reused, and partial downloads resume where possible.");
                        }
                        Some(SetupKind::Existing) => {
                            ui.label("The selected model is already saved. Setup checks local files and downloads replacements only when needed.");
                        }
                        None => {}
                    }
                    ui.label("Pausing or closing Bonsai stops setup and retains partial downloads.");
                });
            })
            .response
    }

    pub(super) fn setup_controls(&mut self, ui: &mut egui::Ui) {
        let preparing =
            self.worker.is_none() && (self.startup_request.is_some() || self.startup.is_some());
        if preparing {
            let _ = self.preparation_card(ui);
            ui.add_space(8.0);
        }
    }

    pub(super) fn setup_error_actions(&mut self, ui: &mut egui::Ui) {
        if ui
            .add_enabled(self.can_retry_setup(), egui::Button::new("Retry setup"))
            .clicked()
        {
            self.retry_setup();
        }
    }

    fn speech_setup_retry_button(&mut self, ui: &mut egui::Ui, retry: bool) {
        if ui
            .add_enabled(retry, egui::Button::new("Retry speech setup"))
            .clicked()
        {
            self.retry_speech_setup();
        }
    }

    pub(super) fn speech_setup_current_error_actions(&mut self, ui: &mut egui::Ui) {
        let retry = self.can_retry_speech_setup();
        self.speech_setup_retry_button(ui, retry);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speech_edit_apply_releases_idle_services_and_preserves_chat() -> io::Result<()> {
        let (mut request, directory) = super::super::startup_tests::fixture_with_broker(false)?;
        request.asr_edit_preference = Some(true);
        request.tts_edit_preference = Some(true);
        let (commands, incoming) = std::sync::mpsc::channel();
        let (_events, events) = crate::client::event_channel();
        let (session, old_commands) = crate::speech::Session::fixture()?;
        let mut state = State::initial_state(commands, events, None, Some(session));
        state.preview = false;
        state.input = "Preserve my draft".into();
        state.model = ModelLifecycle::Generating;
        state.speech_checked = true;
        state.speech_input = true;
        state.audio_file_input = true;
        state.speech_output = true;
        state.setup.request = Some(request);
        state.setup.broker = Some(directory.join("broker.exe"));
        assert!(state.speech_edit_action().is_none());
        let q8 = Some("Qwen3-ASR-1.7B-Q8_0.gguf");
        assert!(
            state
                .setup
                .recognizer_label(q8)
                .is_some_and(|label| label.contains("unavailable"))
        );
        assert_eq!(state.speech_edit_action(), Some("Retry smaller model"));
        state.appearance.original_asr = true;
        assert_eq!(state.speech_edit_action(), Some("Apply speech changes"));
        state.speaking = true;
        assert!(!state.can_retry_speech_setup());
        state.speaking = false;
        state.dictation_requested = true;
        assert!(!state.can_retry_speech_setup());
        state.dictation_requested = false;
        assert!(state.can_retry_speech_setup());
        let (preparation, result) = crate::startup::Session::fixture();
        state.retry_speech_setup_with(|request, broker, previous| {
            assert_eq!(broker, directory.join("broker.exe"));
            assert_eq!(request.asr_edit_preference, Some(false));
            assert_eq!(request.tts_edit_preference, Some(true));
            let mut previous = previous.ok_or_else(|| io::Error::other("Missing old worker"))?;
            previous.shutdown()?;
            Ok(preparation)
        });
        assert!(matches!(
            old_commands.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Disconnected)
        ));
        assert!(state.startup.is_some() && state.speech.is_none());
        assert!(!state.speech_checked && !state.speech_output);
        assert!(!state.speech_input && !state.audio_file_input);
        assert!(!state.can_retry_speech_setup());
        assert!(
            state
                .setup
                .recognizer_label(q8)
                .is_some_and(|label| !label.contains("unavailable"))
        );
        result
            .send(Ok(crate::startup::Progress::Speech(Err(io::Error::other(
                "Synthetic setup failure",
            )))))
            .map_err(|_| io::Error::other("Missing preparation receiver"))?;
        state.poll_startup(&egui::Context::default());
        assert!(state.setup.speech_error.is_some() && state.can_retry_speech_setup());
        assert_eq!(state.model, ModelLifecycle::Generating);
        assert_eq!(state.input, "Preserve my draft");
        assert!(incoming.try_recv().is_err());
        std::fs::remove_dir_all(directory)
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Keep native setup phase transitions, layout bounds and pause behavior in one model-free fixture."
    )]
    fn setup_card_separates_downloads_from_local_preparation_and_fits_narrow_layouts() {
        use egui_kittest::{Harness, kittest::Queryable as _};
        struct Fixture {
            app: State,
            card: egui::Rect,
        }
        for width in [320.0, 480.0, 800.0] {
            let (commands, incoming) = std::sync::mpsc::channel();
            let (_events, events) = crate::client::event_channel();
            let mut app = State::create(commands, events, None, None);
            app.input = "Keep my draft".into();
            let (session, _outgoing) = crate::startup::Session::fixture();
            app.startup = Some(session);
            let mut harness = Harness::builder()
                .with_size([width, 480.0])
                .with_context_setup(super::super::configure)
                .build_ui_state(
                    |ui, fixture: &mut Fixture| {
                        fixture.card = fixture.app.preparation_card(ui).rect;
                    },
                    Fixture {
                        app,
                        card: egui::Rect::NOTHING,
                    },
                );
            assert!(harness.query_by_label("Preparing Bonsai").is_some());
            assert!(harness.query_by_label("First-time model setup").is_none());
            for (kind, activity, title, message, details, downloading) in [
                (
                    SetupKind::FirstRun,
                    SetupActivity::Downloading,
                    "Downloading Bonsai",
                    "Downloading the Bonsai model…",
                    "First-time model setup",
                    true,
                ),
                (
                    SetupKind::Existing,
                    SetupActivity::Verifying,
                    "Preparing Bonsai",
                    "Verifying the saved Bonsai model…",
                    "Saved model found",
                    false,
                ),
                (
                    SetupKind::Existing,
                    SetupActivity::Preparing,
                    "Preparing Bonsai",
                    "Unpacking the saved runtime…",
                    "Saved model found",
                    false,
                ),
                (
                    SetupKind::Existing,
                    SetupActivity::Ready,
                    "Starting Bonsai",
                    "Starting your local model…",
                    "Saved model found",
                    false,
                ),
            ] {
                let app = &mut harness.state_mut().app;
                app.setup.progress = Some(SetupStatus {
                    kind: Some(kind),
                    activity,
                    message: message.into(),
                    // Stale observations must never become a verification bar.
                    downloaded: Some(1024 * 1024 * 1024),
                    expected: Some(2 * 1024 * 1024 * 1024),
                });
                harness.run_steps(2);
                assert!(harness.query_by_label(title).is_some());
                assert!(harness.query_by_label(message).is_some());
                assert!(
                    harness
                        .query_by_role_and_label(egui::Role::DisclosureTriangle, details)
                        .is_some()
                );
                assert_eq!(
                    harness
                        .query_by_role_and_label(
                            egui::Role::ProgressIndicator,
                            "50% · 1.00 GiB / 2.00 GiB"
                        )
                        .is_some(),
                    downloading
                );
                let card = harness.state().card;
                assert!(
                    card.max.x <= width && card.height() < 164.0,
                    "Card bounds: {card:?}"
                );
                assert!(
                    card.contains_rect(
                        harness
                            .get_by_role_and_label(egui::Role::Button, "Pause setup")
                            .rect()
                    )
                );
                assert_eq!(harness.state().app.input, "Keep my draft");
                assert!(incoming.try_recv().is_err());
            }
            harness
                .get_by_role_and_label(egui::Role::Button, "Pause setup")
                .click();
            harness.run_steps(2);
            assert!(harness.state().app.setup.pausing);
            assert!(harness.query_by_label("Pausing setup").is_some());
            assert!(harness.query_by_label("Stopping setup safely…").is_some());
            assert!(
                harness
                    .query_by_role_and_label(
                        egui::Role::ProgressIndicator,
                        "50% · 1.00 GiB / 2.00 GiB"
                    )
                    .is_none()
            );
        }
    }

    #[test]
    fn setup_failure_advice_keeps_cleanup_unknowns_closed_and_pauses_resumable() {
        assert!(!cleanup_known(
            "Setup process cleanup could not be confirmed. download failed"
        ));
        assert!(
            failure_message(&io::Error::other(
                "Setup process cleanup could not be confirmed. disk"
            ))
            .contains("Close Bonsai")
        );
        assert!(
            failure_message(&io::Error::new(io::ErrorKind::Interrupted, "paused"))
                .contains("Retry setup")
        );
        assert!(failure_message(&io::Error::other("Not enough disk space")).contains("storage"));
        assert!(failure_message(&io::Error::other("Access is denied")).contains("permissions"));
        assert!(failure_message(&io::Error::other("Pinned download failed")).contains("internet"));
        assert!(failure_message(&io::Error::other("Bonsai model setup failed: Artifact storage could not be opened safely. Check the internet connection, free storage and folder permissions.")).contains("permissions"));
        assert!(failure_message(&io::Error::other("Pinned download failed (6): Could not resolve host; check free disk space and folder permissions")).contains("internet"));
        assert!(failure_message(&io::Error::other("Required Windows sandbox (PSEC 1.1) is unavailable because a Windows Update restart is pending. Restart Windows, then reopen Bonsai. No model files were downloaded.")).contains("pending restart"));
        assert!(failure_message(&io::Error::other("Required Windows sandbox (PSEC 1.1) is unavailable on this Windows build. Open Settings > Windows Update. No model files were downloaded.")).contains("Windows updates"));
        assert!(failure_message(&io::Error::other("The required native Windows sandbox rejected inherited service credentials in the parent environment.")).contains("service credentials"));
    }
}
