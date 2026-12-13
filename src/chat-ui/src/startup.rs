//! Cancellable native preparation while the existing chat window is available.
#![expect(
    clippy::redundant_pub_crate,
    reason = "Keep the private preparation worker visible only within the native application."
)]
use crate::tool_capture;
use bonsai_cpu_policy::chat_startup::{PreparedOutput, PreparedResponse};
use bonsai_windows_process::ToolProcessSpec;
use std::{
    collections::BTreeMap,
    ffi::OsString,
    fs, io,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

mod progress;
pub(crate) use progress::{Activity as SetupActivity, Kind as SetupKind, Status as SetupStatus};

const MAX_OUTPUT: u64 = 1024 * 1024;
const OUTPUT_EXCEEDED: &str = "Native startup output exceeded its bound.";
pub(crate) const CLEANUP_UNCONFIRMED: &str = "Setup process cleanup could not be confirmed.";

#[derive(Debug, thiserror::Error)]
#[error("{CLEANUP_UNCONFIRMED} Close Bonsai before trying again. {0}")]
struct UnconfirmedCleanup(#[source] io::Error);

fn unconfirmed_cleanup(error: io::Error) -> io::Error {
    io::Error::other(UnconfirmedCleanup(error))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Preparation {
    Combined,
    Staged,
}

#[derive(Clone)]
pub(crate) struct Request {
    executable: PathBuf,
    payload: PathBuf,
    working: PathBuf,
    pub(crate) data: PathBuf,
    pub(crate) markdown_image: Option<PathBuf>,
    pub(crate) canary_configured: bool,
    pub(crate) tts_configured: bool,
    preparation: Preparation,
    prepared_output: bool,
    pub(crate) portable_update: bool,
    pub(crate) vision_projector_cli_override: bool,
    pub(crate) vision_projector_override: Option<bonsai_cpu_policy::VisionProjector>,
    // None keeps the service under explicit launch or external ownership.
    pub(crate) asr_edit_preference: Option<bool>,
    pub(crate) tts_edit_preference: Option<bool>,
    explicit_asr_edit: bool,
}

#[derive(Default, serde::Deserialize)]
#[serde(rename_all = "PascalCase")]
struct RequestedStartup {
    #[serde(default)]
    broker_path: Option<PathBuf>,
    #[serde(default)]
    canary_key_file: Option<String>,
    #[serde(default)]
    tts_key_file: Option<String>,
    #[serde(default)]
    no_tts: bool,
    #[serde(default)]
    tts_quantization: Option<String>,
    #[serde(default)]
    no_tts_weight_edit: bool,
    #[serde(default)]
    tts_weight_edit: Option<bool>,
    #[serde(default)]
    asr_weight_edit: Option<bool>,
    #[serde(default)]
    no_asr_weight_edit: bool,
    #[serde(default)]
    no_speech_models: bool,
    #[serde(default)]
    speech_models_only: bool,
    #[serde(default)]
    preparation_stage: Option<String>,
    #[serde(default)]
    prepared_output: Option<PreparedOutput>,
    #[serde(default)]
    portable_executable: Option<PathBuf>,
    #[serde(default)]
    no_mmproj: bool,
    #[serde(default)]
    vision_projector: Option<bonsai_cpu_policy::VisionProjector>,
    #[serde(default)]
    nariq_variant: Option<bonsai_cpu_policy::NariqVariant>,
    #[serde(default)]
    placement: Option<String>,
}

impl Request {
    pub(crate) fn select_speech_edits(&mut self, asr: bool, tts: bool) {
        self.asr_edit_preference = self.asr_edit_preference.map(|_| asr);
        self.tts_edit_preference = self.tts_edit_preference.map(|_| tts);
    }

    pub(crate) fn expects_asr_edit(&self) -> bool {
        self.explicit_asr_edit || self.asr_edit_preference == Some(true)
    }

    pub(crate) fn update_tool(&self) -> &Path {
        &self.executable
    }

    pub(crate) fn update_handoff_path(&self) -> PathBuf {
        self.payload.with_extension("update.json")
    }

    pub(crate) fn parse(arguments: &[OsString]) -> io::Result<Self> {
        if arguments.len() != 6
            || arguments[0] != "--startup-tool"
            || arguments[2] != "--startup-request"
            || arguments[4] != "--startup-data-directory"
        {
            return Err(io::Error::other(
                "Use --startup-tool ABSOLUTE_EXE --startup-request ABSOLUTE_JSON --startup-data-directory ABSOLUTE_DIRECTORY.",
            ));
        }
        let executable = PathBuf::from(&arguments[1]);
        let request = PathBuf::from(&arguments[3]);
        for path in [&executable, &request] {
            bonsai_windows_credentials::validate_external_path(path)?;
            if !path.is_file() {
                return Err(io::Error::other(
                    "Native startup requires existing external tool and request files.",
                ));
            }
        }
        let payload = bounded_text(&request)?;
        let speech: RequestedStartup = serde_json::from_str(&payload).map_err(io::Error::other)?;
        if let Some(broker) = &speech.broker_path {
            bonsai_windows_credentials::validate_external_path(broker)?;
            if !broker.is_file() {
                return Err(io::Error::other(
                    "Native startup requires the configured headless broker image.",
                ));
            }
        }
        // New launchers advertise the stage contract in their serialized request.
        // An older maintenance executable can still build this UI from source;
        // retain its combined preparation protocol until it is rebuilt too.
        let preparation = if speech.preparation_stage.as_deref() == Some("all") {
            Preparation::Staged
        } else {
            Preparation::Combined
        };
        let portable_update = speech.portable_executable.as_deref() == Some(executable.as_path());
        let vision_projector_cli_override = speech.vision_projector.is_some()
            || speech.no_mmproj
            || speech.nariq_variant.is_some()
            || speech.placement.as_deref() == Some("vulkan");
        let has_canary_key = speech
            .canary_key_file
            .as_deref()
            .is_some_and(|value| !value.is_empty());
        let has_tts_key = speech
            .tts_key_file
            .as_deref()
            .is_some_and(|value| !value.is_empty());
        let canary_configured =
            !speech.speech_models_only && (!speech.no_speech_models || has_canary_key);
        let tts_configured = !speech.speech_models_only
            && ((!speech.no_speech_models && !speech.no_tts) || has_tts_key);
        let managed = preparation == Preparation::Staged && !speech.no_speech_models;
        let asr_edit_preference = (managed
            && canary_configured
            && !has_canary_key
            && speech.asr_weight_edit.is_none()
            && !speech.no_asr_weight_edit)
            .then_some(true);
        let tts_edit_preference = (managed
            && tts_configured
            && !has_tts_key
            && !speech.no_tts_weight_edit
            && speech.tts_weight_edit.is_none()
            && speech
                .tts_quantization
                .as_deref()
                .is_none_or(|q| q.eq_ignore_ascii_case("Q8_0")))
        .then_some(true);
        let working = request
            .parent()
            .ok_or_else(|| io::Error::other("Startup request needs an external parent directory."))?
            .to_owned();
        let data = PathBuf::from(&arguments[5]);
        bonsai_windows_credentials::validate_external_path(&data)?;
        Ok(Self {
            executable,
            payload: request,
            working,
            data,
            markdown_image: speech.broker_path,
            canary_configured,
            tts_configured,
            preparation,
            prepared_output: speech.prepared_output == Some(PreparedOutput::AdvertisedV1),
            portable_update,
            vision_projector_cli_override,
            vision_projector_override: None,
            asr_edit_preference,
            tts_edit_preference,
            explicit_asr_edit: managed && !has_canary_key && speech.asr_weight_edit == Some(true),
        })
    }
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "PascalCase", deny_unknown_fields)]
struct Prepared {
    arguments: Vec<String>,
}

fn bounded_text(path: &Path) -> io::Result<String> {
    crate::bounded_file::text(path, MAX_OUTPUT, OUTPUT_EXCEEDED)
}

fn configuration(output: &str) -> io::Result<crate::client::Config> {
    let prepared: Prepared = serde_json::from_str(output).map_err(io::Error::other)?;
    if prepared.arguments.len() > 64
        || prepared
            .arguments
            .iter()
            .any(|argument| argument.len() > 32768)
    {
        return Err(io::Error::other(
            "Native startup arguments exceeded their bound.",
        ));
    }
    crate::configuration(prepared.arguments.into_iter().map(OsString::from))
        .map_err(io::Error::other)
}

fn prepared_choice<T>(
    value: Option<String>,
    parse: impl FnOnce(&str) -> Option<T>,
) -> io::Result<Option<T>> {
    value
        .as_deref()
        .map(|text| {
            parse(text).ok_or_else(|| io::Error::other("Unrecognized native preparation option."))
        })
        .transpose()
}

fn prepared_configuration(output: &str) -> io::Result<crate::client::Config> {
    use crate::{canary, client, native_speech, tts};
    use bonsai_cpu_policy::{Bonsai25Variant, NariqVariant};

    let prepared: PreparedResponse = serde_json::from_str(output).map_err(io::Error::other)?;
    let prepared = prepared.configuration_v1;
    let canary = prepared.canary.map(|service| canary::Config {
        port: service.port,
        key_file: service.key_file,
        launch: service.owned.map(|owned| native_speech::Launch {
            executable: owned.executable,
            model: owned.model,
            codec: None,
            voice_model: None,
            quantization: None,
            no_weight_edit: false,
            threads: None,
            evidence: prepared.evidence.clone(),
        }),
    });
    let qwen_tts = prepared.tts.map(|service| tts::Config {
        port: service.port,
        key_file: service.key_file,
        launch: service.owned.map(|owned| native_speech::Launch {
            executable: owned.executable,
            model: owned.model,
            codec: Some(owned.codec),
            voice_model: Some(owned.voice_model),
            quantization: Some(owned.quantization),
            no_weight_edit: owned.no_weight_edit,
            threads: owned.threads,
            evidence: prepared.evidence.clone(),
        }),
    });
    let config = client::Config {
        broker: prepared.broker,
        data: prepared.data,
        evidence: prepared.evidence,
        frontend_port: prepared.frontend_port,
        backend_port: prepared.backend_port,
        require_broker_pipe: prepared.require_broker_pipe,
        daisyrose_lora: prepared.daisyrose_lora,
        no_daisyrose_lora: prepared.no_daisyrose_lora,
        extra_loras: prepared.extra_loras,
        compacted_ffn_plan: prepared.compacted_ffn_plan,
        ffn_compensation: prepared.ffn_compensation,
        residual_direction: prepared.residual_direction,
        no_residual_direction: prepared.no_residual_direction,
        no_mmproj: prepared.no_mmproj,
        vision_projector: prepared.vision_projector,
        bonsai25_variant: prepared.bonsai25_variant.map(|variant| match variant {
            Bonsai25Variant::Pq2 => client::Bonsai25Variant::Pq2,
            Bonsai25Variant::Ptq1 => client::Bonsai25Variant::Ptq1,
        }),
        nariq_variant: prepared.nariq_variant.map(|variant| match variant {
            NariqVariant::Bpw2_0 => client::NariqVariant::Bpw2_0,
            NariqVariant::Bpw2_5 => client::NariqVariant::Bpw2_5,
            NariqVariant::Bpw3_0 => client::NariqVariant::Bpw3_0,
        }),
        native_row_workers: prepared.native_row_workers,
        prompt_reuse: prepared_choice(prepared.prompt_reuse, client::PromptReuse::from_cli)?
            .unwrap_or_default(),
        prompt_reuse_checkpoints: prepared.prompt_reuse_checkpoints,
        prompt_reuse_checkpoint_bytes: prepared.prompt_reuse_checkpoint_bytes,
        kv_cache: prepared_choice(prepared.kv_cache, client::KvCache::from_cli)?,
        cpu_prefill_tokens: prepared.cpu_prefill_tokens,
        cpu_prefill_gdn: prepared_choice(
            prepared.cpu_prefill_gdn,
            client::CpuPrefillGdn::from_cli,
        )?,
        spec_type: prepared_choice(prepared.spec_type, client::SpeculationType::from_cli)?,
        draft_max: prepared.draft_max,
        cpu_family: prepared_choice(prepared.cpu_family, client::CpuFamily::from_cli)?,
        placement: prepared_choice(prepared.placement, client::Placement::from_cli)?,
        hexagon_poll_ms: prepared.hexagon_poll_ms,
        canary,
        qwen_tts,
    };
    crate::finalize_configuration(config, false, false).map_err(io::Error::other)
}

fn prepare_stage_payload(
    request: &Request,
    stage: &str,
    broker: Option<&Path>,
) -> io::Result<serde_json::Value> {
    let mut payload: serde_json::Value =
        serde_json::from_str(&bounded_text(&request.payload)?).map_err(io::Error::other)?;
    let object = payload
        .as_object_mut()
        .ok_or_else(|| io::Error::other("Native startup requires an object."))?;
    object.insert(
        "WorkingDirectory".into(),
        serde_json::json!(request.working),
    );
    if stage != "all" {
        object.insert("PreparationStage".into(), stage.into());
    }
    if let Some(broker) = broker {
        object.insert("BrokerPath".into(), serde_json::json!(broker));
    }
    if stage != "model" {
        if request.asr_edit_preference == Some(false) {
            object.insert("NoAsrWeightEdit".into(), true.into());
        }
        if request.tts_edit_preference == Some(false) {
            object.insert("NoTtsWeightEdit".into(), true.into());
        }
    }
    if !request.vision_projector_cli_override
        && let Some(projector) = request.vision_projector_override
    {
        object.insert(
            "VisionProjector".into(),
            serde_json::to_value(projector).map_err(io::Error::other)?,
        );
    }
    if request.prepared_output {
        object.insert(
            "PreparedOutput".into(),
            serde_json::to_value(PreparedOutput::SelectedV1).map_err(io::Error::other)?,
        );
    }
    Ok(payload)
}

fn execute(
    request: &Request,
    stage: &str,
    broker: Option<&Path>,
    cancelled: &AtomicBool,
    progress: &progress::Shared,
) -> io::Result<crate::client::Config> {
    let payload = prepare_stage_payload(request, stage, broker)?;
    let path = request.working.join(format!("chat-prepare-{stage}.json"));
    bonsai_windows_credentials::validate_external_path(&path)?;
    let file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)?;
    serde_json::to_writer(file, &payload).map_err(io::Error::other)?;
    let stdout = request.working.join(format!("chat-prepare-{stage}.stdout"));
    let stderr = request.working.join(format!("chat-prepare-{stage}.stderr"));
    let arguments = vec![
        "chat-prepare".into(),
        "--request".into(),
        path.clone().into_os_string(),
    ];
    let output = capture(
        &ToolProcessSpec {
            executable: request.executable.clone(),
            arguments,
            working_directory: request.working.clone(),
            stdout,
            stderr,
            environment: BTreeMap::new(),
        },
        cancelled,
        // Each download/build retains its existing deadline. In particular,
        // cold multi-gigabyte speech provisioning can legitimately exceed an
        // hour overall; only cancellation bounds the aggregate operation.
        Duration::ZERO,
        stage == "speech",
        Some((request, progress)),
    );
    let output = finish_request(&path, output)?;
    let config = if request.prepared_output {
        prepared_configuration(&output)?
    } else {
        configuration(&output)?
    };
    if config.data != request.data {
        return Err(io::Error::other(
            "Native preparation returned a different data directory.",
        ));
    }
    Ok(config)
}

fn finish_request(path: &Path, output: io::Result<String>) -> io::Result<String> {
    // Keep the stage request available to any child whose exit is unknown.
    // After confirmed teardown only the original request is a replay input.
    let cleanup = if output.as_ref().is_err_and(|error| {
        error
            .get_ref()
            .is_some_and(|source| source.is::<UnconfirmedCleanup>())
    }) {
        Ok(())
    } else {
        fs::remove_file(path)
    };
    let output = output?;
    cleanup?;
    Ok(output)
}

fn capture(
    spec: &ToolProcessSpec,
    cancelled: &AtomicBool,
    deadline: Duration,
    background: bool,
    progress: Option<(&Request, &progress::Shared)>,
) -> io::Result<String> {
    const POLL: Duration = Duration::from_millis(20);
    let cancellation =
        || io::Error::new(io::ErrorKind::Interrupted, "Native startup was cancelled.");
    let timed_out = || io::Error::new(io::ErrorKind::TimedOut, "Native startup timed out.");
    // Speech setup can compile native libraries while Bonsai verifies/loads.
    // Lower its complete owned Job's CPU priority so compiler descendants also
    // yield to model startup and text requests on smaller Snapdragon systems.
    let child =
        tool_capture::start(spec, background, cancelled, cancellation).map_err(|error| {
            if bonsai_windows_process::process_start_cleanup_unconfirmed(&error) {
                unconfirmed_cleanup(error)
            } else {
                error
            }
        })?;
    let started = Instant::now();
    let mut observed = Instant::now();
    let outcome = tool_capture::poll(
        &child,
        cancelled,
        cancellation,
        || {
            tool_capture::check_output(spec, MAX_OUTPUT, OUTPUT_EXCEEDED)?;
            if deadline.is_zero() {
                Ok(POLL)
            } else {
                Ok(POLL.min(tool_capture::remaining(started, deadline, timed_out)?))
            }
        },
        || {
            if observed.elapsed() >= Duration::from_millis(250) {
                if let Some((request, progress)) = progress {
                    progress.observe(&request.working, &request.data);
                }
                observed = Instant::now();
            }
            if !deadline.is_zero() && started.elapsed() >= deadline {
                return Err(timed_out());
            }
            Ok(())
        },
    );
    let status = finish_capture(outcome, || child.stop(Duration::from_secs(10)))?;
    if status != 0 {
        return Err(preparation_failure(
            status,
            bounded_text(&spec.stderr),
            &spec.working_directory,
        ));
    }
    bounded_text(&spec.stdout)
}

fn finish_capture(
    outcome: io::Result<u32>,
    stop: impl FnOnce() -> io::Result<()>,
) -> io::Result<u32> {
    // Every ordinary return reaches this one explicit cleanup attempt. Tool
    // ownership still closes the kill-on-close Job during unwinding; a Drop
    // wrapper must not grant another timeout after this allowance was spent.
    stop().map_err(unconfirmed_cleanup)?;
    outcome
}

fn preparation_failure(
    status: u32,
    diagnostic: io::Result<String>,
    working_directory: &Path,
) -> io::Error {
    // Diagnostic intake must never erase the observed process exit. In
    // particular, Windows loader failures may produce no stderr at all.
    // Stdout contains the preparation protocol, including credential paths;
    // it is deliberately not used as a fallback diagnostic.
    let detail = match diagnostic {
        Ok(text) if !text.trim().is_empty() => text.trim().to_owned(),
        Ok(_) => "The preparation process wrote no standard-error diagnostics.".to_owned(),
        Err(error) => format!(
            "The preparation diagnostics could not be read ({:?}).",
            error.kind()
        ),
    };
    io::Error::other(format!(
        "Setup could not finish (process exited {status}, 0x{status:08X}). {detail} Diagnostics: {}",
        working_directory.display()
    ))
}

pub(crate) struct Session {
    incoming: Receiver<io::Result<Progress>>,
    cancelled: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
    progress: progress::Shared,
}

pub(crate) enum Progress {
    Model {
        config: crate::client::Config,
        speech_pending: bool,
    },
    Speech(io::Result<crate::client::Config>),
}

fn prepare_stages(
    request: &Request,
    outgoing: &mpsc::SyncSender<io::Result<Progress>>,
    cancelled: &AtomicBool,
    mut prepare: impl FnMut(&str, Option<&Path>) -> io::Result<crate::client::Config>,
) {
    let staged = request.preparation == Preparation::Staged;
    let config = match prepare(if staged { "model" } else { "all" }, None) {
        Ok(config) => config,
        Err(error) => {
            let _sent = outgoing.send(Err(error));
            return;
        }
    };
    if cancelled.load(Ordering::Acquire) {
        let _sent = outgoing.send(Err(io::Error::new(
            io::ErrorKind::Interrupted,
            "Native startup was cancelled.",
        )));
        return;
    }
    let broker = config.broker.clone();
    let speech_pending = staged && (request.canary_configured || request.tts_configured);
    if outgoing
        .send(Ok(Progress::Model {
            config,
            speech_pending,
        }))
        .is_err()
        || !speech_pending
    {
        return;
    }
    if cancelled.load(Ordering::Acquire) {
        let _sent = outgoing.send(Ok(Progress::Speech(Err(io::Error::new(
            io::ErrorKind::Interrupted,
            "Native startup was cancelled.",
        )))));
        return;
    }
    let _sent = outgoing.send(Ok(Progress::Speech(prepare("speech", Some(&broker)))));
}

impl Session {
    #[cfg(test)]
    pub(crate) fn fixture() -> (Self, mpsc::SyncSender<io::Result<Progress>>) {
        let (outgoing, incoming) = mpsc::sync_channel(2);
        (
            Self {
                incoming,
                cancelled: Arc::new(AtomicBool::new(false)),
                worker: None,
                progress: progress::Shared::default(),
            },
            outgoing,
        )
    }

    pub(crate) fn start(request: Request) -> io::Result<Self> {
        Self::start_mode(request, None, None)
    }

    pub(crate) fn start_speech(
        request: Request,
        broker: PathBuf,
        previous: Option<crate::speech::Session>,
    ) -> io::Result<Self> {
        Self::start_mode(request, Some(broker), previous)
    }

    fn create_unique_working_dir(
        base: &Path,
        nonce: u128,
        sequence: &std::sync::atomic::AtomicU64,
    ) -> io::Result<PathBuf> {
        let mut attempts = 0_usize;
        loop {
            let seq = sequence.fetch_add(1, Ordering::Relaxed);
            let candidate = base.join(format!("setup-{}-{nonce}-{seq}", std::process::id()));
            bonsai_windows_credentials::validate_external_path(&candidate)?;
            match fs::create_dir(&candidate) {
                Ok(()) => return Ok(candidate),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists && attempts < 3 => {
                    attempts += 1;
                }
                Err(error) => return Err(error),
            }
        }
    }

    fn start_mode(
        mut request: Request,
        broker: Option<PathBuf>,
        previous: Option<crate::speech::Session>,
    ) -> io::Result<Self> {
        // Exactly two results can be produced. Neither send can block teardown
        // when the window closes before consuming the model handoff.
        let (outgoing, incoming) = mpsc::sync_channel(2);
        let cancelled = Arc::new(AtomicBool::new(false));
        let cancellation = Arc::clone(&cancelled);
        let progress = progress::Shared::default();
        let observation = progress.clone();
        let worker = thread::Builder::new()
            .name("bonsai-chat-prepare".into())
            .spawn(move || {
                // Warm services can hold model and credential handles. Release
                // these on the preparation worker before attempting a repair.
                if let Some(mut previous) = previous
                    && let Err(error) = previous.shutdown()
                {
                    let _sent =
                        outgoing.send(Ok(Progress::Speech(Err(unconfirmed_cleanup(error)))));
                    return;
                }
                let attempt = (|| {
                    static STARTUP_SEQUENCE: std::sync::atomic::AtomicU64 =
                        std::sync::atomic::AtomicU64::new(0);
                    let nonce = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_nanos();
                    request.working = Self::create_unique_working_dir(
                        &request.working,
                        nonce,
                        &STARTUP_SEQUENCE,
                    )?;
                    Ok(())
                })();
                if let Err(error) = attempt {
                    let _sent = outgoing.send(Err(error));
                    return;
                }
                if let Some(broker) = broker {
                    let result = execute(
                        &request,
                        "speech",
                        Some(&broker),
                        &cancellation,
                        &observation,
                    );
                    let _sent = outgoing.send(Ok(Progress::Speech(result)));
                    return;
                }
                prepare_stages(&request, &outgoing, &cancellation, |stage, broker| {
                    execute(&request, stage, broker, &cancellation, &observation)
                });
            })?;
        Ok(Self {
            incoming,
            cancelled,
            worker: Some(worker),
            progress,
        })
    }

    pub(crate) fn progress(&self) -> Option<SetupStatus> {
        self.progress.latest()
    }

    pub(crate) fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub(crate) fn poll(&self) -> Option<io::Result<Progress>> {
        match self.incoming.try_recv() {
            Ok(result) => Some(result),
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => Some(Err(unconfirmed_cleanup(
                io::Error::other("The preparation worker stopped unexpectedly."),
            ))),
        }
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            let _joined = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preparation_cleanup_failure_is_terminal_after_one_stop_attempt() {
        for outcome in [Ok(0), Ok(7), Err(io::ErrorKind::Interrupted)] {
            let mut stops = 0;
            let result = finish_capture(outcome.map_err(io::Error::from), || {
                stops += 1;
                Err(io::Error::from(io::ErrorKind::TimedOut))
            });
            assert_eq!(stops, 1);
            assert!(result.is_err_and(|error| error.to_string().contains(
                "Setup process cleanup could not be confirmed. Close Bonsai before trying again."
            )));
        }
        let mut stops = 0;
        let result = finish_capture(Err(io::Error::from(io::ErrorKind::Interrupted)), || {
            stops += 1;
            Ok(())
        });
        assert_eq!(stops, 1);
        assert!(result.is_err_and(|error| error.kind() == io::ErrorKind::Interrupted));
    }

    #[test]
    fn preparation_failure_preserves_unsigned_exit_with_empty_or_unreadable_stderr() {
        let directory = Path::new("C:\\startup-diagnostics");
        for diagnostic in [
            Ok(String::new()),
            Ok(" \r\n\t ".to_owned()),
            Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "private diagnostic read detail",
            )),
            Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "private diagnostic read detail",
            )),
        ] {
            let readable = diagnostic.is_ok();
            let error = preparation_failure(0xC000_0142, diagnostic, directory);
            let message = error.to_string();
            assert!(message.contains("process exited 3221225794, 0xC0000142"));
            assert!(message.contains("Diagnostics: C:\\startup-diagnostics"));
            assert!(!message.contains("private diagnostic read detail"));
            if readable {
                assert!(message.contains("wrote no standard-error diagnostics"));
            } else {
                assert!(message.contains("diagnostics could not be read"));
            }
        }
        let error = preparation_failure(7, Ok("\r\nSynthetic failure\r\n".into()), directory);
        assert_eq!(
            error.to_string(),
            "Setup could not finish (process exited 7, 0x00000007). Synthetic failure Diagnostics: C:\\startup-diagnostics"
        );
    }

    #[test]
    fn unexpected_setup_worker_exit_requires_close_before_retry() -> io::Result<()> {
        let (session, outgoing) = Session::fixture();
        drop(outgoing);
        let error = session
            .poll()
            .ok_or_else(|| io::Error::other("Missing worker failure"))?
            .err()
            .ok_or_else(|| io::Error::other("Unexpected setup success"))?;
        assert!(
            error
                .to_string()
                .contains("Setup process cleanup could not be confirmed.")
        );
        Ok(())
    }

    fn model_config() -> crate::client::Config {
        let data = std::env::temp_dir();
        crate::client::Config {
            broker: data.join("broker.exe"),
            data: data.clone(),
            evidence: data,
            frontend_port: 5173,
            backend_port: 8081,
            require_broker_pipe: false,
            daisyrose_lora: None,
            no_daisyrose_lora: false,
            extra_loras: Vec::new(),
            compacted_ffn_plan: None,
            ffn_compensation: None,
            residual_direction: None,
            no_residual_direction: false,
            no_mmproj: false,
            vision_projector: None,
            bonsai25_variant: None,
            nariq_variant: None,
            native_row_workers: 4,
            prompt_reuse: crate::client::PromptReuse::Disabled,
            prompt_reuse_checkpoints: None,
            prompt_reuse_checkpoint_bytes: None,
            kv_cache: None,
            cpu_prefill_tokens: None,
            cpu_prefill_gdn: None,
            spec_type: None,
            draft_max: None,
            cpu_family: None,
            placement: None,
            hexagon_poll_ms: None,
            canary: None,
            qwen_tts: None,
        }
    }

    #[test]
    fn model_handoff_precedes_speech_completion_and_keeps_speech_failure_separate() -> io::Result<()>
    {
        let config = model_config();
        let broker = config.broker.clone();
        let request = Request {
            executable: config.data.join("tool.exe"),
            payload: config.data.join("request.json"),
            working: config.data.clone(),
            data: config.data.clone(),
            markdown_image: None,
            canary_configured: true,
            tts_configured: true,
            preparation: Preparation::Staged,
            prepared_output: false,
            portable_update: false,
            vision_projector_cli_override: false,
            vision_projector_override: None,
            asr_edit_preference: Some(true),
            tts_edit_preference: Some(true),
            explicit_asr_edit: false,
        };
        let (outgoing, incoming) = mpsc::sync_channel(2);
        let (release, gate) = mpsc::channel();
        let worker = thread::spawn(move || {
            prepare_stages(
                &request,
                &outgoing,
                &AtomicBool::new(false),
                |stage, path| {
                    if stage == "model" {
                        assert!(path.is_none());
                        return Ok(config.clone());
                    }
                    assert_eq!(stage, "speech");
                    assert_eq!(path, Some(broker.as_path()));
                    gate.recv_timeout(Duration::from_secs(2))
                        .map_err(io::Error::other)?;
                    Err(io::Error::other("Synthetic speech failure"))
                },
            );
        });
        assert!(matches!(
            incoming.recv_timeout(Duration::from_secs(2)),
            Ok(Ok(Progress::Model {
                speech_pending: true,
                ..
            }))
        ));
        assert!(incoming.try_recv().is_err());
        release.send(()).map_err(io::Error::other)?;
        assert!(matches!(
            incoming.recv_timeout(Duration::from_secs(2)),
            Ok(Ok(Progress::Speech(Err(error)))) if error.to_string() == "Synthetic speech failure"
        ));
        worker
            .join()
            .map_err(|_| io::Error::other("Preparation fixture panicked"))?;
        Ok(())
    }

    #[test]
    fn staged_preparation_finishes_with_both_results_unread_and_skips_cancelled_speech() {
        let config = model_config();
        let mut request = Request {
            executable: config.data.join("tool.exe"),
            payload: config.data.join("request.json"),
            working: config.data.clone(),
            data: config.data.clone(),
            markdown_image: None,
            canary_configured: true,
            tts_configured: true,
            preparation: Preparation::Staged,
            prepared_output: false,
            portable_update: false,
            vision_projector_cli_override: false,
            vision_projector_override: None,
            asr_edit_preference: Some(true),
            tts_edit_preference: Some(true),
            explicit_asr_edit: false,
        };
        for (cancelled, staged, speech) in [
            (false, true, true),
            (true, true, true),
            (false, false, true),
            (false, true, false),
        ] {
            request.preparation = if staged {
                Preparation::Staged
            } else {
                Preparation::Combined
            };
            request.canary_configured = speech;
            request.tts_configured = speech;
            let (outgoing, incoming) = mpsc::sync_channel(2);
            let mut stages = Vec::new();
            prepare_stages(
                &request,
                &outgoing,
                &AtomicBool::new(cancelled),
                |stage, _| {
                    stages.push(stage.to_owned());
                    Ok(config.clone())
                },
            );
            let prepares_speech = !cancelled && staged && speech;
            assert_eq!(stages.len(), if prepares_speech { 2 } else { 1 });
            assert_eq!(stages[0], if staged { "model" } else { "all" });
            let first = incoming.try_recv();
            if cancelled {
                assert!(
                    matches!(first, Ok(Err(error)) if error.kind() == io::ErrorKind::Interrupted)
                );
            } else {
                assert!(matches!(first, Ok(Ok(Progress::Model { .. }))));
            }
            assert_eq!(incoming.try_recv().is_ok(), prepares_speech);
        }
    }

    #[test]
    fn prepared_configuration_rejects_unknown_fields_and_unbounded_arguments() {
        assert!(configuration(r#"{"Arguments":[],"Extra":true}"#).is_err());
        assert!(
            configuration(&serde_json::json!({"Arguments": vec!["x";65]}).to_string()).is_err()
        );
        assert!(
            configuration(&serde_json::json!({"Arguments":["x".repeat(32769)]}).to_string())
                .is_err()
        );
    }

    fn scratch(name: &str) -> io::Result<PathBuf> {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let directory = std::env::temp_dir().join(format!(
            "Bonsai-Startup-{name}-{}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_err(io::Error::other)?
                .as_nanos()
        ));
        fs::create_dir(&directory)?;
        Ok(directory)
    }

    #[test]
    fn stage_request_remains_available_only_when_setup_cleanup_is_unconfirmed() -> io::Result<()> {
        let directory = scratch("request-cleanup")?;
        let path = directory.join("chat-prepare-speech.json");
        fs::write(&path, b"stage request")?;
        let error = unconfirmed_cleanup(io::Error::other("Fixture worker"));
        assert!(
            finish_request(&path, Err(error))
                .is_err_and(|error| error.to_string().contains(CLEANUP_UNCONFIRMED))
        );
        assert_eq!(fs::read(&path)?, b"stage request");

        let error = io::Error::new(io::ErrorKind::Interrupted, "Fixture cancellation");
        assert!(
            finish_request(&path, Err(error))
                .is_err_and(|error| error.kind() == io::ErrorKind::Interrupted)
        );
        assert!(!path.try_exists()?);

        fs::write(&path, b"stage request")?;
        assert_eq!(
            finish_request(&path, Ok("stage reply".into()))?,
            "stage reply"
        );
        assert!(!path.try_exists()?);
        fs::remove_dir(directory)
    }

    #[test]
    fn packaged_preparation_shares_runtime_admission_and_rejects_unknown_fields() -> io::Result<()>
    {
        let directory = scratch("typed")?;
        let broker = directory.join("bonsai-broker.exe");
        let key = directory.join("canary.key");
        fs::write(&broker, [])?;
        fs::write(&key, [])?;
        let mut value = serde_json::json!({
            "ConfigurationV1": {
                "Broker": broker,
                "Data": directory,
                "Evidence": directory,
                "FrontendPort": 5173,
                "BackendPort": 8081,
                "RequireBrokerPipe": true,
                "NoDaisyroseLora": true,
                "NoResidualDirection": true,
                "NoMmproj": false,
                "Bonsai25Variant": "ptq1",
                "NativeRowWorkers": 8,
                "PromptReuse": "latest",
                "PromptReuseCheckpoints": 2,
                "KvCache": "f16",
                "CpuPrefillTokens": 16,
                "CpuPrefillGdn": "wy-f32",
                "CpuFamily": "x2",
                "Placement": "composite",
                "HexagonPollMs": 250,
                "Canary": {"Port": 8766, "KeyFile": key}
            }
        });
        let typed = prepared_configuration(&value.to_string())?;
        assert_eq!(typed.broker, broker);
        assert_eq!(typed.data, directory);
        assert_eq!(
            typed.bonsai25_variant,
            Some(crate::client::Bonsai25Variant::Ptq1)
        );
        assert_eq!(typed.prompt_reuse_checkpoints, Some(2));
        assert_eq!(
            typed.cpu_prefill_gdn,
            Some(crate::client::CpuPrefillGdn::WyF32)
        );
        assert_eq!(typed.cpu_family, Some(crate::client::CpuFamily::X2));
        assert_eq!(typed.hexagon_poll_ms, Some(250));
        assert!(typed.canary.is_some_and(|service| service.launch.is_none()));
        assert!(configuration(&value.to_string()).is_err());
        let mut candidate = value.clone();
        candidate["ConfigurationV1"]["CpuPrefillGdn"] = serde_json::json!("wy_f32");
        assert!(
            prepared_configuration(&candidate.to_string())
                .is_err_and(|error| error.to_string() == "Unrecognized native preparation option.")
        );
        for (field, invalid) in [
            ("NativeRowWorkers", serde_json::json!(3)),
            ("PromptReuse", serde_json::json!("disabled")),
            ("CpuPrefillTokens", serde_json::json!(7)),
            ("HexagonPollMs", serde_json::json!(501)),
            ("BackendPort", serde_json::json!(5173)),
            ("Extra", serde_json::json!(true)),
        ] {
            let mut candidate = value.clone();
            candidate["ConfigurationV1"][field] = invalid;
            assert!(
                prepared_configuration(&candidate.to_string()).is_err(),
                "{field}"
            );
        }
        value["ConfigurationV1"]["Canary"]["KeyFile"] = serde_json::json!("missing.key");
        assert!(prepared_configuration(&value.to_string()).is_err());
        fs::remove_dir_all(directory)
    }

    #[test]
    fn prepared_configuration_maps_and_validates_vision_projector() -> io::Result<()> {
        let directory = scratch("vision-projector")?;
        let broker = directory.join("bonsai-broker.exe");
        fs::write(&broker, [])?;
        let base = serde_json::json!({
            "ConfigurationV1": {
                "Broker": broker,
                "Data": directory,
                "Evidence": directory,
                "FrontendPort": 5173,
                "BackendPort": 8081,
                "RequireBrokerPipe": true,
                "NoDaisyroseLora": true,
                "NoResidualDirection": true,
                "NoMmproj": false,
                "NativeRowWorkers": 4
            }
        });

        let omitted = prepared_configuration(&base.to_string())?;
        assert_eq!(omitted.vision_projector, None);

        let mut zwz2 = base.clone();
        zwz2["ConfigurationV1"]["VisionProjector"] = serde_json::json!("zwz2");
        let parsed_zwz2 = prepared_configuration(&zwz2.to_string())?;
        assert_eq!(
            parsed_zwz2.vision_projector,
            Some(bonsai_cpu_policy::VisionProjector::Zwz2)
        );

        let mut bonsai = base.clone();
        bonsai["ConfigurationV1"]["VisionProjector"] = serde_json::json!("bonsai");
        let parsed_bonsai = prepared_configuration(&bonsai.to_string())?;
        assert_eq!(
            parsed_bonsai.vision_projector,
            Some(bonsai_cpu_policy::VisionProjector::Bonsai)
        );

        for projector in ["zwz2", "bonsai"] {
            let mut conflict = base.clone();
            conflict["ConfigurationV1"]["NoMmproj"] = serde_json::json!(true);
            conflict["ConfigurationV1"]["VisionProjector"] = serde_json::json!(projector);
            assert!(
                prepared_configuration(&conflict.to_string()).is_err(),
                "{projector}"
            );
            conflict["ConfigurationV1"]["NoMmproj"] = serde_json::json!(false);
            conflict["ConfigurationV1"]["Placement"] = serde_json::json!("vulkan");
            assert!(prepared_configuration(&conflict.to_string()).is_err());
        }

        let mut invalid = base;
        invalid["ConfigurationV1"]["VisionProjector"] = serde_json::json!("other");
        assert!(prepared_configuration(&invalid.to_string()).is_err());

        fs::remove_dir_all(directory)
    }

    const NATIVE_PROBE: &str = "startup::tests::native_startup_probe";

    fn spec(directory: &Path, mode: &str) -> io::Result<ToolProcessSpec> {
        Ok(ToolProcessSpec {
            executable: std::env::current_exe()?,
            arguments: ["--exact", NATIVE_PROBE, "--ignored", "--nocapture"]
                .into_iter()
                .map(OsString::from)
                .collect(),
            working_directory: directory.into(),
            stdout: directory.join("prepare.stdout"),
            stderr: directory.join("prepare.stderr"),
            environment: BTreeMap::from([("BONSAI_STARTUP_PROBE".into(), mode.into())]),
        })
    }

    #[test]
    #[ignore = "Replayed only inside a native owned startup process."]
    #[expect(
        clippy::exit,
        reason = "The synthetic child must expose an exact nonzero process exit without libtest writing stderr."
    )]
    fn native_startup_probe() -> io::Result<()> {
        use std::{
            io::Write as _,
            os::windows::process::CommandExt as _,
            process::{Command, Stdio},
        };
        use windows::Win32::System::Threading::CREATE_NO_WINDOW;

        let directory = std::env::current_dir()?;
        match std::env::var("BONSAI_STARTUP_PROBE").as_deref() {
            Ok("failure") => {
                io::stderr().lock().write_all(b"Synthetic failure\n")?;
                std::process::exit(7);
            }
            Ok("empty-failure") => std::process::exit(7),
            Ok("bound") => {
                let mut output = io::stdout().lock();
                output.write_all(&vec![b'x'; 1_048_577])?;
                output.flush()?;
            }
            Ok("tree") => {
                let mut child = Command::new(std::env::current_exe()?)
                    .args(["--exact", NATIVE_PROBE, "--ignored", "--nocapture"])
                    .env("BONSAI_STARTUP_PROBE", "leaf")
                    .current_dir(&directory)
                    .stdin(Stdio::null())
                    .stdout(Stdio::inherit())
                    .stderr(Stdio::inherit())
                    .creation_flags(CREATE_NO_WINDOW.0)
                    .spawn()?;
                let status = child.wait()?;
                return Err(io::Error::other(format!(
                    "Synthetic startup descendant exited unexpectedly: {status}"
                )));
            }
            Ok("leaf") => {
                let marker = directory.join("descendant.txt");
                let partial = marker.with_extension("partial");
                fs::write(
                    &partial,
                    format!(
                        "{}\n{}",
                        std::process::id(),
                        bonsai_windows_process::process_creation_file_time(std::process::id())?
                    ),
                )?;
                fs::rename(partial, marker)?;
            }
            _ => return Err(io::Error::other("Missing synthetic startup probe mode.")),
        }
        thread::sleep(Duration::from_secs(60));
        Err(io::Error::other(
            "Synthetic startup probe outlived its owner deadline.",
        ))
    }

    #[test]
    fn cancelled_startup_stops_native_descendants_before_returning() -> io::Result<()> {
        let directory = scratch("Cancel")?;
        let marker = directory.join("descendant.txt");
        let spec = spec(&directory, "tree")?;
        let cancelled = Arc::new(AtomicBool::new(false));
        let cancellation = Arc::clone(&cancelled);
        let worker = thread::spawn(move || {
            capture(&spec, &cancellation, Duration::from_secs(30), false, None)
        });
        let descendant = (|| {
            let started = Instant::now();
            while !marker.is_file()
                && !worker.is_finished()
                && started.elapsed() < Duration::from_secs(20)
            {
                let elapsed = started.elapsed();
                let step = if elapsed < Duration::from_millis(25) {
                    Duration::from_millis(1)
                } else if elapsed < Duration::from_millis(250) {
                    Duration::from_millis(5)
                } else {
                    Duration::from_millis(10)
                };
                thread::sleep(step);
            }
            if !marker.is_file() {
                return Err(io::Error::other(
                    "Synthetic startup descendant did not start.",
                ));
            }
            let identity = fs::read_to_string(&marker)?;
            let (id, creation) = identity
                .split_once('\n')
                .ok_or_else(|| io::Error::other("Incomplete descendant identity."))?;
            bonsai_windows_process::ParentProcess::open(
                id.trim().parse().map_err(io::Error::other)?,
                creation.trim().parse().map_err(io::Error::other)?,
            )
        })();
        // Join even if fixture setup or identity parsing fails: a failing
        // control must not leave its synthetic owner/descendant running.
        cancelled.store(true, Ordering::Release);
        let result = worker
            .join()
            .map_err(|_| io::Error::other("Synthetic startup worker panicked."))?;
        let child = descendant.map_err(|error| {
            io::Error::other(format!(
                "{error} Capture result: {result:?}; stdout: {:?}; stderr: {:?}",
                bounded_text(&directory.join("prepare.stdout")),
                bounded_text(&directory.join("prepare.stderr"))
            ))
        })?;
        assert!(
            result
                .as_ref()
                .is_err_and(|error| error.kind() == io::ErrorKind::Interrupted),
            "Unexpected startup cancellation result: {result:?}"
        );
        assert!(
            child.ensure_alive().is_err(),
            "Startup descendant survived cancellation."
        );
        drop(child);
        fs::remove_dir_all(&directory)?;
        Ok(())
    }

    #[test]
    fn native_startup_bounds_output_and_reports_preparation_failure() -> io::Result<()> {
        let cases = [
            ("Failure", "failure", "Synthetic failure"),
            (
                "Empty",
                "empty-failure",
                "wrote no standard-error diagnostics",
            ),
            ("Bound", "bound", "exceeded its bound"),
        ];
        thread::scope(|scope| -> io::Result<()> {
            let handles: Vec<_> = cases
                .into_iter()
                .map(|(name, mode, expected)| {
                    scope.spawn(move || -> io::Result<()> {
                        let directory = scratch(name)?;
                        let result = capture(
                            &spec(&directory, mode)?,
                            &AtomicBool::new(false),
                            Duration::from_secs(30),
                            false,
                            None,
                        );
                        let error = result.err().ok_or_else(|| {
                            io::Error::other("Synthetic startup unexpectedly succeeded.")
                        })?;
                        let message = error.to_string();
                        assert!(message.contains(expected), "{name}: {message}");
                        if mode != "bound" {
                            assert!(message.contains("process exited 7, 0x00000007"));
                        }
                        fs::remove_dir_all(&directory)?;
                        Ok(())
                    })
                })
                .collect();
            for handle in handles {
                handle
                    .join()
                    .map_err(|_| io::Error::other("startup worker panicked"))??;
            }
            Ok(())
        })
    }

    #[test]
    fn create_unique_working_dir_handles_same_nonce_and_retries_collisions() -> io::Result<()> {
        let root = scratch("unique-workdir")?;
        let seq = std::sync::atomic::AtomicU64::new(0);
        let first = Session::create_unique_working_dir(&root, 42, &seq)?;
        let second = Session::create_unique_working_dir(&root, 42, &seq)?;
        assert_ne!(first, second);
        assert!(first.is_dir());
        assert!(second.is_dir());

        // Pre-create collisions for sequences 2 and 3; attempt 3 (seq 4) succeeds.
        for collided in 2_u64..=3 {
            fs::create_dir(root.join(format!("setup-{}-42-{collided}", std::process::id())))?;
        }
        let recovered = Session::create_unique_working_dir(&root, 42, &seq)?;
        assert!(recovered.ends_with(format!("setup-{}-42-4", std::process::id())));

        // Pre-create collisions for all 4 retry attempts (5..=8) -> fails closed.
        for collided in 5_u64..=8 {
            fs::create_dir(root.join(format!("setup-{}-42-{collided}", std::process::id())))?;
        }
        let err = Session::create_unique_working_dir(&root, 42, &seq)
            .err()
            .ok_or_else(|| io::Error::other("expected AlreadyExists exhaustion"))?;
        assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);

        fs::remove_dir_all(&root)
    }

    #[test]
    fn speech_edit_preferences_follow_owned_setup_and_preserve_launch_overrides() -> io::Result<()>
    {
        let directory = scratch("speech-weight-edits")?;
        let tool = directory.join("tool.exe");
        let payload = directory.join("startup.json");
        fs::write(&tool, [])?;
        let parse = |body: serde_json::Value| -> io::Result<Request> {
            fs::write(&payload, serde_json::to_vec(&body)?)?;
            Request::parse(&[
                "--startup-tool".into(),
                tool.clone().into_os_string(),
                "--startup-request".into(),
                payload.clone().into_os_string(),
                "--startup-data-directory".into(),
                directory.clone().into_os_string(),
            ])
        };
        let mut request = parse(serde_json::json!({"PreparationStage": "all"}))?;
        assert_eq!(request.asr_edit_preference, Some(true));
        assert_eq!(request.tts_edit_preference, Some(true));
        for (asr, tts) in [(true, true), (false, true), (true, false), (false, false)] {
            request.select_speech_edits(asr, tts);
            assert_eq!(request.expects_asr_edit(), asr);
            for stage in ["model", "speech"] {
                let prepared = prepare_stage_payload(&request, stage, None)?;
                assert_eq!(
                    prepared.get("NoAsrWeightEdit"),
                    (stage == "speech" && !asr).then_some(&serde_json::Value::Bool(true))
                );
                assert_eq!(
                    prepared.get("NoTtsWeightEdit"),
                    (stage == "speech" && !tts).then_some(&serde_json::Value::Bool(true))
                );
            }
        }
        for body in [
            serde_json::json!({}),
            serde_json::json!({"PreparationStage":"all", "NoSpeechModels":true}),
            serde_json::json!({"PreparationStage":"all", "CanaryKeyFile":"asr.key", "TtsKeyFile":"tts.key"}),
            serde_json::json!({"PreparationStage":"all", "AsrWeightEdit":true, "TtsQuantization":"Q4_K_M"}),
            serde_json::json!({"PreparationStage":"all", "AsrWeightEdit":false, "NoTts":true}),
            serde_json::json!({"PreparationStage":"all", "AsrWeightEdit":true, "TtsWeightEdit":true}),
            serde_json::json!({"PreparationStage":"all", "AsrWeightEdit":false, "TtsWeightEdit":false}),
            serde_json::json!({"PreparationStage":"all", "NoAsrWeightEdit":true, "NoTtsWeightEdit":true}),
        ] {
            let mut fixed = parse(body.clone())?;
            fixed.select_speech_edits(false, false);
            assert!(fixed.asr_edit_preference.is_none());
            assert!(fixed.tts_edit_preference.is_none());
            assert_eq!(
                fixed.expects_asr_edit(),
                body["AsrWeightEdit"].as_bool() == Some(true)
            );
            let prepared = prepare_stage_payload(&fixed, "speech", None)?;
            for name in [
                "AsrWeightEdit",
                "NoAsrWeightEdit",
                "TtsWeightEdit",
                "NoTtsWeightEdit",
            ] {
                assert_eq!(prepared.get(name), body.get(name));
            }
        }
        fs::remove_dir_all(directory)
    }

    #[test]
    fn startup_request_detects_vision_projector_cli_overrides_and_syncs_preference()
    -> io::Result<()> {
        let directory = scratch("vision-override")?;
        let tool = directory.join("tool.exe");
        let payload_path = directory.join("startup.json");
        fs::write(&tool, [])?;

        let parse_with = |body: serde_json::Value| -> io::Result<Request> {
            fs::write(&payload_path, body.to_string())?;
            let arguments = vec![
                OsString::from("--startup-tool"),
                tool.clone().into_os_string(),
                OsString::from("--startup-request"),
                payload_path.clone().into_os_string(),
                OsString::from("--startup-data-directory"),
                directory.clone().into_os_string(),
            ];
            Request::parse(&arguments)
        };

        let mut plain = parse_with(serde_json::json!({}))?;
        assert!(!plain.vision_projector_cli_override);
        plain.vision_projector_override = Some(bonsai_cpu_policy::VisionProjector::Zwz2);
        let stage_payload = prepare_stage_payload(&plain, "model", None)?;
        assert_eq!(stage_payload["VisionProjector"], "zwz2");

        for override_payload in [
            serde_json::json!({"VisionProjector": "bonsai"}),
            serde_json::json!({"NoMmproj": true}),
            serde_json::json!({"NariqVariant": "2.5bpw"}),
            serde_json::json!({"Placement": "vulkan"}),
        ] {
            let mut overridden = parse_with(override_payload.clone())?;
            assert!(
                overridden.vision_projector_cli_override,
                "expected override for {override_payload}"
            );
            overridden.vision_projector_override = Some(bonsai_cpu_policy::VisionProjector::Zwz2);
            let payload = prepare_stage_payload(&overridden, "model", None)?;
            assert_eq!(
                payload.get("VisionProjector"),
                override_payload.get("VisionProjector")
            );
        }

        fs::remove_dir_all(&directory)
    }
}
