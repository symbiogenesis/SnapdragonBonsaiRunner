//! Planning, request validation, and shared helpers for paired Bonsai vs ZwZ2 projector capture.
#![cfg_attr(
    not(windows),
    expect(
        dead_code,
        reason = "Projector capture helpers and request fields are consumed by Windows execution."
    )
)]

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use bonsai_cpu_policy::{DaisyRoseLoraLock, hardware::SnapdragonFamily};
use serde::Deserialize;
use serde_json::{Value, json};

use super::super::readiness::{
    BaseModelProfile, BlindResponseEntry, DrG2Evidence, MultimodalArm, MultimodalPromptPair,
    ScoredAnswerCompletion, ScoredAnswerStatus, build_dr_g2_contract,
    capture_admission::locked_server, hash_contract, with_vision_primary,
    zwz2_discovery::COMPLETION_CAP,
};
use super::server_arguments::calibrated_server_memory_bytes;
use super::{
    CLEANUP_RESERVE_SECONDS, CaptureEndpoint, ChatCompletionOutcome, DEFAULT_MAX_COMPLETION_TOKENS,
    DEFAULT_REASONING_EFFORT, DiscoveryProfile, DrG2CaptureConfig, HttpExchangeError,
    MAX_CHAT_RESPONSE_BYTES, MAX_CONTROL_RESPONSE_BYTES, MAX_TIME_BUDGET_SECONDS,
    MIN_TIME_BUDGET_SECONDS, VisionMemoryObservation, VisionMemoryStage, bounded_utf8_preview,
    detect_repetition_loop, estimate_thinking_tokens, extract_inline_think_and_answer,
    loopback_http_exchange, validate_output_path, validate_owner_clock_config,
};

pub(in crate::lora_diff_audit) const TEXT_PARITY_PROMPT_ID: &str = "pq2-projector-text-parity";
pub(in crate::lora_diff_audit) const TEXT_PARITY_PROMPT_TEXT: &str =
    "Reply with exactly the single word READY.";
pub(in crate::lora_diff_audit) const TEXT_PARITY_MAX_TOKENS: u32 = 64;
pub(in crate::lora_diff_audit) const HELDOUT_IMAGE_MAX_TOKENS: u32 = COMPLETION_CAP;
const FIXED_IMAGE_REQUESTS: u32 = 6;
const FIXED_TEXT_REQUESTS: u32 = 2;
const TEXT_CONTROL_ESTIMATE: Duration = Duration::from_secs(15);
const MIN_PRISM_VERSION_FOR_ZWZ2: (u64, u64, u64) = (0, 1, 55);
const X2_RECEIPT: &[u8] =
    include_bytes!("../../../../../docs/evidence/zwz2-pq2-x2-context4352.json");
const X2_TILED_RECEIPT: &[u8] =
    include_bytes!("../../../../../docs/evidence/zwz2-pq2-x2-tiled-discovery.json");
const PRISM_LOCK: &str = include_str!("../../../../../config/prism-inference.lock.json");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AdapterMode {
    None,
    DaisyRose,
}

impl AdapterMode {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::DaisyRose => "daisyrose",
        }
    }

    fn parse(raw: Option<&str>) -> crate::Result<Self> {
        match raw.unwrap_or("none") {
            "none" => Ok(Self::None),
            "daisyrose" => Ok(Self::DaisyRose),
            other => Err(format!(
                "Unsupported projector capture adapterMode '{other}'; expected 'none' or 'daisyrose'."
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::lora_diff_audit) enum ProjectorCaptureProfile {
    SingleImage,
    SingleImageTiled,
}

impl ProjectorCaptureProfile {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::SingleImage => "single-image",
            Self::SingleImageTiled => "single-image-tiled",
        }
    }

    pub(in crate::lora_diff_audit) fn parse(raw: Option<&str>) -> crate::Result<Self> {
        match raw.unwrap_or("single-image-tiled") {
            "single-image-tiled" => Ok(Self::SingleImageTiled),
            "single-image" => Ok(Self::SingleImage),
            other => Err(format!(
                "Unsupported projector capture profile '{other}'; expected 'single-image-tiled' or 'single-image'."
            )),
        }
    }

    pub(in crate::lora_diff_audit) fn discovery_profile(
        self,
        prefill_row_workers: u8,
    ) -> DiscoveryProfile {
        match self {
            Self::SingleImage => DiscoveryProfile::SingleImage,
            Self::SingleImageTiled => DiscoveryProfile::SingleImageTiled {
                prefill_row_workers,
            },
        }
    }
}

struct X2Reference {
    receipt: Value,
    completed: usize,
    longest: Duration,
}

impl X2Reference {
    fn memory_requirements(
        &self,
        profile: ProjectorCaptureProfile,
        adapter: AdapterMode,
    ) -> crate::Result<(u64, u64)> {
        let workers = SnapdragonFamily::default_native_row_worker_budget(Some(
            SnapdragonFamily::X2EliteExtreme,
        ))
        .1;
        let config = profile
            .discovery_profile(workers)
            .config("projector".into());
        let adapter_bytes = match adapter {
            AdapterMode::None => None,
            AdapterMode::DaisyRose => Some(DaisyRoseLoraLock::compiled()?.bytes),
        };
        // Both arms run one server at a time. Only report required bytes here.
        // Capture checks live availability again before each launch.
        let required = |stage, field: &str| -> crate::Result<u64> {
            let historical = self.receipt[field]["observedAvailablePhysicalBytes"]
                .as_u64()
                .ok_or("Missing X2 reference memory snapshot.")?;
            Ok(
                single_server_vision_memory_observation(&config, adapter_bytes, historical, stage)?
                    .required_available_physical_bytes,
            )
        };
        Ok((
            required(VisionMemoryStage::Selection, "memoryBeforeIntake")?,
            required(VisionMemoryStage::BeforeSpawn, "memoryAdmission")?,
        ))
    }

    fn load(bytes: &[u8]) -> crate::Result<Self> {
        let mut record: Value = serde_json::from_slice(bytes)
            .map_err(|error| crate::cli::bounded_json_error(&error))?;
        let receipt = record["discovery"].take();
        let mut completed = 0;
        let mut longest = Duration::ZERO;
        for case in receipt["cases"]
            .as_array()
            .ok_or("Missing X2 timing cases.")?
        {
            for arm in case["attempts"]
                .as_array()
                .ok_or("Missing X2 timing arms.")?
            {
                if arm["answerStatus"] == "complete" {
                    let millis = arm["wallMilliseconds"]
                        .as_u64()
                        .filter(|v| *v > 0)
                        .ok_or("Missing X2 completion time.")?;
                    longest = longest.max(Duration::from_millis(millis));
                    completed += 1;
                }
            }
        }
        if completed == 0 {
            return Err("No completed requests in the X2 timing reference.".into());
        }
        Ok(Self {
            receipt,
            completed,
            longest,
        })
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct PlanProjectorCaptureRequest {
    schema_version: u32,
    operation: String,
    setup_and_control_seconds: u64,
    time_budget_seconds: Option<u64>,
    #[serde(default)]
    profile: Option<String>,
    #[serde(default)]
    measured_pace_milliseconds: Option<u64>,
    #[serde(default)]
    adapter_mode: Option<String>,
}

/// Plans the fixed eight-request paired projector capture workload without launching processes.
pub(in crate::lora_diff_audit) fn plan(value: Value) -> crate::Result<Value> {
    let plan: PlanProjectorCaptureRequest =
        serde_json::from_value(value).map_err(|error| crate::cli::bounded_json_error(&error))?;
    let budget = plan.time_budget_seconds.unwrap_or(300);
    if plan.schema_version != 1
        || plan.operation != "plan-projector-capture"
        || !(MIN_TIME_BUDGET_SECONDS..=MAX_TIME_BUDGET_SECONDS).contains(&budget)
        || plan.setup_and_control_seconds == 0
    {
        return Err(
            "Expected a schema-1 plan-projector-capture request with a positive setupAndControlSeconds estimate and a 30..=900 second allowance."
                .into(),
        );
    }
    let profile = ProjectorCaptureProfile::parse(plan.profile.as_deref())?;
    let adapter_mode = AdapterMode::parse(plan.adapter_mode.as_deref())?;
    if plan.measured_pace_milliseconds == Some(0) {
        return Err("measuredPaceMilliseconds must be positive.".into());
    }
    let receipt_bytes = match profile {
        ProjectorCaptureProfile::SingleImage => X2_RECEIPT,
        ProjectorCaptureProfile::SingleImageTiled => X2_TILED_RECEIPT,
    };
    let reference = X2Reference::load(receipt_bytes)?;
    let (pace, pace_source) = match (profile, plan.measured_pace_milliseconds) {
        (ProjectorCaptureProfile::SingleImageTiled, Some(millis)) => {
            (Duration::from_millis(millis), "measured-tiled")
        }
        (ProjectorCaptureProfile::SingleImage, Some(millis)) => {
            (Duration::from_millis(millis), "measured-single-image")
        }
        (ProjectorCaptureProfile::SingleImageTiled, None) => {
            (reference.longest, "x2-reference-single-image-tiled")
        }
        (ProjectorCaptureProfile::SingleImage, None) => {
            (reference.longest, "x2-reference-single-image")
        }
    };
    let image_ms = pace
        .as_millis()
        .checked_mul(u128::from(FIXED_IMAGE_REQUESTS))
        .ok_or("Projector capture image estimate overflow.")?;
    let text_ms = TEXT_CONTROL_ESTIMATE.as_millis();
    let completion_ms = image_ms
        .checked_add(text_ms)
        .ok_or("Projector capture completion estimate overflow.")?;
    let reserve = CLEANUP_RESERVE_SECONDS.min(budget / 3);
    let total = completion_ms.div_ceil(1000)
        + u128::from(plan.setup_and_control_seconds)
        + u128::from(reserve);
    let total = u64::try_from(total).map_err(|_| "Projector capture estimate overflow.")?;
    let (before_intake, before_spawn) = reference.memory_requirements(profile, adapter_mode)?;
    let receipt = &reference.receipt;
    Ok(json!({
        "schemaVersion": 1,
        "operation": "plan-projector-capture",
        "profile": profile.as_str(),
        "adapterMode": adapter_mode.as_str(),
        "paceSource": pace_source,
        "measuredPaceMilliseconds": plan.measured_pace_milliseconds,
        "receiptSha256": crate::identity::sha256(receipt_bytes),
        "processor": receipt["hostIdentity"]["processor_name"],
        "serverSha256": receipt["serverIdentity"]["sha256"],
        "modelSha256": receipt["modelIdentity"]["sha256"],
        "projectorSha256": receipt["projectorIdentity"]["sha256"],
        "serverLaunchSettings": receipt["serverLaunchSettings"],
        "requiredAvailablePhysicalBytesBeforeIntake": before_intake,
        "requiredAvailablePhysicalBytesBeforeSpawn": before_spawn,
        "referencePowerBefore": receipt["ownerPowerBefore"],
        "referencePowerAfter": receipt["ownerPowerAfter"],
        "observedCompletions": reference.completed,
        "longestObservedCompletionMilliseconds": reference.longest.as_millis(),
        "fixedImageRequests": FIXED_IMAGE_REQUESTS,
        "fixedTextControlRequests": FIXED_TEXT_REQUESTS,
        "fixedRequests": FIXED_IMAGE_REQUESTS + FIXED_TEXT_REQUESTS,
        "estimatedImageMilliseconds": image_ms,
        "estimatedTextControlMilliseconds": text_ms,
        "estimatedCompletionMilliseconds": completion_ms,
        "setupAndControlSeconds": plan.setup_and_control_seconds,
        "cleanupReserveSeconds": reserve,
        "estimatedTotalSeconds": total,
        "timeBudgetSeconds": budget,
        "estimateFits": total <= budget,
        "scope": "Sequential single-server paired Bonsai vs ZwZ2 Q8_0 projector capture: 6 held-out image requests (3 frozen held-out cases x 2 projectors) plus 2 short text-parity control requests (1 x 2 projectors).",
    }))
}

/// Both servers draw on the same work cutoff, with teardown and retention
/// already reserved. Carry observed request costs across the server change.
pub(super) struct ProjectorWorkload {
    images: u32,
    controls: u32,
    image_time: Duration,
    control_time: Duration,
}

impl ProjectorWorkload {
    pub(super) fn new(image_time: Option<Duration>) -> Self {
        Self {
            images: FIXED_IMAGE_REQUESTS,
            controls: FIXED_TEXT_REQUESTS,
            // Only X2 has a retained projection. On X1 the owner estimate
            // governs until the first complete request provides a local pace.
            image_time: image_time.unwrap_or_default(),
            control_time: TEXT_CONTROL_ESTIMATE / FIXED_TEXT_REQUESTS,
        }
    }

    pub(super) fn fits(&self, remaining: Duration) -> bool {
        self.image_time
            .saturating_mul(self.images)
            .saturating_add(self.control_time.saturating_mul(self.controls))
            < remaining
    }

    pub(super) fn completed_image(&mut self, elapsed: Duration) {
        self.images -= 1;
        self.image_time = self.image_time.max(elapsed);
    }

    pub(super) fn completed_control(&mut self, elapsed: Duration) {
        self.controls -= 1;
        self.control_time = self.control_time.max(elapsed);
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct CaptureProjectorRequest {
    pub(super) schema_version: u32,
    pub(super) operation: String,
    pub(super) server_path: PathBuf,
    #[serde(default)]
    pub(super) server_sha256: Option<String>,
    #[serde(default)]
    pub(super) bonsai_server_path: Option<PathBuf>,
    #[serde(default)]
    pub(super) bonsai_server_sha256: Option<String>,
    pub(super) model_path: PathBuf,
    pub(super) bonsai_mmproj_path: PathBuf,
    pub(super) zwz2_mmproj_path: PathBuf,
    #[serde(default)]
    pub(super) adapter_mode: Option<String>,
    #[serde(default)]
    pub(super) daisy_rose_adapter_path: Option<PathBuf>,
    #[serde(default)]
    pub(super) profile: Option<String>,
    #[serde(default)]
    pub(super) source_build_trial: Option<bool>,
    pub(super) responses_output_path: PathBuf,
    pub(super) evidence_output_path: PathBuf,
    #[serde(default)]
    pub(super) output_path: Option<PathBuf>,
    pub(super) estimated_total_seconds: u64,
    #[serde(default)]
    pub(super) time_budget_seconds: Option<u64>,
    #[serde(default)]
    pub(super) budget_reason: Option<String>,
    #[serde(default)]
    pub(super) owner_started_tick: Option<u64>,
    #[serde(default)]
    pub(super) owner_started_utc: Option<String>,
    #[serde(default)]
    pub(super) owner_clock_frequency: Option<u64>,
    #[serde(default)]
    pub(super) work_deadline_tick: Option<u64>,
}

pub(super) struct ValidatedCaptureProjectorRequest {
    pub(super) request: CaptureProjectorRequest,
    pub(super) budget_seconds: u64,
    pub(super) cleanup_reserve_seconds: u64,
    pub(super) profile: ProjectorCaptureProfile,
    pub(super) adapter_mode: AdapterMode,
    pub(super) source_build_trial: bool,
    pub(super) expected_server_sha256: String,
    pub(super) expected_server_bytes: Option<u64>,
    pub(super) expected_baseline_server_sha256: Option<String>,
    pub(super) expected_baseline_server_bytes: Option<u64>,
    pub(super) expected_prism_revision: Option<String>,
    pub(super) server_pin_scope: &'static str,
}

struct ServerPinValidation {
    expected_server_sha256: String,
    expected_server_bytes: Option<u64>,
    expected_baseline_server_sha256: Option<String>,
    expected_baseline_server_bytes: Option<u64>,
    expected_prism_revision: Option<String>,
    server_pin_scope: &'static str,
}

fn validate_server_pins(
    request: &CaptureProjectorRequest,
    source_build_trial: bool,
) -> crate::Result<ServerPinValidation> {
    if !source_build_trial
        && (request.bonsai_server_path.is_some() || request.bonsai_server_sha256.is_some())
    {
        return Err(
            "bonsaiServerPath and bonsaiServerSha256 are only permitted when sourceBuildTrial is true."
                .into(),
        );
    }
    let (expected_server_sha256, expected_server_bytes, expected_prism_revision, server_pin_scope) =
        if source_build_trial {
            let Some(sha) = request
                .server_sha256
                .as_ref()
                .filter(|sha| crate::identity::is_lower_hex(sha, 64))
                .cloned()
            else {
                return Err(
                    "sourceBuildTrial requires an explicit lowercase 64-hex serverSha256.".into(),
                );
            };
            (sha, None, None, "source-built-trial")
        } else {
            let (digest, server_bytes, revision) = locked_server()?;
            if let Some(sha) = &request.server_sha256 {
                if !crate::identity::is_lower_hex(sha, 64) {
                    return Err("serverSha256 must be a lowercase 64-hex SHA-256 digest.".into());
                }
                if sha != &digest {
                    return Err("serverSha256 differs from the compiled Prism lock.".into());
                }
            }
            (
                digest,
                Some(server_bytes),
                Some(revision),
                "compiled-prism-lock",
            )
        };

    let (expected_baseline_server_sha256, expected_baseline_server_bytes) =
        if let Some(baseline_path) = &request.bonsai_server_path {
            bonsai_artifacts::validate_external_path(baseline_path)
                .map_err(|e| format!("bonsaiServerPath: {e}"))?;
            let (locked_sha, locked_bytes, _) = locked_server()?;
            match &request.bonsai_server_sha256 {
                Some(sha) => {
                    if !crate::identity::is_lower_hex(sha, 64) {
                        return Err(
                            "bonsaiServerSha256 must be a lowercase 64-hex SHA-256 digest.".into(),
                        );
                    }
                    let expected_bytes = (sha == &locked_sha).then_some(locked_bytes);
                    (Some(sha.clone()), expected_bytes)
                }
                None => (Some(locked_sha), Some(locked_bytes)),
            }
        } else if request.bonsai_server_sha256.is_some() {
            return Err("bonsaiServerSha256 requires bonsaiServerPath.".into());
        } else {
            (None, None)
        };

    Ok(ServerPinValidation {
        expected_server_sha256,
        expected_server_bytes,
        expected_baseline_server_sha256,
        expected_baseline_server_bytes,
        expected_prism_revision,
        server_pin_scope,
    })
}

/// Deserializes and validates a `capture-projector` request without launching processes.
pub(super) fn validate_capture_projector_request(
    value: Value,
) -> crate::Result<ValidatedCaptureProjectorRequest> {
    let request: CaptureProjectorRequest =
        serde_json::from_value(value).map_err(|error| crate::cli::bounded_json_error(&error))?;
    if request.schema_version != 1 || request.operation != "capture-projector" {
        return Err("Expected ZwZ2 capture-projector schema version 1.".into());
    }
    let budget_seconds = request.time_budget_seconds.unwrap_or(300);
    if !(MIN_TIME_BUDGET_SECONDS..=MAX_TIME_BUDGET_SECONDS).contains(&budget_seconds)
        || !(1..=budget_seconds).contains(&request.estimated_total_seconds)
        || (budget_seconds > 300
            && request
                .budget_reason
                .as_deref()
                .is_none_or(|s| s.trim().is_empty()))
    {
        return Err(
            "capture-projector needs a positive estimatedTotalSeconds within 30..=900 seconds of total allowance. An allowance above 300 seconds requires budgetReason."
                .into(),
        );
    }
    let profile = ProjectorCaptureProfile::parse(request.profile.as_deref())?;
    let adapter_mode = AdapterMode::parse(request.adapter_mode.as_deref())?;
    match (adapter_mode, &request.daisy_rose_adapter_path) {
        (AdapterMode::None, Some(_)) => {
            return Err("daisyRoseAdapterPath is forbidden when adapterMode is 'none'.".into());
        }
        (AdapterMode::DaisyRose, None) => {
            return Err("daisyRoseAdapterPath is required when adapterMode is 'daisyrose'.".into());
        }
        (AdapterMode::None, None) | (AdapterMode::DaisyRose, Some(_)) => {}
    }

    let source_build_trial = request.source_build_trial.unwrap_or(false);
    let server_pins = validate_server_pins(&request, source_build_trial)?;

    for (path, label) in [
        (&request.server_path, "serverPath"),
        (&request.model_path, "modelPath"),
        (&request.bonsai_mmproj_path, "bonsaiMmprojPath"),
        (&request.zwz2_mmproj_path, "zwz2MmprojPath"),
    ] {
        bonsai_artifacts::validate_external_path(path).map_err(|e| format!("{label}: {e}"))?;
    }
    if let Some(adapter_path) = &request.daisy_rose_adapter_path {
        bonsai_artifacts::validate_external_path(adapter_path)
            .map_err(|e| format!("daisyRoseAdapterPath: {e}"))?;
    }
    if request.bonsai_mmproj_path == request.zwz2_mmproj_path {
        return Err(
            "bonsaiMmprojPath and zwz2MmprojPath must refer to distinct projector files.".into(),
        );
    }

    validate_output_path(&request.responses_output_path)
        .map_err(|e| format!("responsesOutputPath: {e}"))?;
    validate_output_path(&request.evidence_output_path)
        .map_err(|e| format!("evidenceOutputPath: {e}"))?;
    if request.responses_output_path == request.evidence_output_path {
        return Err("responsesOutputPath and evidenceOutputPath must differ.".into());
    }
    if let Some(output_path) = &request.output_path {
        validate_output_path(output_path).map_err(|e| format!("outputPath: {e}"))?;
        if output_path == &request.responses_output_path
            || output_path == &request.evidence_output_path
        {
            return Err(
                "outputPath must differ from responsesOutputPath and evidenceOutputPath.".into(),
            );
        }
    }

    let clock_config = DrG2CaptureConfig {
        owner_started_tick: request.owner_started_tick,
        owner_started_utc: request.owner_started_utc.clone(),
        owner_clock_frequency: request.owner_clock_frequency,
        work_deadline_tick: request.work_deadline_tick,
        ..Default::default()
    };
    validate_owner_clock_config(&clock_config, budget_seconds)?;

    let cleanup_reserve_seconds = CLEANUP_RESERVE_SECONDS.min(budget_seconds / 3);
    Ok(ValidatedCaptureProjectorRequest {
        request,
        budget_seconds,
        cleanup_reserve_seconds,
        profile,
        adapter_mode,
        source_build_trial,
        expected_server_sha256: server_pins.expected_server_sha256,
        expected_server_bytes: server_pins.expected_server_bytes,
        expected_baseline_server_sha256: server_pins.expected_baseline_server_sha256,
        expected_baseline_server_bytes: server_pins.expected_baseline_server_bytes,
        expected_prism_revision: server_pins.expected_prism_revision,
        server_pin_scope: server_pins.server_pin_scope,
    })
}

pub(super) fn parse_semver_triple(version: &str) -> Option<(u64, u64, u64)> {
    let mut parts = version.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    let patch = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((major, minor, patch))
}

pub(super) fn is_promotion_eligible_with_version(
    server_pin_scope: &str,
    compiled_prism_version: &str,
    completed: bool,
    owner_deadline_exceeded: bool,
    text_parity_matched: bool,
    lingering_server_count: usize,
    scratch_removed: bool,
) -> bool {
    let prism_supports_zwz2 = parse_semver_triple(compiled_prism_version)
        .is_some_and(|version| version >= MIN_PRISM_VERSION_FOR_ZWZ2);
    server_pin_scope == "compiled-prism-lock"
        && prism_supports_zwz2
        && completed
        && !owner_deadline_exceeded
        && text_parity_matched
        && lingering_server_count == 0
        && scratch_removed
}

pub(super) fn is_promotion_eligible(
    server_pin_scope: &str,
    completed: bool,
    owner_deadline_exceeded: bool,
    text_parity_matched: bool,
    lingering_server_count: usize,
    scratch_removed: bool,
) -> crate::Result<bool> {
    let prism_lock: Value = serde_json::from_str(PRISM_LOCK)
        .map_err(|error| format!("Invalid compiled Prism lock: {error}"))?;
    let prism_version = prism_lock["version"]
        .as_str()
        .ok_or("Compiled Prism lock is missing version.")?;
    Ok(is_promotion_eligible_with_version(
        server_pin_scope,
        prism_version,
        completed,
        owner_deadline_exceeded,
        text_parity_matched,
        lingering_server_count,
        scratch_removed,
    ))
}

pub(super) fn evaluate_text_parity(
    baseline: Option<&ChatCompletionOutcome>,
    candidate: Option<&ChatCompletionOutcome>,
) -> bool {
    matches!(
        (baseline, candidate),
        (Some(base), Some(cand))
            if matches!(base.answer_status, ScoredAnswerStatus::Complete)
                && matches!(cand.answer_status, ScoredAnswerStatus::Complete)
                && base.response_sha256 == cand.response_sha256
    )
}

/// Reconstruct admission for a sequential projector arm. The general DR-G2
/// comparison reserves two servers whenever an adapter is present.
pub(in crate::lora_diff_audit) fn projector_memory_admission(
    profile: DiscoveryProfile,
    adapter_bytes: Option<u64>,
    available_bytes: u64,
    stage: VisionMemoryStage,
) -> crate::Result<Value> {
    let memory = single_server_vision_memory_observation(
        &profile.config(PathBuf::from("projector")),
        adapter_bytes,
        available_bytes,
        stage,
    )?;
    memory.admit()?;
    Ok(json!(memory))
}

pub(super) fn single_server_vision_memory_observation(
    config: &DrG2CaptureConfig,
    adapter_bytes: Option<u64>,
    available_bytes: u64,
    stage: VisionMemoryStage,
) -> crate::Result<VisionMemoryObservation> {
    use bonsai_cpu_policy::{
        DAISYROSE_SCRATCH_HEADROOM_BYTES, MMPROJ_RESERVE_BYTES,
        context::{HOST_RESERVE_BYTES, STARTUP_RESERVE_BYTES},
    };
    let (base_bytes, _) = calibrated_server_memory_bytes(config)?;
    let adapter_payload_bytes = adapter_bytes.unwrap_or(0);
    let adapter_scratch = adapter_bytes.map_or(0, |_| DAISYROSE_SCRATCH_HEADROOM_BYTES);
    let startup_reserve = match stage {
        VisionMemoryStage::Selection => STARTUP_RESERVE_BYTES,
        VisionMemoryStage::BeforeSpawn => 0,
    };
    let required_bytes = base_bytes
        .checked_add(MMPROJ_RESERVE_BYTES)
        .and_then(|bytes| bytes.checked_add(startup_reserve))
        .and_then(|bytes| bytes.checked_add(adapter_payload_bytes))
        .and_then(|bytes| bytes.checked_add(adapter_scratch))
        .and_then(|bytes| bytes.checked_add(HOST_RESERVE_BYTES))
        .ok_or("Projector capture single-server memory admission calculation overflowed.")?;
    Ok(VisionMemoryObservation {
        base_working_set_bytes_per_server: base_bytes,
        projector_reserve_bytes_per_server: MMPROJ_RESERVE_BYTES,
        startup_reserve_bytes_per_server: startup_reserve,
        adapter_payload_bytes,
        server_count: 1,
        adapter_scratch_reserve_bytes: adapter_scratch,
        host_reserve_bytes: HOST_RESERVE_BYTES,
        required_available_physical_bytes: required_bytes,
        observed_available_physical_bytes: available_bytes,
    })
}

pub(super) fn build_projector_chat_payload(
    prompt_text: &str,
    max_completion_tokens: u32,
    has_daisyrose_adapter: bool,
    image_url: Option<&str>,
) -> crate::Result<Vec<u8>> {
    let content = image_url.map_or_else(
        || json!(prompt_text),
        |url| {
            json!([
                { "type": "text", "text": prompt_text },
                { "type": "image_url", "image_url": { "url": url } }
            ])
        },
    );
    let mut payload = json!({
        "messages": [{ "role": "user", "content": content }],
        "max_completion_tokens": max_completion_tokens,
        "stream": false,
        "n": 1,
        "cache_prompt": false,
        "n_cache_reuse": 0,
        "ignore_eos": false,
        "seed": 42,
        "temperature": 0.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "repeat_penalty": 1.0,
        "chat_template_kwargs": {
            "enable_thinking": false,
            "reasoning_effort": DEFAULT_REASONING_EFFORT,
            "preserve_thinking": true,
        }
    });
    if has_daisyrose_adapter && let Some(obj) = payload.as_object_mut() {
        obj.insert("lora".to_owned(), json!([{ "id": 0, "scale": 1.0 }]));
    }
    serde_json::to_vec(&payload).map_err(|e| format!("Cannot serialize chat payload: {e}"))
}

fn parse_chat_completion_outcome(
    resp_bytes: &[u8],
    max_completion_tokens: u32,
    wall_milliseconds: u64,
) -> Result<ChatCompletionOutcome, HttpExchangeError> {
    let resp: Value = serde_json::from_slice(resp_bytes)
        .map_err(|e| HttpExchangeError::Fatal(format!("Invalid chat completion JSON: {e}")))?;
    let choices = resp["choices"].as_array().ok_or_else(|| {
        HttpExchangeError::Fatal("Chat completion JSON missing choices array.".into())
    })?;
    let choice = choices.first().ok_or_else(|| {
        HttpExchangeError::Fatal("Chat completion JSON has empty choices.".into())
    })?;
    let message = &choice["message"];
    let content = match message.get("content") {
        None | Some(Value::Null) => "",
        Some(Value::String(s)) => s.as_str(),
        Some(_) => {
            return Err(HttpExchangeError::Fatal(
                "Chat completion message.content must be a string.".into(),
            ));
        }
    };
    let raw_reasoning = match message.get("reasoning_content") {
        None | Some(Value::Null) => "",
        Some(Value::String(s)) => s.as_str(),
        Some(_) => {
            return Err(HttpExchangeError::Fatal(
                "Chat completion message.reasoning_content must be a string.".into(),
            ));
        }
    };

    let (canonical_text, reasoning_for_tokens, answer_for_tokens) = if !raw_reasoning.is_empty() {
        let combined = if content.is_empty() {
            format!("<think>{raw_reasoning}</think>")
        } else {
            format!("<think>{raw_reasoning}</think>\n{content}")
        };
        (combined, raw_reasoning, content)
    } else {
        let (inline_think, inline_ans) = extract_inline_think_and_answer(content);
        (content.to_owned(), inline_think, inline_ans)
    };

    let response_sha256 = crate::identity::sha256(canonical_text.as_bytes());
    let thinking_tokens = estimate_thinking_tokens(
        reasoning_for_tokens,
        answer_for_tokens,
        &resp["usage"],
        false,
    );
    let prompt_tokens = resp["usage"]["prompt_tokens"].as_u64();
    let completion_tokens = resp["usage"]["completion_tokens"].as_u64();
    let finish_reason = choice["finish_reason"].as_str().map(str::to_owned);
    let answer_status = match finish_reason.as_deref() {
        Some("length") => ScoredAnswerStatus::LengthLimited,
        Some("stop") if answer_for_tokens.trim().is_empty() => ScoredAnswerStatus::MissingAnswer,
        Some("stop") => ScoredAnswerStatus::Complete,
        _ => ScoredAnswerStatus::UnconfirmedTermination,
    };
    let hit4096_truncation = (max_completion_tokens >= DEFAULT_MAX_COMPLETION_TOKENS
        && finish_reason.as_deref() == Some("length"))
        || completion_tokens.is_some_and(|t| t >= u64::from(DEFAULT_MAX_COMPLETION_TOKENS));
    let loop_detected = detect_repetition_loop(&canonical_text);

    Ok(ChatCompletionOutcome {
        canonical_text,
        response_sha256,
        enable_thinking: false,
        max_completion_tokens,
        thinking_tokens,
        hit4096_truncation,
        loop_detected,
        prompt_tokens,
        completion_tokens,
        finish_reason,
        answer_status,
        wall_milliseconds,
    })
}

pub(super) fn run_projector_chat_completion(
    endpoint: &CaptureEndpoint<'_>,
    prompt_text: &str,
    max_completion_tokens: u32,
    has_daisyrose_adapter: bool,
    image_url: Option<&str>,
    deadline: Instant,
    check: impl Fn() -> crate::Result<()>,
) -> Result<ChatCompletionOutcome, HttpExchangeError> {
    let payload = build_projector_chat_payload(
        prompt_text,
        max_completion_tokens,
        has_daisyrose_adapter,
        image_url,
    )
    .map_err(HttpExchangeError::Fatal)?;

    let (reset_status, reset_bytes) = loopback_http_exchange(
        endpoint,
        "POST",
        "/reset",
        None,
        MAX_CONTROL_RESPONSE_BYTES,
        deadline,
        &check,
    )?;
    if reset_status != 200 {
        return Err(HttpExchangeError::Fatal(format!(
            "Loopback /reset returned HTTP {reset_status}: {}",
            bounded_utf8_preview(&reset_bytes)
        )));
    }

    let (count_status, count_bytes) = loopback_http_exchange(
        endpoint,
        "POST",
        "/v1/chat/completions/input_tokens",
        Some(&payload),
        MAX_CONTROL_RESPONSE_BYTES,
        deadline,
        &check,
    )?;
    if count_status != 200 {
        return Err(HttpExchangeError::Fatal(format!(
            "Loopback /v1/chat/completions/input_tokens returned HTTP {count_status}: {}",
            bounded_utf8_preview(&count_bytes)
        )));
    }

    let gen_started = Instant::now();
    let (status, resp_bytes) = loopback_http_exchange(
        endpoint,
        "POST",
        "/v1/chat/completions",
        Some(&payload),
        MAX_CHAT_RESPONSE_BYTES,
        deadline,
        check,
    )?;
    let wall_milliseconds = u64::try_from(gen_started.elapsed().as_millis()).unwrap_or(u64::MAX);
    if status != 200 {
        return Err(HttpExchangeError::Fatal(format!(
            "Loopback /v1/chat/completions returned HTTP {status}: {}",
            bounded_utf8_preview(&resp_bytes)
        )));
    }
    parse_chat_completion_outcome(&resp_bytes, max_completion_tokens, wall_milliseconds)
}

pub(super) struct HeldoutCapturedPair<'a> {
    pub(super) case: &'a crate::zwz2::Case,
    pub(super) baseline: &'a ChatCompletionOutcome,
    pub(super) candidate: &'a ChatCompletionOutcome,
}

pub(super) fn build_evidence_and_responses(
    zwz2_projector_sha256: &str,
    daisy_lock: Option<&DaisyRoseLoraLock>,
    pairs: &[HeldoutCapturedPair<'_>],
) -> crate::Result<(DrG2Evidence, String, BTreeMap<String, BlindResponseEntry>)> {
    let base_model_sha256 = BaseModelProfile::Bonsai25Pq2.base_model_sha256()?;
    let (candidate_adapter_sha256, candidate_max_rank, candidate_target_count) = match daisy_lock {
        Some(lock) => (
            lock.sha256.clone(),
            Some(lock.max_rank),
            Some(lock.target_count),
        ),
        None => (zwz2_projector_sha256.to_owned(), None, None),
    };
    let scale_grid = vec![0.0, 1.0];
    let contract = with_vision_primary(
        build_dr_g2_contract(
            Some(BaseModelProfile::Bonsai25Pq2),
            true,
            &base_model_sha256,
            None,
            &scale_grid,
            Some(&candidate_adapter_sha256),
            candidate_max_rank,
            candidate_target_count,
        ),
        true,
    );
    let contract_sha256 = hash_contract(&contract)?;

    let mut multimodal_prompts = Vec::with_capacity(pairs.len());
    let mut blind_responses = BTreeMap::new();
    for pair in pairs {
        let arm = |scale, response_sha256: &str| MultimodalArm {
            scale,
            response_sha256: response_sha256.to_owned(),
            human_reviewed: false,
            reviewer_id: String::new(),
            score: 0.0,
            visual_grounding_preserved: false,
        };
        multimodal_prompts.push(MultimodalPromptPair {
            prompt_id: pair.case.prompt_id.clone(),
            prompt_sha256: pair.case.prompt_sha256(),
            image_sha256: pair.case.image_sha256.clone(),
            category: Some(pair.case.category.clone()),
            baseline: arm(0.0, &pair.baseline.response_sha256),
            candidate: arm(1.0, &pair.candidate.response_sha256),
            answer_completion: Some(ScoredAnswerCompletion {
                baseline: pair.baseline.answer_status,
                candidate: pair.candidate.answer_status,
            }),
        });
        blind_responses.insert(
            pair.case.prompt_id.clone(),
            BlindResponseEntry {
                prompt_text: Some(pair.case.prompt_text.clone()),
                baseline_text: pair.baseline.canonical_text.clone(),
                candidate_text: pair.candidate.canonical_text.clone(),
            },
        );
    }

    let evidence = DrG2Evidence {
        schema_version: 1,
        agent_review: None,
        base_model: Some(BaseModelProfile::Bonsai25Pq2),
        include_multimodal_checks: true,
        vision_primary: true,
        contract_sha256: contract_sha256.clone(),
        base_model_sha256,
        orca_adapter_sha256: None,
        orca_scale: 0.0,
        candidate_adapter_sha256,
        candidate_max_rank,
        candidate_target_count,
        scale_grid,
        selected_scale: 1.0,
        training_prompt_sha256s: Vec::new(),
        thinking_on_prompts: Vec::new(),
        thinking_off_prompts: Vec::new(),
        multimodal_prompts,
        zero_scale_controls: Vec::new(),
    };
    Ok((evidence, contract_sha256, blind_responses))
}

pub(super) fn write_pretty_json_with_sha256(
    path: &Path,
    value: &(impl serde::Serialize + ?Sized),
) -> crate::Result<String> {
    let bytes = crate::bounded_input::pretty_json_bytes(value)?;
    let sha256 = crate::identity::sha256(&bytes);
    crate::bounded_input::write_new_synced(path, &bytes)?;
    Ok(sha256)
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead as _, BufReader, Read as _, Write as _};
    use std::net::{Ipv4Addr, TcpListener};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread;

    use super::*;
    use crate::bounded_input::ScratchDir;
    use crate::lora_diff_audit::readiness::validate_evidence_header;

    fn sample_capture_request(scratch: &ScratchDir) -> Value {
        json!({
            "schemaVersion": 1,
            "operation": "capture-projector",
            "serverPath": r"C:\External\prism-inference-server.exe",
            "modelPath": r"C:\External\Ternary-Bonsai-2.5-27B-PQ2_0.gguf",
            "bonsaiMmprojPath": r"C:\External\bonsai-mmproj.gguf",
            "zwz2MmprojPath": r"C:\External\zwz2-mmproj.gguf",
            "responsesOutputPath": scratch.join("responses.json"),
            "evidenceOutputPath": scratch.join("evidence.json"),
            "estimatedTotalSeconds": 240,
        })
    }

    fn outcome(text: &str, status: ScoredAnswerStatus) -> ChatCompletionOutcome {
        ChatCompletionOutcome {
            canonical_text: text.to_owned(),
            response_sha256: crate::identity::sha256(text.as_bytes()),
            enable_thinking: false,
            max_completion_tokens: 64,
            thinking_tokens: 0,
            hit4096_truncation: false,
            loop_detected: false,
            prompt_tokens: Some(12),
            completion_tokens: Some(1),
            finish_reason: Some("stop".to_owned()),
            answer_status: status,
            wall_milliseconds: 100,
        }
    }

    #[test]
    fn projector_admission_carries_the_slowest_requests_into_the_second_server() {
        let mut work = ProjectorWorkload::new(Some(Duration::from_millis(109_096)));
        assert!(!work.fits(Duration::from_millis(669_576)));
        assert!(work.fits(Duration::from_millis(669_577)));
        work.completed_control(Duration::from_secs(10));
        for seconds in [120, 95, 112] {
            work.completed_image(Duration::from_secs(seconds));
        }
        assert!(!work.fits(Duration::from_secs(370)));
        assert!(work.fits(Duration::from_secs(371)));
        work.completed_control(Duration::from_secs(8));
        assert!(!work.fits(Duration::from_secs(360)));
        work.completed_image(Duration::from_secs(145));
        assert!(!work.fits(Duration::from_secs(290)));
        assert!(work.fits(Duration::from_secs(291)));
    }

    #[test]
    fn plan_projector_capture_reserves_one_server_at_both_memory_checks() -> crate::Result<()> {
        let daisy_bytes = DaisyRoseLoraLock::compiled()?.bytes
            + bonsai_cpu_policy::DAISYROSE_SCRATCH_HEADROOM_BYTES;
        for profile in ["single-image", "single-image-tiled"] {
            let discovery = super::super::discovery_budget::plan(json!({
                "schemaVersion": 1, "operation": "plan-discovery",
                "setupAndControlSeconds": 55, "profile": profile,
            }))?;
            for (adapter, extra) in [("none", 0), ("daisyrose", daisy_bytes)] {
                let capture = plan(json!({
                    "schemaVersion": 1, "operation": "plan-projector-capture",
                    "setupAndControlSeconds": 55, "profile": profile, "adapterMode": adapter,
                }))?;
                for key in [
                    "requiredAvailablePhysicalBytesBeforeIntake",
                    "requiredAvailablePhysicalBytesBeforeSpawn",
                ] {
                    let baseline = discovery[key]
                        .as_u64()
                        .ok_or("Missing discovery threshold.")?;
                    assert_eq!(capture[key], baseline + extra, "{profile}/{adapter}/{key}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn plan_projector_capture_computes_eight_request_workload_and_validates_inputs()
    -> crate::Result<()> {
        let measured = crate::lora_diff_audit::zwz2_screen(json!({
            "schemaVersion": 1,
            "operation": "plan-projector-capture",
            "setupAndControlSeconds": 55,
            "timeBudgetSeconds": 300,
            "measuredPaceMilliseconds": 25_000,
        }))?;
        assert_eq!(measured["schemaVersion"], 1);
        assert_eq!(measured["operation"], "plan-projector-capture");
        assert_eq!(measured["profile"], "single-image-tiled");
        assert_eq!(measured["adapterMode"], "none");
        assert_eq!(measured["paceSource"], "measured-tiled");
        assert_eq!(measured["fixedImageRequests"], 6);
        assert_eq!(measured["fixedTextControlRequests"], 2);
        assert_eq!(measured["fixedRequests"], 8);
        assert_eq!(measured["estimatedImageMilliseconds"], 150_000);
        assert_eq!(measured["estimatedTextControlMilliseconds"], 15_000);
        assert_eq!(measured["estimatedCompletionMilliseconds"], 165_000);
        assert_eq!(measured["cleanupReserveSeconds"], 30);
        assert_eq!(measured["estimatedTotalSeconds"], 250);
        assert_eq!(measured["estimateFits"], true);

        let untiled = plan(json!({
            "schemaVersion": 1,
            "operation": "plan-projector-capture",
            "setupAndControlSeconds": 55,
            "timeBudgetSeconds": 800,
            "profile": "single-image",
            "adapterMode": "daisyrose",
        }))?;
        assert_eq!(untiled["profile"], "single-image");
        assert_eq!(untiled["adapterMode"], "daisyrose");
        assert_eq!(untiled["paceSource"], "x2-reference-single-image");
        assert_eq!(untiled["estimatedImageMilliseconds"], 701_220);
        assert_eq!(untiled["estimatedTextControlMilliseconds"], 15_000);
        assert_eq!(untiled["estimatedCompletionMilliseconds"], 716_220);
        assert_eq!(untiled["estimatedTotalSeconds"], 802);
        assert_eq!(untiled["estimateFits"], false);

        let tiled = plan(json!({
            "schemaVersion": 1,
            "operation": "plan-projector-capture",
            "setupAndControlSeconds": 55,
            "timeBudgetSeconds": 800,
        }))?;
        assert_eq!(tiled["profile"], "single-image-tiled");
        assert_eq!(tiled["paceSource"], "x2-reference-single-image-tiled");
        assert_eq!(
            tiled["receiptSha256"],
            "bd2c395548610d2499dece964c9d0b111d6d854cb888210e65b231f9acb84de4"
        );
        assert_eq!(tiled["observedCompletions"], 6);
        assert_eq!(tiled["longestObservedCompletionMilliseconds"], 109_096);
        assert_eq!(tiled["estimatedImageMilliseconds"], 654_576);
        assert_eq!(tiled["estimatedTextControlMilliseconds"], 15_000);
        assert_eq!(tiled["estimatedCompletionMilliseconds"], 669_576);
        assert_eq!(tiled["estimatedTotalSeconds"], 755);
        assert_eq!(tiled["estimateFits"], true);

        for bad in [
            json!({
                "schemaVersion": 2,
                "operation": "plan-projector-capture",
                "setupAndControlSeconds": 55,
            }),
            json!({
                "schemaVersion": 1,
                "operation": "plan-projector-capture",
                "setupAndControlSeconds": 0,
            }),
            json!({
                "schemaVersion": 1,
                "operation": "plan-projector-capture",
                "setupAndControlSeconds": 55,
                "timeBudgetSeconds": 29,
            }),
            json!({
                "schemaVersion": 1,
                "operation": "plan-projector-capture",
                "setupAndControlSeconds": 55,
                "timeBudgetSeconds": 901,
            }),
            json!({
                "schemaVersion": 1,
                "operation": "plan-projector-capture",
                "setupAndControlSeconds": 55,
                "measuredPaceMilliseconds": 0,
            }),
            json!({
                "schemaVersion": 1,
                "operation": "plan-projector-capture",
                "setupAndControlSeconds": 55,
                "profile": "legacy-8k",
            }),
            json!({
                "schemaVersion": 1,
                "operation": "plan-projector-capture",
                "setupAndControlSeconds": 55,
                "adapterMode": "orca",
            }),
            json!({
                "schemaVersion": 1,
                "operation": "plan-projector-capture",
                "setupAndControlSeconds": 55,
                "unknownField": true,
            }),
        ] {
            assert!(plan(bad).is_err());
        }
        Ok(())
    }

    #[test]
    fn capture_projector_request_validates_adapter_mode_and_server_pin_rules() -> crate::Result<()>
    {
        let scratch = ScratchDir::new("Bonsai-ProjCaptureValidate")?;
        let base = sample_capture_request(&scratch);

        let default_ok = validate_capture_projector_request(base.clone())?;
        assert_eq!(
            default_ok.profile,
            ProjectorCaptureProfile::SingleImageTiled
        );
        assert_eq!(default_ok.adapter_mode, AdapterMode::None);
        assert_eq!(default_ok.server_pin_scope, "compiled-prism-lock");
        assert_eq!(default_ok.budget_seconds, 300);
        assert_eq!(default_ok.cleanup_reserve_seconds, 30);
        assert!(default_ok.expected_prism_revision.is_some());

        let mut daisy_ok = base.clone();
        daisy_ok["adapterMode"] = json!("daisyrose");
        daisy_ok["daisyRoseAdapterPath"] = json!(r"C:\External\daisyrose.gguf");
        daisy_ok["profile"] = json!("single-image");
        let daisy_validated = validate_capture_projector_request(daisy_ok)?;
        assert_eq!(daisy_validated.adapter_mode, AdapterMode::DaisyRose);
        assert_eq!(
            daisy_validated.profile,
            ProjectorCaptureProfile::SingleImage
        );

        let mut missing_daisy_path = base.clone();
        missing_daisy_path["adapterMode"] = json!("daisyrose");
        assert!(validate_capture_projector_request(missing_daisy_path).is_err());

        let mut forbidden_daisy_path = base.clone();
        forbidden_daisy_path["daisyRoseAdapterPath"] = json!(r"C:\External\daisyrose.gguf");
        assert!(validate_capture_projector_request(forbidden_daisy_path).is_err());

        let mut explicit_none_with_path = base.clone();
        explicit_none_with_path["adapterMode"] = json!("none");
        explicit_none_with_path["daisyRoseAdapterPath"] = json!(r"C:\External\daisyrose.gguf");
        assert!(validate_capture_projector_request(explicit_none_with_path).is_err());

        let mut trial_missing_sha = base.clone();
        trial_missing_sha["sourceBuildTrial"] = json!(true);
        assert!(validate_capture_projector_request(trial_missing_sha).is_err());

        let mut trial_ok = base.clone();
        trial_ok["sourceBuildTrial"] = json!(true);
        trial_ok["serverSha256"] = json!("ab".repeat(32));
        let trial_validated = validate_capture_projector_request(trial_ok)?;
        assert_eq!(trial_validated.server_pin_scope, "source-built-trial");
        assert_eq!(trial_validated.expected_server_bytes, None);
        assert_eq!(trial_validated.expected_prism_revision, None);
        assert_eq!(trial_validated.expected_baseline_server_sha256, None);

        let (locked_sha, locked_bytes, _) = locked_server()?;

        let mut split_non_trial = base.clone();
        split_non_trial["bonsaiServerPath"] = json!(r"C:\External\locked-server.exe");
        assert!(validate_capture_projector_request(split_non_trial).is_err());

        let mut split_explicit_false = base.clone();
        split_explicit_false["sourceBuildTrial"] = json!(false);
        split_explicit_false["bonsaiServerPath"] = json!(r"C:\External\locked-server.exe");
        assert!(validate_capture_projector_request(split_explicit_false).is_err());

        let mut split_sha_only = base.clone();
        split_sha_only["sourceBuildTrial"] = json!(true);
        split_sha_only["serverSha256"] = json!("ab".repeat(32));
        split_sha_only["bonsaiServerSha256"] = json!(locked_sha.clone());
        assert!(validate_capture_projector_request(split_sha_only).is_err());

        let mut split_trial_locked_default = base.clone();
        split_trial_locked_default["sourceBuildTrial"] = json!(true);
        split_trial_locked_default["serverSha256"] = json!("ab".repeat(32));
        split_trial_locked_default["bonsaiServerPath"] = json!(r"C:\External\locked-server.exe");
        let split_default_validated =
            validate_capture_projector_request(split_trial_locked_default)?;
        assert_eq!(
            split_default_validated
                .expected_baseline_server_sha256
                .as_deref(),
            Some(locked_sha.as_str())
        );
        assert_eq!(
            split_default_validated.expected_baseline_server_bytes,
            Some(locked_bytes)
        );

        let custom_baseline_sha = "cd".repeat(32);
        let mut split_trial_explicit_sha = base.clone();
        split_trial_explicit_sha["sourceBuildTrial"] = json!(true);
        split_trial_explicit_sha["serverSha256"] = json!("ab".repeat(32));
        split_trial_explicit_sha["bonsaiServerPath"] = json!(r"C:\External\baseline-server.exe");
        split_trial_explicit_sha["bonsaiServerSha256"] = json!(custom_baseline_sha);
        let split_explicit_validated =
            validate_capture_projector_request(split_trial_explicit_sha)?;
        assert_eq!(
            split_explicit_validated
                .expected_baseline_server_sha256
                .as_deref(),
            Some(custom_baseline_sha.as_str())
        );
        assert_eq!(
            split_explicit_validated.expected_baseline_server_bytes,
            None
        );

        let mut split_trial_bad_sha = base.clone();
        split_trial_bad_sha["sourceBuildTrial"] = json!(true);
        split_trial_bad_sha["serverSha256"] = json!("ab".repeat(32));
        split_trial_bad_sha["bonsaiServerPath"] = json!(r"C:\External\baseline-server.exe");
        split_trial_bad_sha["bonsaiServerSha256"] = json!("not-hex");
        assert!(validate_capture_projector_request(split_trial_bad_sha).is_err());

        let mut locked_wrong_sha = base.clone();
        locked_wrong_sha["serverSha256"] = json!("00".repeat(32));
        assert!(validate_capture_projector_request(locked_wrong_sha).is_err());

        let mut locked_exact_sha = base.clone();
        locked_exact_sha["serverSha256"] = json!(locked_sha);
        assert!(validate_capture_projector_request(locked_exact_sha).is_ok());

        let mut over_300_no_reason = base.clone();
        over_300_no_reason["timeBudgetSeconds"] = json!(400);
        assert!(validate_capture_projector_request(over_300_no_reason).is_err());

        let mut over_300_with_reason = base.clone();
        over_300_with_reason["timeBudgetSeconds"] = json!(400);
        over_300_with_reason["budgetReason"] = json!("Conservative projector comparison window");
        assert!(validate_capture_projector_request(over_300_with_reason).is_ok());

        let mut same_out = base.clone();
        same_out["evidenceOutputPath"] = same_out["responsesOutputPath"].clone();
        assert!(validate_capture_projector_request(same_out).is_err());

        let mut same_proj = base.clone();
        same_proj["zwz2MmprojPath"] = same_proj["bonsaiMmprojPath"].clone();
        assert!(validate_capture_projector_request(same_proj).is_err());

        let mut unknown_field = base;
        unknown_field["extra"] = json!(1);
        assert!(validate_capture_projector_request(unknown_field).is_err());

        #[cfg(not(windows))]
        {
            let res = crate::lora_diff_audit::zwz2_screen(sample_capture_request(&scratch));
            assert_eq!(
                res.err().as_deref(),
                Some("capture-projector requires Windows.")
            );
        }
        Ok(())
    }

    #[test]
    fn promotion_eligibility_and_text_parity_enforce_fail_closed_gates() -> crate::Result<()> {
        assert!(is_promotion_eligible(
            "compiled-prism-lock",
            true,
            false,
            true,
            0,
            true,
        )?);
        assert!(!is_promotion_eligible_with_version(
            "compiled-prism-lock",
            "0.1.54",
            true,
            false,
            true,
            0,
            true,
        ));
        assert!(!is_promotion_eligible_with_version(
            "compiled-prism-lock",
            "0.1.55-rc1",
            true,
            false,
            true,
            0,
            true,
        ));
        for ver in ["0.1.55", "0.1.56", "0.2.0", "1.0.0"] {
            assert!(is_promotion_eligible_with_version(
                "compiled-prism-lock",
                ver,
                true,
                false,
                true,
                0,
                true,
            ));
        }
        assert!(!is_promotion_eligible_with_version(
            "source-built-trial",
            "0.1.55",
            true,
            false,
            true,
            0,
            true,
        ));
        assert!(!is_promotion_eligible_with_version(
            "compiled-prism-lock",
            "0.1.55",
            false,
            false,
            true,
            0,
            true,
        ));
        assert!(!is_promotion_eligible_with_version(
            "compiled-prism-lock",
            "0.1.55",
            true,
            true,
            true,
            0,
            true,
        ));
        assert!(!is_promotion_eligible_with_version(
            "compiled-prism-lock",
            "0.1.55",
            true,
            false,
            false,
            0,
            true,
        ));
        assert!(!is_promotion_eligible_with_version(
            "compiled-prism-lock",
            "0.1.55",
            true,
            false,
            true,
            1,
            true,
        ));
        assert!(!is_promotion_eligible_with_version(
            "compiled-prism-lock",
            "0.1.55",
            true,
            false,
            true,
            0,
            false,
        ));

        let ready_a = outcome("READY", ScoredAnswerStatus::Complete);
        let ready_b = outcome("READY", ScoredAnswerStatus::Complete);
        let different = outcome("READY.", ScoredAnswerStatus::Complete);
        let length_limited = outcome("READY", ScoredAnswerStatus::LengthLimited);
        assert!(evaluate_text_parity(Some(&ready_a), Some(&ready_b)));
        assert!(!evaluate_text_parity(Some(&ready_a), Some(&different)));
        assert!(!evaluate_text_parity(Some(&ready_a), Some(&length_limited)));
        assert!(!evaluate_text_parity(Some(&ready_a), None));
        assert!(!evaluate_text_parity(None, Some(&ready_b)));
        Ok(())
    }

    #[test]
    fn single_server_memory_admission_fits_both_32_gib_and_48_gib_devices() -> crate::Result<()> {
        let mut config = DiscoveryProfile::SingleImageTiled {
            prefill_row_workers: 12,
        }
        .config(PathBuf::from("projector.gguf"));
        config.base_model = Some(BaseModelProfile::Bonsai25Pq2);
        let lock = DaisyRoseLoraLock::compiled()?;

        let none_sel = single_server_vision_memory_observation(
            &config,
            None,
            20_000_000_000,
            VisionMemoryStage::Selection,
        )?;
        assert_eq!(none_sel.server_count, 1);
        assert_eq!(none_sel.adapter_payload_bytes, 0);
        assert!(none_sel.admit().is_ok());

        let daisy_sel = single_server_vision_memory_observation(
            &config,
            Some(lock.bytes),
            20_000_000_000,
            VisionMemoryStage::Selection,
        )?;
        assert_eq!(daisy_sel.server_count, 1);
        assert_eq!(daisy_sel.adapter_payload_bytes, lock.bytes);
        assert_eq!(
            daisy_sel.adapter_scratch_reserve_bytes,
            bonsai_cpu_policy::DAISYROSE_SCRATCH_HEADROOM_BYTES
        );
        assert!(daisy_sel.admit().is_ok());

        let short = single_server_vision_memory_observation(
            &config,
            Some(lock.bytes),
            daisy_sel.required_available_physical_bytes - 1,
            VisionMemoryStage::Selection,
        )?;
        assert!(short.admit().is_err());
        Ok(())
    }

    #[test]
    fn projector_evidence_and_responses_feed_dr_g2_blind_packet_cleanly() -> crate::Result<()> {
        let scratch = ScratchDir::new("Bonsai-ProjBlindPacket")?;
        let cases = crate::zwz2::cases("heldout")?;
        let base_ans = outcome(
            r#"{"grounding":"Baseline saw shapes."}"#,
            ScoredAnswerStatus::Complete,
        );
        let cand_ans = outcome(
            r#"{"grounding":"Candidate saw exact colors."}"#,
            ScoredAnswerStatus::Complete,
        );
        let pairs: Vec<_> = cases
            .iter()
            .map(|case| HeldoutCapturedPair {
                case,
                baseline: &base_ans,
                candidate: &cand_ans,
            })
            .collect();

        let daisy_lock = DaisyRoseLoraLock::compiled()?;
        for (label, lock) in [("none", None), ("daisyrose", Some(&daisy_lock))] {
            let (evidence, _contract_sha, responses) =
                build_evidence_and_responses(bonsai_cpu_policy::ZWZ2_MMPROJ_SHA256, lock, &pairs)?;
            assert_eq!(validate_evidence_header(&evidence)?, "candidate-bound");

            let ev_path = scratch.join(&format!("evidence-{label}.json"));
            let resp_path = scratch.join(&format!("responses-{label}.json"));
            let packet_path = scratch.join(&format!("packet-{label}.json"));
            let key_path = scratch.join(&format!("key-{label}.json"));
            let _ = write_pretty_json_with_sha256(&ev_path, &evidence)?;
            let _ = write_pretty_json_with_sha256(&resp_path, &responses)?;

            let blind = crate::lora_diff_audit::run(json!({
                "schemaVersion": 1,
                "operation": "dr-g2-blind-packet",
                "evidencePath": ev_path,
                "outputPath": packet_path,
                "blindConfig": {
                    "responsesPath": resp_path,
                    "blindKeyPath": key_path,
                    "blindSalt": "ab".repeat(32),
                },
            }))?;
            assert_eq!(blind["status"], "blind-packet-written");
            assert_eq!(blind["itemCount"], 3);
        }
        Ok(())
    }

    #[test]
    fn projector_chat_completion_sends_seed_42_temp_zero_and_thinking_off() -> crate::Result<()> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).map_err(|e| e.to_string())?;
        listener.set_nonblocking(true).map_err(|e| e.to_string())?;
        let port = listener.local_addr().map_err(|e| e.to_string())?.port();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop);
        let captured_payloads: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let payloads_ref = Arc::clone(&captured_payloads);
        let expected_token = "33".repeat(32);
        let token_clone = expected_token.clone();

        let join = thread::spawn(move || {
            let mut counted: Option<Vec<u8>> = None;
            while !stop_flag.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let Ok(cloned) = stream.try_clone() else {
                            break;
                        };
                        let mut reader = BufReader::new(cloned);
                        let mut req_line = String::new();
                        if reader.read_line(&mut req_line).is_err() {
                            break;
                        }
                        let mut content_length = 0_usize;
                        let mut auth_ok = false;
                        let expected_auth = format!("Bearer {token_clone}");
                        loop {
                            let mut line = String::new();
                            if reader.read_line(&mut line).is_err()
                                || line == "\r\n"
                                || line.is_empty()
                            {
                                break;
                            }
                            if let Some((name, val)) = line.split_once(':') {
                                if name.trim().eq_ignore_ascii_case("content-length") {
                                    content_length = val.trim().parse().unwrap_or(0);
                                } else if name.trim().eq_ignore_ascii_case("authorization")
                                    && val.trim() == expected_auth
                                {
                                    auth_ok = true;
                                }
                            }
                        }
                        let mut body = vec![0_u8; content_length];
                        if content_length > 0 && reader.read_exact(&mut body).is_err() {
                            break;
                        }
                        let (status, resp_json) = if !auth_ok {
                            ("401 Unauthorized", json!({"error": "unauthorized"}))
                        } else if req_line.starts_with("POST /reset ") {
                            counted = None;
                            ("200 OK", json!({"status": "ok"}))
                        } else if req_line.starts_with("POST /v1/chat/completions/input_tokens ") {
                            counted = Some(body);
                            ("200 OK", json!({"input_tokens": 12}))
                        } else if req_line.starts_with("POST /v1/chat/completions ") {
                            if counted.as_deref() != Some(body.as_slice()) {
                                ("400 Bad Request", json!({"error": "count_mismatch"}))
                            } else if let Ok(val) = serde_json::from_slice::<Value>(&body) {
                                if let Ok(mut guard) = payloads_ref.lock() {
                                    guard.push(val);
                                }
                                (
                                    "200 OK",
                                    json!({
                                        "choices": [{
                                            "index": 0,
                                            "finish_reason": "stop",
                                            "message": { "role": "assistant", "content": "READY" }
                                        }],
                                        "usage": { "prompt_tokens": 12, "completion_tokens": 1 }
                                    }),
                                )
                            } else {
                                ("400 Bad Request", json!({"error": "bad_json"}))
                            }
                        } else {
                            ("404 Not Found", json!({"error": "not_found"}))
                        };
                        if let Ok(resp_bytes) = serde_json::to_vec(&resp_json) {
                            let head = format!(
                                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                resp_bytes.len()
                            );
                            let _ = stream.write_all(head.as_bytes());
                            let _ = stream.write_all(&resp_bytes);
                            let _ = stream.flush();
                        }
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(1));
                    }
                    Err(_) => break,
                }
            }
        });

        let endpoint = CaptureEndpoint {
            port,
            token: &expected_token,
        };
        let deadline = Instant::now() + Duration::from_secs(10);
        let outcome = run_projector_chat_completion(
            &endpoint,
            TEXT_PARITY_PROMPT_TEXT,
            TEXT_PARITY_MAX_TOKENS,
            true,
            None,
            deadline,
            || Ok(()),
        );
        stop.store(true, Ordering::Relaxed);
        let _ = join.join();
        let outcome = outcome.map_err(|e| format!("Mock chat completion failed: {e:?}"))?;
        assert_eq!(outcome.canonical_text, "READY");
        assert!(matches!(
            outcome.answer_status,
            ScoredAnswerStatus::Complete
        ));

        let recorded = captured_payloads
            .lock()
            .map_err(|_| "Mock payload mutex poisoned.".to_owned())?;
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0]["seed"], 42);
        assert_eq!(recorded[0]["temperature"], 0.0);
        assert_eq!(recorded[0]["max_completion_tokens"], 64);
        assert_eq!(
            recorded[0]["chat_template_kwargs"]["enable_thinking"],
            false
        );
        assert_eq!(recorded[0]["lora"], json!([{"id": 0, "scale": 1.0}]));
        Ok(())
    }
}
