//! Windows sequential single-server execution for paired Bonsai vs ZwZ2 projector capture.

use std::{
    fs,
    net::{Ipv4Addr, TcpListener},
    path::Path,
    time::{Duration, Instant},
};

use base64::{Engine as _, engine::general_purpose::STANDARD};
use bonsai_artifacts::{ArtifactError, VerifiedFile};
use bonsai_cpu_policy::{
    Bonsai25Variant, DAISYROSE_SCRATCH_HEADROOM_BYTES, DEFAULT_IMAGE_MAX_TOKENS, DaisyRoseLoraLock,
    MmprojArtifact, VisionProjector, hardware::SnapdragonFamily, power::compare_samples,
};
use bonsai_windows_credentials::PrivateCredentials;
use bonsai_windows_process::{OwnedProcess, ProcessSpec, SystemAwakeGuard, available_memory_bytes};
use serde_json::{Value, json};

use super::super::super::gguf_adapter::{VerifyPolicy, verify_lora_gguf_with_checkpoint};
use super::super::super::readiness::ScoredAnswerStatus;
use super::super::discovery_budget::TimingReference;
use super::super::projector_capture::{
    HELDOUT_IMAGE_MAX_TOKENS, HeldoutCapturedPair, ProjectorWorkload, TEXT_PARITY_MAX_TOKENS,
    TEXT_PARITY_PROMPT_ID, TEXT_PARITY_PROMPT_TEXT, ValidatedCaptureProjectorRequest,
    build_evidence_and_responses, evaluate_text_parity, is_promotion_eligible,
    run_projector_chat_completion, single_server_vision_memory_observation,
    validate_capture_projector_request, write_pretty_json_with_sha256,
};
use super::super::{
    CandidateAdapterMeta, CaptureEndpoint, ChatCompletionOutcome, DrG2CaptureConfig,
    HttpExchangeError, VisionMemoryStage, capture_projector_artifact, wait_endpoint_ready,
};
use super::{
    CaptureScratchRoot, build_server_arguments, capture_deadlines, capture_settings,
    original_owner_expired, server_job_memory_limit_bytes, server_memory, stop_server,
    unexpected_server_exit_error, validate_regular_external_file, verify_helper, verify_model,
    verify_server,
};

struct VerifiedDaisyRose {
    lock: DaisyRoseLoraLock,
    candidate_meta: CandidateAdapterMeta,
    _guard: VerifiedFile,
}

struct ArmPromptRecord {
    outcome: Option<ChatCompletionOutcome>,
    power_before: Value,
    power_after: Value,
    request_wall_ms: u128,
    missed_facts: Option<Vec<String>>,
    error: Option<String>,
}

struct ArmRunResult {
    launch_settings: Value,
    prelaunch_memory: Value,
    server_power: Value,
    text_parity: Option<ArmPromptRecord>,
    heldout: Vec<ArmPromptRecord>,
    power_samples: Vec<Value>,
    server_memory: Value,
    lingering: Option<usize>,
    stop_error: Option<String>,
    budget_exceeded: bool,
}

fn verify_variant_projector(
    path: &Path,
    variant: VisionProjector,
    label: &str,
    mut checkpoint: impl FnMut() -> crate::Result<()>,
) -> crate::Result<(MmprojArtifact, VerifiedFile)> {
    validate_regular_external_file(path, label)?;
    let artifact = capture_projector_artifact(path, variant)?;
    let guard = VerifiedFile::verify_with(path, artifact.bytes, &artifact.sha256, || {
        checkpoint().map_err(|_| ArtifactError::Cancelled)
    })
    .map_err(|error| format!("Verify {label}: {error}"))?;
    Ok((artifact, guard))
}

fn verify_daisyrose_adapter(
    path: &Path,
    lock: DaisyRoseLoraLock,
    mut checkpoint: impl FnMut() -> crate::Result<()>,
) -> crate::Result<VerifiedDaisyRose> {
    validate_regular_external_file(path, "daisyRoseAdapterPath")?;
    if lock.base_model_sha256 != Bonsai25Variant::Pq2.sha256() {
        return Err("Compiled DaisyRose lock does not target Bonsai 2.5 PQ2.".into());
    }
    let verification = verify_lora_gguf_with_checkpoint(
        path,
        &VerifyPolicy {
            expected_sha256: Some(lock.sha256.clone()),
            expected_envelope: None,
            require_npu_friendly: true,
            require_no_grouped_ssm: true,
            max_allowed_rank: Some(usize::from(lock.max_rank)),
        },
        &mut checkpoint,
    )?;
    if verification["verified"] != true {
        return Err("daisyRoseAdapterPath failed verify-adapter checks.".into());
    }
    let bytes = verification["bytes"]
        .as_u64()
        .ok_or("Verified DaisyRose adapter missing byte count.")?;
    let max_rank = verification["maxRank"]
        .as_u64()
        .and_then(|v| u16::try_from(v).ok())
        .ok_or("Verified DaisyRose adapter missing maxRank.")?;
    let pair_count = verification["pairCount"]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or("Verified DaisyRose adapter missing pairCount.")?;
    if bytes != lock.bytes || max_rank != lock.max_rank || pair_count != lock.target_count {
        return Err(
            "daisyRoseAdapterPath metadata differs from the compiled DaisyRose lock.".into(),
        );
    }
    let guard = VerifiedFile::verify_with(path, lock.bytes, &lock.sha256, || {
        checkpoint().map_err(|_| ArtifactError::Cancelled)
    })
    .map_err(|error| format!("Retain verified DaisyRose adapter: {error}"))?;
    Ok(VerifiedDaisyRose {
        candidate_meta: CandidateAdapterMeta {
            sha256: lock.sha256.clone(),
            max_rank: Some(lock.max_rank),
            target_count: Some(lock.target_count),
        },
        lock,
        _guard: guard,
    })
}

fn arm_prompt_json(record: &ArmPromptRecord) -> Value {
    match &record.outcome {
        Some(outcome) => json!({
            "responseSha256": outcome.response_sha256,
            "answer": outcome.canonical_text,
            "answerStatus": outcome.answer_status,
            "finishReason": outcome.finish_reason,
            "promptTokens": outcome.prompt_tokens,
            "completionTokens": outcome.completion_tokens,
            "wallMilliseconds": outcome.wall_milliseconds,
            "requestWallMilliseconds": record.request_wall_ms,
            "missedFacts": record.missed_facts,
            "powerBefore": record.power_before,
            "powerAfter": record.power_after,
            "error": record.error,
        }),
        None => json!({
            "responseSha256": null,
            "answer": null,
            "answerStatus": null,
            "finishReason": null,
            "promptTokens": null,
            "completionTokens": null,
            "wallMilliseconds": null,
            "requestWallMilliseconds": record.request_wall_ms,
            "missedFacts": null,
            "powerBefore": record.power_before,
            "powerAfter": record.power_after,
            "error": record.error,
        }),
    }
}

fn projector_identity_json(variant: &str, artifact: &MmprojArtifact) -> Value {
    json!({
        "variant": variant,
        "bytes": artifact.bytes,
        "sha256": artifact.sha256,
        "matchedExpectedSha256": true,
        "repository": artifact.repository,
        "revision": artifact.revision,
        "filename": artifact.filename,
        "imageMaxTokens": DEFAULT_IMAGE_MAX_TOKENS,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "Runs one sequential projector server arm with explicit credentials, memory admission, and shutdown."
)]
fn run_projector_arm(
    arm_label: &str,
    arm_dir: &Path,
    arm_config: &DrG2CaptureConfig,
    projector: &MmprojArtifact,
    daisyrose: Option<&VerifiedDaisyRose>,
    cases: &[crate::zwz2::Case],
    workload: &mut ProjectorWorkload,
    inference_deadline: Instant,
    shutdown_deadline: Instant,
) -> crate::Result<ArmRunResult> {
    let checkpoint = || -> crate::Result<()> {
        crate::startup_cancel::checkpoint()?;
        if Instant::now() >= inference_deadline {
            return Err(format!(
                "Projector capture {arm_label} arm exceeded the work deadline."
            ));
        }
        Ok(())
    };
    checkpoint()?;
    fs::create_dir(arm_dir).map_err(|e| format!("Create {arm_label} scratch dir: {e}"))?;
    let credentials = PrivateCredentials::create(arm_dir)
        .map_err(|e| format!("Create {arm_label} private credentials: {e}"))?;
    let socket = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .map_err(|e| format!("Bind {arm_label} loopback port: {e}"))?;
    let port = socket
        .local_addr()
        .map_err(|e| format!("Inspect {arm_label} loopback port: {e}"))?
        .port();
    if port < 1024 {
        return Err(format!(
            "Allocated privileged port {port} for {arm_label} arm."
        ));
    }

    let has_daisy = daisyrose.is_some();
    let adapter_bytes = daisyrose.map(|d| d.lock.bytes);
    let adapter_sha = daisyrose.map_or("", |d| d.lock.sha256.as_str());
    let args = build_server_arguments(
        arm_config,
        port,
        credentials.backend_path(),
        has_daisy,
        adapter_bytes.unwrap_or(0),
        adapter_sha,
    )?;
    let launch_settings = capture_settings(&args);

    let mut memory_limit_bytes = server_job_memory_limit_bytes(arm_config, true)?;
    if let Some(bytes) = adapter_bytes {
        let extra = bytes
            .checked_add(DAISYROSE_SCRATCH_HEADROOM_BYTES)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or("DaisyRose server Job memory calculation overflowed.")?;
        memory_limit_bytes = memory_limit_bytes
            .checked_add(extra)
            .ok_or("DaisyRose server Job memory calculation overflowed.")?;
    }

    let available_bytes = available_memory_bytes()
        .map_err(|e| format!("Read available physical memory before {arm_label}: {e}"))?;
    let prelaunch = single_server_vision_memory_observation(
        arm_config,
        adapter_bytes,
        available_bytes,
        VisionMemoryStage::BeforeSpawn,
    )?;
    prelaunch.admit()?;
    checkpoint()?;
    if !workload.fits(inference_deadline.saturating_duration_since(Instant::now())) {
        return Err(format!(
            "Remaining projector requests cannot fit before {arm_label} launch."
        ));
    }

    let spec = ProcessSpec {
        executable: arm_config.server_path.clone(),
        arguments: args,
        working_directory: arm_dir.to_owned(),
        stdout: arm_dir.join("stdout.log"),
        stderr: arm_dir.join("stderr.log"),
        memory_limit_bytes,
        active_process_limit: 1,
    };
    drop(socket);
    let power_before_server = crate::host_cpu::power_snapshot();
    let process = OwnedProcess::start(&spec)
        .map_err(|e| format!("Launch {arm_label} prism-inference-server: {e}"))?;

    let check = || -> crate::Result<()> {
        crate::startup_cancel::checkpoint()?;
        if let Some(code) = process.try_wait().map_err(|e| e.to_string())? {
            return Err(unexpected_server_exit_error(arm_label, code, &spec.stderr));
        }
        Ok(())
    };
    let endpoint = CaptureEndpoint {
        port,
        token: credentials.backend_key(),
    };
    let candidate_meta = daisyrose.map(|d| &d.candidate_meta);

    let mut text_parity: Option<ArmPromptRecord> = None;
    let mut heldout = Vec::with_capacity(cases.len());
    let mut power_samples = Vec::with_capacity(1 + cases.len());
    let mut budget_exceeded = false;

    let exec_result = wait_endpoint_ready(
        &endpoint,
        candidate_meta,
        Some(&projector.sha256),
        inference_deadline,
        check,
    )
    .and_then(|()| -> crate::Result<()> {
        // 1. Short Thinking-OFF text-parity control prompt.
        if !workload.fits(inference_deadline.saturating_duration_since(Instant::now())) {
            budget_exceeded = true;
            return Ok(());
        }
        let power_before = crate::host_cpu::power_snapshot();
        let req_started = Instant::now();
        let response = run_projector_chat_completion(
            &endpoint,
            TEXT_PARITY_PROMPT_TEXT,
            TEXT_PARITY_MAX_TOKENS,
            has_daisy,
            None,
            inference_deadline,
            check,
        );
        let req_elapsed = req_started.elapsed();
        let req_wall_ms = req_elapsed.as_millis();
        let power_after = crate::host_cpu::power_snapshot();
        power_samples.push(json!({"powerBefore": power_before, "powerAfter": power_after}));
        match response {
            Ok(outcome) => {
                workload.completed_control(req_elapsed);
                text_parity = Some(ArmPromptRecord {
                    outcome: Some(outcome),
                    power_before,
                    power_after,
                    request_wall_ms: req_wall_ms,
                    missed_facts: None,
                    error: None,
                });
            }
            Err(HttpExchangeError::DeadlineExpired) => {
                budget_exceeded = true;
                text_parity = Some(ArmPromptRecord {
                    outcome: None,
                    power_before,
                    power_after,
                    request_wall_ms: req_wall_ms,
                    missed_facts: None,
                    error: Some("Work deadline expired during text-parity control.".into()),
                });
                return Ok(());
            }
            Err(HttpExchangeError::Fatal(detail)) => return Err(detail),
        }

        // 2. All three frozen held-out ZwZ2 cases (Thinking OFF, 128 tokens, seed 42, temp 0.0).
        for case in cases {
            if !workload.fits(inference_deadline.saturating_duration_since(Instant::now())) {
                budget_exceeded = true;
                break;
            }
            let image_url = format!("data:image/png;base64,{}", STANDARD.encode(case.png()));
            let p_before = crate::host_cpu::power_snapshot();
            let c_started = Instant::now();
            let c_resp = run_projector_chat_completion(
                &endpoint,
                &case.prompt_text,
                HELDOUT_IMAGE_MAX_TOKENS,
                has_daisy,
                Some(&image_url),
                inference_deadline,
                check,
            );
            let image_elapsed = c_started.elapsed();
            let c_wall_ms = image_elapsed.as_millis();
            let p_after = crate::host_cpu::power_snapshot();
            power_samples.push(json!({"powerBefore": p_before, "powerAfter": p_after}));
            match c_resp {
                Ok(outcome) => {
                    workload.completed_image(image_elapsed);
                    let missed_facts =
                        if matches!(outcome.answer_status, ScoredAnswerStatus::Complete) {
                            case.missed_facts(&outcome.canonical_text)
                        } else {
                            None
                        };
                    heldout.push(ArmPromptRecord {
                        outcome: Some(outcome),
                        power_before: p_before,
                        power_after: p_after,
                        request_wall_ms: c_wall_ms,
                        missed_facts,
                        error: None,
                    });
                }
                Err(HttpExchangeError::DeadlineExpired) => {
                    budget_exceeded = true;
                    heldout.push(ArmPromptRecord {
                        outcome: None,
                        power_before: p_before,
                        power_after: p_after,
                        request_wall_ms: c_wall_ms,
                        missed_facts: None,
                        error: Some("Work deadline expired during held-out image request.".into()),
                    });
                    break;
                }
                Err(HttpExchangeError::Fatal(detail)) => return Err(detail),
            }
        }
        Ok(())
    });

    let memory = server_memory(&process);
    let stop = stop_server(&process, shutdown_deadline);
    let lingering = process
        .active_processes()
        .ok()
        .and_then(|count| usize::try_from(count).ok());
    let stop_error = stop.as_ref().err().map(ToString::to_string);
    drop(process);
    drop(credentials);
    let power_after_server = crate::host_cpu::power_snapshot();

    exec_result?;
    stop.map_err(|e| format!("Stop {arm_label} server: {e}"))?;
    if lingering != Some(0) {
        return Err(format!(
            "Projector capture {arm_label} server cleanup left {lingering:?} active processes."
        ));
    }

    Ok(ArmRunResult {
        launch_settings,
        prelaunch_memory: json!(prelaunch),
        server_power: json!({"powerBefore": power_before_server, "powerAfter": power_after_server}),
        text_parity,
        heldout,
        power_samples,
        server_memory: memory,
        lingering,
        stop_error,
        budget_exceeded,
    })
}

fn collect_heldout_pairs<'a>(
    cases: &'a [crate::zwz2::Case],
    arm_a: &'a ArmRunResult,
    arm_b: &'a ArmRunResult,
) -> (Vec<HeldoutCapturedPair<'a>>, bool, Vec<Value>) {
    let mut pairs = Vec::with_capacity(cases.len());
    let mut all_complete = true;
    let mut diagnostic_facts = Vec::with_capacity(cases.len());

    for (idx, case) in cases.iter().enumerate() {
        let base_rec = arm_a.heldout.get(idx);
        let cand_rec = arm_b.heldout.get(idx);
        let base_out = base_rec.and_then(|r| r.outcome.as_ref());
        let cand_out = cand_rec.and_then(|r| r.outcome.as_ref());

        let base_complete =
            base_out.is_some_and(|o| matches!(o.answer_status, ScoredAnswerStatus::Complete));
        let cand_complete =
            cand_out.is_some_and(|o| matches!(o.answer_status, ScoredAnswerStatus::Complete));
        if !base_complete || !cand_complete {
            all_complete = false;
        }
        if let (Some(base), Some(cand)) = (base_out, cand_out) {
            pairs.push(HeldoutCapturedPair {
                case,
                baseline: base,
                candidate: cand,
            });
        }

        let format_arm = |rec: Option<&ArmPromptRecord>| -> Value {
            match rec {
                Some(r) => {
                    let mut val = arm_prompt_json(r);
                    if let Some(obj) = val.as_object_mut() {
                        let matched_count = r
                            .missed_facts
                            .as_ref()
                            .map(|missed| case.expected_answer.len().saturating_sub(missed.len()));
                        obj.insert("matchedFacts".to_owned(), json!(matched_count));
                    }
                    val
                }
                None => Value::Null,
            }
        };

        diagnostic_facts.push(json!({
            "promptId": case.prompt_id,
            "promptSha256": case.prompt_sha256(),
            "imageSha256": case.image_sha256,
            "category": case.category,
            "maxCompletionTokens": HELDOUT_IMAGE_MAX_TOKENS,
            "requiredFacts": case.expected_answer.len(),
            "baseline": format_arm(base_rec),
            "candidate": format_arm(cand_rec),
        }));
    }

    (pairs, all_complete, diagnostic_facts)
}

#[expect(
    clippy::too_many_lines,
    reason = "Owns sequential projector capture intake, both server arms, cleanup, artifacts, and Contract B receipt."
)]
pub(in super::super) fn capture_projector(value: Value) -> crate::Result<Value> {
    let started = Instant::now();
    let validated: ValidatedCaptureProjectorRequest = validate_capture_projector_request(value)?;
    let budget_seconds = validated.budget_seconds;
    let reserve = validated.cleanup_reserve_seconds;
    let clock_config = DrG2CaptureConfig {
        owner_started_tick: validated.request.owner_started_tick,
        owner_started_utc: validated.request.owner_started_utc.clone(),
        owner_clock_frequency: validated.request.owner_clock_frequency,
        work_deadline_tick: validated.request.work_deadline_tick,
        ..Default::default()
    };
    let (owner_clock, owner_deadline, shutdown_deadline, inference_deadline) =
        capture_deadlines(&clock_config, started, budget_seconds, reserve)?;
    if owner_deadline.saturating_duration_since(started)
        < Duration::from_secs(validated.request.estimated_total_seconds)
    {
        return Err(
            "The declared capture-projector estimate cannot fit the remaining owner allowance."
                .into(),
        );
    }

    let owner_power_before = crate::host_cpu::power_snapshot();
    let host_identity = crate::host_cpu::host_identity_snapshot();
    let family = host_identity["processor_name"]
        .as_str()
        .and_then(SnapdragonFamily::from_processor_name)
        .filter(|_| cfg!(target_arch = "aarch64"))
        .ok_or(
            "capture-projector requires native Windows ARM64 with observed X1 or X2 Elite Extreme hardware.",
        )?;
    let device_model = family.device_model();

    let _awake_guard = SystemAwakeGuard::acquire()
        .map_err(|error| format!("Failed to acquire Windows idle-sleep inhibition: {error}"))?;
    let checkpoint = || -> crate::Result<()> {
        crate::startup_cancel::checkpoint()?;
        if Instant::now() >= inference_deadline {
            return Err("Projector capture preparation exceeded the work deadline.".into());
        }
        Ok(())
    };

    let (helper_bytes, helper_sha256) = verify_helper(checkpoint)?;
    validate_regular_external_file(&validated.request.server_path, "serverPath")?;
    validate_regular_external_file(&validated.request.model_path, "modelPath")?;

    let prefill_row_workers = SnapdragonFamily::default_native_row_worker_budget(Some(family)).1;
    let discovery_profile = validated.profile.discovery_profile(prefill_row_workers);
    let mut base_config = DrG2CaptureConfig {
        server_path: validated.request.server_path.clone(),
        server_sha256: Some(validated.expected_server_sha256.clone()),
        model_path: validated.request.model_path.clone(),
        owner_started_tick: validated.request.owner_started_tick,
        owner_started_utc: validated.request.owner_started_utc.clone(),
        owner_clock_frequency: validated.request.owner_clock_frequency,
        work_deadline_tick: validated.request.work_deadline_tick,
        ..discovery_profile.config(validated.request.bonsai_mmproj_path.clone())
    };
    let adapter = if let Some(adapter_path) = &validated.request.daisy_rose_adapter_path {
        base_config.candidate_adapter_path = adapter_path.clone();
        base_config.selected_scale = 1.0;
        Some((adapter_path, DaisyRoseLoraLock::compiled()?))
    } else {
        None
    };

    let reference = TimingReference::for_profile(discovery_profile)?;
    let mut workload = ProjectorWorkload::new(reference.projected_pace(&json!(device_model)));
    let declared_work = Duration::from_secs(
        validated
            .request
            .estimated_total_seconds
            .saturating_sub(reserve),
    );
    if !workload
        .fits(declared_work.min(inference_deadline.saturating_duration_since(Instant::now())))
    {
        return Err("Six held-out images and two text controls cannot fit the declared projector workload before cleanup.".into());
    }
    let available_before = available_memory_bytes()
        .map_err(|e| format!("Read available physical memory before projector intake: {e}"))?;
    let preflight_memory = single_server_vision_memory_observation(
        &base_config,
        adapter.as_ref().map(|(_, lock)| lock.bytes),
        available_before,
        VisionMemoryStage::Selection,
    )?;
    preflight_memory.admit()?;
    checkpoint()?;

    let (model_bytes, model_sha256, _model_guard) = verify_model(&base_config, checkpoint)?;
    let (server_bytes, server_sha256, _server_guard) = verify_server(&base_config, checkpoint)?;
    if let Some(expected_bytes) = validated.expected_server_bytes
        && server_bytes != expected_bytes
    {
        return Err("Server byte count differs from the compiled Prism lock.".into());
    }
    let (arm_a_config, _baseline_server_guard, baseline_server_identity) =
        if let Some(baseline_path) = &validated.request.bonsai_server_path {
            validate_regular_external_file(baseline_path, "bonsaiServerPath")?;
            let mut cfg = base_config.clone();
            cfg.server_path = baseline_path.clone();
            cfg.server_sha256 = validated.expected_baseline_server_sha256.clone();
            let (baseline_bytes, baseline_sha256, baseline_guard) =
                verify_server(&cfg, checkpoint)?;
            if let Some(expected_bytes) = validated.expected_baseline_server_bytes
                && baseline_bytes != expected_bytes
            {
                return Err(
                    "Baseline server byte count differs from the compiled Prism lock.".into(),
                );
            }
            let baseline_source_trial = validated.expected_baseline_server_bytes.is_none();
            let identity = json!({
                "bytes": baseline_bytes,
                "sha256": baseline_sha256,
                "matchedExpectedSha256": true,
                "sourceBuildTrial": baseline_source_trial,
                "serverPinScope": if baseline_source_trial {
                    "source-built-trial"
                } else {
                    "compiled-prism-lock"
                },
            });
            (cfg, baseline_guard, Some(identity))
        } else {
            (base_config.clone(), None, None)
        };
    let (bonsai_proj, _bonsai_guard) = verify_variant_projector(
        &validated.request.bonsai_mmproj_path,
        VisionProjector::Bonsai,
        "bonsaiMmprojPath",
        checkpoint,
    )?;
    let (zwz2_proj, _zwz2_guard) = verify_variant_projector(
        &validated.request.zwz2_mmproj_path,
        VisionProjector::Zwz2,
        "zwz2MmprojPath",
        checkpoint,
    )?;
    let daisyrose = adapter
        .map(|(path, lock)| verify_daisyrose_adapter(path, lock, checkpoint))
        .transpose()?;
    if let Some(d) = &daisyrose {
        base_config.candidate_adapter_sha256 = Some(d.lock.sha256.clone());
    }

    let cases = crate::zwz2::cases("heldout")?;
    if cases.len() != 3 {
        return Err("The frozen ZwZ2 held-out workload requires three cases.".into());
    }

    checkpoint()?;

    let scratch = CaptureScratchRoot::new()?;
    let scratch_path = scratch.path().to_path_buf();

    // Sequential Arm A (baseline: Bonsai Q8_0 projector).
    let arm_a = run_projector_arm(
        "baseline",
        &scratch.path().join("baseline"),
        &arm_a_config,
        &bonsai_proj,
        daisyrose.as_ref(),
        &cases,
        &mut workload,
        inference_deadline,
        shutdown_deadline,
    )?;

    // Sequential Arm B (candidate: ZwZ2 Q8_0 projector).
    let mut arm_b_config = base_config.clone();
    arm_b_config.mmproj_path = Some(validated.request.zwz2_mmproj_path.clone());
    let arm_b = if arm_a.budget_exceeded
        || !workload.fits(inference_deadline.saturating_duration_since(Instant::now()))
    {
        ArmRunResult {
            launch_settings: Value::Null,
            prelaunch_memory: Value::Null,
            server_power: Value::Null,
            text_parity: None,
            heldout: Vec::new(),
            power_samples: Vec::new(),
            server_memory: Value::Null,
            lingering: Some(0),
            stop_error: None,
            budget_exceeded: true,
        }
    } else {
        run_projector_arm(
            "candidate",
            &scratch.path().join("candidate"),
            &arm_b_config,
            &zwz2_proj,
            daisyrose.as_ref(),
            &cases,
            &mut workload,
            inference_deadline,
            shutdown_deadline,
        )?
    };

    drop(scratch);
    let scratch_removed = fs::symlink_metadata(&scratch_path)
        .is_err_and(|err| err.kind() == std::io::ErrorKind::NotFound);
    if !scratch_removed {
        return Err("Projector capture scratch cleanup is unconfirmed.".into());
    }

    let lingering_server_count = arm_a
        .lingering
        .unwrap_or(1)
        .saturating_add(arm_b.lingering.unwrap_or(1));
    if lingering_server_count != 0 {
        return Err(format!(
            "Projector capture cleanup left {lingering_server_count} active server process(es)."
        ));
    }

    let text_a_out = arm_a.text_parity.as_ref().and_then(|r| r.outcome.as_ref());
    let text_b_out = arm_b.text_parity.as_ref().and_then(|r| r.outcome.as_ref());
    let text_parity_matched = evaluate_text_parity(text_a_out, text_b_out);
    let text_both_complete = text_a_out
        .is_some_and(|o| matches!(o.answer_status, ScoredAnswerStatus::Complete))
        && text_b_out.is_some_and(|o| matches!(o.answer_status, ScoredAnswerStatus::Complete));

    let (pairs, heldout_complete, heldout_diagnostic_facts) =
        collect_heldout_pairs(&cases, &arm_a, &arm_b);

    let (evidence, contract_sha256, blind_responses) = build_evidence_and_responses(
        &zwz2_proj.sha256,
        daisyrose.as_ref().map(|d| &d.lock),
        &pairs,
    )?;
    let responses_sha256 =
        write_pretty_json_with_sha256(&validated.request.responses_output_path, &blind_responses)?;
    let evidence_sha256 =
        write_pretty_json_with_sha256(&validated.request.evidence_output_path, &evidence)?;

    let mut all_power_samples = arm_a.power_samples.clone();
    all_power_samples.extend(arm_b.power_samples.iter().cloned());
    let arm_power_comparison = compare_samples(&all_power_samples);

    let owner_power_after = crate::host_cpu::power_snapshot();
    let owner_finished = Instant::now();
    let owner_clock_expired = original_owner_expired(owner_clock.as_ref());
    let owner_deadline_exceeded = owner_finished >= owner_deadline || owner_clock_expired;
    let budget_exceeded = arm_a.budget_exceeded || arm_b.budget_exceeded || owner_deadline_exceeded;

    let status = if owner_deadline_exceeded {
        "owner-deadline-exceeded"
    } else if budget_exceeded {
        "budget-exceeded-incomplete"
    } else if text_both_complete && heldout_complete && pairs.len() == cases.len() {
        "capture-completed"
    } else {
        "scored-answers-incomplete"
    };
    let completed = status == "capture-completed";
    let promotion_eligible = is_promotion_eligible(
        validated.server_pin_scope,
        completed,
        owner_deadline_exceeded,
        text_parity_matched,
        lingering_server_count,
        scratch_removed,
    )?;

    let adapter_identity = match &daisyrose {
        Some(d) => json!({
            "mode": "daisyrose",
            "bytes": d.lock.bytes,
            "sha256": d.lock.sha256,
            "maxRank": d.lock.max_rank,
            "targetCount": d.lock.target_count,
            "envelope": d.lock.envelope,
            "dtype": d.lock.dtype,
            "scale": 1.0,
            "matchedExpectedSha256": true,
        }),
        None => Value::Null,
    };

    let mut receipt = json!({
        "schemaVersion": 1,
        "operation": "capture-projector",
        "status": status,
        "completed": completed,
        "budgetExceeded": budget_exceeded,
        "ownerDeadlineExceeded": owner_deadline_exceeded,
        "adapterMode": validated.adapter_mode.as_str(),
        "profile": validated.profile.as_str(),
        "serverPinScope": validated.server_pin_scope,
        "promotionEligible": promotion_eligible,
        "expectedPrismRevision": validated.expected_prism_revision,
        "timeBudgetSeconds": budget_seconds,
        "estimatedTotalSeconds": validated.request.estimated_total_seconds,
        "budgetReason": validated.request.budget_reason,
        "cleanupReserveSeconds": reserve,
        "ownerElapsedMilliseconds": u64::try_from(owner_finished.duration_since(started).as_millis()).unwrap_or(u64::MAX),
        "ownerClock": owner_clock.as_ref().map(super::super::OwnerClockBudget::receipt_json),
        "ownerPowerBefore": owner_power_before,
        "ownerPowerAfter": owner_power_after,
        "serverPower": {"baseline": arm_a.server_power, "candidate": arm_b.server_power},
        "armPowerComparison": arm_power_comparison,
        "hostIdentity": host_identity,
        "deviceModel": device_model,
        "helperIdentity": {
            "bytes": helper_bytes,
            "sha256": helper_sha256,
        },
        "modelIdentity": {
            "bytes": model_bytes,
            "sha256": model_sha256,
            "matchedExpectedSha256": true,
        },
        "serverIdentity": {
            "bytes": server_bytes,
            "sha256": server_sha256,
            "matchedExpectedSha256": true,
            "sourceBuildTrial": validated.source_build_trial,
        },
        "adapterIdentity": adapter_identity,
        "projectorPairIdentity": {
            "baseline": projector_identity_json("bonsai", &bonsai_proj),
            "candidate": projector_identity_json("zwz2", &zwz2_proj),
        },
        "serverLaunchSettings": {
            "baseline": arm_a.launch_settings,
            "candidate": arm_b.launch_settings,
        },
        "textParityControl": {
            "promptId": TEXT_PARITY_PROMPT_ID,
            "promptSha256": crate::identity::sha256(TEXT_PARITY_PROMPT_TEXT.as_bytes()),
            "enableThinking": false,
            "maxCompletionTokens": TEXT_PARITY_MAX_TOKENS,
            "seed": 42,
            "temperature": 0.0,
            "matched": text_parity_matched,
            "baseline": arm_a.text_parity.as_ref().map(arm_prompt_json),
            "candidate": arm_b.text_parity.as_ref().map(arm_prompt_json),
        },
        "textParityMatched": text_parity_matched,
        "heldoutDiagnosticFacts": heldout_diagnostic_facts,
        "contractSha256": contract_sha256,
        "evidenceSha256": evidence_sha256,
        "responsesSha256": responses_sha256,
        "serverMemory": {
            "scope": "Sequential single-server execution. Final process counters and lifetime peaks sampled immediately before each server shutdown. Null is unknown.",
            "baseline": arm_a.server_memory,
            "candidate": arm_b.server_memory,
        },
        "visionMemoryAdmission": {
            "beforeIntake": preflight_memory,
            "baselineBeforeSpawn": arm_a.prelaunch_memory,
            "candidateBeforeSpawn": arm_b.prelaunch_memory,
        },
        "serverStopError": {
            "baseline": arm_a.stop_error,
            "candidate": arm_b.stop_error,
        },
        "lingeringServerCount": lingering_server_count,
        "scratchRemoved": scratch_removed,
    });

    if let Some(baseline_id) = baseline_server_identity
        && let Some(obj) = receipt.as_object_mut()
    {
        obj.insert("baselineServerIdentity".to_owned(), baseline_id);
    }

    if let Some(output_path) = &validated.request.output_path {
        let _ = write_pretty_json_with_sha256(output_path, &receipt)?;
    }

    Ok(receipt)
}
