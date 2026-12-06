//! Windows process, power and input ownership for DR-G2 capture.

use std::{
    fs,
    io::Read as _,
    net::{Ipv4Addr, TcpListener},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use bonsai_artifacts::{ArtifactError, VerifiedFile};
use bonsai_cpu_policy::{
    DAISYROSE_SCRATCH_HEADROOM_BYTES, DEFAULT_IMAGE_MAX_TOKENS, MMPROJ_RESERVE_BYTES,
    MmprojArtifact,
    context::{HOST_RESERVE_BYTES, STARTUP_RESERVE_BYTES},
};
use bonsai_windows_process::{OwnedProcess, available_memory_bytes};
use serde_json::{Value, json};

mod discovery;
pub(super) use discovery::discover;

use super::super::gguf_adapter::{VerifyPolicy, verify_lora_gguf_with_checkpoint};
use super::{
    CLEANUP_RESERVE_SECONDS, CandidateAdapterMeta, CaptureEndpoint, DrG2CaptureConfig,
    OwnerClockBudget, Request, bounded_utf8_preview, capture_against_endpoints_inner,
    capture_projector_artifact, compiled_orca_adapter_sha256, effective_time_budget_seconds,
    load_supplement_inputs,
    server_arguments::{build_server_arguments, calibrated_server_memory_bytes, capture_settings},
};

const SERVER_STOP_TIMEOUT: Duration = Duration::from_secs(10);
const OWNER_RETENTION_RESERVE_SECONDS: u64 = 10;
const SERVER_JOB_MEMORY_LIMIT_BYTES: usize = 12_348_030_976;

struct VerifiedCandidate {
    metadata: CandidateAdapterMeta,
    bytes: u64,
    factor_profile: Value,
    _guard: VerifiedFile,
    _orca_guard: Option<VerifiedFile>,
}

fn validate_regular_external_file(path: &Path, label: &str) -> crate::Result<()> {
    bonsai_artifacts::validate_external_path(path).map_err(|e| format!("{label}: {e}"))?;
    let meta = fs::symlink_metadata(path).map_err(|e| format!("{label}: {e}"))?;
    if !meta.is_file() || bonsai_artifacts::is_redirect(&meta) || meta.len() == 0 {
        return Err(format!(
            "{label} must refer to a non-empty regular non-reparse file."
        ));
    }
    Ok(())
}

fn verify_capture_inputs(
    config: &DrG2CaptureConfig,
    mut checkpoint: impl FnMut() -> crate::Result<()>,
) -> crate::Result<VerifiedCandidate> {
    validate_regular_external_file(&config.server_path, "captureConfig.serverPath")?;
    validate_regular_external_file(&config.model_path, "captureConfig.modelPath")?;
    validate_regular_external_file(
        &config.candidate_adapter_path,
        "captureConfig.candidateAdapterPath",
    )?;
    if let Some(sup_ev) = &config.supplement_evidence_path {
        validate_regular_external_file(sup_ev, "captureConfig.supplementEvidencePath")?;
    }
    if let Some(sup_resp) = &config.supplement_responses_path {
        validate_regular_external_file(sup_resp, "captureConfig.supplementResponsesPath")?;
    }
    let orca_guard = if let Some(orca_path) = &config.orca_adapter_path {
        validate_regular_external_file(orca_path, "captureConfig.orcaAdapterPath")?;
        let bytes = fs::metadata(orca_path)
            .map_err(|error| format!("Inspect capture Orca adapter: {error}"))?
            .len();
        let expected_orca = compiled_orca_adapter_sha256()?;
        Some(
            VerifiedFile::verify_with(orca_path, bytes, &expected_orca, || {
                checkpoint().map_err(|_| ArtifactError::Cancelled)
            })
            .map_err(|error| format!("Verify capture Orca adapter: {error}"))?,
        )
    } else {
        None
    };

    let verification = verify_lora_gguf_with_checkpoint(
        &config.candidate_adapter_path,
        &VerifyPolicy {
            expected_sha256: config.candidate_adapter_sha256.clone(),
            expected_envelope: None,
            require_npu_friendly: false,
            require_no_grouped_ssm: true,
            max_allowed_rank: Some(64),
        },
        &mut checkpoint,
    )?;
    if verification["verified"] != true {
        return Err("captureConfig.candidateAdapterPath failed verify-adapter checks.".into());
    }
    let bytes = verification["bytes"]
        .as_u64()
        .ok_or("Verified candidate adapter missing byte count.")?;
    let sha256 = verification["sha256"]
        .as_str()
        .filter(|s| crate::identity::is_lower_hex(s, 64))
        .ok_or("Verified candidate adapter missing valid SHA-256.")?
        .to_owned();
    let verified_max_rank = verification["maxRank"]
        .as_u64()
        .and_then(|v| u16::try_from(v).ok())
        .ok_or("Verified candidate adapter missing valid maxRank.")?;
    let verified_target_count = verification["pairCount"]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or("Verified candidate adapter missing valid pairCount.")?;
    if let Some(expected_rank) = config.candidate_max_rank
        && expected_rank != verified_max_rank
    {
        return Err(format!(
            "captureConfig.candidateMaxRank ({expected_rank}) disagrees with verified adapter ({verified_max_rank})."
        ));
    }
    if let Some(expected_count) = config.candidate_target_count
        && expected_count != verified_target_count
    {
        return Err(format!(
            "captureConfig.candidateTargetCount ({expected_count}) disagrees with verified adapter ({verified_target_count})."
        ));
    }

    let guard = VerifiedFile::verify_with(&config.candidate_adapter_path, bytes, &sha256, || {
        checkpoint().map_err(|_| ArtifactError::Cancelled)
    })
    .map_err(|error| format!("Retain verified capture candidate adapter: {error}"))?;
    Ok(VerifiedCandidate {
        metadata: CandidateAdapterMeta {
            sha256,
            max_rank: Some(verified_max_rank),
            target_count: Some(verified_target_count),
        },
        bytes,
        factor_profile: json!({
            "envelope": verification["detectedEnvelope"],
            "dtypes": verification["dtypes"],
            "preservesHexagonFfnChains": verification["preservesHexagonFfnChains"],
        }),
        _guard: guard,
        _orca_guard: orca_guard,
    })
}

struct CaptureScratchRoot(PathBuf);

impl CaptureScratchRoot {
    fn new() -> crate::Result<Self> {
        let path = std::env::temp_dir().join(format!(
            "Bonsai-DrG2Capture-{}",
            crate::startup_process::unique()
        ));
        bonsai_artifacts::validate_external_path(&path).map_err(|e| e.to_string())?;
        fs::create_dir(&path).map_err(|e| e.to_string())?;
        Ok(Self(path))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for CaptureScratchRoot {
    fn drop(&mut self) {
        if let Ok(parent) = fs::canonicalize(std::env::temp_dir())
            && let Ok(target) = fs::canonicalize(&self.0)
            && target.parent() == Some(parent.as_path())
            && fs::symlink_metadata(&self.0).is_ok_and(|meta| !bonsai_artifacts::is_redirect(&meta))
        {
            let _ = crate::fs_guard::remove_dir_all_with_retry(&self.0);
        }
    }
}

fn allocate_two_loopback_ports() -> crate::Result<(u16, u16)> {
    let listener_a = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .map_err(|e| format!("Bind loopback port A: {e}"))?;
    let port_a = listener_a
        .local_addr()
        .map_err(|e| format!("Inspect loopback port A: {e}"))?
        .port();
    let listener_b = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .map_err(|e| format!("Bind loopback port B: {e}"))?;
    let port_b = listener_b
        .local_addr()
        .map_err(|e| format!("Inspect loopback port B: {e}"))?
        .port();
    drop(listener_a);
    drop(listener_b);
    if port_a < 1024 || port_b < 1024 || port_a == port_b {
        return Err("Failed to allocate two distinct nonprivileged loopback ports.".into());
    }
    Ok((port_a, port_b))
}

fn read_stderr_preview(path: &Path) -> String {
    let Ok(file) = fs::File::open(path) else {
        return String::new();
    };
    let mut buf = Vec::new();
    if file.take(4096).read_to_end(&mut buf).is_err() {
        return String::new();
    }
    bounded_utf8_preview(&buf)
}

fn unexpected_server_exit_error(label: &str, code: u32, stderr_path: &Path) -> String {
    let preview = read_stderr_preview(stderr_path);
    if preview.is_empty() {
        format!("{label} prism-inference-server exited unexpectedly with code {code}.")
    } else {
        format!("{label} prism-inference-server exited unexpectedly with code {code}: {preview}")
    }
}

fn verify_helper(
    mut checkpoint: impl FnMut() -> crate::Result<()>,
) -> crate::Result<(u64, String)> {
    let exe = std::env::current_exe()
        .map_err(|error| format!("Resolve capture helper executable: {error}"))?;
    validate_regular_external_file(&exe, "captureHelper")?;
    let bytes = fs::metadata(&exe)
        .map_err(|error| format!("Inspect capture helper: {error}"))?
        .len();
    let mut file = bonsai_artifacts::open_locked_file(&exe)
        .map_err(|error| format!("Open capture helper: {error}"))?;
    let (_, sha256) =
        crate::identity::hash_reader_checked(&mut file, Some(bytes), None, &mut checkpoint)?;
    Ok((bytes, sha256))
}

fn verify_model(
    config: &DrG2CaptureConfig,
    mut checkpoint: impl FnMut() -> crate::Result<()>,
) -> crate::Result<(u64, String, VerifiedFile)> {
    let profile = config.base_model.unwrap_or_default();
    let expected_sha256 = match &config.model_sha256 {
        Some(expected) => expected.clone(),
        None => profile.base_model_sha256()?,
    };
    let bytes = fs::metadata(&config.model_path)
        .map_err(|error| format!("Inspect capture model: {error}"))?
        .len();
    let verified = VerifiedFile::verify_with(&config.model_path, bytes, &expected_sha256, || {
        checkpoint().map_err(|_| ArtifactError::Cancelled)
    })
    .map_err(|error| format!("Verify capture model: {error}"))?;
    Ok((bytes, expected_sha256, verified))
}

fn verify_projector(
    config: &DrG2CaptureConfig,
    mut checkpoint: impl FnMut() -> crate::Result<()>,
) -> crate::Result<Option<(MmprojArtifact, VerifiedFile)>> {
    let Some(path) = &config.mmproj_path else {
        return Ok(None);
    };
    validate_regular_external_file(path, "captureConfig.mmprojPath")?;
    let artifact = capture_projector_artifact(path)?;
    let guard = VerifiedFile::verify_with(path, artifact.bytes, &artifact.sha256, || {
        checkpoint().map_err(|_| ArtifactError::Cancelled)
    })
    .map_err(|error| format!("Verify capture projector: {error}"))?;
    Ok(Some((artifact, guard)))
}

fn admit_vision_capture_memory(
    config: &DrG2CaptureConfig,
    candidate: Option<u64>,
) -> crate::Result<Value> {
    let (base_bytes, _) = calibrated_server_memory_bytes(config)?;
    let server_count = if candidate.is_some() { 2 } else { 1 };
    let candidate_bytes = candidate.unwrap_or(0);
    let adapter_scratch = candidate.map_or(0, |_| DAISYROSE_SCRATCH_HEADROOM_BYTES);
    let required_bytes = base_bytes
        .checked_add(MMPROJ_RESERVE_BYTES)
        .and_then(|bytes| bytes.checked_add(STARTUP_RESERVE_BYTES))
        .and_then(|bytes| bytes.checked_mul(server_count))
        .and_then(|bytes| bytes.checked_add(candidate_bytes))
        .and_then(|bytes| bytes.checked_add(adapter_scratch))
        .and_then(|bytes| bytes.checked_add(HOST_RESERVE_BYTES))
        .ok_or("DR-G2 vision memory admission calculation overflowed.")?;
    let available_bytes = available_memory_bytes()
        .map_err(|error| format!("Read DR-G2 vision capture available physical memory: {error}"))?;
    if available_bytes < required_bytes {
        return Err(format!(
            "Vision capture requires {required_bytes} available physical bytes for {server_count} server(s); observed {available_bytes}."
        ));
    }
    Ok(json!({
        "baseWorkingSetBytesPerServer": base_bytes,
        "projectorReserveBytesPerServer": MMPROJ_RESERVE_BYTES,
        "startupReserveBytesPerServer": STARTUP_RESERVE_BYTES,
        "adapterPayloadBytes": candidate_bytes,
        "serverCount": server_count,
        "adapterScratchReserveBytes": adapter_scratch,
        "hostReserveBytes": HOST_RESERVE_BYTES,
        "requiredAvailablePhysicalBytes": required_bytes,
        "observedAvailablePhysicalBytes": available_bytes,
    }))
}

fn verify_server(
    config: &DrG2CaptureConfig,
    mut checkpoint: impl FnMut() -> crate::Result<()>,
) -> crate::Result<(u64, String, Option<VerifiedFile>)> {
    let bytes = fs::metadata(&config.server_path)
        .map_err(|error| format!("Inspect capture server: {error}"))?
        .len();
    if let Some(expected) = &config.server_sha256 {
        let verified = VerifiedFile::verify_with(&config.server_path, bytes, expected, || {
            checkpoint().map_err(|_| ArtifactError::Cancelled)
        })
        .map_err(|error| format!("Verify capture server: {error}"))?;
        Ok((bytes, expected.clone(), Some(verified)))
    } else {
        let mut server = bonsai_artifacts::open_locked_file(&config.server_path)
            .map_err(|error| format!("Open capture server: {error}"))?;
        let (_, sha256) =
            crate::identity::hash_reader_checked(&mut server, Some(bytes), None, &mut checkpoint)?;
        Ok((bytes, sha256, None))
    }
}

fn server_memory(process: &OwnedProcess) -> Value {
    let memory = process.memory_usage().ok();
    json!({
        "lifetimePeakWorkingSetBytes": memory.as_ref().map(|value| value.peak_working_set_bytes),
        "finalWorkingSetBytes": memory.as_ref().map(|value| value.working_set_bytes),
        "finalPrivateBytes": memory.as_ref().map(|value| value.private_bytes),
        "peakJobCommitBytes": process.peak_job_memory_bytes().ok(),
    })
}

fn stop_server(process: &OwnedProcess, deadline: Instant) -> std::io::Result<()> {
    let remaining = deadline.saturating_duration_since(Instant::now());
    // A one-millisecond stop still issues Job termination after an expired
    // cleanup deadline and prevents Drop from starting another cleanup wait.
    process.stop(remaining.clamp(Duration::from_millis(1), SERVER_STOP_TIMEOUT))
}

fn original_owner_expired(clock: Option<&OwnerClockBudget>) -> bool {
    clock.is_some_and(|clock| {
        match (
            bonsai_windows_process::monotonic_ticks(),
            crate::native_acceptance_budget::utc_ticks(&bonsai_windows_process::utc_now()),
        ) {
            (Ok((end_tick, end_freq)), Ok(end_utc)) if end_freq == clock.frequency() => {
                clock.observe(end_tick, end_utc, 0).is_err()
            }
            _ => true,
        }
    })
}

fn capture_deadlines(
    config: &DrG2CaptureConfig,
    owner_started: Instant,
    budget_seconds: u64,
    reserve: u64,
) -> crate::Result<(Option<OwnerClockBudget>, Instant, Instant, Instant)> {
    let deadline_after = |seconds| {
        owner_started
            .checked_add(Duration::from_secs(seconds))
            .ok_or("DR-G2 capture deadline overflow.")
    };
    let owner_clock = OwnerClockBudget::from_config(config, budget_seconds)?;
    let mut owner_deadline = deadline_after(budget_seconds)?;
    let mut shutdown_deadline =
        deadline_after(budget_seconds - OWNER_RETENTION_RESERVE_SECONDS.min(reserve / 3))?;
    let mut inference_deadline = deadline_after(budget_seconds - reserve)?;
    if let Some(clock) = &owner_clock {
        let (now_tick, now_freq) = bonsai_windows_process::monotonic_ticks()
            .map_err(|error| format!("Read monotonic clock: {error}"))?;
        if now_freq != clock.frequency() {
            return Err(
                "Original DR-G2 owner clock frequency differs from host monotonic clock.".into(),
            );
        }
        let now_utc =
            crate::native_acceptance_budget::utc_ticks(&bonsai_windows_process::utc_now())?;
        let remaining = clock.observe(now_tick, now_utc, reserve)?;
        let capture_now = Instant::now();
        owner_deadline = owner_deadline.min(
            capture_now
                .checked_add(remaining)
                .ok_or("DR-G2 capture owner deadline overflow.")?,
        );
        let shutdown_reserve =
            Duration::from_secs(OWNER_RETENTION_RESERVE_SECONDS.min(reserve / 3));
        shutdown_deadline = shutdown_deadline.min(
            capture_now
                .checked_add(remaining.saturating_sub(shutdown_reserve))
                .ok_or("DR-G2 capture shutdown deadline overflow.")?,
        );
        inference_deadline = inference_deadline.min(
            capture_now
                .checked_add(remaining.saturating_sub(Duration::from_secs(reserve)))
                .ok_or("DR-G2 capture inference deadline overflow.")?,
        );
    }
    Ok((
        owner_clock,
        owner_deadline,
        shutdown_deadline,
        inference_deadline,
    ))
}

#[expect(
    clippy::too_many_lines,
    reason = "Owns capture inputs, loopback servers, cleanup and the evidence receipt."
)]
pub(super) fn run_capture(request: &Request) -> crate::Result<Value> {
    use bonsai_windows_credentials::PrivateCredentials;
    use bonsai_windows_process::{ProcessSpec, SystemAwakeGuard};

    let owner_started = Instant::now();
    let config = request
        .capture_config
        .as_ref()
        .ok_or("dr-g2-capture requires captureConfig.")?;
    let output_path = request
        .output_path
        .as_ref()
        .ok_or("dr-g2-capture requires outputPath.")?;
    let budget_seconds = effective_time_budget_seconds(request, config)?;
    let reserve = CLEANUP_RESERVE_SECONDS.min(budget_seconds / 3);
    let (owner_clock, owner_deadline, shutdown_deadline, inference_deadline) =
        capture_deadlines(config, owner_started, budget_seconds, reserve)?;
    let owner_power_before = crate::host_cpu::power_snapshot();
    let checkpoint = || -> crate::Result<()> {
        crate::startup_cancel::checkpoint()?;
        if Instant::now() >= inference_deadline {
            return Err("DR-G2 capture preparation exceeded the work deadline.".into());
        }
        Ok(())
    };

    let _awake_guard = SystemAwakeGuard::acquire()
        .map_err(|error| format!("Failed to acquire Windows idle-sleep inhibition: {error}"))?;
    let (helper_bytes, helper_sha256) = verify_helper(checkpoint)?;
    let candidate = verify_capture_inputs(config, checkpoint)?;
    let (model_bytes, model_sha256, _model_guard) = verify_model(config, checkpoint)?;
    let (server_bytes, server_sha256, _server_guard) = verify_server(config, checkpoint)?;
    let projector = verify_projector(config, checkpoint)?;
    let supplement = load_supplement_inputs(config, &candidate.metadata)?;
    checkpoint()?;

    let scratch = CaptureScratchRoot::new()?;
    let cred_a = PrivateCredentials::create(scratch.path())
        .map_err(|e| format!("Failed to create Server A private credentials: {e}"))?;
    let cred_b = PrivateCredentials::create(scratch.path())
        .map_err(|e| format!("Failed to create Server B private credentials: {e}"))?;
    let work_a = scratch.path().join("server-a");
    let work_b = scratch.path().join("server-b");
    fs::create_dir(&work_a).map_err(|e| e.to_string())?;
    fs::create_dir(&work_b).map_err(|e| e.to_string())?;

    let (port_a, port_b) = allocate_two_loopback_ports()?;
    let args_a = build_server_arguments(
        config,
        port_a,
        cred_a.backend_path(),
        false,
        candidate.bytes,
        &candidate.metadata.sha256,
    )?;
    let args_b = build_server_arguments(
        config,
        port_b,
        cred_b.backend_path(),
        true,
        candidate.bytes,
        &candidate.metadata.sha256,
    )?;
    let settings = json!({
        "absent": capture_settings(&args_a),
        "loaded": capture_settings(&args_b),
    });

    let projector_reserve = if projector.is_some() {
        usize::try_from(MMPROJ_RESERVE_BYTES).map_err(|error| error.to_string())?
    } else {
        0
    };
    let server_job_memory_limit_bytes = SERVER_JOB_MEMORY_LIMIT_BYTES
        .checked_add(projector_reserve)
        .ok_or("DR-G2 server Job memory calculation overflowed.")?;
    let spec_a = ProcessSpec {
        executable: config.server_path.clone(),
        arguments: args_a,
        working_directory: work_a.clone(),
        stdout: work_a.join("stdout.log"),
        stderr: work_a.join("stderr.log"),
        memory_limit_bytes: server_job_memory_limit_bytes,
        active_process_limit: 1,
    };
    let spec_b = ProcessSpec {
        executable: config.server_path.clone(),
        arguments: args_b,
        working_directory: work_b.clone(),
        stdout: work_b.join("stdout.log"),
        stderr: work_b.join("stderr.log"),
        memory_limit_bytes: server_job_memory_limit_bytes,
        active_process_limit: 1,
    };

    checkpoint()?;
    let vision_memory_admission = projector
        .as_ref()
        .map(|_| admit_vision_capture_memory(config, Some(candidate.bytes)))
        .transpose()?;
    checkpoint()?;
    let proc_a = OwnedProcess::start(&spec_a)
        .map_err(|e| format!("Failed to start Server A prism-inference-server: {e}"))?;
    let proc_b = checkpoint()
        .and_then(|()| {
            OwnedProcess::start(&spec_b)
                .map_err(|e| format!("Failed to start Server B prism-inference-server: {e}"))
        })
        .inspect_err(|_| {
            let _ = stop_server(&proc_a, shutdown_deadline);
        })?;

    let endpoint_a = CaptureEndpoint {
        port: port_a,
        token: cred_a.backend_key(),
    };
    let endpoint_b = CaptureEndpoint {
        port: port_b,
        token: cred_b.backend_key(),
    };

    let check_servers = || -> crate::Result<()> {
        crate::startup_cancel::checkpoint()?;
        if let Some(code) = proc_a.try_wait().map_err(|e| e.to_string())? {
            return Err(unexpected_server_exit_error(
                "Server A",
                code,
                &work_a.join("stderr.log"),
            ));
        }
        if let Some(code) = proc_b.try_wait().map_err(|e| e.to_string())? {
            return Err(unexpected_server_exit_error(
                "Server B",
                code,
                &work_b.join("stderr.log"),
            ));
        }
        Ok(())
    };

    let capture_result = capture_against_endpoints_inner(
        config,
        &candidate.metadata,
        supplement,
        output_path,
        &endpoint_a,
        &endpoint_b,
        budget_seconds,
        inference_deadline,
        true,
        check_servers,
    );

    let memory_a = server_memory(&proc_a);
    let memory_b = server_memory(&proc_b);
    let stop_a = stop_server(&proc_a, shutdown_deadline);
    let stop_b = stop_server(&proc_b, shutdown_deadline);
    let lingering_a = proc_a.active_processes().unwrap_or(1);
    let lingering_b = proc_b.active_processes().unwrap_or(1);
    let lingering_count = lingering_a.saturating_add(lingering_b);
    drop(proc_a);
    drop(proc_b);

    let cred_dir_a = cred_a.directory().to_path_buf();
    let cred_dir_b = cred_b.directory().to_path_buf();
    drop(cred_a);
    drop(cred_b);
    let scratch_path = scratch.path().to_path_buf();
    drop(scratch);

    let mut receipt = capture_result?;
    stop_a.map_err(|e| format!("Failed stopping Server A Job: {e}"))?;
    stop_b.map_err(|e| format!("Failed stopping Server B Job: {e}"))?;
    if lingering_count != 0 {
        return Err(format!(
            "DR-G2 capture cleanup left {lingering_count} active server process(es)."
        ));
    }

    let cred_dir_exists_after = cred_dir_a.exists() || cred_dir_b.exists() || scratch_path.exists();
    let owner_power_after = crate::host_cpu::power_snapshot();
    let owner_finished = Instant::now();
    let owner_clock_expired = original_owner_expired(owner_clock.as_ref());
    let owner_deadline_exceeded = owner_finished >= owner_deadline || owner_clock_expired;
    receipt["ownerElapsedMilliseconds"] = json!(
        u64::try_from(owner_finished.duration_since(owner_started).as_millis()).unwrap_or(u64::MAX)
    );
    receipt["ownerDeadlineExceeded"] = json!(owner_deadline_exceeded);
    if owner_deadline_exceeded {
        receipt["status"] = json!("owner-deadline-exceeded");
        receipt["completed"] = json!(false);
        receipt["budgetExceeded"] = json!(true);
    }
    if let Some(clock) = &owner_clock {
        receipt["ownerClock"] = clock.receipt_json();
    }
    receipt["cleanupReserveSeconds"] = json!(reserve);
    receipt["ownerPowerBefore"] = owner_power_before;
    receipt["ownerPowerAfter"] = owner_power_after;
    receipt["helperIdentity"] = json!({
        "bytes": helper_bytes,
        "sha256": helper_sha256,
    });
    receipt["modelIdentity"] = json!({
        "bytes": model_bytes,
        "sha256": model_sha256,
        "matchedExpectedSha256": true,
    });
    receipt["serverIdentity"] = json!({
        "bytes": server_bytes,
        "sha256": server_sha256,
        "matchedExpectedSha256": config.server_sha256.is_some(),
    });
    receipt["serverLaunchSettings"] = settings;
    if let Some((artifact, _guard)) = projector {
        receipt["hostIdentity"] = crate::host_cpu::host_identity_snapshot();
        receipt["candidateFactorProfile"] = candidate.factor_profile;
        receipt["projectorIdentity"] = json!({
            "bytes": artifact.bytes,
            "sha256": artifact.sha256,
            "matchedExpectedSha256": true,
            "repository": artifact.repository,
            "revision": artifact.revision,
            "filename": artifact.filename,
            "imageMaxTokens": DEFAULT_IMAGE_MAX_TOKENS,
        });
        receipt["visionMemoryAdmission"] = json!({
            "physical": vision_memory_admission,
            "jobCommitLimitBytesPerServer": server_job_memory_limit_bytes,
        });
    }
    receipt["candidateAdapterBytes"] = json!(candidate.bytes);
    receipt["serverMemory"] = json!({
        "scope": "Final process counters and lifetime peaks sampled immediately before server shutdown. The loaded server covers both zero and configured scales. Working set and Job commit overlap. Null is unknown.",
        "absent": memory_a,
        "loaded": memory_b,
    });
    receipt["lingeringServerCount"] = json!(lingering_count);
    receipt["credDirExistsAfter"] = json!(cred_dir_exists_after);
    Ok(receipt)
}
