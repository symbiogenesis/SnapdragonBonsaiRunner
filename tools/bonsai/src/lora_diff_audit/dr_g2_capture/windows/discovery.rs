//! Windows ownership and receipts for the six-request plain PQ2 screen.

use std::{
    fs,
    net::{Ipv4Addr, TcpListener},
    path::PathBuf,
    time::{Duration, Instant},
};

use bonsai_cpu_policy::{VisionProjector, hardware::SnapdragonFamily};
use bonsai_windows_credentials::PrivateCredentials;
use bonsai_windows_process::{OwnedProcess, ProcessSpec, SystemAwakeGuard};
use serde::Deserialize;
use serde_json::{Value, json};

use super::super::{
    CLEANUP_RESERVE_SECONDS, CaptureEndpoint, DiscoveryProfile, DrG2CaptureConfig,
    MAX_TIME_BUDGET_SECONDS, MIN_TIME_BUDGET_SECONDS, VisionMemoryStage,
    capture_projector_artifact,
    discovery::collect,
    discovery_budget::{REQUESTS, TimingReference, admit_estimate, admit_remaining},
    wait_endpoint_ready,
};
use super::{
    CaptureScratchRoot, build_server_arguments, capture_deadlines, capture_settings,
    observe_vision_capture_memory, original_owner_expired, server_job_memory_limit_bytes,
    server_memory, stop_server, unexpected_server_exit_error, validate_regular_external_file,
    verify_helper, verify_model, verify_projector, verify_server,
};
use crate::lora_diff_audit::readiness::capture_admission::locked_server;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Request {
    schema_version: u32,
    operation: String,
    server_path: PathBuf,
    server_sha256: Option<String>,
    model_path: PathBuf,
    mmproj_path: PathBuf,
    estimated_total_seconds: u64,
    time_budget_seconds: Option<u64>,
    budget_reason: Option<String>,
    owner_started_tick: Option<u64>,
    owner_started_utc: Option<String>,
    owner_clock_frequency: Option<u64>,
    work_deadline_tick: Option<u64>,
    #[serde(default)]
    profile: Option<String>,
    #[serde(default)]
    projector_variant: Option<VisionProjector>,
    #[serde(default)]
    source_build_trial: Option<bool>,
}

pub(in crate::lora_diff_audit::dr_g2_capture) fn discover(value: Value) -> crate::Result<Value> {
    let started = Instant::now();
    let request: Request =
        serde_json::from_value(value).map_err(|error| crate::cli::bounded_json_error(&error))?;
    if request.schema_version != 1 || request.operation != "discover" {
        return Err("Expected ZwZ2 discover schema version 1.".into());
    }
    let budget = request.time_budget_seconds.unwrap_or(300);
    if !(MIN_TIME_BUDGET_SECONDS..=MAX_TIME_BUDGET_SECONDS).contains(&budget)
        || !(1..=budget).contains(&request.estimated_total_seconds)
        || (budget > 300
            && request
                .budget_reason
                .as_deref()
                .is_none_or(|s| s.trim().is_empty()))
    {
        return Err("Discovery needs a positive whole-workload estimate within 30..=900 seconds of total allowance. An allowance above 300 seconds requires budgetReason.".into());
    }
    let profile_name = request.profile.as_deref().unwrap_or("single-image-tiled");
    let is_tiled = match profile_name {
        "single-image" => false,
        "single-image-tiled" => true,
        _ => {
            return Err(format!(
                "Unsupported ZwZ2 discovery profile '{profile_name}'; expected 'single-image' or 'single-image-tiled'."
            ));
        }
    };
    let projector = request.projector_variant.unwrap_or_default();
    let source_build_trial = request.source_build_trial.unwrap_or(false);
    if source_build_trial && projector == VisionProjector::Bonsai {
        return Err("sourceBuildTrial is only permitted with projectorVariant 'zwz2'; Bonsai projector discovery requires the compiled Prism lock.".into());
    }
    let (digest, expected_server_bytes, revision, server_pin_scope) = if source_build_trial {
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
        (sha, None, Value::Null, "source-built-trial")
    } else {
        let (digest, server_bytes, revision) = locked_server()?;
        if request
            .server_sha256
            .as_ref()
            .is_some_and(|sha| sha != &digest)
        {
            return Err("serverSha256 differs from the compiled Prism lock.".into());
        }
        (
            digest,
            Some(server_bytes),
            json!(revision),
            "compiled-prism-lock",
        )
    };
    let clock_config = DrG2CaptureConfig {
        owner_started_tick: request.owner_started_tick,
        owner_started_utc: request.owner_started_utc.clone(),
        owner_clock_frequency: request.owner_clock_frequency,
        work_deadline_tick: request.work_deadline_tick,
        ..Default::default()
    };
    let reserve = CLEANUP_RESERVE_SECONDS.min(budget / 3);
    let schema_version: u32 = if is_tiled { 3 } else { 2 };
    let mut receipt = json!({
        "schemaVersion": schema_version, "operation": "discover", "status": "unresolved",
        "profile": profile_name, "projectorVariant": projector.as_str(),
        "serverPinScope": server_pin_scope,
        "repeatableGap": null, "workload": "Plain PQ2, three frozen discovery images, two reset requests per image, 128 completion tokens per request.",
        "timeBudgetSeconds": budget, "estimatedTotalSeconds": request.estimated_total_seconds,
        "budgetReason": request.budget_reason, "cleanupReserveSeconds": reserve,
        "ownerPowerBefore": crate::host_cpu::power_snapshot(), "cases": [],
        "expectedPrismRevision": revision, "lingeringServerCount": null, "scratchRemoved": null,
    });
    let mut aggregate_deadline = None;
    let result = (|| -> crate::Result<()> {
        let (clock, end, shutdown, inference) =
            capture_deadlines(&clock_config, started, budget, reserve)?;
        aggregate_deadline = Some((clock, end));
        if end.saturating_duration_since(started)
            < Duration::from_secs(request.estimated_total_seconds)
        {
            return Err(
                "The declared discovery estimate cannot fit the remaining owner allowance.".into(),
            );
        }
        let host = crate::host_cpu::host_identity_snapshot();
        let family = host["processor_name"]
            .as_str()
            .and_then(SnapdragonFamily::from_processor_name);
        receipt["hostIdentity"] = host;
        let family = family.filter(|_| cfg!(target_arch = "aarch64"))
            .ok_or("Discovery requires native Windows ARM64 with observed X1 or X2 Elite Extreme hardware.")?;
        receipt["deviceModel"] = json!(family.device_model());
        let profile = if is_tiled {
            DiscoveryProfile::SingleImageTiled {
                prefill_row_workers: SnapdragonFamily::default_native_row_worker_budget(Some(
                    family,
                ))
                .1,
            }
        } else {
            DiscoveryProfile::SingleImage
        };
        let config = DrG2CaptureConfig {
            model_path: request.model_path,
            server_path: request.server_path,
            server_sha256: Some(digest),
            vision_projector: Some(projector),
            owner_started_tick: request.owner_started_tick,
            owner_started_utc: request.owner_started_utc,
            owner_clock_frequency: request.owner_clock_frequency,
            work_deadline_tick: request.work_deadline_tick,
            ..profile.config(request.mmproj_path)
        };
        let scratch = CaptureScratchRoot::new()?;
        let scratch_path = scratch.path().to_path_buf();
        let result = run(
            profile,
            &config,
            expected_server_bytes,
            &scratch,
            request.estimated_total_seconds.saturating_sub(reserve),
            inference,
            shutdown,
            &mut receipt,
        );
        drop(scratch);
        let removed = fs::symlink_metadata(scratch_path)
            .is_err_and(|err| err.kind() == std::io::ErrorKind::NotFound);
        receipt["scratchRemoved"] = json!(removed);
        result?;
        if !removed {
            return Err("Discovery scratch cleanup is unconfirmed.".into());
        }
        Ok(())
    })();
    receipt["ownerPowerAfter"] = crate::host_cpu::power_snapshot();
    let expired = aggregate_deadline.as_ref().is_some_and(|(clock, end)| {
        Instant::now() >= *end || original_owner_expired(clock.as_ref())
    });
    receipt["ownerDeadlineExceeded"] = json!(aggregate_deadline.as_ref().map(|_| expired));
    if let Some((Some(clock), _)) = aggregate_deadline {
        receipt["ownerClock"] = clock.receipt_json();
    }
    if let Err(error) = result {
        receipt["error"] = json!(error);
    }
    if receipt["error"].is_string() || expired {
        receipt["status"] = json!("unresolved");
        receipt["repeatableGap"] = Value::Null;
    }
    receipt["ownerElapsedMilliseconds"] =
        json!(u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX));
    Ok(receipt)
}

fn run(
    profile: DiscoveryProfile,
    config: &DrG2CaptureConfig,
    expected_server_bytes: Option<u64>,
    scratch: &CaptureScratchRoot,
    estimated_work_seconds: u64,
    inference: Instant,
    shutdown: Instant,
    receipt: &mut Value,
) -> crate::Result<()> {
    let checkpoint = || -> crate::Result<()> {
        crate::startup_cancel::checkpoint()?;
        if Instant::now() >= inference {
            return Err("Discovery work deadline expired.".into());
        }
        Ok(())
    };
    checkpoint()?;
    let _awake = SystemAwakeGuard::acquire().map_err(|e| e.to_string())?;
    let (helper_bytes, helper_sha) = verify_helper(checkpoint)?;
    receipt["helperIdentity"] = json!({"bytes":helper_bytes, "sha256":helper_sha});
    let reference = TimingReference::for_profile(profile)?;
    let projector_path = config
        .mmproj_path
        .as_deref()
        .ok_or("Missing discovery projector path.")?;
    let matched = reference.matching_pace(
        &receipt["hostIdentity"],
        &receipt["ownerPowerBefore"],
        config
            .server_sha256
            .as_deref()
            .ok_or("Missing discovery server digest.")?,
        &capture_projector_artifact(projector_path, config.vision_projector.unwrap_or_default())?
            .sha256,
        &profile.launch_settings()?,
    );
    let pace = matched.or_else(|| reference.projected_pace(&receipt["deviceModel"]));
    if let Some(pace) = matched {
        receipt["referenceCompletionMilliseconds"] = json!(pace.as_millis());
    } else if let Some(pace) = pace {
        receipt["projectedCompletionMilliseconds"] = json!(pace.as_millis());
    }
    if let Some(pace) = pace {
        admit_estimate(pace, estimated_work_seconds)?;
        admit_remaining(
            pace,
            REQUESTS,
            inference.saturating_duration_since(Instant::now()),
        )?;
    }
    let preflight = observe_vision_capture_memory(config, None, VisionMemoryStage::Selection)?;
    receipt["memoryBeforeIntake"] = json!(preflight);
    preflight.admit()?;
    let cases = crate::zwz2::cases("discovery")?;
    if cases.len() != 3 {
        return Err("The frozen discovery workload requires three cases.".into());
    }
    validate_regular_external_file(&config.model_path, "modelPath")?;
    validate_regular_external_file(&config.server_path, "serverPath")?;
    let (model_bytes, model_sha, _model) = verify_model(config, checkpoint)?;
    let (server_bytes, server_sha, _server) = verify_server(config, checkpoint)?;
    if let Some(expected_bytes) = expected_server_bytes
        && server_bytes != expected_bytes
    {
        return Err("Server byte count differs from the compiled Prism lock.".into());
    }
    let (projector, _projector) = verify_projector(config, checkpoint)?
        .ok_or("Discovery requires a verified vision projector.")?;
    receipt["modelIdentity"] = json!({"bytes":model_bytes, "sha256":model_sha});
    receipt["serverIdentity"] = json!({"bytes":server_bytes, "sha256":server_sha});
    receipt["projectorIdentity"] = json!({"bytes":projector.bytes, "sha256":projector.sha256,
        "repository":projector.repository, "revision":projector.revision, "filename":projector.filename});
    let credentials = PrivateCredentials::create(scratch.path()).map_err(|e| e.to_string())?;
    let socket = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).map_err(|e| e.to_string())?;
    let port = socket.local_addr().map_err(|e| e.to_string())?.port();
    let args = build_server_arguments(config, port, credentials.backend_path(), false, 0, "")?;
    receipt["serverLaunchSettings"] = capture_settings(&args);
    let memory_limit_bytes = server_job_memory_limit_bytes(config, true)?;
    let spec = ProcessSpec {
        executable: config.server_path.clone(),
        arguments: args,
        working_directory: scratch.path().to_owned(),
        stdout: scratch.path().join("stdout.log"),
        stderr: scratch.path().join("stderr.log"),
        memory_limit_bytes,
        active_process_limit: 1,
    };
    let prelaunch = observe_vision_capture_memory(config, None, VisionMemoryStage::BeforeSpawn)?;
    receipt["memoryAdmission"] = json!(prelaunch);
    prelaunch.admit()?;
    checkpoint()?;
    if let Some(pace) = pace {
        admit_remaining(
            pace,
            REQUESTS,
            inference.saturating_duration_since(Instant::now()),
        )?;
    }
    drop(socket);
    let process =
        OwnedProcess::start(&spec).map_err(|e| format!("Launch discovery server: {e}"))?;
    let check = || -> crate::Result<()> {
        checkpoint()?;
        if let Some(code) = process.try_wait().map_err(|e| e.to_string())? {
            return Err(unexpected_server_exit_error(
                "Discovery",
                code,
                &spec.stderr,
            ));
        }
        Ok(())
    };
    let endpoint = CaptureEndpoint {
        port,
        token: credentials.backend_key(),
    };
    let result = wait_endpoint_ready(&endpoint, None, Some(&projector.sha256), inference, check)
        .and_then(|()| collect(&cases, &endpoint, inference, pace, check, receipt));
    receipt["serverMemory"] = server_memory(&process);
    let stop = stop_server(&process, shutdown);
    let lingering = process.active_processes().ok();
    receipt["lingeringServerCount"] = json!(lingering);
    receipt["serverStopError"] = json!(stop.as_ref().err().map(ToString::to_string));
    result?;
    stop.map_err(|e| format!("Stop discovery server: {e}"))?;
    if lingering != Some(0) {
        return Err("Discovery server cleanup is unconfirmed.".into());
    }
    Ok(())
}
