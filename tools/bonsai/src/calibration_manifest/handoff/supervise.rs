//! Own one source-bound Prism capture or replay under the original owner deadline.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Deserialize;
use serde_json::{Value, json};

use super::{
    Plan, ProbeCheck, check_probe_request, decode, fit_plan_identity, read, reviewed_plan, sha256,
    verify_rows,
};
use crate::Result;

const CLEANUP_RESERVE_SECONDS: u64 = 15;
const MAX_PROBE_REQUEST_BYTES: usize = 256 * 1024;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Request {
    schema_version: u32,
    operation: String,
    check: ProbeCheck,
    executable: PathBuf,
    evidence_directory: PathBuf,
    recovery_artifact_sha256: Option<String>,
    memory_limit_bytes: u64,
    required_available_bytes: u64,
    physical_reserve_bytes: u64,
    timeout_seconds: u64,
    deadline_tick: u64,
    tick_frequency: u64,
    parent_process_id: u32,
    parent_creation_time_file_time: u64,
}

fn file_identity(path: &Path, digest: &str) -> Result<Value> {
    bonsai_artifacts::validate_external_path(path).map_err(|e| e.to_string())?;
    let bytes = crate::bounded_input::open_regular_file(path)?
        .metadata()
        .map_err(|e| e.to_string())?
        .len();
    if bytes == 0 || !crate::identity::is_lower_hex(digest, 64) {
        return Err("W8 supervision requires a nonempty file and a pinned digest.".into());
    }
    Ok(json!({"path":path,"bytes":bytes,"sha256":digest}))
}

fn path(value: &Value) -> Result<PathBuf> {
    let path: PathBuf =
        serde_json::from_value(value.clone()).map_err(|_| "Missing W8 probe path.")?;
    bonsai_artifacts::validate_external_path(&path).map_err(|e| e.to_string())?;
    Ok(path)
}

fn limits(req: &Request, now_tick: u64, frequency: u64, now_unix_ms: u64) -> Result<(u64, u64)> {
    let owner_ticks = req
        .deadline_tick
        .checked_sub(now_tick)
        .ok_or("Owner W8 deadline expired.")?;
    if frequency == 0
        || frequency != req.tick_frequency
        || owner_ticks > frequency.checked_mul(900).ok_or("W8 clock overflow.")?
    {
        return Err("Invalid original W8 monotonic deadline.".into());
    }
    let wall_remaining = req.check.probe["absoluteDeadlineUnixMs"]
        .as_u64()
        .and_then(|deadline| deadline.checked_sub(now_unix_ms))
        .filter(|remaining| (1..=240_000).contains(remaining))
        .ok_or("Invalid or expired W8 probe wall deadline.")?;
    let total = (owner_ticks / frequency)
        .min(wall_remaining / 1000)
        .checked_sub(CLEANUP_RESERVE_SECONDS)
        .filter(|seconds| *seconds > req.timeout_seconds.saturating_add(11))
        .ok_or("Original W8 deadline cannot fit the full declared arm and cleanup.")?;
    if req.timeout_seconds == 0
        || req.memory_limit_bytes == 0
        || req.physical_reserve_bytes == 0
        || req.required_available_bytes <= req.physical_reserve_bytes
    {
        return Err("W8 supervision requires fixed positive time and resource bounds.".into());
    }
    let tick = now_tick
        .checked_add(
            total
                .checked_mul(frequency)
                .ok_or("W8 deadline overflow.")?,
        )
        .ok_or("W8 deadline overflow.")?;
    Ok((total, tick))
}

fn clock_sample() -> Result<(u64, u64, u64)> {
    let (tick, frequency) = bonsai_windows_process::monotonic_ticks().map_err(|e| e.to_string())?;
    let unix_ms = u64::try_from(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|e| e.to_string())?
            .as_millis(),
    )
    .map_err(|e| e.to_string())?;
    Ok((tick, frequency, unix_ms))
}

fn check_live_probe_fields(probe: &Value) -> Result<()> {
    // The Prism producer accepts only these named fields. Reject unknown
    // inputs before allocating a Job or touching the private request file.
    const REQUIRED: &[&str] = &[
        "schemaVersion",
        "captureKind",
        "modelPath",
        "adapterScaleBits",
        "weightRepresentation",
        "layer",
        "runtimeSourceCommit",
        "absoluteDeadlineUnixMs",
        "capturePath",
        "omittedGroups",
        "sequences",
    ];
    const OPTIONAL: &[&str] = &["adapterPath", "patchPath"];
    if probe.as_object().is_none_or(|fields| {
        REQUIRED.iter().any(|field| !fields.contains_key(*field))
            || fields.keys().any(|field| {
                !REQUIRED.contains(&field.as_str()) && !OPTIONAL.contains(&field.as_str())
            })
    }) {
        return Err("W8 live probe request has missing or unknown producer fields.".into());
    }
    Ok(())
}

fn recovery(req: &Request, manifest: &Plan) -> Result<Option<Value>> {
    match (
        &req.check.probe["patchPath"],
        req.recovery_artifact_sha256.as_deref(),
    ) {
        (Value::Null, None) => Ok(None),
        (value, Some(digest)) if value.is_string() => {
            let path = path(value)?;
            let bytes = read(&path, 8 * 1024 * 1024)?;
            if sha256(&bytes) != digest {
                return Err("W8 replay factors differ from the independently pinned bytes.".into());
            }
            let mut artifact = decode(&bytes)?;
            let source = &manifest.source;
            if artifact["source"]["modelSha256"] != source.model_sha256
                || artifact["source"]["runtimeSha256"] != source.runtime_sha256
                || artifact["source"]["runtimeSourceCommit"] != source.runtime_source_commit
                || artifact["source"]["weightRepresentation"] != manifest.representation()?
                || artifact["source"]["adapterSha256"] != json!(source.adapter_sha256)
                || artifact["source"]["adapterScaleBits"] != source.adapter_scale_bits
                || artifact["source"]["executionProfile"] != source.execution_profile
                || artifact["source"]["graphIdentity"] != source.graph_identity
                || artifact["site"]["layer"] != manifest.capture.layer
                || artifact["omission"]["omittedGroups"] != json!(manifest.capture.omitted_groups)
            {
                return Err(
                    "W8 supervised replay factors differ from the reviewed fit plan.".into(),
                );
            }
            let (_, identity) = fit_plan_identity(
                manifest,
                &req.check.manifest_sha256,
                &req.check.selected_sites,
                &req.check.plan_representation,
                &artifact["controls"],
            )?;
            if identity != req.check.fit_plan_sha256 {
                return Err(
                    "W8 supervised replay factors differ from the reviewed fit plan.".into(),
                );
            }
            crate::ffn_surrogate::recovery_geometry(&mut artifact)?;
            file_identity(&path, digest).map(Some)
        }
        _ => Err("W8 replay requires both a factor path and its independent digest.".into()),
    }
}

pub(super) fn run(value: Value) -> Result<Value> {
    let mut req: Request =
        serde_json::from_value(value).map_err(|_| "Invalid W8 supervision request.")?;
    if req.schema_version != 1 || req.operation != "supervise-probe" || !req.check.probe.is_object()
    {
        return Err("Invalid W8 supervision schema.".into());
    }
    check_live_probe_fields(&req.check.probe)?;
    // Check that the full fixed arm still fits before any file intake, then
    // check again immediately before creating the private request. Never
    // let hashing or preparatory I/O silently renew the owner's clock.
    let (now_tick, frequency, now_unix_ms) = clock_sample()?;
    limits(&req, now_tick, frequency, now_unix_ms)?;
    let manifest = reviewed_plan(&req.check.manifest_path, &req.check.manifest_sha256)?;
    let factors = recovery(&req, &manifest)?;
    let patch = req.check.probe["patchPath"].take();
    let plan_receipt = check_probe_request(&req.check, &manifest)?;
    req.check.probe["patchPath"] = patch;
    let model_path = path(&req.check.probe["modelPath"])?;
    // Prism's pinned representation loader authenticates the full model on
    // intake. Avoid a redundant prehash of the multi-GiB model in this arm.
    if !model_path.is_file() {
        return Err("W8 probe model file is missing.".into());
    }
    let capture_path = path(&req.check.probe["capturePath"])?;
    match fs::symlink_metadata(&capture_path) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        _ => return Err("W8 capture output must be new.".into()),
    }
    let capture_parent = capture_path.parent().ok_or("Missing W8 capture parent.")?;
    if !capture_parent.is_dir() {
        return Err("W8 capture output requires an existing directory.".into());
    }
    bonsai_artifacts::validate_external_path(&req.evidence_directory).map_err(|e| e.to_string())?;
    if !req.evidence_directory.is_dir()
        || fs::read_dir(&req.evidence_directory)
            .map_err(|e| e.to_string())?
            .next()
            .is_some()
    {
        return Err("W8 supervision requires an existing empty evidence directory per arm.".into());
    }
    let mut artifacts = vec![file_identity(
        &req.executable,
        &manifest.source.runtime_sha256,
    )?];
    if let Some(digest) = &manifest.source.adapter_sha256 {
        artifacts.push(file_identity(
            &path(&req.check.probe["adapterPath"])?,
            digest,
        )?);
    }
    if let Some(factors) = factors {
        artifacts.push(factors);
    }
    let request_path = req.evidence_directory.join("probe-request.json");
    let capture_directory = fs::canonicalize(capture_parent).map_err(|e| e.to_string())?;
    let evidence_directory =
        fs::canonicalize(&req.evidence_directory).map_err(|e| e.to_string())?;
    if capture_directory == evidence_directory
        && capture_path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| {
                [
                    "probe-request.json",
                    "probe-receipt.json",
                    "supervision.json",
                    "stdout.txt",
                    "stderr.txt",
                ]
                .iter()
                .any(|reserved| reserved.eq_ignore_ascii_case(name))
            })
    {
        return Err("W8 capture output conflicts with a native supervision record.".into());
    }
    let working_directory = req
        .executable
        .parent()
        .ok_or("W8 probe executable has no parent.")?;
    let bytes = serde_json::to_vec(&req.check.probe).map_err(|e| e.to_string())?;
    if bytes.len() > MAX_PROBE_REQUEST_BYTES {
        return Err("W8 private producer request exceeds its bound.".into());
    }
    let request_digest = sha256(&bytes);
    let power_before = crate::host_cpu::power_snapshot();
    let (now_tick, frequency, now_unix_ms) = clock_sample()?;
    let (total_timeout_seconds, execution_tick) = limits(&req, now_tick, frequency, now_unix_ms)?;
    crate::bounded_input::write_new_synced(&request_path, &bytes)?;
    // Verify and retain the input request in the same supervisor as the
    // executable and adapters; no mutable request is passed after admission.
    artifacts.push(json!({"path":request_path,"bytes":bytes.len(),"sha256":request_digest}));
    let result = crate::completion::run_before_tick(
        json!({
            "schemaVersion":1,"executable":req.executable,"arguments":[request_path],
            "workingDirectory":working_directory,"evidenceDirectory":req.evidence_directory,
            "artifacts":artifacts,"memoryLimitBytes":req.memory_limit_bytes,
            "requiredAvailableBytes":req.required_available_bytes,"physicalReserveBytes":req.physical_reserve_bytes,
            "timeoutSeconds":req.timeout_seconds,"totalTimeoutSeconds":total_timeout_seconds,
            "stdoutLimitBytes":64 * 1024,"stderrLimitBytes":64 * 1024,"requireNonemptyStdout":true,"ciOnly":false,
            "parentProcessId":req.parent_process_id,"parentCreationTimeFileTime":req.parent_creation_time_file_time
        }),
        execution_tick,
        frequency,
    );
    let request_removed = fs::remove_file(&request_path).is_ok();
    // Neither empty diagnostics nor the private token request are evidence.
    let stderr_path = req.evidence_directory.join("stderr.txt");
    let mut retention_failures = Vec::new();
    if let Ok(bytes) = read(&stderr_path, 64 * 1024)
        && bytes.iter().all(u8::is_ascii_whitespace)
        && fs::remove_file(&stderr_path).is_err()
    {
        retention_failures.push("blank-stderr-removal");
    }
    let stdout_path = req.evidence_directory.join("stdout.txt");
    // Preserve the native supervisor's own terminal observations separately
    // from the producer receipt, including explicit unknown on an intake error.
    let owned_job_empty = result
        .as_ref()
        .ok()
        .and_then(|value| value["OwnedJobEmpty"].as_bool());
    let cleanup_succeeded = result
        .as_ref()
        .ok()
        .and_then(|value| value["CleanupSucceeded"].as_bool());
    let terminal_status = result
        .as_ref()
        .ok()
        .and_then(|value| value["Status"].as_str())
        .map(str::to_owned);
    let outcome = (|| -> Result<Value> {
        let supervision = result?;
        if supervision["Status"] != "completed"
            || supervision["OwnedJobEmpty"] != true
            || supervision["CleanupSucceeded"] != true
            || !request_removed
        {
            return Err("W8 probe ownership or cleanup was not confirmed.".into());
        }
        let receipt = decode(&read(&stdout_path, 64 * 1024)?)?;
        let captured = read(&capture_path, 32 * 1024 * 1024)?;
        let packet = decode(&captured)?;
        verify_rows(&manifest, &packet)?;
        let replay = req.recovery_artifact_sha256.is_some();
        let capture_name = capture_path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or("W8 capture output requires a Unicode basename.")?;
        if receipt["event"] != "ffn-probe-captured"
            || receipt["recoveryApplied"] != replay
            || receipt["recoveryArtifactSha256"] != json!(req.recovery_artifact_sha256)
            || receipt["captureArtifact"]["sha256"] != sha256(&captured)
            || receipt["captureArtifact"]["bytes"] != captured.len()
            || receipt["captureArtifact"]["role"] != "structured-ffn-capture"
            || receipt["captureArtifact"]["name"] != capture_name
            || receipt["rows"]
                != packet["rows"]
                    .as_array()
                    .ok_or("Missing capture rows.")?
                    .len()
            || packet["schemaVersion"] != if replay { 3 } else { 2 }
            || packet["recoveryArtifactSha256"] != json!(req.recovery_artifact_sha256)
        {
            return Err("W8 probe receipt disagrees with the source-bound capture.".into());
        }
        Ok(receipt)
    })();
    let mut receipt = json!({
        "schemaVersion":1,"status":"failed","manifestSha256":req.check.manifest_sha256,
        "fitPlanSha256":req.check.fit_plan_sha256,"selectedGeometrySha256":plan_receipt["selectedGeometrySha256"],
        "runtimeSha256":manifest.source.runtime_sha256,"requestSha256":request_digest,
        "recoveryArtifactSha256":req.recovery_artifact_sha256,
        "ownerDeadlineTick":req.deadline_tick,"executionDeadlineTick":execution_tick,"clockFrequency":frequency,
        "powerBefore":power_before,"privateRequestRemoved":request_removed,
        "supervisorStatus":terminal_status,"ownedJobEmpty":owned_job_empty,"cleanupSucceeded":cleanup_succeeded,
        "behaviorQualified":false,"performanceQualified":false
    });
    match outcome {
        Ok(producer) => {
            receipt["status"] = json!("captured");
            receipt["producerReceipt"] = producer;
            // The parsed producer receipt is retained here; no duplicate
            // successful stdout file is needed by the offline handoff.
            if fs::remove_file(&stdout_path).is_err() {
                retention_failures.push("successful-stdout-removal");
            }
            if stderr_path.is_file() && fs::remove_file(&stderr_path).is_err() {
                retention_failures.push("successful-stderr-removal");
            }
        }
        Err(error) => {
            receipt["failure"] = json!(error);
            if let Ok(bytes) = read(&stdout_path, 64 * 1024)
                && bytes.iter().all(u8::is_ascii_whitespace)
                && fs::remove_file(&stdout_path).is_err()
            {
                retention_failures.push("blank-stdout-removal");
            }
        }
    }
    receipt["retentionCleanupSucceeded"] = json!(retention_failures.is_empty());
    receipt["retentionCleanupFailures"] = json!(retention_failures);
    if !retention_failures.is_empty() {
        receipt["status"] = json!("failed");
        if receipt.get("failure").is_none() {
            receipt["failure"] = json!("W8 evidence cleanup was not confirmed.");
        }
    }
    receipt["powerAfter"] = crate::host_cpu::power_snapshot();
    let (after_tick, after_frequency) =
        bonsai_windows_process::monotonic_ticks().map_err(|e| e.to_string())?;
    receipt["finishedTick"] = json!(after_tick);
    if after_frequency != frequency || after_tick >= req.deadline_tick {
        receipt["status"] = json!("failed");
        receipt["failure"] =
            json!("Original W8 owner deadline expired during arm intake or cleanup.");
    }
    crate::bounded_input::write_pretty_json_new(
        &req.evidence_directory.join("probe-receipt.json"),
        &receipt,
    )?;
    Ok(receipt)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Result<Request> {
        serde_json::from_value(json!({
            "schemaVersion":1,"operation":"supervise-probe",
            "check":{"schemaVersion":1,"operation":"check-probe","manifestPath":"manifest.json",
                "manifestSha256":"a".repeat(64),"probe":{"absoluteDeadlineUnixMs":241_000},
                "selectedSites":[],"rank":1,"controls":{},"fitPlanSha256":"c".repeat(64),"planRepresentation":"PQ2_0"},
            "executable":"probe.exe","evidenceDirectory":"evidence",
            "memoryLimitBytes":12_000_000_000_u64,"requiredAvailableBytes":15_000_000_000_u64,
            "physicalReserveBytes":2_000_000_000_u64,"timeoutSeconds":120,
            "deadlineTick":301_000,"tickFrequency":1000,
            "parentProcessId":1,"parentCreationTimeFileTime":1
        })).map_err(|e| e.to_string())
    }

    #[test]
    fn supervised_probe_requires_fixed_arm_to_fit_original_deadline() -> Result<()> {
        let mut req = fixture()?;
        assert_eq!(limits(&req, 1000, 1000, 1000)?, (225, 226_000));
        req.deadline_tick = 141_000;
        assert!(limits(&req, 1000, 1000, 1000).is_err());
        req.deadline_tick = 301_000;
        assert!(limits(&req, 1000, 1000, 120_000).is_err());
        assert!(limits(&req, 1000, 999, 1000).is_err());
        req.timeout_seconds = 0;
        assert!(limits(&req, 1000, 1000, 1000).is_err());
        Ok(())
    }

    #[test]
    fn supervised_probe_rejects_ambiguous_live_request_fields() -> Result<()> {
        let probe = json!({
            "schemaVersion":1,"captureKind":"ffn-group-omission",
            "modelPath":"model.gguf","adapterPath":null,"adapterScaleBits":"00000000",
            "weightRepresentation":"Bonsai-2.5-PQ2_0","layer":15,
            "runtimeSourceCommit":"b".repeat(40),"absoluteDeadlineUnixMs":240_000,
            "capturePath":"capture.json","omittedGroups":[2,3],
            "sequences":[]
        });
        check_live_probe_fields(&probe)?;
        let mut missing = probe.clone();
        missing
            .as_object_mut()
            .ok_or("Expected object fixture.")?
            .remove("absoluteDeadlineUnixMs");
        assert!(check_live_probe_fields(&missing).is_err());
        let mut extra = probe;
        extra["outputPath"] = json!("unexpected.json");
        assert!(check_live_probe_fields(&extra).is_err());
        Ok(())
    }
}
