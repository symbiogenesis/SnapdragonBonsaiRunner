//! Check the actual probe file against the reviewed manifest before fitting or replay intake.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{Hasher, Plan, Request};
use crate::identity::{is_lower_hex, sha256};

#[cfg(windows)]
mod activate;
mod compose;
#[cfg(windows)]
mod supervise;
#[cfg(windows)]
pub(super) use activate::{activate_omission, activate_recovery};
pub(super) use compose::compose_recovery;

#[derive(Deserialize)]
#[serde(rename_all = "kebab-case")]
enum Operation {
    FitCapture,
    CheckReplay,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Handoff {
    schema_version: u32,
    operation: Operation,
    manifest_path: PathBuf,
    manifest_sha256: String,
    capture_path: PathBuf,
    capture_file_sha256: Option<String>,
    uncompensated_capture_path: Option<PathBuf>,
    uncompensated_capture_file_sha256: Option<String>,
    recovery_artifact_sha256: Option<String>,
    recovery_artifact_path: Option<PathBuf>,
    compacted_plan_output_path: Option<PathBuf>,
    controls: Option<Value>,
    fit_plan_sha256: String,
    selected_sites: Option<Vec<Value>>,
    plan_representation: Option<String>,
    output_path: Option<PathBuf>,
    owner_deadline_tick: Option<u64>,
    tick_frequency: Option<u64>,
}

// Live fitting and replay both share the owner's original monotonic budget.
// Preserve the final 15 seconds for synchronous publication, output,
// power snapshots and teardown; the fitter's internal clock never renews it.
#[cfg(any(windows, test))]
fn remaining_handoff_seconds(
    deadline_tick: u64,
    tick_frequency: u64,
    now_tick: u64,
    frequency: u64,
) -> crate::Result<u64> {
    if frequency == 0 || tick_frequency != frequency {
        return Err("Invalid W8 handoff monotonic clock.".into());
    }
    deadline_tick
        .checked_sub(now_tick)
        .filter(|remaining| {
            frequency
                .checked_mul(900)
                .is_some_and(|limit| *remaining <= limit)
        })
        .and_then(|remaining| (remaining / frequency).checked_sub(15))
        .filter(|remaining| *remaining > 0)
        .ok_or_else(|| "Original W8 deadline cannot fit handoff and cleanup.".into())
}

fn owner_deadline(
    deadline_tick: Option<u64>,
    tick_frequency: Option<u64>,
) -> crate::Result<Option<Instant>> {
    match (deadline_tick, tick_frequency) {
        (None, None) => Ok(None), // Independent, offline replay without a device trial.
        (Some(deadline), Some(frequency)) => {
            #[cfg(windows)]
            {
                let started = Instant::now();
                let (now_tick, actual_frequency) =
                    bonsai_windows_process::monotonic_ticks().map_err(|e| e.to_string())?;
                let seconds =
                    remaining_handoff_seconds(deadline, frequency, now_tick, actual_frequency)?;
                started
                    .checked_add(std::time::Duration::from_secs(seconds))
                    .map(Some)
                    .ok_or_else(|| "W8 handoff clock overflow.".into())
            }
            #[cfg(not(windows))]
            {
                let _ = (deadline, frequency);
                Err("Live W8 handoff requires the Windows monotonic clock.".into())
            }
        }
        _ => Err("W8 handoff requires both original monotonic deadline fields.".into()),
    }
}

fn check_deadline(deadline: Option<Instant>) -> crate::Result<()> {
    if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
        return Err("Original W8 handoff deadline expired.".into());
    }
    Ok(())
}

fn read(path: &Path, limit: u64) -> crate::Result<Vec<u8>> {
    bonsai_artifacts::validate_external_path(path).map_err(|err| err.to_string())?;
    crate::bounded_input::read_regular_file(path, limit, "W8 handoff file exceeds its byte bound.")
}

fn decode(bytes: &[u8]) -> crate::Result<Value> {
    crate::strict_json::decode(bytes).map_err(|_| "Invalid W8 handoff JSON.".into())
}

fn reviewed_plan(path: &Path, expected: &str) -> crate::Result<Box<Plan>> {
    let manifest = decode(&read(path, 1024 * 1024)?)?;
    if !is_lower_hex(expected, 64)
        || manifest["operation"] != "plan"
        || super::run(manifest.clone())?["manifestSha256"] != expected
    {
        return Err("W8 handoff requires the same reviewed calibration plan.".into());
    }
    match serde_json::from_value(manifest).map_err(|_| "Invalid W8 manifest.")? {
        Request::Plan(plan) => Ok(plan),
        Request::Identify(_) => Err("W8 handoff requires a calibration plan.".into()),
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ProbeCheck {
    schema_version: u32,
    operation: String,
    manifest_path: PathBuf,
    manifest_sha256: String,
    probe: Value,
    selected_sites: Vec<Value>,
    rank: u64,
    plan_representation: String,
    controls: Value,
    fit_plan_sha256: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct FitPlan {
    schema_version: u32,
    operation: String,
    manifest_path: PathBuf,
    manifest_sha256: String,
    selected_sites: Vec<Value>,
    plan_representation: String,
    controls: Value,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct FitControls {
    rank: u64,
    ridge: f64,
    time_budget_milliseconds: u64,
    #[serde(
        default,
        skip_serializing_if = "crate::ffn_surrogate::FitMethod::is_legacy"
    )]
    method: crate::ffn_surrogate::FitMethod,
}

fn fit_plan_identity(
    manifest: &Plan,
    manifest_sha256: &str,
    selected_sites: &[Value],
    plan_representation: &str,
    controls: &Value,
) -> crate::Result<(String, String)> {
    if !controls.is_object() {
        return Err("W8 fitting requires named, independently selected controls.".into());
    }
    let controls: FitControls = serde_json::from_value(controls.clone())
        .map_err(|_| "W8 fitting requires explicit rank, ridge and time controls.")?;
    if !controls.ridge.is_finite()
        || !(1e-8..=1e6).contains(&controls.ridge)
        || !(1..=30_000).contains(&controls.time_budget_milliseconds)
    {
        return Err("W8 fitting controls exceed the finite ridge or time bounds.".into());
    }
    let geometry_sha256 =
        verify_selection(manifest, selected_sites, controls.rank, plan_representation)?;
    let value = json!({
        "manifestSha256":manifest_sha256,
        "selectedGeometrySha256":geometry_sha256,
        "controls":controls
    });
    let bytes = serde_json::to_vec(&value).map_err(|error| error.to_string())?;
    let plan_sha256 = super::digest(b"bonsai-w8-fit-plan-v1\0", &bytes)?;
    Ok((geometry_sha256, plan_sha256))
}

pub(super) fn plan_fit(value: Value) -> crate::Result<Value> {
    let req: FitPlan = serde_json::from_value(value).map_err(|_| "Invalid W8 fit plan.")?;
    if req.schema_version != 1 || req.operation != "plan-fit" {
        return Err("Invalid W8 fit-plan schema.".into());
    }
    let manifest = reviewed_plan(&req.manifest_path, &req.manifest_sha256)?;
    let (geometry_sha, fit_plan_sha) = fit_plan_identity(
        &manifest,
        &req.manifest_sha256,
        &req.selected_sites,
        &req.plan_representation,
        &req.controls,
    )?;
    Ok(json!({"schemaVersion":1,"status":"fit-plan-identity-only",
        "manifestSha256":req.manifest_sha256,"selectedGeometrySha256":geometry_sha,
        "fitPlanSha256":fit_plan_sha,"approved":false,"sourceAuthenticated":false}))
}

pub(super) fn check_probe(value: Value) -> crate::Result<Value> {
    let req: ProbeCheck = serde_json::from_value(value).map_err(|_| "Invalid W8 probe check.")?;
    let manifest = reviewed_plan(&req.manifest_path, &req.manifest_sha256)?;
    check_probe_request(&req, &manifest)
}

#[cfg(windows)]
pub(super) fn supervise_probe(value: Value) -> crate::Result<Value> {
    supervise::run(value)
}

fn check_probe_request(req: &ProbeCheck, manifest: &Plan) -> crate::Result<Value> {
    let (selection_sha, fit_plan_sha) = fit_plan_identity(
        manifest,
        &req.manifest_sha256,
        &req.selected_sites,
        &req.plan_representation,
        &req.controls,
    )?;
    let source = &manifest.source;
    let capture = &manifest.capture;
    let probe = &req.probe;
    if req.schema_version != 1
        || req.operation != "check-probe"
        || req.controls["rank"] != req.rank
        || req.fit_plan_sha256 != fit_plan_sha
        || probe["schemaVersion"] != 1
        || probe["captureKind"] != "ffn-group-omission"
        || !probe["patchPath"].is_null()
        || probe["runtimeSourceCommit"] != source.runtime_source_commit
        || probe["weightRepresentation"] != manifest.representation()?
        || probe["adapterScaleBits"] != source.adapter_scale_bits
        || probe["adapterPath"].is_null() != source.adapter_sha256.is_none()
        || probe["layer"] != capture.layer
        || probe["omittedGroups"] != json!(capture.omitted_groups)
        || probe["sequences"] != json!(capture.sequences)
    {
        return Err(
            "W8 probe request must match the selected FFN site and reviewed calibration plan."
                .into(),
        );
    }
    Ok(
        json!({"schemaVersion":1,"status":"probe-plan-matched","manifestSha256":req.manifest_sha256,
            "selectedGeometrySha256":selection_sha,"fitPlanSha256":fit_plan_sha}),
    )
}

fn physical_sites(selected_sites: &[Value]) -> crate::Result<Vec<Value>> {
    if selected_sites.is_empty() || selected_sites.len() > 64 {
        return Err("W8 selection requires 1..=64 unique physical FFN layers.".into());
    }
    let mut layers = BTreeSet::new();
    let mut explicit_sites = Vec::new();
    for site in selected_sites {
        if site.get("omitted_groups").is_some() {
            return Err("W8 selection has ambiguous omitted groups.".into());
        }
        let layer = site["layer"]
            .as_u64()
            .ok_or("Missing selected FFN layer.")?;
        let rank = site["recoveryRank"]
            .as_u64()
            .ok_or("Missing selected FFN rank.")?;
        let groups = site["omittedGroups"]
            .as_array()
            .ok_or("Missing selected FFN groups.")?;
        if layer >= 64 || !layers.insert(layer) {
            return Err("W8 selection requires unique physical FFN layers 0..63.".into());
        }
        // U2 may include an unchanged layer as an explicit zero-rank option.
        if groups.is_empty() && rank == 0 {
            continue;
        }
        explicit_sites.push(json!({"layer":layer,"recoveryRank":rank,"omittedGroups":groups}));
    }
    explicit_sites.sort_by_key(|site| site["layer"].as_u64());
    Ok(explicit_sites)
}

fn verify_selection(
    manifest: &Plan,
    selected_sites: &[Value],
    rank: u64,
    plan_representation: &str,
) -> crate::Result<String> {
    let capture = &manifest.capture;
    let rep = manifest.representation()?;
    let plan_rep = match rep {
        "Bonsai-2.5-PQ2_0" => "PQ2_0",
        "Bonsai-2.5-PTQ1_0" => "current-repacked-PTQ1_0",
        _ => return Err("Unsupported W8 representation.".into()),
    };
    let explicit_sites = physical_sites(selected_sites)?;
    let geometry = json!({"schemaVersion":1,"weightRepresentation":plan_representation,"sites":explicit_sites});
    crate::ffn_plan::run(geometry.clone())?;
    let selected = explicit_sites
        .iter()
        .find(|site| site["layer"] == capture.layer)
        .ok_or("W8 calibration site missing from FFN plan.")?;
    let fit_rows: usize = capture
        .sequences
        .iter()
        .filter(|s| s.split == super::Split::Fit)
        .map(|s| s.capture_token_indices.len())
        .sum();
    if plan_representation != plan_rep
        || selected["omittedGroups"] != json!(capture.omitted_groups)
        || selected["recoveryRank"] != rank
        || !(1..=16).contains(&rank)
        || usize::try_from(rank).map_or(true, |rank| rank > fit_rows)
    {
        return Err(
            "W8 rank, representation and selected FFN site must match the reviewed calibration plan.".into(),
        );
    }
    let bytes = serde_json::to_vec(&geometry).map_err(|error| error.to_string())?;
    super::digest(b"bonsai-w8-selected-geometry-v1\0", &bytes)
}

fn prefix_sha256(graph: &str, tokens: &[u32]) -> crate::Result<String> {
    let mut h = Hasher::new()?;
    h.update(b"prism-ffn-capture-token-prefix-v1\0")?;
    h.update(
        &u64::try_from(graph.len())
            .map_err(|e| e.to_string())?
            .to_le_bytes(),
    )?;
    h.update(graph.as_bytes())?;
    h.update(
        &u64::try_from(tokens.len())
            .map_err(|e| e.to_string())?
            .to_le_bytes(),
    )?;
    for token in tokens {
        h.update(&token.to_le_bytes())?;
    }
    h.finalize_hex()
}

// Mirror the exact Prism producer policy, not a digest of the captured rows.
// This binds reset policy, fixed token sequences, groups and the recovery file
// to each declared student graph; the original producer still needs review.
fn prefix_policy_sha256(plan: &Plan, student: &Value, recovery: &str) -> crate::Result<String> {
    let policy = json!({
        "graphIdentity":student["graphIdentity"],
        "omittedGroups":plan.capture.omitted_groups,
        "executionProfile":student["executionProfile"],
        "recovery":recovery,
        "rollout":"fixed-token-ids-teacher-forced",
        "reset":"before-each-sequence",
        "sequences":plan.capture.sequences.iter().map(|sequence|json!({
            "sampleId":sequence.sample_id,"groupId":sequence.group_id,
            "split":sequence.split,"tokenIds":sequence.token_ids,
        })).collect::<Vec<_>>()
    });
    let bytes = serde_json::to_vec(&policy).map_err(|error| error.to_string())?;
    super::digest(b"prism-ffn-student-prefix-policy-v1\0", &bytes)
}

fn verify_rows(plan: &Plan, packet: &Value) -> crate::Result<()> {
    let source = &plan.source;
    let actual = &packet["source"];
    if actual["modelSha256"] != source.model_sha256
        || actual["weightRepresentation"] != plan.representation()?
        || actual["runtimeSha256"] != source.runtime_sha256
        || actual["runtimeSourceCommit"] != source.runtime_source_commit
        || actual["executionProfile"] != source.execution_profile
        || actual["graphIdentity"] != source.graph_identity
        || actual.get("adapterSha256") != Some(&json!(source.adapter_sha256))
        || actual["adapterScaleBits"] != source.adapter_scale_bits
        || packet["site"]["layer"] != plan.capture.layer
        || packet["omission"]["omittedGroups"] != json!(plan.capture.omitted_groups)
    {
        return Err(
            "Probe source, graph, site or groups disagree with the calibration manifest.".into(),
        );
    }
    let student_graph = packet["studentExecution"]["graphIdentity"]
        .as_str()
        .filter(|g| {
            !g.is_empty()
                && g.len() <= 1024
                && !g.chars().any(char::is_control)
                && *g != source.graph_identity
        })
        .ok_or("Missing distinct student graph in W8 capture.")?;
    let recovery = match packet["schemaVersion"].as_u64() {
        Some(2) => "none",
        Some(3) => packet["recoveryArtifactSha256"]
            .as_str()
            .filter(|digest| is_lower_hex(digest, 64))
            .ok_or("Missing frozen recovery digest for W8 student policy.")?,
        _ => return Err("Unsupported W8 capture schema.".into()),
    };
    if packet["studentExecution"]["prefixPolicySha256"]
        != prefix_policy_sha256(plan, &packet["studentExecution"], recovery)?
    {
        return Err("W8 student prefix policy differs from reviewed sequences or recovery.".into());
    }
    let mut rows = packet["rows"]
        .as_array()
        .ok_or("Missing W8 capture rows.")?
        .iter();
    for sequence in &plan.capture.sequences {
        for &token_index in &sequence.capture_token_indices {
            let row = rows.next().ok_or("W8 capture omitted a planned row.")?;
            let tokens = &sequence.token_ids[..=token_index];
            if row["sampleId"] != sequence.sample_id
                || row["groupId"] != sequence.group_id
                || row["split"] != json!(sequence.split)
                || row["tokenIndex"] != token_index
                || row["studentPrefixSha256"] != prefix_sha256(student_graph, tokens)?
                || row["originalPrefixSha256"] != prefix_sha256(&source.graph_identity, tokens)?
            {
                return Err(
                    "W8 capture row order, split or graph-bound token prefix differs from plan."
                        .into(),
                );
            }
        }
    }
    if rows.next().is_some() {
        return Err("W8 capture contains unplanned rows.".into());
    }
    Ok(())
}

pub(super) fn run(value: Value) -> crate::Result<Value> {
    let req: Handoff = serde_json::from_value(value).map_err(|_| "Invalid W8 handoff request.")?;
    if req.schema_version != 1
        || !is_lower_hex(&req.manifest_sha256, 64)
        || !is_lower_hex(&req.fit_plan_sha256, 64)
        || !req
            .capture_file_sha256
            .as_deref()
            .is_some_and(|sha| is_lower_hex(sha, 64))
    {
        return Err("Invalid W8 handoff schema or SHA-256.".into());
    }
    let deadline = owner_deadline(req.owner_deadline_tick, req.tick_frequency)?;
    let plan = reviewed_plan(&req.manifest_path, &req.manifest_sha256)?;
    check_deadline(deadline)?;
    let bytes = read(&req.capture_path, 32 * 1024 * 1024)?;
    let file_sha256 = sha256(&bytes);
    if !is_lower_hex(&file_sha256, 64)
        || req
            .capture_file_sha256
            .as_ref()
            .is_some_and(|digest| *digest != file_sha256)
    {
        return Err("W8 capture bytes differ from the probe receipt.".into());
    }
    let mut packet = decode(&bytes)?;
    verify_rows(&plan, &packet)?;
    check_deadline(deadline)?;
    let mut result = match req.operation {
        Operation::FitCapture => {
            if packet["schemaVersion"] != 2
                || req.uncompensated_capture_path.is_some()
                || req.uncompensated_capture_file_sha256.is_some()
                || req.recovery_artifact_sha256.is_some()
                || req.recovery_artifact_path.is_some()
                || req.compacted_plan_output_path.is_some()
                || packet.get("outputPath").is_some()
                || packet.get("controls").is_some()
            {
                return Err("W8 fitting requires an uncompensated schema-2 capture.".into());
            }
            let controls = req
                .controls
                .ok_or("W8 fitting needs separately selected controls.")?;
            let (selection_sha, fit_plan_sha) = fit_plan_identity(
                &plan,
                &req.manifest_sha256,
                req.selected_sites
                    .as_deref()
                    .ok_or("Missing selected FFN sites.")?,
                req.plan_representation
                    .as_deref()
                    .ok_or("Missing selected FFN representation.")?,
                &controls,
            )?;
            if req.fit_plan_sha256 != fit_plan_sha {
                return Err("W8 fitting differs from the independently pinned fit plan.".into());
            }
            packet["controls"] = controls;
            if let Some(path) = req.output_path {
                packet["outputPath"] = json!(path);
            }
            let mut fit = crate::ffn_surrogate::run_structured_before(packet, deadline)?;
            fit["selectedGeometrySha256"] = json!(selection_sha);
            fit["fitPlanSha256"] = json!(fit_plan_sha);
            fit
        }
        Operation::CheckReplay => {
            let recovery = req
                .recovery_artifact_sha256
                .as_deref()
                .filter(|sha| is_lower_hex(sha, 64))
                .ok_or("Frozen recovery artifact SHA-256 required for replay.")?;
            if req.controls.is_some()
                || req.output_path.is_some()
                || packet["schemaVersion"] != 3
                || packet["recoveryArtifactSha256"] != recovery
                || packet["kind"] != "experimental-structured-ffn-compensated-replay-v1"
                || packet["factorApplicationArithmetic"] != "rank-major-source-order-f32-dot-add-v1"
                || packet["studentExecution"]["executionProfile"]
                    != "experimental-ffn-group-compensation-cpu-scalar-unfused-v1"
            {
                return Err(
                    "W8 replay must bind the frozen factors and the compensated probe profile."
                        .into(),
                );
            }
            let path = req
                .recovery_artifact_path
                .as_deref()
                .ok_or("Missing frozen recovery artifact.")?;
            check_deadline(deadline)?;
            let factors = read(path, 8 * 1024 * 1024)?;
            if sha256(&factors) != recovery {
                return Err("Replay recovery file differs from the frozen artifact.".into());
            }
            let mut artifact = decode(&factors)?;
            let (selection_sha, fit_plan_sha) = fit_plan_identity(
                &plan,
                &req.manifest_sha256,
                req.selected_sites
                    .as_deref()
                    .ok_or("Missing selected FFN sites.")?,
                req.plan_representation
                    .as_deref()
                    .ok_or("Missing selected FFN representation.")?,
                &artifact["controls"],
            )?;
            if req.fit_plan_sha256 != fit_plan_sha {
                return Err("W8 replay differs from the independently pinned fit plan.".into());
            }
            if artifact["studentExecution"]["prefixPolicySha256"]
                != prefix_policy_sha256(&plan, &artifact["studentExecution"], "none")?
            {
                return Err(
                    "Frozen recovery was fitted with a different student prefix policy.".into(),
                );
            }
            let original_path = req
                .uncompensated_capture_path
                .as_deref()
                .ok_or("Missing independently pinned uncompensated capture.")?;
            let original_digest = req
                .uncompensated_capture_file_sha256
                .as_deref()
                .filter(|sha| is_lower_hex(sha, 64))
                .ok_or("Missing uncompensated capture file SHA-256.")?;
            check_deadline(deadline)?;
            let original_bytes = read(original_path, 32 * 1024 * 1024)?;
            if sha256(&original_bytes) != original_digest {
                return Err(
                    "Uncompensated capture differs from its independently pinned bytes.".into(),
                );
            }
            let original = decode(&original_bytes)?;
            verify_rows(&plan, &original)?;
            let replay = crate::ffn_surrogate::check_replay_factors(
                &mut artifact,
                original,
                &mut packet,
                deadline,
            )?;
            let passed = replay["developmentScreen"]["passed"] == true;
            let compacted_plan_sha256 = if let Some(path) =
                req.compacted_plan_output_path.filter(|_| passed)
            {
                // A replay covers only this site. Derive a one-site plan from
                // the observed omission and effective frozen rank.
                let compacted = json!({"schemaVersion":1,"weightRepresentation":plan.representation()?,
                    "sites":[{"layer":plan.capture.layer,"omittedGroups":plan.capture.omitted_groups,
                        "recoveryRank":artifact["rank"]}]});
                crate::ffn_plan::run(compacted.clone())?;
                let bytes = serde_json::to_vec(&compacted).map_err(|e| e.to_string())?;
                bonsai_artifacts::validate_external_path(&path).map_err(|e| e.to_string())?;
                let digest = sha256(&bytes);
                if !is_lower_hex(&digest, 64) {
                    return Err("Could not hash the compacted FFN plan.".into());
                }
                check_deadline(deadline)?;
                crate::weight_patch::publish(&path, &bytes)?;
                Some(digest)
            } else {
                None
            };
            json!({"schemaVersion":1,
                "status":if passed {"replay-handoff-verified"} else {"replay-development-rejected"},
                "evidenceKind":"teacher-forced-forward",
                "bitwiseVerifiedCompensatedRows":replay["bitwiseVerifiedCompensatedRows"],
                "bitwiseVerifiedOriginalPrefixRows":replay["bitwiseVerifiedOriginalPrefixRows"],
                "verifiedFitInputSha256":replay["verifiedFitInputSha256"],
                "uncompensatedCaptureFileSha256":original_digest,
                "selectedGeometrySha256":selection_sha,"fitPlanSha256":fit_plan_sha,
                "developmentScreen":replay["developmentScreen"],
                "diagnostics":replay["diagnostics"],
                "compactedPlanSha256":compacted_plan_sha256,
                "recoveryArtifactSha256":recovery, "behaviorQualified":false, "performanceQualified":false})
        }
    };
    check_deadline(deadline)?;
    result["calibrationManifestSha256"] = json!(req.manifest_sha256);
    result["captureFileSha256"] = json!(file_sha256);
    if let (Some(tick), Some(frequency)) = (req.owner_deadline_tick, req.tick_frequency) {
        result["ownerDeadlineTick"] = json!(tick);
        result["clockFrequency"] = json!(frequency);
    }
    Ok(result)
}

#[cfg(test)]
mod tests;
