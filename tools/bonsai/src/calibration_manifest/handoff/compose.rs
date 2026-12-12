//! Offline composition replays pinned one-site captures before packaging the
//! original frozen artifact bytes for the existing selective loader.

use super::{
    Deserialize, Handoff, Operation, PathBuf, Value, is_lower_hex, json, read, reviewed_plan,
    sha256,
};
use bonsai_artifacts::ffn_recovery::{KIND, RecoverySet, RecoverySite};

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Request {
    schema_version: u32,
    operation: String,
    compacted_plan_path: PathBuf,
    compacted_plan_sha256: String,
    replays: Vec<Value>,
    output_path: PathBuf,
}

struct Verified {
    artifact_sha256: String,
    replay_receipt_sha256: String,
    bytes: Vec<u8>,
}

// Artifact geometry covers only positive ranks. A changed omission-only
// layer would otherwise survive a recomputed plan pin and every site replay.
fn verify_inventory(plan_bytes: &[u8], replays: &[Value]) -> crate::Result<()> {
    let plan = super::decode(plan_bytes)?;
    if plan["schemaVersion"] != 1 {
        return Err("FFN composition requires a schema-1 serving plan.".into());
    }
    let evaluated = crate::ffn_plan::run(plan)?;
    let serving = evaluated["sites"]
        .as_array()
        .ok_or("Missing FFN serving sites.")?;
    let mut common = None;
    for replay in replays {
        let selected = super::physical_sites(
            replay["selectedSites"]
                .as_array()
                .ok_or("Missing FFN replay selection.")?,
        )?;
        // The fitter can emit fewer independent directions than requested.
        // The final factor check still requires the exact exported rank.
        if common.as_ref().is_some_and(|sites| sites != &selected)
            || replay["planRepresentation"] != evaluated["weightRepresentation"]
            || selected.len() != serving.len()
            || selected.iter().zip(serving).any(|(fit, actual)| {
                fit["layer"] != actual["layer"]
                    || fit["omittedGroups"] != actual["omittedGroups"]
                    || (fit["recoveryRank"] == 0) != (actual["recoveryRank"] == 0)
                    || fit["recoveryRank"].as_u64() < actual["recoveryRank"].as_u64()
            })
        {
            return Err(
                "FFN composition changes the physical inventory of the frozen fit plans.".into(),
            );
        }
        common = Some(selected);
    }
    Ok(())
}

fn replay_site(request: Value, cohort: &mut Option<String>) -> crate::Result<Verified> {
    let check: Handoff = serde_json::from_value(request.clone())
        .map_err(|_| "Invalid FFN recovery set replay request.")?;
    if !matches!(check.operation, Operation::CheckReplay)
        || check.compacted_plan_output_path.is_some()
        || check.owner_deadline_tick.is_some()
        || check.tick_frequency.is_some()
    {
        return Err(
            "FFN composition requires offline check-replay inputs without publication.".into(),
        );
    }
    // Keep fit, development and sealed held-out cases, token selections,
    // template, source and primary adapter identical across physical sites.
    let manifest = reviewed_plan(&check.manifest_path, &check.manifest_sha256)?;
    let common = serde_json::to_vec(&(
        &manifest.source,
        &manifest.held_out_packet_sha256,
        &manifest.cases,
        &manifest.capture.sequences,
    ))
    .map_err(|e| e.to_string())?;
    let cohort_sha = super::super::digest(b"bonsai-w8-recovery-cohort-v1\0", &common)?;
    if cohort
        .as_ref()
        .is_some_and(|expected| expected != &cohort_sha)
    {
        return Err(
            "FFN composition changes the calibration source, splits or token cohort.".into(),
        );
    }
    *cohort = Some(cohort_sha);
    let receipt = super::run(request)?;
    if receipt["status"] != "replay-handoff-verified"
        || receipt["developmentScreen"]["passed"] != true
    {
        return Err(format!(
            "FFN layer {} failed its compensated development replay.",
            manifest.capture.layer
        ));
    }
    let replay_receipt_sha256 = sha256(&serde_json::to_vec(&receipt).map_err(|e| e.to_string())?);
    let artifact_sha256 = check
        .recovery_artifact_sha256
        .ok_or("Missing FFN artifact pin.")?;
    let bytes = read(
        &check
            .recovery_artifact_path
            .ok_or("Missing FFN artifact path.")?,
        bonsai_artifacts::MAX_FFN_COMPENSATION_BYTES,
    )?;
    if sha256(&bytes) != artifact_sha256 {
        return Err("Frozen site changed after replay.".into());
    }
    Ok(Verified {
        artifact_sha256,
        replay_receipt_sha256,
        bytes,
    })
}

pub(in crate::calibration_manifest) fn compose_recovery(value: Value) -> crate::Result<Value> {
    let request: Request =
        serde_json::from_value(value).map_err(|_| "Invalid FFN recovery composition request.")?;
    if request.schema_version != 1
        || request.operation != "compose-recovery"
        || !(2..=64).contains(&request.replays.len())
        || !is_lower_hex(&request.compacted_plan_sha256, 64)
    {
        return Err(
            "Composition requires 2..=64 independently pinned site replays and a frozen plan."
                .into(),
        );
    }
    bonsai_artifacts::validate_external_path(&request.output_path).map_err(|e| e.to_string())?;
    if request
        .output_path
        .try_exists()
        .map_err(|e| e.to_string())?
    {
        return Err("FFN recovery set destination already exists.".into());
    }
    let plan_bytes = read(
        &request.compacted_plan_path,
        bonsai_artifacts::MAX_COMPACTED_FFN_PLAN_BYTES,
    )?;
    if sha256(&plan_bytes) != request.compacted_plan_sha256 {
        return Err("FFN composition plan differs from its independent pin.".into());
    }
    verify_inventory(&plan_bytes, &request.replays)?;
    let mut cohort = None;
    let mut verified = Vec::new();
    let mut total = 0_u64;
    for replay in request.replays {
        let site = replay_site(replay, &mut cohort)?;
        total += u64::try_from(site.bytes.len()).map_err(|_| "Invalid FFN site size.")?;
        if total > bonsai_artifacts::MAX_FFN_RECOVERY_SET_BYTES {
            return Err("FFN recovery set exceeds 256 MiB.".into());
        }
        verified.push(site);
    }
    let mut sites = Vec::with_capacity(verified.len());
    for item in &verified {
        sites.push(RecoverySite {
            artifact_sha256: &item.artifact_sha256,
            replay_receipt_sha256: &item.replay_receipt_sha256,
            artifact: serde_json::from_slice(&item.bytes).map_err(|_| "Malformed FFN site.")?,
        });
    }
    let set = RecoverySet {
        schema_version: 3,
        kind: KIND,
        compacted_plan_sha256: &request.compacted_plan_sha256,
        sites,
    };
    let output = serde_json::to_vec(&set).map_err(|e| e.to_string())?;
    let identities = verified
        .iter()
        .map(|item| {
            json!({
                "artifactSha256":item.artifact_sha256,
                "replayReceiptSha256":item.replay_receipt_sha256
            })
        })
        .collect::<Vec<_>>();
    drop(verified);
    crate::adapter_stack::verify_composed_ffn(
        &request.compacted_plan_path,
        &request.compacted_plan_sha256,
        &output,
    )?;
    let output_sha = sha256(&output);
    if !is_lower_hex(&output_sha, 64) {
        return Err("Could not hash the FFN recovery set.".into());
    }
    crate::weight_patch::publish(&request.output_path, &output)?;
    Ok(json!({
        "schemaVersion":1,"status":"independent-site-replays-verified",
        "compactedPlanSha256":request.compacted_plan_sha256,
        "recoverySetSha256":output_sha,"recoverySetBytes":output.len(),
        "calibrationCohortSha256":cohort,"sites":identities,
        "sourceAuthenticated":false,"changedPrefixDriftRecoveryQualified":false,
        "behaviorQualified":false,"performanceQualified":false,
    }))
}
