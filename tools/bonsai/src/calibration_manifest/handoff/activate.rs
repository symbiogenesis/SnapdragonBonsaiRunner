//! Install the exact offline replay result, without sending model trial paths
//! or independent calibration inputs to the packaged runtime.

use super::{Deserialize, Path, PathBuf, Value, is_lower_hex, json, sha256};
use crate::Result;

fn stage_path(data: &Path) -> Result<PathBuf> {
    bonsai_artifacts::validate_external_path(data).map_err(|err| err.to_string())?;
    if !data.is_absolute() || !data.is_dir() {
        return Err("FFN activation requires an existing absolute data directory.".into());
    }
    Ok(data.join(format!(".ffn-{}.json", crate::startup_process::unique())))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Omission {
    schema_version: u32,
    operation: String,
    data_directory: PathBuf,
    sensitivity_path: PathBuf,
    selection_input_sha256: String,
    frozen_selection_sha256: String,
    #[serde(default)]
    replace_existing: bool,
}

pub(in crate::calibration_manifest) fn activate_omission(value: Value) -> Result<Value> {
    let req: Omission =
        serde_json::from_value(value).map_err(|_| "Invalid FFN omission activation request.")?;
    if req.schema_version != 1
        || req.operation != "activate-omission"
        || !req.sensitivity_path.is_absolute()
        || !is_lower_hex(&req.selection_input_sha256, 64)
        || !is_lower_hex(&req.frozen_selection_sha256, 64)
    {
        return Err("FFN omission activation requires a frozen input and selection.".into());
    }
    let stage = stage_path(&req.data_directory)?;
    // Replay the actual sensitivity request, never the producer's selection
    // receipt. Only the selected physical omissions enter the installed file.
    let request = super::decode(&super::read(&req.sensitivity_path, 16 * 1024 * 1024)?)?;
    if request["schemaVersion"] != 2 {
        return Err("Expected a schema-2 FFN sensitivity request.".into());
    }
    let receipt = crate::ffn_plan::run(request)?;
    if receipt["selectionInputSha256"] != req.selection_input_sha256
        || receipt["frozenSelectionSha256"] != req.frozen_selection_sha256
    {
        return Err("FFN sensitivity replay differs from the pinned input or selection.".into());
    }
    let sites = super::physical_sites(
        receipt["selectedFfnSites"]
            .as_array()
            .ok_or("Missing selected FFN sites.")?,
    )?;
    if sites.is_empty() || sites.iter().any(|site| site["recoveryRank"] != 0) {
        return Err(
            "An omission-only default requires one or more omissions and zero recovery ranks."
                .into(),
        );
    }
    let plan = json!({
        "schemaVersion":1, "weightRepresentation":receipt["weightRepresentation"], "sites":sites
    });
    if crate::ffn_plan::run(plan.clone())?["aggregate"] != receipt["aggregate"] {
        return Err("Selected FFN omissions disagree with canonical accounting.".into());
    }
    let bytes = serde_json::to_vec(&plan).map_err(|err| err.to_string())?;
    let digest = sha256(&bytes);
    let _parents = crate::startup_download::repair_parents(&stage)?;
    crate::weight_patch::publish(&stage, &bytes)?;
    let _cleanup = crate::fs_guard::TempFileGuard::new(stage.clone());
    let activation = crate::adapter_stack::activate_ffn(
        &req.data_directory,
        None,
        (&stage, &digest),
        None,
        req.replace_existing,
    )?;
    Ok(json!({
        "schemaVersion":1,"operation":"activate-omission","activation":activation,
        "selectionInputSha256":req.selection_input_sha256,"frozenSelectionSha256":req.frozen_selection_sha256,
        "compactedPlanSha256":digest,"aggregate":receipt["aggregate"],"siteCount":sites.len(),
        "sourceAuthenticated":false,"behaviorQualified":false,"performanceQualified":false
    }))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Request {
    schema_version: u32,
    operation: String,
    data_directory: PathBuf,
    primary_path: Option<PathBuf>,
    #[serde(default)]
    replace_existing: bool,
    replay: Value,
}

pub(in crate::calibration_manifest) fn activate_recovery(value: Value) -> Result<Value> {
    let mut req: Request =
        serde_json::from_value(value).map_err(|_| "Invalid FFN activation request.")?;
    if req.schema_version != 1
        || req.operation != "activate-recovery"
        || !req.replay["ownerDeadlineTick"].is_null()
        || !req.replay["tickFrequency"].is_null()
        || !req.replay["compactedPlanOutputPath"].is_null()
        || !req.replay["outputPath"].is_null()
    {
        return Err(
            "FFN activation requires schema 1 and an offline replay without output paths.".into(),
        );
    }
    let composed = match req.replay["operation"].as_str() {
        Some("check-replay") => false,
        Some("compose-recovery") => {
            if !bonsai_cpu_policy::chat_startup::pinned_prism_version_supports_v0_1_55() {
                return Err("Multi-site FFN activation requires Prism 0.1.55 or newer.".into());
            }
            true
        }
        _ => return Err("Expected check-replay or compose-recovery for FFN activation.".into()),
    };
    let data = &req.data_directory;
    // Delegate publication to the producer, which exclusively creates this
    // path. Only arm cleanup after the producer confirms it published bytes.
    let stage = stage_path(data)?;
    let _parents = crate::startup_download::repair_parents(&stage)?;
    let (plan, recovery, receipt, key) = if composed {
        let plan: PathBuf = serde_json::from_value(req.replay["compactedPlanPath"].clone())
            .map_err(|_| "Missing independently pinned FFN composition plan.")?;
        req.replay["outputPath"] = json!(stage);
        let receipt = super::compose_recovery(req.replay)?;
        (plan, stage.clone(), receipt, "recoverySetSha256")
    } else {
        let recovery: PathBuf = serde_json::from_value(req.replay["recoveryArtifactPath"].clone())
            .map_err(|_| "Missing frozen recovery artifact.")?;
        req.replay["compactedPlanOutputPath"] = json!(stage);
        let receipt = super::run(req.replay)?;
        if receipt["status"] != "replay-handoff-verified"
            || receipt["developmentScreen"]["passed"] != true
        {
            // Preserve the losing diagnostics, with no fallback activation.
            return Ok(json!({
                "schemaVersion":1, "operation":"activate-recovery", "replay":receipt,
                "activation":{"activated":false, "reason":"replay-development-rejected"}
            }));
        }
        (stage.clone(), recovery, receipt, "recoveryArtifactSha256")
    };
    let _cleanup = crate::fs_guard::TempFileGuard::new(stage);
    let plan_pin = receipt["compactedPlanSha256"]
        .as_str()
        .ok_or("Missing replay plan pin.")?;
    let recovery_pin = receipt[key]
        .as_str()
        .ok_or("Missing replay recovery pin.")?;
    let activation = crate::adapter_stack::activate_ffn(
        data,
        req.primary_path.as_deref(),
        (&plan, plan_pin),
        Some((&recovery, recovery_pin)),
        req.replace_existing,
    )?;
    Ok(json!({
        "schemaVersion":1, "operation":"activate-recovery", "replay":receipt,
        "activation":activation, "behaviorQualified":false, "performanceQualified":false
    }))
}
