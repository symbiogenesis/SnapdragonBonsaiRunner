//! Install the exact offline replay result, without sending model trial paths
//! or independent calibration inputs to the packaged runtime.

use super::{Deserialize, PathBuf, Value, json};
use crate::Result;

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
    bonsai_artifacts::validate_external_path(data).map_err(|err| err.to_string())?;
    if !data.is_absolute() || !data.is_dir() {
        return Err("FFN activation requires an existing absolute data directory.".into());
    }
    // Delegate publication to the producer, which exclusively creates this
    // path. Only arm cleanup after the producer confirms it published bytes.
    let stage = data.join(format!(".ffn-{}.json", crate::startup_process::unique()));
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
    let activation = crate::adapter_stack::activate_recovery(
        data,
        req.primary_path.as_deref(),
        (&plan, plan_pin),
        (&recovery, recovery_pin),
        req.replace_existing,
    )?;
    Ok(json!({
        "schemaVersion":1, "operation":"activate-recovery", "replay":receipt,
        "activation":activation, "behaviorQualified":false, "performanceQualified":false
    }))
}
