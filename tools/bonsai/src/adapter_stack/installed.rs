//! Install a complete, content-addressed local graph. Never persist external
//! input names, launcher arguments, or a partially published composition.

use std::path::{Path, PathBuf};

use bonsai_cpu_policy::Bonsai25Variant;
use bonsai_cpu_policy::chat_startup::weight_edits::{self, Pin, Stack};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{PlanRequest, run_plan, validate_existing_external_path};
use crate::Result;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct DeactivateRequest {
    #[serde(default = "super::default_schema_version")]
    schema_version: u32,
    data_directory: PathBuf,
    #[serde(default)]
    bonsai25_variant: Option<Bonsai25Variant>,
    #[serde(default, rename = "json")]
    _json: bool,
}

fn pin(item: &Value) -> Result<Pin> {
    Ok(Pin {
        bytes: item
            .get("fileBytes")
            .unwrap_or(&item["bytes"])
            .as_u64()
            .ok_or("Missing planned artifact length.")?,
        sha256: item["sha256"]
            .as_str()
            .ok_or("Missing planned artifact digest.")?
            .to_owned(),
    })
}

fn publish(data: &Path, variant: Bonsai25Variant, clear: &[u8]) -> Result<()> {
    let path = weight_edits::selection_path(data, variant);
    bonsai_artifacts::validate_external_path(&path).map_err(|err| err.to_string())?;
    let _parents = crate::startup_download::repair_parents(&path)?;
    let _lock = crate::startup_cache::lock_file(&path.with_added_extension("lock"))?;
    let sealed =
        bonsai_windows_credentials::protect_private_data(clear).map_err(|err| err.to_string())?;
    crate::fs_guard::write_atomic_bytes(&path, &sealed).map_err(|err| err.to_string())
}

pub(super) fn deactivate(req: DeactivateRequest) -> Result<Value> {
    if req.schema_version != super::SCHEMA_VERSION {
        return Err("adapter-stack deactivate requires schemaVersion 1.".into());
    }
    validate_existing_external_path(&req.data_directory, "--data")?;
    let variant = req.bonsai25_variant.unwrap_or(Bonsai25Variant::Pq2);
    publish(
        &req.data_directory,
        variant,
        &weight_edits::encode(variant, None)?,
    )?;
    Ok(
        json!({"schemaVersion":1, "operation":"deactivate", "bonsai25Variant":variant, "active":false}),
    )
}

pub(super) fn activate(mut req: PlanRequest) -> Result<Value> {
    // Activation means the first turn uses the normal scale. A launch override
    // for a different calibrated scale cannot be represented by this default.
    let expected = if req.primary_path.is_some() {
        "3f800000"
    } else {
        "00000000"
    };
    if req
        .primary_scale_bits
        .get_or_insert_with(|| expected.into())
        .as_str()
        != expected
    {
        return Err("Local defaults require primary scale 1.0, or zero without a primary.".into());
    }
    let report = run_plan(&req)?;
    if report["launcherAdapterStackEligible"] != true
        || (req.compacted_ffn_path.is_some()
            && report["compactedFfn"]["researchLauncherFlagsEligible"] != true)
    {
        return Err(
            "The adapter or recovery composition was rejected by the launch planner.".into(),
        );
    }
    let variant =
        serde_json::from_value::<Option<Bonsai25Variant>>(report["bonsai25Variant"].clone())
            .map_err(|err| err.to_string())?
            .unwrap_or(Bonsai25Variant::Pq2);
    let data = &req.data_directory;
    let optional = |item: &Value| (!item.is_null()).then(|| pin(item)).transpose();
    let stack = Stack {
        primary: optional(&report["primaryAdapter"])?,
        extras: report["extraAdapters"]
            .as_array()
            .ok_or("Missing extra adapter inventory.")?
            .iter()
            .map(pin)
            .collect::<Result<_>>()?,
        plan: optional(&report["compactedFfn"])?,
        recovery: optional(&report["ffnCompensation"])?,
        steering: optional(&report["steering"])?,
    };
    if let Some(path) = &req.steering_path {
        let bytes = crate::bounded_input::read_regular_file(
            path,
            bonsai_cpu_policy::residual_projection::MAX_SB2STR02_BYTES,
            "Oversized steering artifact.",
        )?;
        bonsai_cpu_policy::residual_projection::validate_sb2str02_bytes(&bytes)?;
        if report["steering"]["sha256"] != crate::identity::sha256(&bytes) {
            return Err("Steering bundle changed after planning.".into());
        }
    }
    let clear = weight_edits::encode(variant, Some(stack.clone()))?;
    let sources = req
        .primary_path
        .iter()
        .chain(&req.extra_paths)
        .chain(&req.compacted_ffn_path)
        .chain(&req.ffn_compensation_path)
        .chain(&req.steering_path);
    let mut guards = Vec::new();
    for (source, (pin, role)) in sources.zip(stack.pins()) {
        let destination = pin.path(data, role)?;
        crate::startup_download::install_local(
            source,
            &destination,
            pin.bytes,
            &pin.sha256,
            data,
            |_| Ok(()),
        )?;
        guards.push(
            bonsai_artifacts::VerifiedFile::verify(&destination, pin.bytes, &pin.sha256)
                .map_err(|err| err.to_string())?,
        );
    }
    if guards.len() != stack.pins().count() {
        return Err("Incomplete weight edit installation.".into());
    }
    publish(data, variant, &clear)?;
    Ok(json!({
        "schemaVersion":1, "operation":"activate", "active":true, "bonsai25Variant":variant,
        "baseModelSha256":variant.sha256(), "stack":stack, "memoryLedger":report["memoryLedger"],
        "appliesOnNextLaunch":true, "behaviorQualified":false, "performanceQualified":false
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapter_stack::run;
    use bonsai_cpu_policy::chat_startup::weight_edits::Role;
    use std::fs;

    #[test]
    fn installed_weight_edits_verify_repair_preserve_on_failure_and_deactivate() -> Result<()> {
        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-LocalEdits")?;
        let data = scratch.path();
        let source = data.join("plan.json");
        let plan = json!({"schemaVersion":1,"weightRepresentation":"PQ2_0",
            "sites":[{"layer":15,"omittedGroups":[0],"recoveryRank":0}]});
        fs::write(&source, plan.to_string()).map_err(|err| err.to_string())?;
        let activate =
            json!({"operation":"activate", "dataDirectory":data, "compactedFfnPath":source});
        let receipt = run(activate.clone())?;
        let variant = Bonsai25Variant::Pq2;
        let settings = weight_edits::selection_path(data, variant);
        let read = || -> Result<Option<Stack>> {
            let bytes = fs::read(&settings).map_err(|err| err.to_string())?;
            let clear = bonsai_windows_credentials::unprotect_private_data(&bytes)
                .map_err(|err| err.to_string())?;
            weight_edits::decode(&clear, variant)
        };
        let saved = read()?.ok_or("Missing installed stack.")?;
        assert_eq!(receipt["stack"], json!(saved));
        let path = saved
            .plan
            .as_ref()
            .ok_or("Missing plan.")?
            .path(data, Role::Plan)?;
        fs::write(&path, b"corrupt").map_err(|err| err.to_string())?;
        run(activate.clone())?;
        assert_eq!(
            fs::read_to_string(&path).map_err(|err| err.to_string())?,
            plan.to_string()
        );
        let mut crossed = activate.clone();
        crossed["bonsai25Variant"] = json!("ptq1");
        assert!(run(crossed).is_err());
        fs::write(&source, b"{}").map_err(|err| err.to_string())?;
        assert!(run(activate).is_err());
        assert_eq!(read()?, Some(saved));
        let mut clear = json!({"operation":"deactivate", "schemaVersion":2, "dataDirectory":data});
        assert!(run(clear.clone()).is_err());
        assert!(read()?.is_some());
        clear["schemaVersion"] = json!(1);
        run(clear)?;
        assert!(read()?.is_none());
        assert!(path.is_file());
        Ok(())
    }
}
