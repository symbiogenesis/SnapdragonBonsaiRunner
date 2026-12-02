//! Independent full-state replay of the configured DaisyRose cancellation control.

use std::{collections::BTreeMap, path::Path};

use bonsai_cpu_policy::hardware::SnapdragonFamily;

use super::{
    TOKEN, VOCABULARY, Value, checker, configured_scale, decode, integer, inventory, is_lower_hex,
    json, native, owner, path, read, read_match, read_stdout, require, sha256, state_layout, text,
    verify_loaded_adapter, verify_loaded_weights,
};

pub(super) const LANE: &str = "configured-rollback";
const RECEIPT_BYTES: u64 = 65_536;
const LOGITS: &str = "logits.f32le";
const SCOPE: &str = "source-graph-transactional-cancellation-and-fresh-continuation";
const MAX_PAYLOAD_BYTES: u64 = 2_147_483_648;
const CHECKPOINT_BYTES: u64 = 268_435_456;
const STEPS: [&str; 6] = [
    "exact-model-and-profile-loaded",
    "complete-pre-cancellation-state-and-logits-captured",
    "extended-prompt-and-one-evaluated-token-cancelled",
    "complete-state-tokens-and-logits-restored-before-any-reset",
    "post-rollback-one-token-continuation-captured",
    "fresh-recompute-continuation-token-full-state-and-logits-match",
];

struct Snapshot {
    manifest_sha256: String,
    payload_bytes: u64,
    digests: BTreeMap<String, String>,
}

fn read_snapshot(
    root: &Path,
    layout: &BTreeMap<String, u64>,
    tokens: &Value,
    claimed_greedy: Option<u64>,
    checkpoint: &mut impl FnMut() -> crate::Result<()>,
) -> crate::Result<Snapshot> {
    let files = inventory(root, false)?;
    require(
        files.iter().eq(layout.keys()),
        "DaisyRose rollback snapshot is missing state or has an unexpected payload",
    )?;
    let manifest = read(&root.join("capture.json"), RECEIPT_BYTES)?;
    let record = decode(&manifest)?;
    let entries = record["files"]
        .as_array()
        .filter(|entries| entries.len() == layout.len())
        .ok_or("DaisyRose rollback snapshot manifest has an incomplete inventory")?;
    require(
        record["tokens"] == *tokens,
        "DaisyRose rollback snapshot committed tokens differ",
    )?;
    let mut digests = BTreeMap::new();
    let mut payload_bytes = 0;
    for entry in entries {
        checkpoint()?;
        let name = text(entry, "file")?;
        let elements = *layout
            .get(name)
            .ok_or("Unexpected DaisyRose rollback snapshot filename")?;
        let bytes = elements * 4;
        let hash = text(entry, "sha256")?;
        require(
            entry["values"] == elements
                && entry["bytes"] == bytes
                && is_lower_hex(hash, 64)
                && digests.insert(name.to_owned(), hash.to_owned()).is_none(),
            "DaisyRose rollback snapshot has a duplicate or invalid manifest entry",
        )?;
        let payload = read_match(&root.join(name), bytes, Some(bytes), Some(hash))?;
        if let Some(greedy) = claimed_greedy.filter(|_| name == LOGITS) {
            native::validate_greedy(&payload, greedy)?;
        } else {
            require(
                payload
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|bits| f32::from_le_bytes(*bits).is_finite()),
                "DaisyRose rollback snapshot contains a nonfinite value",
            )?;
        }
        payload_bytes += bytes;
    }
    Ok(Snapshot {
        manifest_sha256: sha256(&manifest),
        payload_bytes,
        digests,
    })
}

fn snapshot_layouts() -> [BTreeMap<String, u64>; 2] {
    let initial: BTreeMap<String, u64> = state_layout("")
        .into_iter()
        .chain([(LOGITS.into(), VOCABULARY)])
        .collect();
    let mut continued = initial.clone();
    for block in (3..64).step_by(4) {
        for kind in ["key", "value"] {
            continued.insert(format!("block-{block}-{kind}-1.f32le"), 1_024);
        }
    }
    [initial, continued]
}

pub(super) fn replay(request: &Value) -> crate::Result<Value> {
    replay_with_layouts(request, &snapshot_layouts())
}

fn replay_with_layouts(
    request: &Value,
    layouts: &[BTreeMap<String, u64>; 2],
) -> crate::Result<Value> {
    let root = path(request, "rollback")?;
    let owner_path = path(request, "ownerReceipt")?;
    crate::bounded_input::validate_plain_absolute(&owner_path)?;
    let hash = text(request, "ownerReceiptSha256")?;
    require(
        is_lower_hex(hash, 64),
        "Invalid DaisyRose rollback owner digest",
    )?;
    let receipt = decode(&read_match(&owner_path, RECEIPT_BYTES, None, Some(hash))?)?;
    let arm = &receipt["arms"][0];
    let family = text(&receipt, "deviceModel")?;
    require(
        receipt["schemaVersion"] == 1
            && receipt["operation"] == "daisyrose-rollback-capture"
            && receipt["captureExecutionAuthenticated"] == true
            && receipt["arms"]
                .as_array()
                .is_some_and(|arms| arms.len() == 1)
            && arm["name"] == LANE
            && [SnapdragonFamily::XElite, SnapdragonFamily::X2EliteExtreme]
                .iter()
                .any(|device| device.device_model() == family),
        "DaisyRose rollback does not match its independently pinned owner capture",
    )?;
    let job = owner::verify_job(arm, &root.join("supervision.json"))?;
    let power_conditions = owner::verify_power(&receipt)?;
    let mut report = compare_with_layouts(request, layouts, || Ok(()))?;
    require(
        receipt["status"] == report["status"] && receipt["comparison"] == report,
        "DaisyRose rollback replay differs from the complete owner comparison",
    )?;
    report["ownerExecution"] = json!({
        "receiptSha256":hash,"deviceModel":family,"startedUtc":receipt["startedUtc"],
        "ownerWorkSeconds":receipt["ownerWorkSeconds"],"estimatedSeconds":receipt["estimatedSeconds"],
        "arm":job,
        "powerBefore":receipt["powerBefore"],"powerAfter":receipt["powerAfter"],
        "powerConditions":power_conditions,
    });
    report["captureExecutionAuthenticated"] = json!(true);
    report["configuredSourceGraphRollbackVerified"] =
        json!(report["status"] == "passed-configured-source-graph-rollback");
    Ok(report)
}

#[cfg(windows)]
pub(super) fn compare(
    request: &Value,
    checkpoint: impl FnMut() -> crate::Result<()>,
) -> crate::Result<Value> {
    compare_with_layouts(request, &snapshot_layouts(), checkpoint)
}

fn compare_with_layouts(
    request: &Value,
    layouts: &[BTreeMap<String, u64>; 2],
    mut checkpoint: impl FnMut() -> crate::Result<()>,
) -> crate::Result<Value> {
    checkpoint()?;
    let model_lock = decode(include_bytes!(
        "../../../../../config/bonsai-2-5-27b.lock.json"
    ))?;
    let model = &model_lock["variants"]["pq2"];
    let adapter = decode(include_bytes!(
        "../../../../../config/daisyrose-lora.lock.json"
    ))?;
    let runtime = decode(include_bytes!(
        "../../../../../config/prism-inference.lock.json"
    ))?;
    let backend = text(request, "backend")?;
    let workers =
        u8::try_from(integer(request, "rowWorkers")?).map_err(|error| error.to_string())?;
    let revision = text(request, "captureRunnerRevision")?;
    let tools_sha = text(request, "captureToolsSha256")?;
    let tools_path = path(request, "captureTools")?;
    crate::bounded_input::validate_plain_absolute(&tools_path)?;
    require(
        ["scalar", "neon"].contains(&backend)
            && [1, 4].contains(&workers)
            && is_lower_hex(revision, 40)
            && is_lower_hex(tools_sha, 64)
            && adapter["baseModelSha256"] == model["sha256"],
        "DaisyRose rollback requires the active PQ2 and a source-bound CPU selection",
    )?;
    let tools = decode(&read_match(
        &tools_path,
        RECEIPT_BYTES,
        None,
        Some(tools_sha),
    )?)?;
    require(
        tools["SchemaVersion"] == 4,
        "DaisyRose rollback requires a current checker receipt",
    )?;
    let image = checker(&tools, &runtime, revision, workers)?;
    let scale_bits = format!("{:08x}", configured_scale(&adapter)?.to_bits());
    let root = path(request, "rollback")?;
    let (records, stdout_sha256) = read_stdout(&root)?;
    let [weights, loaded] = records.as_slice() else {
        return Err("Expected weights and adapter load events for DaisyRose rollback".into());
    };
    verify_loaded_weights(weights, model)?;
    verify_loaded_adapter(loaded, model, &adapter, &scale_bits)?;

    let raw_receipt = read(&root.join("rollback.json"), RECEIPT_BYTES)?;
    let receipt = decode(&raw_receipt)?;
    let prompt = json!([TOKEN]);
    let identity = json!({
        "modelSha256":model["sha256"],"representation":model["representation"],
        "multiRankAdapterSha256":adapter["sha256"],"multiRankAdapterScaleBits":scale_bits,
        "multiRankAdapterMaxRank":adapter["maxRank"],"rowWorkers":workers,
        "backendRequested":backend,"promptTokens":prompt,
    });
    let token = integer(&receipt, "continuationToken")?;
    require(
        receipt["schemaVersion"] == 1
            && receipt["status"] == "passed"
            && receipt["scope"] == SCOPE
            && receipt["identity"] == identity
            && receipt["captureStopToken"] == 0
            && receipt["captureStopIsProductionSampler"] == false
            && receipt["maximumSnapshotPayloadBytes"] == MAX_PAYLOAD_BYTES
            && receipt["rollbackCheckpointBudgetBytes"] == CHECKPOINT_BYTES
            && receipt["completedSteps"] == json!(STEPS)
            && integer(&receipt, "cancelledProvisionalToken")? < VOCABULARY
            && token < VOCABULARY,
        "DaisyRose checker rollback receipt has an incomplete or changed control",
    )?;
    let continued = json!([TOKEN, token]);
    let before = read_snapshot(
        &root.join("before"),
        &layouts[0],
        &prompt,
        Some(token),
        &mut checkpoint,
    )?;
    let restored = read_snapshot(
        &root.join("restored"),
        &layouts[0],
        &prompt,
        None,
        &mut checkpoint,
    )?;
    let continuation = read_snapshot(
        &root.join("continuation"),
        &layouts[1],
        &continued,
        None,
        &mut checkpoint,
    )?;
    let fresh = read_snapshot(
        &root.join("fresh"),
        &layouts[1],
        &continued,
        None,
        &mut checkpoint,
    )?;
    let payload_bytes = before.payload_bytes
        + restored.payload_bytes
        + continuation.payload_bytes
        + fresh.payload_bytes;
    require(
        payload_bytes <= MAX_PAYLOAD_BYTES
            && receipt["snapshotPayloadBytesWritten"] == payload_bytes,
        "DaisyRose rollback snapshot payload total differs",
    )?;
    let restored_exact = before.digests == restored.digests;
    let continuation_exact = continuation.digests == fresh.digests;
    let status = if restored_exact && continuation_exact {
        "passed-configured-source-graph-rollback"
    } else {
        "failed-configured-source-graph-rollback"
    };
    Ok(json!({
        "schemaVersion":1,"status":status,"scope":SCOPE,"identity":identity,"kvCache":"f16",
        "checker":image,"prismSource":tools["RustSource"],"captureToolsSha256":tools_sha,
        "captureRunnerRevision":revision,"stdoutSha256":stdout_sha256,
        "checkerRollbackSha256":sha256(&raw_receipt),"snapshotPayloadBytes":payload_bytes,
        "cancelledProvisionalToken":receipt["cancelledProvisionalToken"],"continuationToken":token,
        "snapshots":{"before":before.manifest_sha256,"restored":restored.manifest_sha256,
            "continuation":continuation.manifest_sha256,"fresh":fresh.manifest_sha256},
        "restoredByteExact":restored_exact,"continuationByteExact":continuation_exact,
        "configuredSourceGraphRollbackVerified":false,"captureExecutionAuthenticated":false,
        "productionServiceQualified":false,"effectiveBackendQualified":false,"defaultMayChange":false,
    }))
}

#[cfg(test)]
mod tests;
