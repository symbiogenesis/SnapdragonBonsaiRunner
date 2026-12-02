//! Join an independently pinned owner capture to the raw numerical replay.

use bonsai_cpu_policy::{hardware::SnapdragonFamily, power};

use super::{Value, decode, integer, is_lower_hex, json, path, read_match, require, text};

pub(super) const LANES: [&str; 3] = ["absent", "loaded-zero", "configured"];
pub(super) const FORWARD_CAPTURE: &str = "daisyrose-cpu-capture";
pub(super) const ROLLBACK_CAPTURE: &str = "daisyrose-rollback-capture";
pub(super) const BUDGET_SECONDS: u64 = 300;
pub(super) const JOB_FIELDS: [&str; 4] = [
    "ModelProcessStarted",
    "ExitCode",
    "OwnedJobEmpty",
    "CleanupSucceeded",
];
const RECEIPT_LIMIT: u64 = 131_072;

pub(super) fn verify(request: &Value, comparison: &Value) -> crate::Result<Option<Value>> {
    if request.get("ownerReceipt").is_none() && request.get("ownerReceiptSha256").is_none() {
        return Ok(None);
    }
    let digest = text(request, "ownerReceiptSha256")?;
    require(
        is_lower_hex(digest, 64),
        "Invalid DaisyRose owner receipt digest",
    )?;
    let receipt = path(request, "ownerReceipt")?;
    crate::bounded_input::validate_plain_absolute(&receipt)?;
    let owner = decode(&read_match(&receipt, RECEIPT_LIMIT, None, Some(digest))?)?;
    let mut execution = verify_capture(&owner, comparison, digest, FORWARD_CAPTURE)?;
    let arms = owner["arms"]
        .as_array()
        .filter(|arms| arms.len() == LANES.len())
        .ok_or("DaisyRose owner receipt requires all three completed arms")?;
    let mut verified = Vec::with_capacity(LANES.len());
    for (arm, (lane, key)) in
        arms.iter().zip(
            LANES
                .into_iter()
                .zip(["absent", "loadedZero", "configured"]),
        )
    {
        require(arm["name"] == lane, "Invalid DaisyRose owner arm order")?;
        let root = path(request, key)?;
        verified.push(verify_job(arm, &root, &comparison[key]["stdoutSha256"])?);
    }
    execution["armPowerConditions"] = verify_arm_power(&owner, arms)?;
    execution["arms"] = json!(verified);
    Ok(Some(execution))
}

pub(super) fn verify_capture(
    receipt: &Value,
    comparison: &Value,
    digest: &str,
    operation: &str,
) -> crate::Result<Value> {
    let model = text(receipt, "deviceModel")?;
    require(
        receipt["schemaVersion"] == 1
            && receipt["operation"] == operation
            && receipt["captureExecutionAuthenticated"] == true
            && receipt["status"] == comparison["status"]
            && receipt["comparison"] == *comparison
            && receipt["captureToolsSha256"] == comparison["captureToolsSha256"]
            && receipt["captureRunnerRevision"] == comparison["captureRunnerRevision"]
            && receipt["checker"] == comparison["checker"]
            && [SnapdragonFamily::XElite, SnapdragonFamily::X2EliteExtreme]
                .iter()
                .any(|family| family.device_model() == model),
        "DaisyRose owner receipt does not bind this complete capture, checker and supported device",
    )?;
    Ok(json!({
        "receiptSha256":digest,"deviceModel":model,
        "clock":verify_clock(receipt)?,"startedUtc":receipt["startedUtc"],
        "ownerWorkSeconds":receipt["ownerWorkSeconds"],"estimatedSeconds":receipt["estimatedSeconds"],
        "powerBefore":receipt["powerBefore"],"powerAfter":receipt["powerAfter"],
        "powerConditions":verify_power(receipt)?,"sleepInhibitionActive":receipt["sleepInhibitionActive"],
    }))
}

fn verify_clock(receipt: &Value) -> crate::Result<Value> {
    crate::native_acceptance_budget::utc_ticks(text(receipt, "startedUtc")?)?;
    let frequency = integer(receipt, "clockFrequency")?;
    let started = integer(receipt, "startedTick")?;
    let allowance = integer(receipt, "ownerWorkSeconds")?;
    let estimate = integer(receipt, "estimatedSeconds")?;
    let deadline = integer(receipt, "deadlineTick")?;
    let effective = integer(receipt, "effectiveDeadlineTick")?;
    let inherited = match &receipt["inheritedDeadlineTick"] {
        Value::Null => u64::MAX,
        _ => integer(receipt, "inheritedDeadlineTick")?,
    };
    require(
        (1..=1_000_000_000_000).contains(&frequency)
            && (1..=900).contains(&allowance)
            && receipt["maximumBudgetSeconds"] == BUDGET_SECONDS
            && started
                .checked_add(allowance.min(BUDGET_SECONDS) * frequency)
                .is_some_and(|tick| deadline == tick.min(inherited))
            && effective > started
            && effective <= deadline
            && (1..=(deadline - started) / frequency).contains(&estimate),
        "DaisyRose receipt clock or estimate differs from the original allowance",
    )?;
    Ok(
        json!({"frequency":frequency,"startedTick":started,"deadlineTick":deadline,
        "effectiveDeadlineTick":effective,"inheritedDeadlineTick":receipt["inheritedDeadlineTick"]}),
    )
}

pub(super) fn verify_arm_power(receipt: &Value, arms: &[Value]) -> crate::Result<Value> {
    let arm_conditions = power::compare_samples(arms);
    require(
        arm_conditions == receipt["armPowerConditions"],
        "DaisyRose across-arm power conditions differ from retained observations",
    )?;
    Ok(arm_conditions)
}

pub(super) fn verify_job(
    arm: &Value,
    root: &std::path::Path,
    stdout_sha256: &Value,
) -> crate::Result<Value> {
    let hash = text(arm, "supervisionSha256")?;
    require(
        is_lower_hex(hash, 64),
        "Invalid DaisyRose supervision digest",
    )?;
    let job = decode(&read_match(
        &root.join("supervision.json"),
        RECEIPT_LIMIT,
        None,
        Some(hash),
    )?)?;
    let evidence_argument = arm["arguments"]
        .as_array()
        .and_then(|args| args.iter().rev().nth(2))
        .and_then(Value::as_str)
        .ok_or("Missing original DaisyRose checker evidence argument")?;
    require(
        job["SchemaVersion"] == 1
            && job["Status"] == "completed"
            && job["ModelProcessStarted"] == true
            && job["ExitCode"] == 0
            && job["OwnedJobEmpty"] == true
            && job["CleanupSucceeded"] == true
            && job["EvidenceDirectory"] == evidence_argument
            && JOB_FIELDS.iter().all(|field| arm[*field] == job[*field]),
        "DaisyRose supervision does not bind this execution and owned Job teardown",
    )?;
    let stdout_bytes = integer(arm, "stdoutBytes")?;
    let stdout_hash = stdout_sha256
        .as_str()
        .filter(|hash| is_lower_hex(hash, 64))
        .ok_or("Missing DaisyRose stdout digest")?;
    read_match(
        &root.join("stdout.txt"),
        65_536,
        Some(stdout_bytes),
        Some(stdout_hash),
    )?;
    Ok(json!({
        "name":arm["name"],"supervisionSha256":hash,"wallMilliseconds":integer(&job, "WallMilliseconds")?,
        "stdoutBytes":stdout_bytes,"stdoutSha256":stdout_hash,
        "peakJobMemoryBytes":job["PeakJobMemoryBytes"],"processMemory":job["ProcessMemory"],
        "powerBefore":arm["powerBefore"],"powerAfter":arm["powerAfter"],
        "powerConditions": verify_power(arm)?,
    }))
}

fn verify_power(record: &Value) -> crate::Result<Value> {
    let before = &record["powerBefore"];
    let after = &record["powerAfter"];
    let valid_snapshot = |snapshot: &Value| {
        let status = snapshot["status"].as_str();
        snapshot["source"] == "GetSystemPowerStatus"
            && match status {
                Some("observed") => {
                    snapshot["battery_saver"].is_boolean()
                        && snapshot
                            .get("ac_online")
                            .is_some_and(|value| value.is_boolean() || value.is_null())
                        && snapshot.get("battery_percent").is_some_and(|value| {
                            value.is_null() || value.as_u64().is_some_and(|percent| percent <= 100)
                        })
                }
                Some("unknown") => *snapshot == power::unknown_snapshot(),
                _ => false,
            }
    };
    let calculated = power::compare_endpoints(before, after);
    require(
        valid_snapshot(before) && valid_snapshot(after) && calculated == record["powerConditions"],
        "DaisyRose power conditions differ from retained endpoint observations",
    )?;
    Ok(calculated)
}
