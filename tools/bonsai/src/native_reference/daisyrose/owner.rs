//! Join an independently pinned owner capture to the raw numerical replay.

use bonsai_cpu_policy::power;

use super::{Value, decode, integer, is_lower_hex, json, path, read_match, require, text};

pub(super) const LANES: [&str; 3] = ["absent", "loaded-zero", "configured"];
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
    require(
        owner["schemaVersion"] == 1
            && owner["captureExecutionAuthenticated"] == true
            && owner["status"] == comparison["status"]
            && owner["comparison"] == *comparison,
        "DaisyRose owner receipt does not bind this complete numerical replay",
    )?;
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
        let file = path(request, key)?.join("supervision.json");
        verified.push(verify_job(arm, &file)?);
    }
    let arm_conditions = power::compare_samples(arms);
    require(
        arm_conditions == owner["armPowerConditions"],
        "DaisyRose across-arm power conditions differ from retained observations",
    )?;
    Ok(Some(json!({
        "receiptSha256":digest,"deviceModel":owner["deviceModel"],"startedUtc":owner["startedUtc"],
        "ownerWorkSeconds":owner["ownerWorkSeconds"],"estimatedSeconds":owner["estimatedSeconds"],
        "powerBefore":owner["powerBefore"],"powerAfter":owner["powerAfter"],
        "powerConditions":verify_power(&owner)?,"armPowerConditions":arm_conditions,"arms":verified,
    })))
}

pub(super) fn verify_job(arm: &Value, file: &std::path::Path) -> crate::Result<Value> {
    let hash = text(arm, "supervisionSha256")?;
    require(
        is_lower_hex(hash, 64),
        "Invalid DaisyRose supervision digest",
    )?;
    let job = decode(&read_match(file, RECEIPT_LIMIT, None, Some(hash))?)?;
    require(
        job["SchemaVersion"] == 1
            && job["Status"] == "completed"
            && job["ModelProcessStarted"] == true
            && job["ExitCode"] == 0
            && job["OwnedJobEmpty"] == true
            && job["CleanupSucceeded"] == true
            && JOB_FIELDS.iter().all(|field| arm[*field] == job[*field]),
        "DaisyRose supervision does not prove successful execution and owned Job teardown",
    )?;
    Ok(json!({
        "name":arm["name"],"supervisionSha256":hash,"wallMilliseconds":integer(&job, "WallMilliseconds")?,
        "powerBefore":arm["powerBefore"],"powerAfter":arm["powerAfter"],
        "powerConditions": verify_power(arm)?,
    }))
}

pub(super) fn verify_power(record: &Value) -> crate::Result<Value> {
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
