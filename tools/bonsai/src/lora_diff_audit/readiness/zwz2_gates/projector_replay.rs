//! Bind both blinded projector reviews to all eight completed capture requests.

use std::time::Duration;

use bonsai_cpu_policy::hardware::SnapdragonFamily;
use serde_json::Value;

use super::{MultimodalPromptPair, verify_power_pair};
use crate::lora_diff_audit::{
    dr_g2_capture::{
        VisionMemoryStage,
        projector_capture::{
            HELDOUT_IMAGE_MAX_TOKENS, ProjectorCaptureProfile, TEXT_PARITY_MAX_TOKENS,
            TEXT_PARITY_PROMPT_ID, TEXT_PARITY_PROMPT_TEXT, projector_memory_admission,
        },
    },
    readiness::capture_admission::OwnerClock,
};

pub(super) fn verify_launch(cap: &Value, family: SnapdragonFamily) -> crate::Result<()> {
    let profile = cap["profile"]
        .as_str()
        .ok_or("Missing projector capture profile.")?;
    let workers = SnapdragonFamily::default_native_row_worker_budget(Some(family)).1;
    let profile = ProjectorCaptureProfile::parse(Some(profile))?.discovery_profile(workers);
    let expected = profile.launch_settings()?;
    let adapter = cap["adapterIdentity"]["bytes"].as_u64();
    for (key, stage) in [
        ("beforeIntake", VisionMemoryStage::Selection),
        ("baselineBeforeSpawn", VisionMemoryStage::BeforeSpawn),
        ("candidateBeforeSpawn", VisionMemoryStage::BeforeSpawn),
    ] {
        let snapshot = &cap["visionMemoryAdmission"][key];
        let available = snapshot["observedAvailablePhysicalBytes"]
            .as_u64()
            .ok_or_else(|| format!("Missing projector memory observation at {key}."))?;
        if *snapshot != projector_memory_admission(profile, adapter, available, stage)? {
            return Err(format!("Inconsistent projector memory admission at {key}."));
        }
    }
    for arm in ["baseline", "candidate"] {
        if cap["serverLaunchSettings"][arm] != expected
            || cap["serverStopError"].get(arm) != Some(&Value::Null)
        {
            return Err(format!(
                "Projector {arm} requires the declared launch settings and successful server teardown."
            ));
        }
    }
    Ok(())
}

fn elapsed_milliseconds(cap: &Value) -> crate::Result<u64> {
    let budget = cap["timeBudgetSeconds"]
        .as_u64()
        .filter(|v| (30..=900).contains(v))
        .ok_or("Projector capture allowance must be within 30..=900 seconds.")?;
    let elapsed = cap["ownerElapsedMilliseconds"]
        .as_u64()
        .filter(|v| (1..budget * 1000).contains(v))
        .ok_or("Invalid projector capture elapsed time.")?;
    if cap["estimatedTotalSeconds"]
        .as_u64()
        .is_none_or(|v| !(1..=budget).contains(&v))
        || (budget > 300
            && cap["budgetReason"]
                .as_str()
                .is_none_or(|s| s.trim().is_empty()))
    {
        return Err(
            "Projector capture requires an in-budget estimate and justification for extended work."
                .into(),
        );
    }
    if !cap["ownerClock"].is_null() {
        let clock: OwnerClock = serde_json::from_value(cap["ownerClock"].clone())
            .map_err(|e| crate::cli::bounded_json_error(&e))?;
        clock.verify(budget)?;
        if !clock.contains_elapsed(Duration::from_millis(elapsed)) {
            return Err("Projector capture exceeded its inherited deadline.".into());
        }
    }
    Ok(elapsed)
}

fn verify_response(
    record: &Value,
    power: &Value,
    remaining: &mut u64,
    cap: u32,
) -> crate::Result<()> {
    verify_power_pair(power, &record["powerBefore"])?;
    verify_power_pair(power, &record["powerAfter"])?;
    let answer = record["answer"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .ok_or("Missing captured projector answer.")?;
    if record["answerStatus"] != "complete"
        || record["finishReason"] != "stop"
        || !record["error"].is_null()
        || record["responseSha256"] != crate::identity::sha256(answer.as_bytes())
    {
        return Err("Projector answer differs from its captured digest or was incomplete.".into());
    }
    let request_ms = record["requestWallMilliseconds"]
        .as_u64()
        .filter(|ms| *ms > 0)
        .ok_or("Missing projector request duration.")?;
    if record["wallMilliseconds"]
        .as_u64()
        .is_none_or(|ms| !(1..=request_ms).contains(&ms))
        || record["completionTokens"]
            .as_u64()
            .is_none_or(|tokens| !(1..=u64::from(cap)).contains(&tokens))
    {
        return Err("Invalid projector completion duration or token count.".into());
    }
    *remaining = remaining
        .checked_sub(request_ms)
        .ok_or("Projector request durations exceed the measured workload.")?;
    Ok(())
}

pub(super) fn verify_observations(
    cap: &Value,
    pairs: &[MultimodalPromptPair],
) -> crate::Result<()> {
    let power = &cap["ownerPowerBefore"];
    verify_power_pair(power, &cap["ownerPowerAfter"])?;
    let mut remaining = elapsed_milliseconds(cap)?;
    let text = &cap["textParityControl"];
    for arm in ["baseline", "candidate"] {
        let server = &cap["serverPower"][arm];
        verify_power_pair(power, &server["powerBefore"])?;
        verify_power_pair(power, &server["powerAfter"])?;
        verify_response(&text[arm], power, &mut remaining, TEXT_PARITY_MAX_TOKENS)?;
    }
    let matched = text["baseline"]["responseSha256"] == text["candidate"]["responseSha256"];
    if text["promptId"] != TEXT_PARITY_PROMPT_ID
        || text["promptSha256"] != crate::identity::sha256(TEXT_PARITY_PROMPT_TEXT.as_bytes())
        || text["enableThinking"] != false
        || text["seed"] != 42
        || text["temperature"].as_f64() != Some(0.0)
        || text["maxCompletionTokens"] != TEXT_PARITY_MAX_TOKENS
        || text["matched"] != matched
        || cap["textParityMatched"] != matched
    {
        return Err(
            "Projector text parity disagrees with the fixed prompt or captured responses.".into(),
        );
    }
    let rows = cap["heldoutDiagnosticFacts"]
        .as_array()
        .filter(|rows| rows.len() == pairs.len())
        .ok_or("Missing complete held-out projector request inventory.")?;
    // The review path already verifies exactly one pair per frozen case. Match by ID
    // so the replay remains independent of the randomized packet order.
    for pair in pairs {
        let row = rows
            .iter()
            .find(|row| row["promptId"] == pair.prompt_id)
            .ok_or("Missing a reviewed image prompt in the projector capture.")?;
        if row["promptSha256"] != pair.prompt_sha256
            || row["imageSha256"] != pair.image_sha256
            || row["maxCompletionTokens"] != HELDOUT_IMAGE_MAX_TOKENS
        {
            return Err(
                "Reviewed projector prompt or image differs from the captured case.".into(),
            );
        }
        for (arm, reviewed) in [("baseline", &pair.baseline), ("candidate", &pair.candidate)] {
            let record = &row[arm];
            verify_response(record, power, &mut remaining, HELDOUT_IMAGE_MAX_TOKENS)?;
            if record["responseSha256"] != reviewed.response_sha256 {
                return Err(format!(
                    "Reviewed {arm} response differs from the projector capture."
                ));
            }
        }
    }
    Ok(())
}
