//! Replay a pinned adapter-free discovery receipt before opening the held-out comparison.

use std::{collections::BTreeMap, path::PathBuf, time::Duration};

use bonsai_cpu_policy::{Bonsai25Variant, VisionProjector, hardware::SnapdragonFamily};
use serde::Deserialize;
use serde_json::{Value, json};

use super::super::dr_g2_capture::{
    DiscoveryProfile, VisionMemoryStage, discovery_budget::REQUESTS,
};
use super::{
    MAX_DR_G2_EVIDENCE_BYTES,
    capture_admission::{OwnerClock, locked_server},
    strict_dr_g2_json, verify_dr_g2_digest,
};

pub(in crate::lora_diff_audit) const COMPLETION_CAP: u32 = 128;

pub(in crate::lora_diff_audit) fn repeated_misses(
    attempts: &[Option<Vec<String>>],
) -> Option<Vec<String>> {
    let [Some(first), Some(second)] = attempts else {
        return None;
    };
    Some(
        first
            .iter()
            .filter(|fact| second.contains(fact))
            .cloned()
            .collect(),
    )
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(in crate::lora_diff_audit) struct DiscoveryPin {
    receipt_path: PathBuf,
    receipt_sha256: String,
    helper_sha256: String,
    #[serde(default)]
    source_build_server_sha256: Option<String>,
}

impl DiscoveryPin {
    pub(in crate::lora_diff_audit) fn verify(&self) -> crate::Result<Value> {
        self.replay(&self.read_document()?)
    }

    /// Return the exact replayed bytes for additional projector review checks.
    pub(super) fn verify_completed_document(&self) -> crate::Result<(Value, Value)> {
        bonsai_artifacts::validate_external_path(&self.receipt_path).map_err(|e| e.to_string())?;
        let document = self.read_document()?;
        let summary = self.replay(&document)?;
        if !summary["repeatableGap"].is_boolean() {
            return Err("Discovery receipt is unresolved.".into());
        }
        Ok((summary, document))
    }

    fn read_document(&self) -> crate::Result<Value> {
        let file = crate::bounded_input::open_plain_regular_file(&self.receipt_path)?;
        let bytes = crate::bounded_input::read_open_file(
            file,
            MAX_DR_G2_EVIDENCE_BYTES,
            "ZwZ2 discovery receipt exceeds 16 MiB.",
        )?;
        verify_dr_g2_digest(
            "discovery receipt",
            &crate::identity::sha256(&bytes),
            &self.receipt_sha256,
        )?;
        strict_dr_g2_json(&bytes)
    }

    fn replay(&self, document: &Value) -> crate::Result<Value> {
        let receipt = document.get("discovery").unwrap_or(document);
        if receipt["operation"] != "discover" {
            return Err("Expected a ZwZ2 discovery receipt.".into());
        }
        let host = &receipt["hostIdentity"];
        let family = host["processor_name"]
            .as_str()
            .and_then(SnapdragonFamily::from_processor_name)
            .ok_or("Discovery did not identify a supported device family.")?;
        if host["status"] != "observed"
            || host["source"] != crate::host_cpu::HOST_IDENTITY_SOURCE
            || receipt["deviceModel"] != family.device_model()
        {
            return Err("Discovery processor identity and device model disagree.".into());
        }
        let profile = match receipt["schemaVersion"].as_u64() {
            Some(1) => DiscoveryProfile::Legacy8k,
            Some(2) => DiscoveryProfile::SingleImage,
            Some(3) => DiscoveryProfile::SingleImageTiled {
                prefill_row_workers: SnapdragonFamily::default_native_row_worker_budget(Some(
                    family,
                ))
                .1,
            },
            _ => return Err("Unsupported ZwZ2 discovery receipt schema.".into()),
        };
        let projector_variant = match receipt.get("projectorVariant").and_then(Value::as_str) {
            None | Some("bonsai") => VisionProjector::Bonsai,
            Some("zwz2") => VisionProjector::Zwz2,
            Some(_) => return Err("Unsupported ZwZ2 discovery projectorVariant.".into()),
        };
        let helper = &receipt["helperIdentity"];
        verify_dr_g2_digest(
            "discovery helper",
            helper["sha256"].as_str().unwrap_or(""),
            &self.helper_sha256,
        )?;
        if helper["bytes"].as_u64().unwrap_or(0) == 0 {
            return Err("Missing discovery helper byte count.".into());
        }
        let mut summary = json!({
            "status": "unresolved", "repeatableGap": null, "repeatedMissedFacts": null,
            "deviceModel": family.device_model(), "receiptSha256": self.receipt_sha256,
            "helperSha256": self.helper_sha256,
            "projectorVariant": projector_variant.as_str(),
            "performanceQualified": false,
        });
        if let Some(native) = document.get("discovery") {
            verify_owner_record(document, native, &self.helper_sha256)?;
        }
        // A blocked historical attempt remains readable even after the server pin changes.
        if receipt["status"] == "unresolved" && receipt.get("repeatableGap") == Some(&Value::Null) {
            return Ok(summary);
        }
        verify_completed_workload(receipt, profile)?;
        let receipt_dir = self
            .receipt_path
            .parent()
            .ok_or("Missing discovery receipt directory.")?;
        let projector =
            bonsai_cpu_policy::vision_projector_artifact(receipt_dir, projector_variant)?;
        let pq2 = Bonsai25Variant::Pq2;
        let identity = |name: &str, sha: &str, bytes: u64| {
            receipt[name]["sha256"] == sha && receipt[name]["bytes"] == bytes
        };
        let pin_scope = match receipt.get("serverPinScope").and_then(Value::as_str) {
            None | Some("compiled-prism-lock") => {
                if self.source_build_server_sha256.is_some() {
                    return Err(
                        "sourceBuildServerSha256 only applies to source-built-trial receipts."
                            .into(),
                    );
                }
                let (server_sha, server_bytes, revision) = locked_server()?;
                if !identity("serverIdentity", &server_sha, server_bytes)
                    || receipt["expectedPrismRevision"] != revision
                {
                    return Err("Discovery requires the locked Prism server.".into());
                }
                "compiled-prism-lock"
            }
            Some("source-built-trial") => {
                if projector_variant != VisionProjector::Zwz2 {
                    return Err(
                        "source-built-trial discovery is only permitted for the ZwZ2 projector."
                            .into(),
                    );
                }
                let expected_server = self
                    .source_build_server_sha256
                    .as_deref()
                    .filter(|sha| crate::identity::is_lower_hex(sha, 64))
                    .ok_or("Replaying a source-built-trial receipt requires a 64-hex sourceBuildServerSha256 pin.")?;
                if receipt["serverIdentity"]["sha256"] != expected_server
                    || receipt["serverIdentity"]["bytes"].as_u64().unwrap_or(0) == 0
                {
                    return Err("Discovery source-built server identity differs from sourceBuildServerSha256.".into());
                }
                summary["promotionEligible"] = json!(false);
                "source-built-trial"
            }
            Some(_) => return Err("Unsupported ZwZ2 discovery serverPinScope.".into()),
        };
        summary["serverPinScope"] = json!(pin_scope);
        if !identity("modelIdentity", pq2.sha256(), pq2.weight_bytes())
            || !identity("projectorIdentity", &projector.sha256, projector.bytes)
            || receipt["serverLaunchSettings"] != profile.launch_settings()?
        {
            return Err("Discovery requires the locked plain PQ2, verified projector, and CPU launch settings.".into());
        }
        let facts = replay_cases(receipt)?;
        let gap = facts.values().any(|misses| !misses.is_empty());
        let status = if gap {
            "repeatable-gap"
        } else {
            "no-repeatable-gap"
        };
        if receipt["repeatableGap"] != gap || receipt["status"] != status {
            return Err("Discovery gap verdict differs from the six replayed answers.".into());
        }
        replay_timing_telemetry(receipt, &mut summary)?;
        // The launch settings checked above establish the profile, including for
        // earlier receipts that did not emit a label.
        let profile_name = match profile {
            DiscoveryProfile::Legacy8k => "legacy-8k",
            DiscoveryProfile::SingleImage => "single-image",
            DiscoveryProfile::SingleImageTiled { .. } => "single-image-tiled",
        };
        summary["status"] = json!(status);
        summary["repeatableGap"] = json!(gap);
        summary["repeatedMissedFacts"] = json!(facts);
        summary["profile"] = json!(profile_name);
        Ok(summary)
    }
}

fn replay_timing_telemetry(receipt: &Value, summary: &mut Value) -> crate::Result<()> {
    let mut total_wall_ms = 0_u64;
    let mut longest_wall_ms = 0_u64;
    let mut attempt_count = 0;
    let mut total_request_ms = 0_u64;
    let mut all_requests_timed = true;
    let mut total_tokens = Some(0_u64);
    for row in receipt["cases"]
        .as_array()
        .ok_or("Missing discovery cases.")?
    {
        for attempt in row["attempts"]
            .as_array()
            .ok_or("Missing discovery attempts.")?
        {
            // Earlier receipts can lack one timer. Preserve their replay while
            // requiring complete end-to-end timings for throughput evidence.
            let request = attempt["requestWallMilliseconds"].as_u64();
            let wall = attempt["wallMilliseconds"]
                .as_u64()
                .or(request)
                .unwrap_or(0);
            if request.is_some_and(|ms| ms < wall) {
                return Err("Discovery request time is shorter than its completion.".into());
            }
            all_requests_timed &= request.is_some_and(|ms| ms > 0);
            total_request_ms = total_request_ms
                .checked_add(request.unwrap_or(wall))
                .ok_or("Discovery request times overflow.")?;
            total_wall_ms += wall;
            longest_wall_ms = longest_wall_ms.max(wall);
            total_tokens = total_tokens
                .zip(attempt["completionTokens"].as_u64().filter(|n| *n > 0))
                .and_then(|(sum, tokens)| sum.checked_add(tokens));
            attempt_count += 1;
        }
    }
    if attempt_count != REQUESTS {
        return Err("Discovery timing requires six requests.".into());
    }
    if receipt["ownerElapsedMilliseconds"]
        .as_u64()
        .is_none_or(|elapsed| elapsed < total_request_ms)
    {
        return Err("Discovery requests exceed the measured workload duration.".into());
    }
    summary["requestCount"] = json!(attempt_count);
    summary["totalRequestWallMilliseconds"] = json!(all_requests_timed.then_some(total_request_ms));
    summary["totalCompletionTokens"] = json!(total_tokens);
    summary["totalWallMilliseconds"] = json!(total_wall_ms);
    summary["longestRequestWallMilliseconds"] = json!(longest_wall_ms);
    summary["meanRequestWallMilliseconds"] = json!(total_wall_ms / u64::from(REQUESTS));
    Ok(())
}

fn power_recorded(snapshot: &Value) -> bool {
    use bonsai_cpu_policy::power::{observed_snapshot, unknown_snapshot};
    let Some(saver) = snapshot["battery_saver"].as_bool() else {
        return *snapshot == unknown_snapshot();
    };
    let charge = snapshot["battery_percent"]
        .as_u64()
        .filter(|percent| *percent <= 100)
        .and_then(|percent| u8::try_from(percent).ok());
    *snapshot == observed_snapshot(snapshot["ac_online"].as_bool(), saver, charge)
}

fn verify_owner_record(owner: &Value, receipt: &Value, helper_sha: &str) -> crate::Result<()> {
    if owner["schemaVersion"] != 1
        || owner["prebuiltHelperSha256"] != helper_sha
        || owner["allowanceSeconds"] != receipt["timeBudgetSeconds"]
        || owner["estimatedTotalSeconds"] != receipt["estimatedTotalSeconds"]
        || owner["budgetReason"] != receipt["budgetReason"]
        || !owner["originalStartUtc"].is_string()
        || owner["originalStartUtc"] != receipt["ownerClock"]["startedUtc"]
        || !power_recorded(&owner["operatorPowerBefore"])
        || !power_recorded(&owner["operatorPowerAfter"])
    {
        return Err(
            "Discovery owner record disagrees with the helper, declared workload or power record."
                .into(),
        );
    }
    if receipt["status"] != "unresolved" {
        let duration = owner["elapsedMillisecondsBeforeSeal"]
            .as_f64()
            .ok_or("Missing discovery sealing time.")?;
        let elapsed = receipt["ownerElapsedMilliseconds"]
            .as_f64()
            .ok_or("Missing discovery elapsed time.")?;
        let sealing_time = Duration::try_from_secs_f64(duration / 1000.0)
            .map_err(|_| "Invalid discovery sealing time.")?;
        let clock: OwnerClock = serde_json::from_value(receipt["ownerClock"].clone())
            .map_err(|e| crate::cli::bounded_json_error(&e))?;
        if owner["helperExitCode"] != 0
            || owner.get("operatorError") != Some(&Value::Null)
            || duration < elapsed
            || !clock.contains_elapsed(sealing_time)
        {
            return Err(
                "Discovery owner did not seal a completed workload within its allowance.".into(),
            );
        }
    }
    Ok(())
}

fn verify_completed_workload(receipt: &Value, profile: DiscoveryProfile) -> crate::Result<()> {
    let budget = receipt["timeBudgetSeconds"]
        .as_u64()
        .filter(|v| (30..=900).contains(v))
        .ok_or("Discovery allowance must be within 30..=900 seconds.")?;
    let elapsed = receipt["ownerElapsedMilliseconds"]
        .as_u64()
        .filter(|v| (1..budget * 1000).contains(v))
        .ok_or("Invalid discovery elapsed time.")?;
    if receipt["ownerDeadlineExceeded"] != false
        || !receipt["error"].is_null()
        || !receipt["serverStopError"].is_null()
        || receipt["lingeringServerCount"] != 0
        || receipt["scratchRemoved"] != true
        || receipt["estimatedTotalSeconds"]
            .as_u64()
            .is_none_or(|v| !(1..=budget).contains(&v))
        || (budget > 300
            && receipt["budgetReason"]
                .as_str()
                .is_none_or(|s| s.trim().is_empty()))
        || !power_recorded(&receipt["ownerPowerBefore"])
        || !power_recorded(&receipt["ownerPowerAfter"])
    {
        return Err("Discovery requires in-budget completion, workload power observations and confirmed teardown.".into());
    }
    if let Some(value) = receipt.get("ownerClock") {
        let clock: OwnerClock = serde_json::from_value(value.clone())
            .map_err(|e| crate::cli::bounded_json_error(&e))?;
        clock.verify(budget)?;
        if !clock.contains_elapsed(Duration::from_millis(elapsed)) {
            return Err("Discovery exceeded its effective owner deadline.".into());
        }
    }
    if let Some(preflight) = receipt.get("memoryBeforeIntake") {
        verify_memory_admission(preflight, profile, VisionMemoryStage::Selection)?;
    } else if matches!(
        profile,
        DiscoveryProfile::SingleImage | DiscoveryProfile::SingleImageTiled { .. }
    ) {
        return Err("Missing physical-memory observation before discovery intake.".into());
    }
    verify_memory_admission(
        &receipt["memoryAdmission"],
        profile,
        VisionMemoryStage::BeforeSpawn,
    )
}

fn verify_memory_admission(
    memory: &Value,
    profile: DiscoveryProfile,
    stage: VisionMemoryStage,
) -> crate::Result<()> {
    let available = memory["observedAvailablePhysicalBytes"]
        .as_u64()
        .ok_or("Missing observed available physical memory.")?;
    if *memory != profile.memory_admission(available, stage)? {
        return Err(
            "Discovery lacks physical-memory admission for the adapter-free server.".into(),
        );
    }
    Ok(())
}

fn replay_cases(receipt: &Value) -> crate::Result<BTreeMap<String, Vec<String>>> {
    let frozen = crate::zwz2::cases("discovery")?;
    let rows = receipt["cases"]
        .as_array()
        .ok_or("Missing discovery cases.")?;
    if rows.len() != frozen.len() || receipt["resolvedCases"] != frozen.len() {
        return Err("Discovery requires every frozen case resolved exactly once.".into());
    }
    let mut facts = BTreeMap::new();
    for (row, case) in rows.iter().zip(frozen) {
        if row["promptId"] != case.prompt_id
            || row["promptSha256"] != case.prompt_sha256()
            || row["imageSha256"] != case.image_sha256
            || row["category"] != case.category
            || row["maxCompletionTokens"] != COMPLETION_CAP
        {
            return Err(
                "Discovery case inventory differs from the frozen three-image workload.".into(),
            );
        }
        let attempts = row["attempts"]
            .as_array()
            .filter(|a| a.len() == 2)
            .ok_or("Discovery requires two responses per case.")?;
        let mut observations = Vec::with_capacity(2);
        for (index, attempt) in attempts.iter().enumerate() {
            let answer = attempt["answer"]
                .as_str()
                .ok_or("Missing discovery answer.")?;
            if attempt["arm"] != index + 1
                || attempt["answerStatus"] != "complete"
                || attempt["finishReason"] != "stop"
                || !attempt["error"].is_null()
                || attempt["responseSha256"] != crate::identity::sha256(answer.as_bytes())
                || !power_recorded(&attempt["powerBefore"])
                || !power_recorded(&attempt["powerAfter"])
                || attempt["completionTokens"]
                    .as_u64()
                    .is_some_and(|tokens| tokens > u64::from(COMPLETION_CAP))
            {
                return Err("Discovery attempt has inconsistent termination, digest, cap, arm order or power observations.".into());
            }
            let missed = case
                .missed_facts(answer)
                .ok_or("Malformed answer in completed discovery.")?;
            if attempt["missedFacts"] != json!(missed) {
                return Err("Discovery named misses disagree with the frozen answer key.".into());
            }
            observations.push(Some(missed));
        }
        let shared = repeated_misses(&observations).ok_or("Missing discovery answer pair.")?;
        if row["repeatedMissedFacts"] != json!(shared) {
            return Err("Discovery case summary differs from its two scored answers.".into());
        }
        facts.insert(case.prompt_id, shared);
    }
    Ok(facts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn closed_x2() -> crate::Result<(DiscoveryPin, Value)> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(2)
            .ok_or("Missing fixture root.")?
            .join("docs/evidence/zwz2-pq2-x2-discovery.json");
        let bytes = std::fs::read(&path).map_err(|e| e.to_string())?;
        let owner: Value = strict_dr_g2_json(&bytes)?;
        Ok((
            DiscoveryPin {
                receipt_path: path,
                receipt_sha256: crate::identity::sha256(&bytes),
                helper_sha256: owner["prebuiltHelperSha256"]
                    .as_str()
                    .ok_or("Missing helper.")?
                    .to_owned(),
                source_build_server_sha256: None,
            },
            owner,
        ))
    }

    #[test]
    fn zwz2_discovery_keeps_the_closed_x2_receipt_unresolved() -> crate::Result<()> {
        let (mut pin, mut owner) = closed_x2()?;
        let summary = pin.verify()?;
        assert_eq!(summary["repeatableGap"], Value::Null);
        assert!(summary.get("totalWallMilliseconds").is_none());
        assert!(summary.get("profile").is_none());
        owner["discovery"]["repeatableGap"] = json!(true);
        owner["discovery"]["status"] = json!("repeatable-gap");
        assert!(pin.replay(&owner).is_err());
        pin.receipt_sha256 = "ab".repeat(32);
        assert!(pin.verify().is_err());
        Ok(())
    }

    fn synthetic_case(case: &crate::zwz2::Case, missed: bool) -> crate::Result<Value> {
        let mut fields = case.expected_answer.clone();
        fields.insert("grounding".into(), "Both regions were compared.".into());
        if missed {
            let key = case
                .expected_answer
                .keys()
                .next()
                .ok_or("Missing frozen answer.")?;
            fields.insert(key.clone(), "wrong".into());
        }
        let answer = json!(fields).to_string();
        let facts = case.missed_facts(&answer).ok_or("Invalid test answer.")?;
        let power = bonsai_cpu_policy::power::unknown_snapshot();
        let arm = |index| {
            let mut value = json!({
                "arm": index, "answerStatus": "complete", "finishReason":"stop",
                "answer": answer, "responseSha256":crate::identity::sha256(answer.as_bytes()),
                "missedFacts": facts, "completionTokens": 40, "powerBefore": power, "powerAfter": power,
                "requestWallMilliseconds": 1_500 * index
            });
            if index == 1 {
                value["wallMilliseconds"] = json!(1_000);
            }
            value
        };
        Ok(json!({
            "promptId": case.prompt_id, "promptSha256": case.prompt_sha256(), "category": case.category,
            "imageSha256": case.image_sha256, "maxCompletionTokens": COMPLETION_CAP,
            "attempts":[arm(1), arm(2)], "repeatedMissedFacts":facts
        }))
    }

    #[test]
    fn zwz2_discovery_reserves_the_fixed_workload_at_each_memory_check() -> crate::Result<()> {
        use bonsai_cpu_policy::{
            DEFAULT_IMAGE_MAX_TOKENS, MMPROJ_RESERVE_BYTES,
            context::{HOST_RESERVE_BYTES, MIN_CONTEXT_TOKENS, STARTUP_RESERVE_BYTES},
        };
        let profile = DiscoveryProfile::SingleImage;
        let settings = profile.launch_settings()?;
        assert_eq!(settings["contextTokens"], MIN_CONTEXT_TOKENS.to_string());
        // Byte-level tokenization can emit at most one ID per UTF-8 byte of
        // plain text. The pinned one-turn Thinking OFF framing is under 128
        // bytes in addition to the generated image span and the prompt.
        for case in crate::zwz2::cases("discovery")? {
            assert!(
                case.prompt_text.len()
                    + 128
                    + DEFAULT_IMAGE_MAX_TOKENS
                    + usize::try_from(COMPLETION_CAP).map_err(|e| e.to_string())?
                    <= MIN_CONTEXT_TOKENS
            );
        }
        let child_base = settings["memoryLimitBytes"]
            .as_str()
            .ok_or("Missing child limit.")?
            .parse::<u64>()
            .map_err(|e| e.to_string())?;
        let at_launch = child_base + MMPROJ_RESERVE_BYTES + HOST_RESERVE_BYTES;
        for (stage, required) in [
            (VisionMemoryStage::BeforeSpawn, at_launch),
            (
                VisionMemoryStage::Selection,
                at_launch + STARTUP_RESERVE_BYTES,
            ),
        ] {
            assert!(profile.memory_admission(required - 1, stage).is_err());
            assert_eq!(
                profile.memory_admission(required, stage)?["requiredAvailablePhysicalBytes"],
                required
            );
        }
        Ok(())
    }

    #[test]
    fn zwz2_discovery_replays_positive_and_negative_answers_and_rejects_false_claims()
    -> crate::Result<()> {
        let (pin, owner) = closed_x2()?;
        let mut receipt = owner["discovery"].clone();
        receipt
            .as_object_mut()
            .ok_or("Missing fixture object.")?
            .remove("error");
        let (server_sha, server_bytes, revision) = locked_server()?;
        receipt["serverIdentity"] = json!({"sha256":server_sha, "bytes":server_bytes});
        receipt["expectedPrismRevision"] = json!(revision);
        let profile = DiscoveryProfile::SingleImage;
        receipt["schemaVersion"] = json!(2);
        receipt["ownerElapsedMilliseconds"] = json!(14_000);
        receipt["serverLaunchSettings"] = profile.launch_settings()?;
        receipt["lingeringServerCount"] = json!(0);
        receipt["serverStopError"] = Value::Null;
        receipt["memoryAdmission"] =
            profile.memory_admission(20_000_000_000, VisionMemoryStage::BeforeSpawn)?;
        receipt["memoryBeforeIntake"] =
            profile.memory_admission(21_000_000_000, VisionMemoryStage::Selection)?;
        let cases = crate::zwz2::cases("discovery")?;
        receipt["resolvedCases"] = json!(cases.len());
        for missed in [false, true] {
            receipt["cases"] = json!(
                cases
                    .iter()
                    .enumerate()
                    .map(|(i, c)| synthetic_case(c, i == 0 && missed))
                    .collect::<crate::Result<Vec<_>>>()?
            );
            receipt["repeatableGap"] = json!(missed);
            receipt["status"] = json!(if missed {
                "repeatable-gap"
            } else {
                "no-repeatable-gap"
            });
            let summary = pin.replay(&receipt)?;
            assert_eq!(summary["repeatableGap"], missed);
            assert_eq!(summary["performanceQualified"], false);
            assert_eq!(summary["requestCount"], 6);
            assert_eq!(summary["totalRequestWallMilliseconds"], 13_500);
            assert_eq!(summary["totalCompletionTokens"], 240);
            assert_eq!(summary["totalWallMilliseconds"], 12_000);
            assert_eq!(summary["longestRequestWallMilliseconds"], 3_000);
            assert_eq!(summary["meanRequestWallMilliseconds"], 2_000);
            assert_eq!(summary["profile"], "single-image");
        }
        let mut partial = receipt.clone();
        partial["cases"][0]["attempts"][0]["requestWallMilliseconds"] = Value::Null;
        partial["cases"][2]["attempts"][1]["completionTokens"] = json!(0);
        let replay = pin.replay(&partial)?;
        assert_eq!(
            replay.get("totalRequestWallMilliseconds"),
            Some(&Value::Null)
        );
        assert_eq!(replay.get("totalCompletionTokens"), Some(&Value::Null));
        for (path, value) in [
            ("/schemaVersion", json!(1)),
            ("/ownerElapsedMilliseconds", json!(13_499)),
            ("/cases/0/attempts/0/requestWallMilliseconds", json!(999)),
            (
                "/cases/1/attempts/1/requestWallMilliseconds",
                json!(u64::MAX),
            ),
            ("/serverLaunchSettings/contextTokens", json!("8192")),
            ("/cases/0/attempts/1/responseSha256", json!("00".repeat(32))),
            ("/cases/0/attempts/1/answer", json!("{}")),
            ("/cases/0/attempts/1/missedFacts", json!([])),
            ("/cases/0/attempts/1/powerBefore/ac_online", json!("online")),
            ("/cases/0/repeatedMissedFacts", json!([])),
            ("/cases/1/promptId", receipt["cases"][0]["promptId"].clone()),
            ("/scratchRemoved", json!(false)),
            ("/ownerDeadlineExceeded", json!(true)),
            (
                "/memoryBeforeIntake/observedAvailablePhysicalBytes",
                json!(1),
            ),
            ("/memoryAdmission/observedAvailablePhysicalBytes", json!(1)),
            ("/memoryAdmission/requiredAvailablePhysicalBytes", json!(1)),
            ("/repeatableGap", json!(false)),
        ] {
            let mut changed = receipt.clone();
            *changed.pointer_mut(path).ok_or("Missing mutation path.")? = value;
            assert!(pin.replay(&changed).is_err(), "{path}");
        }
        receipt
            .as_object_mut()
            .ok_or("Missing receipt.")?
            .remove("memoryBeforeIntake");
        assert!(pin.replay(&receipt).is_err());
        // Earlier schema-1 helpers used 8K and charged the selection margin at spawn.
        let legacy = DiscoveryProfile::Legacy8k;
        receipt["schemaVersion"] = json!(1);
        receipt["serverLaunchSettings"] = legacy.launch_settings()?;
        receipt["memoryAdmission"] =
            legacy.memory_admission(20_000_000_000, VisionMemoryStage::BeforeSpawn)?;
        let legacy_summary = pin.replay(&receipt)?;
        assert_eq!(legacy_summary["repeatableGap"], true);
        assert_eq!(legacy_summary["profile"], "legacy-8k");
        assert_eq!(legacy_summary["totalWallMilliseconds"], 12_000);
        assert_eq!(legacy_summary["longestRequestWallMilliseconds"], 3_000);
        assert_eq!(legacy_summary["meanRequestWallMilliseconds"], 2_000);

        // Schema-3 tiled discovery uses 32-token wy-f32 CPU prefill and family prefill row workers.
        let tiled = DiscoveryProfile::SingleImageTiled {
            prefill_row_workers: 16,
        };
        receipt["schemaVersion"] = json!(3);
        receipt["profile"] = json!("single-image-tiled");
        receipt["serverLaunchSettings"] = tiled.launch_settings()?;
        receipt["memoryBeforeIntake"] =
            tiled.memory_admission(25_000_000_000, VisionMemoryStage::Selection)?;
        receipt["memoryAdmission"] =
            tiled.memory_admission(25_000_000_000, VisionMemoryStage::BeforeSpawn)?;
        let tiled_summary = pin.replay(&receipt)?;
        assert_eq!(tiled_summary["repeatableGap"], true);
        assert_eq!(tiled_summary["projectorVariant"], "bonsai");
        assert_eq!(tiled_summary["serverPinScope"], "compiled-prism-lock");
        assert_eq!(tiled_summary["profile"], "single-image-tiled");
        assert_eq!(tiled_summary["totalWallMilliseconds"], 12_000);
        assert_eq!(tiled_summary["longestRequestWallMilliseconds"], 3_000);
        assert_eq!(tiled_summary["meanRequestWallMilliseconds"], 2_000);

        // ZwZ2 Q8_0 projector trial with source-built server requires explicit server pin and
        // marks promotionEligible false.
        let zwz2_artifact = bonsai_cpu_policy::zwz2_mmproj_artifact(
            pin.receipt_path.parent().ok_or("Missing receipt parent.")?,
        )?;
        let mut zwz2_pin = DiscoveryPin {
            receipt_path: pin.receipt_path.clone(),
            receipt_sha256: pin.receipt_sha256.clone(),
            helper_sha256: pin.helper_sha256.clone(),
            source_build_server_sha256: Some("cd".repeat(32)),
        };
        receipt["projectorVariant"] = json!("zwz2");
        receipt["serverPinScope"] = json!("source-built-trial");
        receipt["serverIdentity"] = json!({"sha256": "cd".repeat(32), "bytes": 10_000_000});
        receipt["projectorIdentity"] = json!({
            "sha256": zwz2_artifact.sha256,
            "bytes": zwz2_artifact.bytes
        });
        let zwz2_summary = zwz2_pin.replay(&receipt)?;
        assert_eq!(zwz2_summary["projectorVariant"], "zwz2");
        assert_eq!(zwz2_summary["serverPinScope"], "source-built-trial");
        assert_eq!(zwz2_summary["promotionEligible"], false);
        assert_eq!(zwz2_summary["profile"], "single-image-tiled");
        assert_eq!(zwz2_summary["totalWallMilliseconds"], 12_000);
        assert_eq!(zwz2_summary["longestRequestWallMilliseconds"], 3_000);
        assert_eq!(zwz2_summary["meanRequestWallMilliseconds"], 2_000);
        zwz2_pin.source_build_server_sha256 = None;
        assert!(zwz2_pin.replay(&receipt).is_err());
        Ok(())
    }
}
