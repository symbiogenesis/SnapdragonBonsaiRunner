//! Replay a pinned adapter-free discovery receipt before opening the held-out comparison.

use std::{collections::BTreeMap, path::PathBuf, time::Duration};

use bonsai_cpu_policy::{Bonsai25Variant, hardware::SnapdragonFamily};
use serde::Deserialize;
use serde_json::{Value, json};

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
}

impl DiscoveryPin {
    pub(in crate::lora_diff_audit) fn verify(&self) -> crate::Result<Value> {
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
        let document: Value = strict_dr_g2_json(&bytes)?;
        self.replay(&document)
    }

    fn replay(&self, document: &Value) -> crate::Result<Value> {
        let receipt = document.get("discovery").unwrap_or(document);
        if receipt["schemaVersion"] != 1 || receipt["operation"] != "discover" {
            return Err("Expected a schema-1 ZwZ2 discovery receipt.".into());
        }
        let helper = &receipt["helperIdentity"];
        verify_dr_g2_digest(
            "discovery helper",
            helper["sha256"].as_str().unwrap_or(""),
            &self.helper_sha256,
        )?;
        if helper["bytes"].as_u64().unwrap_or(0) == 0 {
            return Err("Missing discovery helper byte count.".into());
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
        let mut summary = json!({
            "status": "unresolved", "repeatableGap": null, "repeatedMissedFacts": null,
            "deviceModel": family.device_model(), "receiptSha256": self.receipt_sha256,
            "helperSha256": self.helper_sha256, "performanceQualified": false,
        });
        if let Some(native) = document.get("discovery") {
            verify_owner_record(document, native, &self.helper_sha256)?;
        }
        // A blocked historical attempt remains readable even after the server pin changes.
        if receipt["status"] == "unresolved" && receipt.get("repeatableGap") == Some(&Value::Null) {
            return Ok(summary);
        }
        verify_completed_workload(receipt)?;
        let (server_sha, server_bytes, revision) = locked_server()?;
        let projector = bonsai_cpu_policy::bonsai25_mmproj_artifact(
            self.receipt_path
                .parent()
                .ok_or("Missing discovery receipt directory.")?,
        )?;
        let pq2 = Bonsai25Variant::Pq2;
        let identity = |name: &str, sha: &str, bytes: u64| {
            receipt[name]["sha256"] == sha && receipt[name]["bytes"] == bytes
        };
        if !identity("modelIdentity", pq2.sha256(), pq2.weight_bytes())
            || !identity("serverIdentity", &server_sha, server_bytes)
            || !identity("projectorIdentity", &projector.sha256, projector.bytes)
            || receipt["expectedPrismRevision"] != revision
            || receipt["serverLaunchSettings"]
                != super::super::dr_g2_capture::discovery_launch_settings()?
        {
            return Err("Discovery requires the locked plain PQ2, projector, Prism server and CPU launch settings.".into());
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
        summary["status"] = json!(status);
        summary["repeatableGap"] = json!(gap);
        summary["repeatedMissedFacts"] = json!(facts);
        Ok(summary)
    }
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

fn verify_completed_workload(receipt: &Value) -> crate::Result<()> {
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
        verify_memory_admission(preflight)?;
    }
    verify_memory_admission(&receipt["memoryAdmission"])
}

fn verify_memory_admission(memory: &Value) -> crate::Result<()> {
    let available = memory["observedAvailablePhysicalBytes"]
        .as_u64()
        .ok_or("Missing observed available physical memory.")?;
    if *memory != super::super::dr_g2_capture::discovery_memory_admission(available)? {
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
            },
            owner,
        ))
    }

    #[test]
    fn zwz2_discovery_keeps_the_closed_x2_receipt_unresolved() -> crate::Result<()> {
        let (mut pin, mut owner) = closed_x2()?;
        assert_eq!(pin.verify()?["repeatableGap"], Value::Null);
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
            json!({
                "arm": index, "answerStatus": "complete", "finishReason":"stop",
                "answer": answer, "responseSha256":crate::identity::sha256(answer.as_bytes()),
                "missedFacts": facts, "completionTokens": 40, "powerBefore": power, "powerAfter": power
            })
        };
        Ok(json!({
            "promptId": case.prompt_id, "promptSha256": case.prompt_sha256(), "category": case.category,
            "imageSha256": case.image_sha256, "maxCompletionTokens": COMPLETION_CAP,
            "attempts":[arm(1), arm(2)], "repeatedMissedFacts":facts
        }))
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
        receipt["serverLaunchSettings"] =
            super::super::super::dr_g2_capture::discovery_launch_settings()?;
        receipt["lingeringServerCount"] = json!(0);
        receipt["serverStopError"] = Value::Null;
        receipt["memoryAdmission"] =
            super::super::super::dr_g2_capture::discovery_memory_admission(20_000_000_000)?;
        receipt["memoryBeforeIntake"] =
            super::super::super::dr_g2_capture::discovery_memory_admission(21_000_000_000)?;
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
        }
        for (path, value) in [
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
        Ok(())
    }
}
