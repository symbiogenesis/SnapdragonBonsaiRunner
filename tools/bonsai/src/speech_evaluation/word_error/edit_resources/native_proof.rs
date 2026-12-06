//! Replay exact source-bound ASR process handoffs, receipts, and resource clocks.

use super::{
    Arm, Artifact, Capture, EditComparison, FilePin, Plan, Power, native_budget_seconds,
    recognition_pin,
};
use crate::{Result, identity};
use bonsai_artifacts::asr_edit_capture::{self, CORPUS_LIMIT};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Proof {
    pub(super) schema_version: u32,
    pub(super) kind: String,
    pub(super) status: String,
    pub(super) plan_sha256: String,
    pub(super) workload_sha256: String,
    pub(super) workers: usize,
    pub(super) owner_started_tick: u64,
    pub(super) clock_frequency: u64,
    pub(super) work_deadline_tick: u64,
    pub(super) hard_deadline_tick: u64,
    pub(super) estimated_seconds: u64,
    pub(super) finished_tick: u64,
    pub(super) before: Power,
    pub(super) after: Power,
    pub(super) arms: Vec<Entry>,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Entry {
    pub(super) arm: Arm,
    pub(super) started_tick: u64,
    pub(super) finished_tick: u64,
    pub(super) request: FilePin,
    pub(super) receipt: FilePin,
    pub(super) recognition: FilePin,
    pub(super) process_id: u32,
    pub(super) exit_code: u32,
    pub(super) remaining_job_members: u32,
    pub(super) teardown_confirmed: bool,
    pub(super) memory_samples: u64,
    pub(super) sampled_peak_private_bytes: u64,
    pub(super) peak_job_memory_bytes: u64,
    pub(super) minimum_available_physical_bytes: u64,
    pub(super) before: Power,
    pub(super) after: Power,
}

pub(super) const MEMORY_LIMIT_BYTES: u64 = 16 * 1024 * 1024 * 1024;
pub(super) const PHYSICAL_RESERVE_BYTES: u64 = 5 * 1024 * 1024 * 1024;
#[cfg(windows)]
pub(super) const REQUIRED_AVAILABLE_BYTES: u64 = 9 * 1024 * 1024 * 1024;
pub(super) const WORK_RESERVE_SECONDS: u64 = 30;

pub(super) fn milliseconds(ticks: u64, frequency: u64) -> Result<u32> {
    if frequency == 0 {
        return Err("Unknown ASR capture clock frequency.".into());
    }
    u32::try_from(u128::from(ticks) * 1_000 / u128::from(frequency))
        .map_err(|error| error.to_string())
}

fn decode<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T> {
    let value = crate::strict_json::decode(bytes).map_err(|error| error.to_string())?;
    serde_json::from_value(value).map_err(|error| error.to_string())
}

pub(super) fn expected_profile(arm: &asr_edit_capture::Arm) -> Value {
    json!({
        "executableSha256":arm.executable_sha256,
        "settingsSha256":arm.settings_sha256,
        "modelSha256":arm.model.sha256,
        "adapterSha256":arm.adapter.as_ref().map(|pin| &pin.sha256),
        "adapterScale":arm.adapter_scale,
    })
}

pub(super) fn verify_arm(
    entry: &Entry,
    plan_pin: &FilePin,
    plan: &Plan,
    proof: &Proof,
    clips: &[Artifact],
) -> Result<()> {
    if entry.exit_code != 0
        || entry.process_id == 0
        || entry.remaining_job_members != 0
        || !entry.teardown_confirmed
        || entry.memory_samples == 0
        || !(1..=MEMORY_LIMIT_BYTES).contains(&entry.sampled_peak_private_bytes)
        || !(1..=MEMORY_LIMIT_BYTES).contains(&entry.peak_job_memory_bytes)
        || entry.minimum_available_physical_bytes < PHYSICAL_RESERVE_BYTES
    {
        return Err("ASR arm lacks complete successful process and memory evidence.".into());
    }
    let handoff: asr_edit_capture::Arm = decode(&entry.request.read(128 * 1024)?)?;
    asr_edit_capture::validate_arm(&handoff).map_err(|error| error.to_string())?;
    if handoff.arm != entry.arm
        || handoff.plan_sha256 != plan_pin.sha256
        || handoff.workload_sha256 != plan.workload_sha256
        || handoff.executable_sha256 != plan.executable_sha256
        || handoff.settings_sha256 != plan.settings_sha256
        || handoff.workers != proof.workers
        || handoff.owner_started_tick != proof.owner_started_tick
        || handoff.work_deadline_tick != proof.work_deadline_tick
        || handoff.clock_frequency != proof.clock_frequency
        || handoff.clips != clips
        || handoff.derivation.path != plan.derivation.path
        || handoff.derivation.sha256 != plan.derivation.sha256
        || handoff.output != entry.recognition.path
        || handoff.adapter_scale != (entry.arm == Arm::Edited).then_some(plan.adapter_scale)
    {
        return Err("ASR native arm handoff differs from the frozen workload or clock.".into());
    }
    let derivation = plan.derivation.read(16 * 1024 * 1024)?;
    asr_edit_capture::verify_derivation(&handoff, &derivation)
        .map_err(|error| error.to_string())?;
    let profile = expected_profile(&handoff);
    let order = clips.iter().map(|clip| &clip.sha256).collect::<Vec<_>>();
    let expected_receipt = json!({
        "schemaVersion":1,"provider":"bonsai-asr-replay-edit-capture",
        "phase":"completed","productionQualified":false,
        "status":"completed","failureKind":null,"armRequestSha256":entry.request.sha256,
        "arm":entry.arm,"planSha256":plan_pin.sha256,"workloadSha256":plan.workload_sha256,
        "profile":profile,"recognitionSha256":entry.recognition.sha256,"pcmSha256s":order
    });
    let receipt: Value = decode(&entry.receipt.read(64 * 1024)?)?;
    if receipt != expected_receipt {
        return Err(
            "ASR native receipt differs from admitted source and corpus identities.".into(),
        );
    }
    let corpus: Value = decode(
        &entry
            .recognition
            .read(u64::try_from(CORPUS_LIMIT).map_err(|error| error.to_string())?)?,
    )?;
    let typed: super::super::Corpus =
        serde_json::from_value(corpus.clone()).map_err(|error| error.to_string())?;
    if typed.schema_version != 2
        || typed.role != super::super::Role::Recognition
        || corpus["profile"] != profile
        || typed.clips.len() != clips.len()
        || typed
            .clips
            .iter()
            .zip(order)
            .any(|(observed, expected)| &observed.pcm_sha256 != expected)
    {
        return Err(
            "ASR native recognition corpus changes the frozen profile or clip order.".into(),
        );
    }
    Ok(())
}

pub(super) fn verify(
    run: &FilePin,
    plan_pin: &FilePin,
    plan: &Plan,
    capture: &Capture,
    comparison: &EditComparison,
    clips: &[Artifact],
) -> Result<()> {
    let proof: Proof = decode(&run.read(256 * 1024)?)?;
    let budget_seconds = native_budget_seconds(plan, proof.estimated_seconds)?;
    let deadline = |seconds: u64| {
        proof
            .clock_frequency
            .checked_mul(seconds)
            .and_then(|ticks| proof.owner_started_tick.checked_add(ticks))
    };
    if proof.schema_version != 1
        || proof.kind != "bonsai-asr-edit-capture-run"
        || proof.status != "completed"
        || proof.plan_sha256 != plan_pin.sha256
        || proof.workload_sha256 != plan.workload_sha256
        || asr_edit_capture::settings_sha256(proof.workers).map_err(|error| error.to_string())?
            != plan.settings_sha256
        || proof.owner_started_tick == 0
        || proof.clock_frequency == 0
        || deadline(budget_seconds) != Some(proof.hard_deadline_tick)
        || deadline(budget_seconds.saturating_sub(WORK_RESERVE_SECONDS))
            != Some(proof.work_deadline_tick)
        || proof.finished_tick < proof.owner_started_tick
        || proof.finished_tick >= proof.hard_deadline_tick
        || milliseconds(
            proof.finished_tick - proof.owner_started_tick,
            proof.clock_frequency,
        )? != capture.aggregate_ms
        || proof.before != capture.before
        || proof.after != capture.after
        || proof.arms.len() != 3
        || !capture.aggregate_cleanup_complete
    {
        return Err(
            "ASR native run differs from the reviewed aggregate workload and clock.".into(),
        );
    }
    let mut previous = proof.owner_started_tick;
    let mut paths = std::collections::BTreeSet::new();
    for ((entry, observation), arm) in proof.arms.iter().zip(&capture.observations).zip(plan.order)
    {
        if entry.arm != arm
            || entry.arm != observation.arm
            || entry.started_tick < previous
            || entry.finished_tick <= entry.started_tick
            || entry.finished_tick >= proof.work_deadline_tick
            || entry.finished_tick > proof.finished_tick
            || milliseconds(
                entry.finished_tick - entry.started_tick,
                proof.clock_frequency,
            )? != observation.total_ms
            || entry.sampled_peak_private_bytes != observation.peak_private_bytes
            || entry.recognition.sha256 != recognition_pin(arm, comparison)
            || entry.recognition.sha256 != observation.recognition_sha256
            || !paths.insert(&entry.request.path)
            || !paths.insert(&entry.receipt.path)
            || !paths.insert(&entry.recognition.path)
            || entry.before != observation.before
            || entry.after != observation.after
            || !observation.complete
            || !observation.cleanup_complete
            || observation
                .pcm_sha256s
                .as_ref()
                .is_none_or(|order| order.iter().ne(clips.iter().map(|clip| &clip.sha256)))
            || !identity::is_lower_hex(&entry.recognition.sha256, 64)
        {
            return Err(
                "ASR native per-arm evidence differs from the retained resource observations."
                    .into(),
            );
        }
        verify_arm(entry, plan_pin, plan, &proof, clips)?;
        previous = entry.finished_tick;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bounded_input::ScratchDir;
    use std::{fs, path::Path};

    #[test]
    fn asr_native_capture_replays_exact_three_arm_receipts_clocks_and_corpora() -> Result<()> {
        let dir = ScratchDir::new("asr-native-proof")?;
        let pin = |path: &Path, value: &Value| -> Result<FilePin> {
            let bytes = serde_json::to_vec(value).map_err(|error| error.to_string())?;
            fs::write(path, &bytes).map_err(|error| error.to_string())?;
            Ok(FilePin {
                path: path.to_owned(),
                sha256: identity::sha256(&bytes),
            })
        };
        let settings = asr_edit_capture::settings_sha256(4).map_err(|error| error.to_string())?;
        let lock: Value = serde_json::from_slice(asr_edit_capture::MODEL_LOCK)
            .map_err(|error| error.to_string())?;
        let model = lock["sha256"].as_str().ok_or("Missing reference.")?;
        let model_bytes = lock["bytes"].as_u64().ok_or("Missing reference size.")?;
        let digests = [
            "a".repeat(64),
            "b".repeat(64),
            "c".repeat(64),
            "d".repeat(64),
        ];
        let derive = pin(
            &dir.join("derive.json"),
            &json!({
                "schemaVersion":2,"kind":"bonsai-speech-lora-diff-extract","target":"asr",
                "sourcePinsVerified":true,"asrRecoveryGeometryCompared":true,
                "asrRecoveryRetainedTensorBytes":1,"published":true,
                "baseGgufSha256":digests[0],"baseGgufBytes":100,
                "tunedGgufSha256":model,"tunedGgufBytes":model_bytes,
                "artifactSha256":digests[1],"artifactBytes":100
            }),
        )?;
        let mut clips = Vec::new();
        for (index, sample) in [0.25_f32, 0.5_f32].into_iter().enumerate() {
            let path = dir.join(format!("clip-{index}.pcm"));
            let bytes = sample
                .to_le_bytes()
                .repeat(asr_edit_capture::MIN_CLIP_SAMPLES);
            fs::write(&path, &bytes).map_err(|error| error.to_string())?;
            clips.push(Artifact {
                path,
                sha256: identity::sha256(&bytes),
                bytes: u64::try_from(bytes.len()).map_err(|error| error.to_string())?,
            });
        }
        let reference = pin(
            &dir.join("reference.json"),
            &json!({
                "schemaVersion":1,"role":"reference",
                "clips":[{"pcmSha256":clips[0].sha256,"text":"one"},{"pcmSha256":clips[1].sha256,"text":"two"}]
            }),
        )?;
        let workload = pin(
            &dir.join("workload.json"),
            &json!({
                "schemaVersion":1,"referenceSha256":reference.sha256,"settingsSha256":settings,
                "clips":clips.iter().map(|clip| json!({"pcm":{"path":clip.path,"sha256":clip.sha256},
                    "sampleCount":asr_edit_capture::MIN_CLIP_SAMPLES})).collect::<Vec<_>>()
            }),
        )?;
        let plan = pin(
            &dir.join("plan.json"),
            &json!({
                "schemaVersion":2,"referenceSha256":reference.sha256,"executableSha256":digests[2],
                "settingsSha256":settings,"referenceModelSha256":model,"smallerModelSha256":digests[0],
                "adapterSha256":digests[1],"adapterScale":1.0,"derivation":derive,
                "workloadSha256":workload.sha256,"order":["smaller","original","edited"],
                "budgetMs":300_000,"budgetReason":"Synthetic source-control fixture.","estimatedSeconds":180,
                "minLatencySavingsBasisPoints":1000,"minPrivateSavingsBytes":10
            }),
        )?;
        let plan_value: Plan = decode(&plan.read(64 * 1024)?)?;
        let power = Power {
            ac_status: super::super::Ac::Connected,
            battery_saver: Some(false),
            charge_percent: Some(50),
        };
        let mut proof = Proof {
            schema_version: 1,
            kind: "bonsai-asr-edit-capture-run".into(),
            status: "completed".into(),
            plan_sha256: plan.sha256.clone(),
            workload_sha256: workload.sha256.clone(),
            workers: 4,
            owner_started_tick: 1000,
            clock_frequency: 1000,
            work_deadline_tick: 271_000,
            hard_deadline_tick: 301_000,
            estimated_seconds: 180,
            finished_tick: 10_000,
            before: power,
            after: power,
            arms: Vec::new(),
        };
        for (index, (arm, name, extent, words)) in [
            (Arm::Smaller, "smaller", 50, ["won", "two"]),
            (Arm::Original, "original", 100, ["one", "two"]),
            (Arm::Edited, "edited", 75, ["one", "two"]),
        ]
        .into_iter()
        .enumerate()
        {
            let handoff = asr_edit_capture::Arm {
                schema_version: 1,
                arm,
                plan_sha256: plan.sha256.clone(),
                workload_sha256: workload.sha256.clone(),
                executable_sha256: digests[2].clone(),
                settings_sha256: settings.clone(),
                workers: 4,
                model: if arm == Arm::Original {
                    Artifact {
                        path: dir.join("reference.gguf"),
                        sha256: model.into(),
                        bytes: model_bytes,
                    }
                } else {
                    Artifact {
                        path: dir.join("smaller.gguf"),
                        sha256: digests[0].clone(),
                        bytes: 100,
                    }
                },
                adapter: (arm == Arm::Edited).then(|| Artifact {
                    path: dir.join("adapter.json"),
                    sha256: digests[1].clone(),
                    bytes: 100,
                }),
                adapter_scale: (arm == Arm::Edited).then_some(1.0),
                derivation: Artifact {
                    path: derive.path.clone(),
                    sha256: derive.sha256.clone(),
                    bytes: u64::try_from(derive.read(64 * 1024)?.len())
                        .map_err(|error| error.to_string())?,
                },
                clips: clips.clone(),
                output: dir.join(format!("{name}.json")),
                owner_started_tick: proof.owner_started_tick,
                work_deadline_tick: proof.work_deadline_tick,
                clock_frequency: proof.clock_frequency,
            };
            let profile = expected_profile(&handoff);
            let request = pin(
                &dir.join(format!("{name}-request.json")),
                &serde_json::to_value(&handoff).map_err(|error| error.to_string())?,
            )?;
            let recognition = pin(
                &handoff.output,
                &json!({
                    "schemaVersion":2,"role":"recognition","profile":profile,
                    "clips":clips.iter().zip(words).map(|(clip,text)|json!({"pcmSha256":clip.sha256,"text":text})).collect::<Vec<_>>()
                }),
            )?;
            let receipt = pin(
                &dir.join(format!("{name}-receipt.json")),
                &json!({
                    "schemaVersion":1,"provider":"bonsai-asr-replay-edit-capture",
                    "phase":"completed","productionQualified":false,"status":"completed","failureKind":null,
                    "armRequestSha256":request.sha256,"arm":arm,"planSha256":plan.sha256,"workloadSha256":workload.sha256,
                    "profile":profile,"recognitionSha256":recognition.sha256,
                    "pcmSha256s":clips.iter().map(|clip| &clip.sha256).collect::<Vec<_>>()
                }),
            )?;
            let start = 2000 + u64::try_from(index).map_err(|error| error.to_string())? * 2000;
            proof.arms.push(Entry {
                arm,
                started_tick: start,
                finished_tick: start + extent,
                request,
                receipt,
                recognition,
                process_id: 1,
                exit_code: 0,
                remaining_job_members: 0,
                teardown_confirmed: true,
                memory_samples: 1,
                sampled_peak_private_bytes: extent,
                peak_job_memory_bytes: extent,
                minimum_available_physical_bytes: PHYSICAL_RESERVE_BYTES,
                before: power,
                after: power,
            });
        }
        let proof_path = dir.join("run.json");
        let screen = |proof: &Proof| -> Result<Value> {
            let native = pin(
                &proof_path,
                &serde_json::to_value(proof).map_err(|error| error.to_string())?,
            )?;
            let observations = proof.arms.iter().map(|entry| json!({
                "arm":entry.arm,"recognitionSha256":entry.recognition.sha256,"totalMs":entry.finished_tick-entry.started_tick,
                "peakPrivateBytes":entry.sampled_peak_private_bytes,"complete":true,"cleanupComplete":true,"before":power,"after":power,
                "pcmSha256s":clips.iter().map(|clip| &clip.sha256).collect::<Vec<_>>()
            })).collect::<Vec<_>>();
            let capture = pin(
                &dir.join("resources.json"),
                &json!({
                    "schemaVersion":2,"planSha256":plan.sha256,"workloadSha256":workload.sha256,
                    "aggregateMs":proof.finished_tick-proof.owner_started_tick,"aggregateCleanupComplete":true,
                    "before":power,"after":power,"observedPowerChange":false,"observations":observations,"nativeRun":native
                }),
            )?;
            crate::speech_evaluation::run(json!({
                "operation":"asr-edit-compare","reference":reference,"executableSha256":digests[2],
                "settingsSha256":settings,"referenceModelSha256":model,"smallerModelSha256":digests[0],
                "adapterSha256":digests[1],"adapterScale":1.0,"original":proof.arms[1].recognition,
                "smaller":proof.arms[0].recognition,"edited":proof.arms[2].recognition,
                "resourceAssessment":{"plan":plan,"capture":capture,"workload":workload}
            }))
        };
        let report = screen(&proof)?;
        assert_eq!(report["resourceScreen"]["sourceBoundScreenPassed"], true);
        assert_eq!(
            report["resourceScreen"]["independentlyFrozenEstimateVerified"],
            true
        );
        assert_eq!(
            report["resourceScreen"]["independentProvenanceVerified"],
            false
        );
        assert_eq!(report["productionQualified"], false);
        proof.arms[2].teardown_confirmed = false;
        assert!(screen(&proof).is_err());
        proof.arms[2].teardown_confirmed = true;
        proof.work_deadline_tick += 1;
        assert!(screen(&proof).is_err());
        proof.work_deadline_tick -= 1;
        proof.estimated_seconds += 1;
        assert!(screen(&proof).is_err());
        proof.estimated_seconds -= 1;
        let mut wrong_receipt: Value = decode(&proof.arms[2].receipt.read(64 * 1024)?)?;
        wrong_receipt["pcmSha256s"]
            .as_array_mut()
            .ok_or("Missing order.")?
            .reverse();
        proof.arms[2].receipt = pin(&dir.join("edited-receipt.json"), &wrong_receipt)?;
        assert!(screen(&proof).is_err());
        // The individual arm gate also rejects a fully repinned wrong receipt.
        assert!(verify_arm(&proof.arms[2], &plan, &plan_value, &proof, &clips).is_err());
        Ok(())
    }
}
