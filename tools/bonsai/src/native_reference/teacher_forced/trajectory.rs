//! Fixed-step greedy replay with a full prompt and two independent feedback chains.

use crate::{Result, calibration_manifest::token_digest};
use bonsai_cpu_policy::context::{KV_BYTES_PER_TOKEN, RECURRENT_BYTES};

use super::{
    Arm, Capture, LOGIT_BYTES, MAX_TOKENS, MODEL_LOCK, Request, Value, bind_adapter, json, require,
};

pub(super) const CONTEXT_TOKENS: usize = 8192;
pub(super) const MAX_STDOUT_BYTES: u64 = 160 * 1024;
const PRODUCER_SNAPSHOT_CAP: u64 = 8 * 1024 * 1024 * 1024;
// visit_state widens both FP16 KV streams to F32 for the evidence files.
const EXPORTED_KV_BYTES_PER_TOKEN: u64 = 2 * KV_BYTES_PER_TOKEN;
pub(super) const TRAJECTORY_ADAPTER_KEYS: [&str; 3] = [
    "multi_rank_adapter_sha256",
    "multi_rank_scale_bits",
    "multi_rank_max_rank",
];

struct Trajectory {
    capture: Capture,
    generated: Vec<u32>,
}

// Both arms export one logits row and all committed logical state per snapshot.
fn snapshot_totals(prompt_tokens: usize, steps: usize) -> Result<Vec<u64>> {
    let mut total = 0;
    let mut totals = Vec::with_capacity(steps + 1);
    for index in 0..=steps {
        let tokens = u64::try_from(prompt_tokens + index).map_err(|e| e.to_string())?;
        total += LOGIT_BYTES + RECURRENT_BYTES + tokens * EXPORTED_KV_BYTES_PER_TOKEN;
        require(
            total <= PRODUCER_SNAPSHOT_CAP,
            "Greedy capture schedule exceeds the producer snapshot byte cap.",
        )?;
        totals.push(total);
    }
    Ok(totals)
}

impl Arm {
    fn trajectory(&self, model: &Value, prompt: &[u32], totals: &[u64]) -> Result<Trajectory> {
        let mut records = self.records(MAX_STDOUT_BYTES)?;
        let steps = totals.len() - 1;
        let fixed_records = steps + 3;
        require(
            matches!(records.len().checked_sub(fixed_records), Some(1..=3)),
            "Greedy capture has missing or unexpected records.",
        )?;
        let start = records.remove(0);
        let complete = records
            .pop()
            .ok_or("Missing terminal trajectory receipt.")?;
        let step_records = records.split_off(records.len() - steps - 1);
        let prompt_ids = json!(prompt);
        require(
            start["event"] == "trajectory-start"
                && start["prompt_token_ids"] == prompt_ids
                && start["prompt_tokens"] == prompt.len()
                && start["greedy_steps"] == steps
                && start["snapshot_count"] == steps + 1
                && start["context_tokens"] == CONTEXT_TOKENS
                && start["maximum_snapshot_payload_bytes"] == PRODUCER_SNAPSHOT_CAP
                && start["stop_policy"] == "fixed-step raw greedy; special IDs are included",
            "Greedy capture input, stop policy or snapshot schedule differs.",
        )?;
        let capture = self.bind_capture(model, &records, step_records, TRAJECTORY_ADAPTER_KEYS)?;
        let generated: Vec<u32> =
            serde_json::from_value(complete["generated_token_ids"].clone())
                .map_err(|_| "Invalid generated token IDs in terminal trajectory receipt.")?;
        require(
            complete["event"] == "trajectory-complete"
                && complete["prompt_token_ids"] == prompt_ids
                && complete["prompt_tokens"] == prompt.len()
                && complete["generated_tokens"] == steps
                && generated.len() == steps,
            "Greedy capture terminal token count differs.",
        )?;
        bind_adapter(
            &complete,
            &capture.receipt["adapter"],
            TRAJECTORY_ADAPTER_KEYS,
        )?;

        let first = prompt.len() - 1;
        let inputs = prompt[first..].iter().chain(&generated);
        for (index, (step, &input)) in capture.steps.iter().zip(inputs).enumerate() {
            let kind = if index == 0 { "prefix" } else { "generated" };
            require(
                step["event"] == "trajectory-step"
                    && step["step"] == index
                    && step["position"] == first + index
                    && step["kind"] == kind
                    && step["input_token"] == input
                    && step["snapshot_payload_bytes_written"] == totals[index]
                    && generated
                        .get(index)
                        .is_none_or(|&next| step["greedy_token"] == next),
                "Greedy capture does not follow its own ordered token feedback chain.",
            )?;
        }
        require(
            complete["snapshot_payload_bytes_written"] == totals[steps],
            "Greedy capture terminal snapshot byte count differs.",
        )?;
        Ok(Trajectory { capture, generated })
    }
}

/// Compares two retained `swift_model_check trajectory` captures of one locked prompt.
///
/// # Errors
/// Rejects invalid schedules, terminal receipts, token feedback and changed full-vocabulary logits.
pub fn compare(request: Value) -> Result<Value> {
    let request = Request::parse(request)?;
    request.validate_identities()?;
    let steps = request
        .greedy_steps
        .filter(|steps| (1..=MAX_TOKENS).contains(steps))
        .ok_or("Greedy capture requires 1–16 generated steps.")?;
    let prompt = &request.token_ids;
    require(
        (1..=CONTEXT_TOKENS - steps).contains(&prompt.len()),
        "Greedy capture prompt and generated steps exceed the context bound.",
    )?;
    let tokens_sha256 = token_digest(prompt)?;
    let totals = snapshot_totals(prompt.len(), steps)?;
    let lock: Value = serde_json::from_str(MODEL_LOCK).map_err(|error| error.to_string())?;
    let capture = |arm: &Arm| arm.trajectory(&lock["variants"][arm.variant.key()], prompt, &totals);
    let mut reference = capture(&request.reference)?;
    let mut candidate = capture(&request.candidate)?;
    super::steering::check_controls(&reference.capture, &candidate.capture)?;
    let first_divergence = reference
        .generated
        .iter()
        .zip(&candidate.generated)
        .position(|(left, right)| left != right);
    let comparable = first_divergence.unwrap_or(steps) + 1;
    let mut positions = Vec::with_capacity(steps + 1);
    for (step, (left, right)) in reference
        .capture
        .steps
        .iter()
        .zip(&candidate.capture.steps)
        .enumerate()
    {
        let position = prompt.len() - 1 + step;
        let left_logits = request.reference.logits(left, position)?;
        let right_logits = request.candidate.logits(right, position)?;
        let kl = (step < comparable)
            .then(|| {
                crate::calibration_metrics::kl_divergence_from_logits(&left_logits, &right_logits)
            })
            .transpose()?;
        positions.push(json!({
            "position": position,
            "top1Agrees": left["greedy_token"] == right["greedy_token"],
            "klNats": kl,
            "referenceLogitsSha256": left["logits"]["sha256"],
            "candidateLogitsSha256": right["logits"]["sha256"],
        }));
    }
    for trajectory in [&mut reference, &mut candidate] {
        trajectory.capture.receipt["generatedTokenIdsSha256"] =
            token_digest(&trajectory.generated)?.into();
    }
    let mut report = json!({
        "schemaVersion": 1,
        "kind": "bonsai-25-greedy-trajectory-comparison",
        "sampleId": request.sample_id,
        "category": request.category,
        "renderedInputSha256": request.rendered_input_sha256,
        "tokenizerMetadataSha256": request.tokenizer_metadata_sha256,
        "templateSha256": request.template_sha256,
        "promptTokenIdsSha256": tokens_sha256,
        "promptTokens": prompt.len(),
        "generatedSteps": steps,
        "snapshotPayloadBytesPerArm": totals[steps],
        "firstDivergentGeneratedIndex": first_divergence,
        "commonPrefixLogitRows": comparable,
        "reference": reference.capture.receipt,
        "candidate": candidate.capture.receipt,
        "positions": positions,
    });
    super::steering::report_parity(&mut report);
    Ok(report)
}
