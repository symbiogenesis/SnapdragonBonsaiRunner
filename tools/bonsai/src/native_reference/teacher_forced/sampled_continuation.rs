//! Offline sampled-continuation comparison with fixed tokens, profile, seed, sampler, and reasoning budget.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{Result, calibration_manifest::token_digest, identity::is_lower_hex};

use super::trajectory::{CONTEXT_TOKENS, MAX_STDOUT_BYTES, TRAJECTORY_ADAPTER_KEYS};
use super::{
    Arm, Capture, Category, LOGIT_COUNT, MODEL_LOCK, Variant, bind_adapter, integer, read_match,
    require, text, validate_sample_identities,
};

const MAX_OUTPUT_BYTES: u64 = 1024 * 1024;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SamplerSettings {
    temperature: f64,
    top_p: f64,
    top_k: u32,
    min_p: Option<f64>,
    repeat_penalty: Option<f64>,
    max_completion_tokens: usize,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SampledArm {
    directory: PathBuf,
    stdout_sha256: String,
    checker_sha256: String,
    prism_source_commit: String,
    variant: Variant,
    residual_direction_path: Option<PathBuf>,
    expected_output_sha256: Option<String>,
}

impl SampledArm {
    fn as_base_arm(&self) -> Arm {
        Arm {
            directory: self.directory.clone(),
            stdout_sha256: self.stdout_sha256.clone(),
            checker_sha256: self.checker_sha256.clone(),
            prism_source_commit: self.prism_source_commit.clone(),
            variant: self.variant,
            residual_direction_path: self.residual_direction_path.clone(),
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SampledRequest {
    schema_version: u32,
    sample_id: String,
    category: Category,
    rendered_input_sha256: String,
    tokenizer_metadata_sha256: String,
    template_sha256: String,
    token_ids: Vec<u32>,
    profile: String,
    seed: u64,
    sampler: SamplerSettings,
    reasoning_budget: u32,
    reference: SampledArm,
    candidate: SampledArm,
}

#[derive(Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
enum ContinuationOutcome {
    Complete,
    Truncated,
    ReasoningOnly,
    ModelFailure,
    InfrastructureFailure,
    Interrupted,
}

#[derive(Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
enum TerminationReason {
    Eos,
    StopSequence,
    LengthLimit,
    ReasoningBudgetExhausted,
    ModelFailure,
    InfrastructureFailure,
    Interrupted,
}

impl ContinuationOutcome {
    const fn is_complete(self) -> bool {
        matches!(self, Self::Complete)
    }

    const fn is_truncated(self) -> bool {
        matches!(self, Self::Truncated | Self::ReasoningOnly)
    }

    const fn is_domain_failure(self) -> bool {
        matches!(
            self,
            Self::ModelFailure | Self::InfrastructureFailure | Self::Interrupted
        )
    }

    const fn matches_termination(self, reason: TerminationReason) -> bool {
        match self {
            Self::Complete => matches!(
                reason,
                TerminationReason::Eos | TerminationReason::StopSequence
            ),
            Self::Truncated | Self::ReasoningOnly => matches!(
                reason,
                TerminationReason::LengthLimit | TerminationReason::ReasoningBudgetExhausted
            ),
            Self::ModelFailure => matches!(reason, TerminationReason::ModelFailure),
            Self::InfrastructureFailure => {
                matches!(reason, TerminationReason::InfrastructureFailure)
            }
            Self::Interrupted => matches!(reason, TerminationReason::Interrupted),
        }
    }
}

struct SampledCapture {
    capture: Capture,
    outcome: ContinuationOutcome,
    termination_reason: TerminationReason,
    generated: Vec<u32>,
    chosen_logprobs: Option<Vec<f64>>,
    output_bytes: Option<u64>,
    output_sha256: Option<String>,
}

fn valid_profile(profile: &str) -> bool {
    (1..=128).contains(&profile.len())
        && profile
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
}

fn plain_relative_name(name: &str) -> bool {
    !name.is_empty()
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains("..")
        && !name.starts_with('.')
        && name.bytes().all(|byte| !byte.is_ascii_control())
}

fn same_f64_bits(record: &Value, key: &str, expected: f64) -> bool {
    record
        .get(key)
        .and_then(Value::as_f64)
        .is_some_and(|observed| observed.to_bits() == expected.to_bits())
}

fn same_opt_f64_bits(record: &Value, key: &str, expected: Option<f64>) -> bool {
    match (record.get(key), expected) {
        (None | Some(Value::Null), None) => true,
        (Some(value), Some(expected)) => value
            .as_f64()
            .is_some_and(|observed| observed.to_bits() == expected.to_bits()),
        _ => false,
    }
}

fn validate_sampler(sampler: &SamplerSettings, prompt_len: usize) -> Result<()> {
    require(
        sampler.temperature.is_finite()
            && (0.0..=2.0).contains(&sampler.temperature)
            && !sampler.temperature.is_sign_negative()
            && sampler.top_p.is_finite()
            && sampler.top_p > 0.0
            && sampler.top_p <= 1.0
            && (sampler.temperature == 0.0 || sampler.top_k >= 1)
            && sampler
                .min_p
                .is_none_or(|v| v.is_finite() && (0.0..=1.0).contains(&v))
            && sampler
                .repeat_penalty
                .is_none_or(|v| v.is_finite() && (0.5..=2.0).contains(&v))
            && sampler.max_completion_tokens >= 1
            && prompt_len
                .checked_add(sampler.max_completion_tokens)
                .is_some_and(|total| total <= CONTEXT_TOKENS),
        "Sampled continuation requires valid finite sampler parameters within context limits.",
    )
}

fn load_sampled_capture(
    arm: &SampledArm,
    model: &Value,
    request: &SampledRequest,
) -> Result<SampledCapture> {
    if let Some(expected) = &arm.expected_output_sha256 {
        require(
            is_lower_hex(expected, 64),
            "Sampled continuation expectedOutputSha256 must be 64-character lowercase hex.",
        )?;
    }
    let base_arm = arm.as_base_arm();
    let mut records = base_arm.records(MAX_STDOUT_BYTES)?;
    require(
        records.len() >= 3,
        "Sampled continuation capture has missing start, load or terminal records.",
    )?;
    let start = records.remove(0);
    let complete = records
        .pop()
        .ok_or("Missing terminal sampled-continuation receipt.")?;
    require(
        matches!(records.len(), 1..=3),
        "Unexpected sampled continuation load events.",
    )?;

    let prompt_ids = json!(&request.token_ids);
    require(
        start["event"] == "sampled-start"
            && start["prompt_token_ids"] == prompt_ids
            && start["prompt_tokens"] == request.token_ids.len()
            && start["profile"] == request.profile
            && start["seed"] == request.seed
            && same_f64_bits(&start, "temperature", request.sampler.temperature)
            && same_f64_bits(&start, "top_p", request.sampler.top_p)
            && start["top_k"] == request.sampler.top_k
            && same_opt_f64_bits(&start, "min_p", request.sampler.min_p)
            && same_opt_f64_bits(&start, "repeat_penalty", request.sampler.repeat_penalty)
            && start["max_completion_tokens"] == request.sampler.max_completion_tokens
            && start["reasoning_budget"] == request.reasoning_budget
            && start["context_tokens"] == CONTEXT_TOKENS,
        "Sampled continuation start record differs from fixed prompt, profile, seed, sampler, or reasoningBudget.",
    )?;

    require(
        complete.get("logit_count") == Some(&json!(LOGIT_COUNT)),
        "Sampled continuation terminal receipt requires locked logit_count.",
    )?;
    let mut capture = base_arm.bind_capture(
        model,
        &records,
        vec![complete.clone()],
        TRAJECTORY_ADAPTER_KEYS,
    )?;
    bind_adapter(
        &complete,
        &capture.receipt["adapter"],
        TRAJECTORY_ADAPTER_KEYS,
    )?;

    let outcome: ContinuationOutcome = serde_json::from_value(complete["outcome"].clone())
        .map_err(|_| "Invalid sampled continuation outcome.")?;
    let termination_reason: TerminationReason =
        serde_json::from_value(complete["termination_reason"].clone())
            .map_err(|_| "Invalid sampled continuation termination_reason.")?;
    require(
        outcome.matches_termination(termination_reason),
        "Sampled continuation outcome and termination_reason are inconsistent.",
    )?;

    let generated: Vec<u32> = serde_json::from_value(complete["generated_token_ids"].clone())
        .map_err(|_| "Invalid generated_token_ids in sampled continuation receipt.")?;
    let reasoning_tokens = u32::try_from(integer(&complete, "reasoning_tokens")?)
        .map_err(|_| "Invalid reasoning_tokens in sampled continuation receipt.")?;
    require(
        complete["event"] == "sampled-complete"
            && complete["prompt_token_ids"] == prompt_ids
            && complete["prompt_tokens"] == request.token_ids.len()
            && complete["profile"] == request.profile
            && complete["seed"] == request.seed
            && complete["reasoning_budget"] == request.reasoning_budget
            && complete["generated_tokens"] == generated.len()
            && generated.len() <= request.sampler.max_completion_tokens
            && reasoning_tokens <= request.reasoning_budget,
        "Sampled continuation terminal receipt violates prompt, budget, or token bounds.",
    )?;

    let chosen_logprobs: Option<Vec<f64>> = match complete.get("chosen_token_logprobs") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let logprobs: Vec<f64> = serde_json::from_value(value.clone())
                .map_err(|_| "Invalid chosen_token_logprobs in sampled continuation receipt.")?;
            require(
                logprobs.len() == generated.len() && logprobs.iter().all(|v| v.is_finite()),
                "Sampled continuation chosen_token_logprobs must be finite and match generated token count.",
            )?;
            Some(logprobs)
        }
    };

    let output_value = complete.get("output").filter(|value| !value.is_null());
    if matches!(outcome, ContinuationOutcome::Complete) {
        require(
            output_value.is_some(),
            "Complete sampled continuation requires an output artifact descriptor.",
        )?;
    }
    if matches!(outcome, ContinuationOutcome::ReasoningOnly) {
        require(
            output_value.is_none() && arm.expected_output_sha256.is_none(),
            "Reasoning-only sampled continuation cannot supply final output bytes or expectedOutputSha256.",
        )?;
    }

    let (output_bytes, output_sha256) = if let Some(artifact) = output_value {
        let name = text(artifact, "name")?;
        let digest = text(artifact, "sha256")?;
        let expected_bytes = integer(artifact, "bytes")?;
        require(
            artifact["role"] == "sampled-output"
                && plain_relative_name(name)
                && expected_bytes <= MAX_OUTPUT_BYTES
                && is_lower_hex(digest, 64),
            "Invalid sampled continuation output artifact descriptor.",
        )?;
        let bytes = read_match(
            &arm.directory.join(name),
            MAX_OUTPUT_BYTES,
            Some(expected_bytes),
            Some(digest),
        )?;
        if matches!(outcome, ContinuationOutcome::Complete) {
            require(
                !bytes.is_empty() && std::str::from_utf8(&bytes).is_ok(),
                "Complete sampled continuation output must be non-empty valid UTF-8.",
            )?;
        }
        if let Some(expected) = &arm.expected_output_sha256 {
            require(
                digest == expected,
                "Sampled continuation output differs from expectedOutputSha256.",
            )?;
        }
        (Some(expected_bytes), Some(digest.to_owned()))
    } else {
        require(
            arm.expected_output_sha256.is_none(),
            "Sampled continuation expectedOutputSha256 requires a retained output artifact.",
        )?;
        (None, None)
    };

    capture.receipt["outcome"] = serde_json::to_value(outcome).map_err(|e| e.to_string())?;
    capture.receipt["terminationReason"] =
        serde_json::to_value(termination_reason).map_err(|e| e.to_string())?;
    capture.receipt["generatedTokens"] = json!(generated.len());
    capture.receipt["generatedTokenIdsSha256"] = token_digest(&generated)?.into();
    capture.receipt["reasoningTokens"] = json!(reasoning_tokens);
    capture.receipt["outputBytes"] = json!(output_bytes);
    capture.receipt["outputSha256"] = json!(output_sha256);

    Ok(SampledCapture {
        capture,
        outcome,
        termination_reason,
        generated,
        chosen_logprobs,
        output_bytes,
        output_sha256,
    })
}

fn logprob_diff_metrics(
    left: Option<&[f64]>,
    right: Option<&[f64]>,
    comparable_len: usize,
) -> Result<(Option<f64>, Option<f64>)> {
    let (Some(left), Some(right)) = (left, right) else {
        return Ok((None, None));
    };
    let count = comparable_len.min(left.len()).min(right.len());
    if count == 0 {
        return Ok((None, None));
    }
    let mut max_diff = 0.0_f64;
    let mut sum_diff = 0.0_f64;
    for (&a, &b) in left[..count].iter().zip(&right[..count]) {
        let diff = (a - b).abs();
        max_diff = max_diff.max(diff);
        sum_diff += diff;
    }
    let denom = f64::from(u32::try_from(count).map_err(|error| error.to_string())?);
    Ok((Some(max_diff), Some(sum_diff / denom)))
}

/// Compares two retained sampled-continuation captures under fixed prompt tokens, profile, seed,
/// sampler settings, and reasoning budget, separating domain failures and truncation from drift.
///
/// # Errors
/// Rejects positional requests, mismatched prompt/profile/seed/sampler/budget/steering controls,
/// tampered stdout/output artifacts, or inconsistent termination outcomes.
pub fn compare(request: Value) -> Result<Value> {
    require(
        request.is_object()
            && request["reference"].is_object()
            && request["candidate"].is_object()
            && request["sampler"].is_object(),
        "Sampled continuation comparison requires JSON objects for request, sampler, reference, and candidate.",
    )?;
    let request: SampledRequest = serde_json::from_value(request)
        .map_err(|_| "Invalid sampled continuation comparison request.")?;
    validate_sample_identities(
        request.schema_version,
        &request.sample_id,
        &request.rendered_input_sha256,
        &request.tokenizer_metadata_sha256,
        &request.template_sha256,
    )?;
    require(
        valid_profile(&request.profile),
        "Sampled continuation requires a valid profile identifier.",
    )?;
    require(
        (1..CONTEXT_TOKENS).contains(&request.token_ids.len()),
        "Sampled continuation requires 1 to 8191 prompt tokens.",
    )?;
    validate_sampler(&request.sampler, request.token_ids.len())?;

    let prompt_sha256 = token_digest(&request.token_ids)?;
    let lock: Value = serde_json::from_str(MODEL_LOCK).map_err(|error| error.to_string())?;
    let reference = load_sampled_capture(
        &request.reference,
        &lock["variants"][request.reference.variant.key()],
        &request,
    )?;
    let candidate = load_sampled_capture(
        &request.candidate,
        &lock["variants"][request.candidate.variant.key()],
        &request,
    )?;
    super::steering::check_controls(&reference.capture, &candidate.capture)?;

    let outcomes = [reference.outcome, candidate.outcome];
    let reasons = [reference.termination_reason, candidate.termination_reason];
    let model_failures = outcomes
        .iter()
        .filter(|outcome| matches!(outcome, ContinuationOutcome::ModelFailure))
        .count();
    let infrastructure_failures = outcomes
        .iter()
        .filter(|outcome| matches!(outcome, ContinuationOutcome::InfrastructureFailure))
        .count();
    let interrupted = outcomes
        .iter()
        .filter(|outcome| matches!(outcome, ContinuationOutcome::Interrupted))
        .count();
    let any_domain_failure = outcomes.iter().any(|o| o.is_domain_failure());

    let reference_truncated = reference.outcome.is_truncated();
    let candidate_truncated = candidate.outcome.is_truncated();
    let any_truncated = reference_truncated || candidate_truncated;
    let reasoning_only_count = outcomes
        .iter()
        .filter(|outcome| matches!(outcome, ContinuationOutcome::ReasoningOnly))
        .count();
    let length_limit_count = reasons
        .iter()
        .filter(|reason| matches!(reason, TerminationReason::LengthLimit))
        .count();
    let reasoning_budget_exhausted_count = reasons
        .iter()
        .filter(|reason| matches!(reason, TerminationReason::ReasoningBudgetExhausted))
        .count();

    let comparable = reference.outcome.is_complete() && candidate.outcome.is_complete();
    let numerical_drift = if comparable {
        let common_prefix = reference
            .generated
            .iter()
            .zip(&candidate.generated)
            .take_while(|(left, right)| left == right)
            .count();
        let exact_token_match = reference.generated == candidate.generated;
        let first_divergent = if exact_token_match {
            None
        } else {
            Some(common_prefix)
        };
        let exact_output_bytes_match = reference.output_sha256 == candidate.output_sha256
            && reference.output_bytes == candidate.output_bytes;
        let termination_reason_match = reference.termination_reason == candidate.termination_reason;
        let ref_len = i64::try_from(reference.generated.len()).map_err(|e| e.to_string())?;
        let cand_len = i64::try_from(candidate.generated.len()).map_err(|e| e.to_string())?;
        let comparable_logprob_prefix = common_prefix
            .saturating_add(1)
            .min(reference.generated.len())
            .min(candidate.generated.len());
        let (max_lp_diff, mean_lp_diff) = logprob_diff_metrics(
            reference.chosen_logprobs.as_deref(),
            candidate.chosen_logprobs.as_deref(),
            comparable_logprob_prefix,
        )?;
        let status = if exact_token_match && exact_output_bytes_match && termination_reason_match {
            "identical"
        } else {
            "drifted"
        };
        json!({
            "comparable": true,
            "status": status,
            "exactTokenMatch": exact_token_match,
            "exactOutputBytesMatch": exact_output_bytes_match,
            "terminationReasonMatch": termination_reason_match,
            "firstDivergentTokenIndex": first_divergent,
            "commonPrefixTokens": common_prefix,
            "tokenLengthDelta": cand_len - ref_len,
            "maxChosenLogprobAbsDiff": max_lp_diff,
            "meanChosenLogprobAbsDiff": mean_lp_diff,
        })
    } else {
        let status = match (any_domain_failure, any_truncated) {
            (true, true) => "not-comparable-mixed",
            (true, false) => "not-comparable-domain-failure",
            (false, true) => "not-comparable-truncation",
            (false, false) => "not-comparable",
        };
        json!({
            "comparable": false,
            "status": status,
            "exactTokenMatch": Value::Null,
            "exactOutputBytesMatch": Value::Null,
            "terminationReasonMatch": Value::Null,
            "firstDivergentTokenIndex": Value::Null,
            "commonPrefixTokens": Value::Null,
            "tokenLengthDelta": Value::Null,
            "maxChosenLogprobAbsDiff": Value::Null,
            "meanChosenLogprobAbsDiff": Value::Null,
        })
    };

    Ok(json!({
        "schemaVersion": 1,
        "kind": "bonsai-25-sampled-continuation-comparison",
        "sampleId": request.sample_id,
        "category": request.category,
        "renderedInputSha256": request.rendered_input_sha256,
        "tokenizerMetadataSha256": request.tokenizer_metadata_sha256,
        "templateSha256": request.template_sha256,
        "promptTokenIdsSha256": prompt_sha256,
        "promptTokens": request.token_ids.len(),
        "profile": request.profile,
        "seed": request.seed,
        "sampler": {
            "temperature": request.sampler.temperature,
            "topP": request.sampler.top_p,
            "topK": request.sampler.top_k,
            "minP": request.sampler.min_p,
            "repeatPenalty": request.sampler.repeat_penalty,
            "maxCompletionTokens": request.sampler.max_completion_tokens,
        },
        "reasoningBudget": request.reasoning_budget,
        "domainFailures": {
            "any": any_domain_failure,
            "referenceFailure": reference.outcome.is_domain_failure().then_some(reference.outcome),
            "candidateFailure": candidate.outcome.is_domain_failure().then_some(candidate.outcome),
            "modelFailures": model_failures,
            "infrastructureFailures": infrastructure_failures,
            "interrupted": interrupted,
        },
        "truncation": {
            "any": any_truncated,
            "referenceTruncated": reference_truncated,
            "candidateTruncated": candidate_truncated,
            "referenceReason": reference_truncated.then_some(reference.termination_reason),
            "candidateReason": candidate_truncated.then_some(candidate.termination_reason),
            "reasoningOnlyCount": reasoning_only_count,
            "lengthLimitCount": length_limit_count,
            "reasoningBudgetExhaustedCount": reasoning_budget_exhausted_count,
        },
        "numericalDrift": numerical_drift,
        "reference": reference.capture.receipt,
        "candidate": candidate.capture.receipt,
    }))
}
