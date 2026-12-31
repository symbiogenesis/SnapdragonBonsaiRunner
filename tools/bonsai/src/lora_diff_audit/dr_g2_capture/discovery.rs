//! Fixed, adapter-free PQ2 discovery cases. Each request resets the same server.

use std::time::{Duration, Instant};

use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde_json::{Value, json};

use super::{
    CaptureEndpoint, ChatRequestControls, DEFAULT_REASONING_EFFORT, HttpExchangeError,
    ScoredAnswerStatus,
    discovery_budget::{REQUESTS, admit_remaining},
    run_chat_completion,
};

use crate::lora_diff_audit::readiness::zwz2_discovery::{COMPLETION_CAP, repeated_misses};

pub(super) fn collect(
    cases: &[crate::zwz2::Case],
    endpoint: &CaptureEndpoint<'_>,
    deadline: Instant,
    reference_pace: Option<Duration>,
    check: impl Fn() -> crate::Result<()>,
    receipt: &mut Value,
) -> crate::Result<()> {
    let mut observations = Vec::with_capacity(cases.len());
    let mut power = Vec::with_capacity(cases.len() * 2);
    let mut resolved = 0;
    let mut repeated = 0;
    let mut failure = None;
    let mut remaining = REQUESTS;
    let mut observed_pace: Option<Duration> = None;
    for case in cases {
        let image_url = format!("data:image/png;base64,{}", STANDARD.encode(case.png()));
        let controls = ChatRequestControls {
            reasoning_effort: DEFAULT_REASONING_EFFORT,
            reasoning_budget: None,
            image_url: Some(&image_url),
            has_orca_adapter: false,
            candidate_scale: None,
            greedy_seed: None,
        };
        let mut attempts = Vec::with_capacity(2);
        let mut missed = Vec::with_capacity(2);
        for arm in 1..=2 {
            if failure.is_some() {
                break;
            }
            if let Err(error) = check() {
                failure = Some(error);
                break;
            }
            if let Some(pace) = observed_pace.or(reference_pace)
                && let Err(error) = admit_remaining(
                    pace,
                    remaining,
                    deadline.saturating_duration_since(Instant::now()),
                )
            {
                failure = Some(error);
                break;
            }
            let before = crate::host_cpu::power_snapshot();
            let started = Instant::now();
            let response = run_chat_completion(
                endpoint,
                &case.prompt_text,
                COMPLETION_CAP,
                false,
                controls,
                deadline,
                &check,
            );
            let elapsed = started.elapsed();
            let after = crate::host_cpu::power_snapshot();
            power.push(json!({"powerBefore": before, "powerAfter": after}));
            let mut attempt = json!({"arm": arm, "powerBefore": before, "powerAfter": after});
            attempt["requestWallMilliseconds"] = json!(elapsed.as_millis());
            match response {
                Ok(outcome) => {
                    remaining -= 1;
                    observed_pace = Some(observed_pace.unwrap_or_default().max(elapsed));
                    let facts = if matches!(outcome.answer_status, ScoredAnswerStatus::Complete) {
                        case.missed_facts(&outcome.canonical_text)
                    } else {
                        None
                    };
                    attempt["answer"] = json!(outcome.canonical_text);
                    attempt["responseSha256"] = json!(outcome.response_sha256);
                    attempt["answerStatus"] = json!(outcome.answer_status);
                    attempt["finishReason"] = json!(outcome.finish_reason);
                    attempt["missedFacts"] = json!(facts);
                    attempt["wallMilliseconds"] = json!(outcome.wall_milliseconds);
                    attempt["completionTokens"] = json!(outcome.completion_tokens);
                    missed.push(facts);
                }
                Err(error) => {
                    let detail = match error {
                        HttpExchangeError::DeadlineExpired => {
                            "Discovery work deadline expired.".into()
                        }
                        HttpExchangeError::Fatal(detail) => detail,
                    };
                    attempt["error"] = json!(detail);
                    failure = Some(detail);
                }
            }
            attempts.push(attempt);
        }
        let shared = repeated_misses(&missed);
        resolved += usize::from(shared.is_some());
        repeated += usize::from(shared.as_ref().is_some_and(|facts| !facts.is_empty()));
        observations.push(json!({
            "promptId": case.prompt_id,
            "promptSha256": case.prompt_sha256(), "imageSha256": case.image_sha256,
            "category": case.category, "maxCompletionTokens": COMPLETION_CAP,
            "attempts": attempts, "repeatedMissedFacts": shared,
        }));
    }
    receipt["cases"] = json!(observations);
    receipt["resolvedCases"] = json!(resolved);
    receipt["armPowerComparison"] = bonsai_cpu_policy::power::compare_samples(&power);
    // A repeated fact in a scored case is retained even if a different case is unresolved.
    // Only a complete fixed workload may set the overall gap verdict.
    if let Some(error) = failure {
        return Err(error);
    }
    if resolved == cases.len() {
        receipt["repeatableGap"] = json!(repeated > 0);
        receipt["status"] = json!(if repeated > 0 {
            "repeatable-gap"
        } else {
            "no-repeatable-gap"
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::repeated_misses;

    #[test]
    fn same_fact_must_be_wrong_in_two_complete_answers() {
        let first = Some(vec!["color".to_owned(), "position".to_owned()]);
        let second = Some(vec!["position".to_owned()]);
        assert_eq!(repeated_misses(&[first.clone(), second.clone()]), second);
        assert_eq!(repeated_misses(&[first.clone(), None]), None);
        assert_eq!(repeated_misses(std::slice::from_ref(&first)), None);
        assert_eq!(repeated_misses(&[first, Some(vec![])]), Some(vec![]));
    }
}
