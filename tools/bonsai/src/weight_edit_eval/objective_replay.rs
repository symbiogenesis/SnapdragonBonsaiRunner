//! Deterministic replay of frozen, independently chosen exact-answer checks.
//! Semantic judgments remain in the independent rubric review.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{Result, hash_domain_bytes, require_nonempty_token, require_sha256};
use crate::identity::Hasher;

const MAX_ANSWER_BYTES: usize = 768 * 1024;
const MAX_CHECKS: usize = 64;
const MAX_CHECK_TEXT_BYTES: usize = 64 * 1024;

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Policy {
    schema_version: u32,
    task_sha256: String,
    checks: Vec<Check>,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Check {
    id: String,
    mandatory: bool,
    condition: Condition,
}

#[derive(Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
enum Condition {
    ExactAnswerSha256 { sha256: String },
    Contains { text: String },
    Excludes { text: String },
    WordCount { min: usize, max: usize },
    ExactJson { expected: Value },
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct PolicyRequest {
    policy: Policy,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct ReplayRequest {
    policy: Policy,
    expected_policy_sha256: String,
    answer: String,
    expected_answer_sha256: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct CheckResult {
    id: String,
    mandatory: bool,
    passed: bool,
}

fn encode<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    serde_json::to_vec(value).map_err(|error| error.to_string())
}

fn check_ids<'a>(ids: impl Iterator<Item = &'a str>) -> Result<()> {
    let mut seen = BTreeSet::new();
    for id in ids {
        require_nonempty_token(id, "objective check id")?;
        if !seen.insert(id) || seen.len() > MAX_CHECKS {
            return Err(
                "Objective checks must have unique identifiers and number at most 64.".into(),
            );
        }
    }
    if seen.is_empty() {
        return Err("Objective checks must not be empty.".into());
    }
    Ok(())
}

impl Policy {
    fn digest(&self) -> Result<String> {
        if self.schema_version != 1 {
            return Err("Objective policy requires schemaVersion 1.".into());
        }
        require_sha256(&self.task_sha256, "objective policy taskSha256")?;
        check_ids(self.checks.iter().map(|check| check.id.as_str()))?;
        for check in &self.checks {
            match &check.condition {
                Condition::ExactAnswerSha256 { sha256 } => {
                    require_sha256(sha256, "expected exact answer digest")?;
                }
                Condition::Contains { text } | Condition::Excludes { text } => {
                    if text.is_empty() || text.len() > MAX_CHECK_TEXT_BYTES {
                        return Err("Objective substring must contain 1..=65536 bytes.".into());
                    }
                }
                Condition::WordCount { min, max } => {
                    if min > max || *max > MAX_ANSWER_BYTES {
                        return Err("Invalid objective word count interval.".into());
                    }
                }
                Condition::ExactJson { expected } => {
                    if encode(expected)?.len() > MAX_CHECK_TEXT_BYTES {
                        return Err("Exact JSON reference exceeds 64 KiB.".into());
                    }
                }
            }
        }
        hash_domain_bytes(b"bonsai-weight-edit-objective-policy-v1\0", &encode(self)?)
    }

    pub(super) fn verify_task(&self, task: &str) -> Result<()> {
        if self.task_sha256 != task {
            return Err("Objective policy differs from its frozen task identity.".into());
        }
        Ok(())
    }

    pub(super) fn verify_source(
        &self,
        expected_policy: &str,
        answer: &str,
        expected_answer: &str,
        checks: &[CheckResult],
    ) -> Result<()> {
        let (_, _, replayed) = replay_checks(self, expected_policy, answer, expected_answer)?;
        if replayed.as_slice() != checks {
            return Err("Objective check results differ from independent source replay.".into());
        }
        Ok(())
    }
}

fn verdicts(checks: &[CheckResult]) -> (bool, bool) {
    (
        checks.iter().all(|check| !check.mandatory || check.passed),
        checks.iter().all(|check| check.passed),
    )
}

fn receipt_digest(policy: &str, answer: &str, checks: &[CheckResult]) -> Result<String> {
    hash_domain_bytes(
        b"bonsai-weight-edit-objective-receipt-v1\0",
        &encode(&(policy, answer, checks))?,
    )
}

/// Replay the digest and aggregate summary of a previously independently
/// captured objective receipt, without retaining a reference or answer here.
pub(super) fn verify_receipt(
    policy: &str,
    answer: &str,
    receipt: &str,
    checks: &[CheckResult],
    mandatory: bool,
    objective: bool,
) -> Result<()> {
    check_ids(checks.iter().map(|check| check.id.as_str()))?;
    if verdicts(checks) != (mandatory, objective)
        || receipt_digest(policy, answer, checks)? != receipt
    {
        return Err(
            "Objective replay receipt disagrees with its digest or aggregate verdicts.".into(),
        );
    }
    Ok(())
}

/// Unlike a single all-checks boolean, this identifies a loss on any individual
/// objective the baseline passed, even when both arms fail some other check.
pub(super) fn objective_losses(
    baseline: &[CheckResult],
    candidate: &[CheckResult],
) -> Result<usize> {
    if baseline.len() != candidate.len() {
        return Err("Objective replay check inventories differ across arms.".into());
    }
    let mut losses = 0;
    for (base, edited) in baseline.iter().zip(candidate) {
        if base.id != edited.id || base.mandatory != edited.mandatory {
            return Err("Objective replay check inventories differ across arms.".into());
        }
        losses += usize::from(base.passed && !edited.passed);
    }
    Ok(losses)
}

pub(super) fn plan(request: PolicyRequest) -> Result<Value> {
    let policy_sha256 = request.policy.digest()?;
    Ok(json!({
        "schemaVersion": 1,
        "kind": "bonsai-weight-edit-objective-policy",
        "taskSha256": request.policy.task_sha256,
        "policySha256": policy_sha256,
        "checkCount": request.policy.checks.len(),
        "pathFree": true,
    }))
}

fn replay_checks(
    policy: &Policy,
    expected_policy: &str,
    answer: &str,
    expected_answer: &str,
) -> Result<(String, String, Vec<CheckResult>)> {
    let policy_sha256 = policy.digest()?;
    require_sha256(expected_policy, "expectedPolicySha256")?;
    require_sha256(expected_answer, "expectedAnswerSha256")?;
    if policy_sha256 != expected_policy {
        return Err("Objective policy differs from its independent pin.".into());
    }
    if answer.trim().is_empty() || answer.len() > MAX_ANSWER_BYTES {
        return Err(
            "Objective replay requires a nonblank complete answer of at most 768 KiB.".into(),
        );
    }
    let mut hasher = Hasher::new()?;
    hasher.update(answer.as_bytes())?;
    let answer_sha256 = hasher.finalize_hex()?;
    if answer_sha256 != expected_answer {
        return Err("Objective answer differs from its independent pin.".into());
    }
    let mut results = Vec::with_capacity(policy.checks.len());
    for check in &policy.checks {
        let passed = match &check.condition {
            Condition::ExactAnswerSha256 { sha256 } => sha256 == &answer_sha256,
            Condition::Contains { text } => answer.contains(text.as_str()),
            Condition::Excludes { text } => !answer.contains(text.as_str()),
            Condition::WordCount { min, max } => {
                (*min..=*max).contains(&answer.split_whitespace().count())
            }
            Condition::ExactJson { expected } => {
                crate::strict_json::decode(answer.as_bytes())
                    .is_ok_and(|actual| &actual == expected)
            }
        };
        results.push(CheckResult {
            id: check.id.clone(),
            mandatory: check.mandatory,
            passed,
        });
    }
    Ok((policy_sha256, answer_sha256, results))
}

pub(super) fn replay(request: ReplayRequest) -> Result<Value> {
    let (policy_sha256, answer_sha256, results) = replay_checks(
        &request.policy,
        &request.expected_policy_sha256,
        &request.answer,
        &request.expected_answer_sha256,
    )?;
    let (mandatory, objective) = verdicts(&results);
    let receipt = receipt_digest(&policy_sha256, &answer_sha256, &results)?;
    Ok(json!({
        "schemaVersion": 1,
        "kind": "bonsai-weight-edit-objective-replay",
        "taskSha256": request.policy.task_sha256,
        "objectiveEvidence": {
            "policySha256": policy_sha256,
            "answerSha256": answer_sha256,
            "receiptSha256": receipt,
            "mandatoryChecksPassed": mandatory,
            "objectiveChecksPassed": objective,
            "checkResults": results,
        },
        "promotionQualified": false,
        "pathFree": true,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn objective_policy_replays_pinned_answers_and_detects_individual_losses() -> Result<()> {
        let policy = json!({
            "schemaVersion": 1,
            "taskSha256": "1".repeat(64),
            "checks": [
                {"id":"red","mandatory":false,"condition":{"kind":"contains","text":"red"}},
                {"id":"blue","mandatory":false,"condition":{"kind":"contains","text":"blue"}},
                {"id":"word-count","mandatory":true,"condition":{"kind":"word-count","min":1,"max":1}},
                {"id":"no-tab","mandatory":true,"condition":{"kind":"excludes","text":"\t"}}
            ],
        });
        let planned = super::super::run(json!({"operation":"objective-policy","policy":policy}))?;
        let replay_request = |answer: &str| {
            json!({"operation":"objective-replay","policy":policy,
                "expectedPolicySha256":planned["policySha256"],
                "answer":answer,"expectedAnswerSha256":crate::identity::sha256(answer.as_bytes())})
        };
        let baseline = super::super::run(replay_request("red"))?;
        let candidate = super::super::run(replay_request("blue"))?;
        let base = &baseline["objectiveEvidence"];
        let edited = &candidate["objectiveEvidence"];
        assert_eq!(base["objectiveChecksPassed"], false);
        assert_eq!(edited["objectiveChecksPassed"], false);
        assert_eq!(base["mandatoryChecksPassed"], true);
        let base_checks: Vec<CheckResult> =
            serde_json::from_value(base["checkResults"].clone()).map_err(|err| err.to_string())?;
        let edited_checks: Vec<CheckResult> =
            serde_json::from_value(edited["checkResults"].clone())
                .map_err(|err| err.to_string())?;
        assert_eq!(objective_losses(&base_checks, &edited_checks)?, 1);
        let str_field = |key: &str| base[key].as_str().ok_or("Missing digest".to_owned());
        verify_receipt(
            str_field("policySha256")?,
            str_field("answerSha256")?,
            str_field("receiptSha256")?,
            &base_checks,
            true,
            false,
        )?;
        assert!(
            verify_receipt(
                str_field("policySha256")?,
                str_field("answerSha256")?,
                str_field("receiptSha256")?,
                &edited_checks,
                true,
                false,
            )
            .is_err()
        );
        let mut wrong_answer = replay_request("red");
        wrong_answer["answer"] = json!("blue");
        assert!(super::super::run(wrong_answer).is_err());
        let mut wrong_policy = replay_request("red");
        wrong_policy["policy"]["checks"][0]["condition"]["text"] = json!("green");
        assert!(super::super::run(wrong_policy).is_err());
        let mut duplicate = replay_request("red");
        duplicate["policy"]["checks"][1]["id"] = json!("red");
        assert!(super::super::run(duplicate).is_err());
        Ok(())
    }

    #[test]
    fn exact_json_objective_rejects_duplicate_keys_and_different_values() -> Result<()> {
        let policy = json!({"schemaVersion":1,"taskSha256":"2".repeat(64),
            "checks":[{"id":"exact-object","mandatory":true,
                "condition":{"kind":"exact-json","expected":{"a":"é","b":4}}}]});
        let planned = super::super::run(json!({"operation":"objective-policy","policy":policy}))?;
        for (answer, passed) in [
            (r#"{"b":4,"a":"é"}"#, true),
            (r#"{"b":4,"a":"had been wrong","a":"é"}"#, false),
            (r#"{"b":5,"a":"é"}"#, false),
        ] {
            let result = super::super::run(json!({"operation":"objective-replay","policy":policy,
                "expectedPolicySha256":planned["policySha256"],
                "answer":answer,
                "expectedAnswerSha256":crate::identity::sha256(answer.as_bytes())}))?;
            assert_eq!(result["objectiveEvidence"]["mandatoryChecksPassed"], passed);
        }
        Ok(())
    }
}
