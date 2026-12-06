//! Independent W1 replay of retained exact answers, policies and review records.
//! Source bindings do not authenticate the producer or reviewers.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Value, json};

use super::assessment::Assessment;
use super::objective_replay::Policy;
use super::review::{AnswerReview, DimensionReview};
use super::{ComparisonFamily, Result, ScoreRequest, require_sha256};

const MAX_MANIFEST_BYTES: u64 = 16 * 1024 * 1024;
const MAX_POLICY_BYTES: u64 = 8 * 1024 * 1024;
const MAX_RUBRIC_BYTES: u64 = 16 * 1024 * 1024;
const MAX_ANSWER_BYTES: u64 = 768 * 1024;
const MAX_REVIEW_BYTES: u64 = 256 * 1024;
const MAX_SOURCE_BYTES: u64 = 512 * 1024 * 1024;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct FilePin {
    pub(super) path: PathBuf,
    pub(super) sha256: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Manifest {
    schema_version: u32,
    plan_sha256: String,
    rubric: FilePin,
    policies: BTreeMap<String, FilePin>,
    captures: BTreeMap<String, CaptureSources>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct CaptureSources {
    answer: FilePin,
    reviews: [FilePin; 2],
}

pub(super) struct ReadBudget(pub(super) u64);

impl FilePin {
    fn read(&self, budget: &mut ReadBudget, limit: u64) -> Result<Vec<u8>> {
        require_sha256(&self.sha256, "source replay file SHA-256")?;
        bonsai_artifacts::validate_external_path(&self.path).map_err(|error| error.to_string())?;
        if !self.path.is_absolute() {
            return Err("W1 source replay requires expanded absolute paths.".into());
        }
        let bytes = crate::bounded_input::read_regular_file(
            &self.path,
            budget.0.min(limit),
            "W1 source replay exceeded its file or aggregate byte limit.",
        )?;
        budget.0 = budget
            .0
            .checked_sub(u64::try_from(bytes.len()).map_err(|error| error.to_string())?)
            .ok_or("W1 source replay exceeded its aggregate byte limit.")?;
        if crate::identity::sha256(&bytes) != self.sha256 {
            return Err("W1 source bytes differ from their independently retained pin.".into());
        }
        Ok(bytes)
    }

    pub(super) fn read_json<T: DeserializeOwned>(
        &self,
        budget: &mut ReadBudget,
        limit: u64,
    ) -> Result<T> {
        let bytes = self.read(budget, limit)?;
        let value = crate::strict_json::decode(crate::bounded_input::strip_utf8_bom(&bytes))
            .map_err(|error| crate::cli::bounded_json_error(&error))?;
        serde_json::from_value(value).map_err(|error| crate::cli::bounded_json_error(&error))
    }
}

struct Replay {
    budget: ReadBudget,
    sources: BTreeMap<String, CaptureSources>,
}

impl Replay {
    fn answer(
        &mut self,
        capture: Option<&str>,
        answer: Option<&str>,
        review: Option<&AnswerReview>,
        policy: &Policy,
        policy_pin: &str,
    ) -> Result<()> {
        let capture = capture.ok_or("W1 source replay requires every capture digest.")?;
        let answer = answer.ok_or("W1 source replay requires every complete answer digest.")?;
        let review = review.ok_or("W1 source replay requires every typed review.")?;
        let sources = self.sources.remove(capture).ok_or(
            "W1 source replay requires one distinct source entry per task/order/arm capture.",
        )?;
        if sources.answer.sha256 != answer || sources.reviews[0].sha256 == sources.reviews[1].sha256
        {
            return Err("W1 source answer or independent review identities disagree.".into());
        }
        let bytes = sources.answer.read(&mut self.budget, MAX_ANSWER_BYTES)?;
        let text = std::str::from_utf8(&bytes).map_err(|_| "W1 source answer must be UTF-8.")?;
        let first: DimensionReview =
            sources.reviews[0].read_json(&mut self.budget, MAX_REVIEW_BYTES)?;
        let second: DimensionReview =
            sources.reviews[1].read_json(&mut self.budget, MAX_REVIEW_BYTES)?;
        review.verify_source(policy, policy_pin, text, answer, &[first, second])
    }
}

pub(super) fn verify(request: &ScoreRequest, family: ComparisonFamily) -> Result<Value> {
    let Some(pin) = &request.source_replay else {
        return Ok(Value::Null);
    };
    let plan = request
        .frozen_plan
        .as_deref()
        .ok_or("W1 source replay requires frozenPlan.")?;
    let assessment: &Assessment = plan
        .w1_assessment
        .as_ref()
        .ok_or("W1 source replay requires the W1 assessment.")?;
    if family != ComparisonFamily::W2WeightEdit {
        return Err("W1 source replay does not apply to the W8 screen.".into());
    }
    if request.expected_observations_sha256.is_none() {
        return Err(
            "W1 source replay requires the independently retained observations pin.".into(),
        );
    }
    let mut budget = ReadBudget(MAX_SOURCE_BYTES);
    let manifest: Manifest = pin.read_json(&mut budget, MAX_MANIFEST_BYTES)?;
    let expected_tasks: BTreeSet<_> = plan.splits.heldout.iter().collect();
    let planned_pairs = expected_tasks
        .len()
        .checked_mul(plan.pair_orderings.len())
        .ok_or("W1 source replay pair count overflows.")?;
    if manifest.schema_version != 1
        || request.plan_sha256.as_ref() != Some(&manifest.plan_sha256)
        || manifest.rubric.sha256 != assessment.source_rubric()?
        || manifest.policies.keys().collect::<BTreeSet<_>>() != expected_tasks
        || request.pairs.len() != planned_pairs
        || Some(manifest.captures.len()) != planned_pairs.checked_mul(3)
    {
        return Err(
            "W1 source manifest differs from the frozen plan, rubric or held-out inventory.".into(),
        );
    }
    if manifest
        .rubric
        .read(&mut budget, MAX_RUBRIC_BYTES)?
        .is_empty()
    {
        return Err("W1 source rubric must not be empty.".into());
    }
    let mut replay = Replay {
        budget,
        sources: manifest.captures,
    };
    // Read and discard one policy and one answer at a time; charge every
    // underlying read even if identical content is intentionally reused.
    let mut verified = 0_usize;
    for pair in &request.pairs {
        let task = pair
            .task_sha256
            .as_deref()
            .ok_or("Missing W1 task identity.")?;
        let policy: Policy = manifest
            .policies
            .get(task)
            .ok_or("Missing W1 source policy.")?
            .read_json(&mut replay.budget, MAX_POLICY_BYTES)?;
        policy.verify_task(task)?;
        let policy_pin = assessment.source_policy(task)?;
        let middle = pair
            .middle_control
            .as_ref()
            .ok_or("Missing W1 edited-dense control.")?;
        if !pair.baseline_complete || !middle.complete || !pair.candidate_complete {
            return Err("W1 source replay requires complete answers in all three arms.".into());
        }
        replay.answer(
            pair.baseline_capture_sha256.as_deref(),
            pair.baseline_answer_sha256.as_deref(),
            pair.baseline_review_evidence.as_ref(),
            &policy,
            policy_pin,
        )?;
        replay.answer(
            Some(&middle.capture_sha256),
            middle.answer_sha256.as_deref(),
            middle.review_evidence.as_ref(),
            &policy,
            policy_pin,
        )?;
        replay.answer(
            pair.candidate_capture_sha256.as_deref(),
            pair.candidate_answer_sha256.as_deref(),
            pair.candidate_review_evidence.as_ref(),
            &policy,
            policy_pin,
        )?;
        verified += 3;
    }
    if !replay.sources.is_empty() {
        return Err("W1 source replay contains surplus capture entries.".into());
    }
    Ok(json!({
        "manifestSha256": pin.sha256,
        "verifiedAnswers": verified,
        "verifiedDimensionReviewRecords": verified * 2,
        "verifiedTaskPolicies": manifest.policies.len(),
        "sourceBytesRead": MAX_SOURCE_BYTES - replay.budget.0,
        "sourceBindingsVerified": true,
        "reviewAuthenticityVerified": false,
        "promotionQualified": false,
    }))
}
