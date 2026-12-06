//! Shared receipt-level checks for W1 and W8 independent dimension reviews.
//! These checks do not authenticate reviewers or replay the answer bytes.

use super::objective_replay::{self, CheckResult};
use super::{BTreeMap, BTreeSet, Result, require_nonempty_token, require_sha256};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
enum ReviewMethod {
    IndependentAgent,
    IndependentHuman,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct DimensionReview {
    review_method: ReviewMethod,
    reviewer_id: String,
    answer_sha256: String,
    rubric_sha256: String,
    decision_sha256: String,
    ratings: BTreeMap<String, Rating>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Rating {
    score: u8,
    reason: String,
    supporting_passage: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct AnswerReview {
    objective_evidence: ObjectiveEvidence,
    dimension_reviews: Vec<DimensionReview>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ObjectiveEvidence {
    policy_sha256: String,
    answer_sha256: String,
    receipt_sha256: String,
    mandatory_checks_passed: bool,
    objective_checks_passed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    check_results: Option<Vec<CheckResult>>,
}

impl AnswerReview {
    pub(super) fn verify_source(
        &self,
        policy: &objective_replay::Policy,
        policy_pin: &str,
        answer: &str,
        answer_pin: &str,
        reviews: &[DimensionReview; 2],
    ) -> Result<()> {
        // Unlike receipt consistency, this step executes every frozen check
        // again on the original answer bytes supplied by independent intake.
        let objective = &self.objective_evidence;
        let checks = objective
            .check_results
            .as_deref()
            .ok_or("Source replay requires every ordered objective check result.")?;
        if objective.policy_sha256 != policy_pin || objective.answer_sha256 != answer_pin {
            return Err(
                "Source replay differs from the reported policy or answer identity.".into(),
            );
        }
        policy.verify_source(policy_pin, answer, answer_pin, checks)?;
        objective_replay::verify_receipt(
            policy_pin,
            answer_pin,
            &objective.receipt_sha256,
            checks,
            objective.mandatory_checks_passed,
            objective.objective_checks_passed,
        )?;
        if self.dimension_reviews.as_slice() != reviews {
            return Err(
                "Dimension reviews differ from their independently pinned source records.".into(),
            );
        }
        Ok(())
    }

    pub(super) fn objective_losses_against(&self, candidate: &Self) -> Result<Option<usize>> {
        let baseline = &self.objective_evidence;
        let candidate = &candidate.objective_evidence;
        match (&baseline.check_results, &candidate.check_results) {
            (Some(base), Some(edited)) => {
                if baseline.policy_sha256 != candidate.policy_sha256 {
                    return Err("Compared objective replays differ in frozen policy.".into());
                }
                objective_replay::objective_losses(base, edited).map(Some)
            }
            (None, None) => Ok(None),
            _ => Err("Compared arms require the same objective replay evidence format.".into()),
        }
    }

    pub(super) fn verify(
        &self,
        policy: &str,
        dimensions: &[String],
        answer: &str,
        rubric: &str,
        objective_checks_passed: Option<bool>,
        mandatory_checks_passed: Option<bool>,
    ) -> Result<Option<BTreeMap<String, u8>>> {
        let objective = &self.objective_evidence;
        require_sha256(&objective.receipt_sha256, "objective receiptSha256")?;
        if objective.policy_sha256 != policy || objective.answer_sha256 != answer {
            return Err(
                "Objective evidence differs from the frozen policy or complete answer.".into(),
            );
        }
        if objective_checks_passed != Some(objective.objective_checks_passed)
            || mandatory_checks_passed
                .is_some_and(|value| value != objective.mandatory_checks_passed)
        {
            return Err("Objective evidence disagrees with the reported verdict.".into());
        }
        if let Some(checks) = &objective.check_results {
            objective_replay::verify_receipt(
                policy,
                answer,
                &objective.receipt_sha256,
                checks,
                objective.mandatory_checks_passed,
                objective.objective_checks_passed,
            )?;
        }
        reviewed_dimensions(&self.dimension_reviews, dimensions, answer, rubric)
    }
}

pub(super) fn reviewed_dimensions(
    reviews: &[DimensionReview],
    dimensions: &[String],
    answer: &str,
    rubric: &str,
) -> Result<Option<BTreeMap<String, u8>>> {
    if reviews.len() != 2 {
        return Err(
            "Expected exactly two independently frozen dimension reviews per complete answer."
                .into(),
        );
    }
    let mut reviewer_ids = BTreeSet::new();
    let mut decisions = BTreeSet::new();
    let expected: BTreeSet<_> = dimensions.iter().collect();
    let mut agreed = None;
    for review in reviews {
        require_nonempty_token(&review.reviewer_id, "reviewerId")?;
        require_sha256(&review.decision_sha256, "review decisionSha256")?;
        if !reviewer_ids.insert(&review.reviewer_id)
            || !decisions.insert(&review.decision_sha256)
            || review.answer_sha256 != answer
            || review.rubric_sha256 != rubric
            || review.ratings.keys().collect::<BTreeSet<_>>() != expected
        {
            return Err(
                "Reviews must be distinct and bind the exact answer, rubric and dimensions.".into(),
            );
        }
        let mut ratings = BTreeMap::new();
        for (dimension, rating) in &review.ratings {
            if rating.score > super::RUBRIC_CEILING
                || rating.reason.trim().is_empty()
                || rating.supporting_passage.trim().is_empty()
            {
                return Err(
                    "Dimension review requires a 0..=4 rating, reason and supporting passage."
                        .into(),
                );
            }
            ratings.insert(dimension.clone(), rating.score);
        }
        if agreed.as_ref().is_some_and(|first| first != &ratings) {
            // Do not settle a disagreement by averaging the candidate's rating.
            return Ok(None);
        }
        agreed = Some(ratings);
    }
    // Historical methods remain readable. The current W1/W8 rubric names
    // two independent agents as its decision method.
    Ok(agreed.filter(|_| {
        reviews
            .iter()
            .all(|review| review.review_method == ReviewMethod::IndependentAgent)
    }))
}
