use super::review::AnswerReview;
use super::{
    ArmKind, BTreeMap, BTreeSet, ComparisonFamily, NumericalCheck, NumericalTolerances,
    OrderingMode, PlanRequest, PromptSplits, Result, ScoreRequest, Value, json,
    require_nonempty_token, require_sha256, validate_plan,
};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum PlanOperation {
    Plan,
}

const CATEGORIES: [&str; 5] = [
    "facts",
    "reasoning",
    "instructions",
    "creative-output",
    "intended-adapter-behavior",
];

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Assessment {
    pub(super) sealed_packet_sha256: String,
    pub(super) execution_settings_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) render_pins: Option<super::w1_inventory::RenderPins>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) goal: Option<Goal>,
    // Keep legacy plans replayable but ineligible for the typed review gate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) rubric_sha256: Option<String>,
    pub(super) tasks: BTreeMap<String, Task>,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub(super) enum Goal {
    CreativeExpansion,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Task {
    pub(super) group_id: String,
    pub(super) category: String,
    pub(super) dimensions: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) objective_policy_sha256: Option<String>,
}

impl Assessment {
    pub(super) fn source_rubric(&self) -> Result<&str> {
        self.rubric_sha256
            .as_deref()
            .ok_or_else(|| "Source replay requires the frozen W1 rubric digest.".into())
    }

    pub(super) fn source_policy(&self, task: &str) -> Result<&str> {
        self.tasks
            .get(task)
            .and_then(|task| task.objective_policy_sha256.as_deref())
            .ok_or_else(|| "Source replay requires a frozen objective policy per task.".into())
    }

    pub(super) fn validate(&self, plan: &PlanRequest, family: ComparisonFamily) -> Result<()> {
        if let Some(pins) = &self.render_pins {
            pins.validate(&plan.pins.base_sha256)?;
        }
        if family != ComparisonFamily::W2WeightEdit
            || plan.ordering_mode != OrderingMode::Counterbalanced
        {
            return Err("W1 assessment requires a counterbalanced W2 comparison.".into());
        }
        if plan.arms
            != [
                ArmKind::OriginalDense,
                ArmKind::EditedDense,
                ArmKind::EditedSparse,
            ]
            || plan.graph_identities.len() != 3
            || plan.pins.checker_sha256.is_none()
            || plan.pins.runtime_sha256.is_none()
        {
            return Err("W1 requires canonical original/edited dense/sparse arms, three graph identities, runtimeSha256 and checkerSha256.".into());
        }
        if !plan.numerical_tolerances.is_some_and(|t| {
            t.max_correction_abs_error.is_some() && t.max_logit_abs_error.is_some()
        }) {
            return Err("W1 requires frozen correction and logit max-abs tolerances.".into());
        }
        self.validate_tasks(&plan.splits)
    }

    pub(super) fn validate_tasks(&self, splits: &PromptSplits) -> Result<()> {
        require_sha256(&self.sealed_packet_sha256, "sealedPacketSha256")?;
        require_sha256(&self.execution_settings_sha256, "executionSettingsSha256")?;
        if let Some(digest) = &self.rubric_sha256 {
            require_sha256(digest, "W1 rubricSha256")?;
        }
        let mut groups = BTreeMap::new();
        let mut task_count = 0;
        for (split, ids) in [
            ("fit", &splits.fit),
            ("development", &splits.development),
            ("heldout", &splits.heldout),
        ] {
            let mut per_category: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
            for id in ids {
                let task = self
                    .tasks
                    .get(id)
                    .ok_or("Missing frozen split task in w1Assessment.tasks.")?;
                require_sha256(&task.group_id, "task.groupId")?;
                if let Some(digest) = &task.objective_policy_sha256 {
                    require_sha256(digest, "W1 objectivePolicySha256")?;
                }
                if !CATEGORIES.contains(&task.category.as_str()) || task.dimensions.is_empty() {
                    return Err("Each W1 task requires a W1 category and rated dimensions.".into());
                }
                let mut dimensions = BTreeSet::new();
                for dimension in &task.dimensions {
                    require_nonempty_token(dimension, "task.dimension")?;
                    if !dimensions.insert(dimension) {
                        return Err("Repeated dimension in W1 task.".into());
                    }
                }
                if task.category == "creative-output"
                    && ["prose", "continuity", "task-completion"]
                        .iter()
                        .any(|required| {
                            !task
                                .dimensions
                                .iter()
                                .any(|dimension| dimension == *required)
                        })
                {
                    return Err("W1 creative-output tasks require separate prose, continuity and task-completion dimensions.".into());
                }
                let assignment = (split, task.category.as_str());
                if groups
                    .insert(&task.group_id, assignment)
                    .is_some_and(|prior| prior != assignment)
                {
                    return Err("W1 content group crosses a split or primary category.".into());
                }
                per_category
                    .entry(&task.category)
                    .or_default()
                    .insert(&task.group_id);
                task_count += 1;
            }
            if CATEGORIES
                .iter()
                .any(|c| per_category.get(*c).is_none_or(|g| g.len() < 4))
            {
                return Err(format!(
                    "W1 {split} needs four distinct groups per category."
                ));
            }
            if self.goal.is_some()
                && split == "heldout"
                && per_category["creative-output"].len() != 4
            {
                return Err(
                    "The creative expansion rubric requires four frozen held-out creative groups."
                        .into(),
                );
            }
        }
        if task_count != self.tasks.len() {
            return Err("W1 task inventory contains tasks outside the frozen splits.".into());
        }
        Ok(())
    }
}

fn typed_review_matches(
    assessment: &Assessment,
    task: &Task,
    evidence: Option<&AnswerReview>,
    answer: Option<&str>,
    ratings: &BTreeMap<String, u8>,
    objective: Option<bool>,
    mandatory: Option<bool>,
) -> Result<bool> {
    let (Some(rubric), Some(policy), Some(evidence), Some(answer)) = (
        &assessment.rubric_sha256,
        &task.objective_policy_sha256,
        evidence,
        answer,
    ) else {
        return Ok(false);
    };
    let agreed = evidence.verify(
        policy,
        &task.dimensions,
        answer,
        rubric,
        objective,
        mandatory,
    )?;
    // Keep the historical scalar summaries readable while refusing to score
    // any result that disagrees with its exact frozen reviewers' decisions.
    match agreed {
        Some(agreed) if &agreed == ratings => Ok(true),
        Some(_) => Err("W1 review evidence disagrees with reported dimension ratings.".into()),
        None => Ok(false),
    }
}

fn within_frozen_tolerances(check: NumericalCheck, tolerances: NumericalTolerances) -> bool {
    let maximum = |observed: Option<f64>, limit: Option<f64>| {
        limit.is_none_or(|limit| observed.is_some_and(|value| value <= limit))
    };
    let minimum = |observed: Option<f64>, limit: Option<f64>| {
        limit.is_none_or(|limit| observed.is_some_and(|value| value >= limit))
    };
    maximum(
        check.max_correction_abs_error,
        tolerances.max_correction_abs_error,
    ) && maximum(check.max_logit_abs_error, tolerances.max_logit_abs_error)
        && minimum(
            check.min_correction_cosine,
            tolerances.min_correction_cosine,
        )
        && minimum(check.min_logit_cosine, tolerances.min_logit_cosine)
}

pub(super) fn check_score(
    request: &ScoreRequest,
    family: ComparisonFamily,
    reasons: &mut Vec<String>,
) -> Result<Value> {
    if family == ComparisonFamily::W8OmittedFfn {
        reasons.push("W8 requires separate three-way latency, 512 MiB serving memory, independent capability improvement and equal-resource assessments.".into());
        return Ok(Value::Null);
    }
    let Some(plan) = request.frozen_plan.as_deref() else {
        reasons.push("W1 requires its original frozenPlan and held-out task inventory.".into());
        return Ok(Value::Null);
    };
    let validated = validate_plan(plan)?;
    if validated.family != family || request.plan_sha256.as_ref() != Some(&validated.plan_sha256) {
        return Err("W1 score differs from the supplied frozen plan identity.".into());
    }
    let Some(assessment) = &plan.w1_assessment else {
        reasons.push("The frozen plan lacks its sealed W1 assessment.".into());
        return Ok(Value::Null);
    };
    let tolerances = plan
        .numerical_tolerances
        .ok_or("Missing frozen tolerances.")?;
    if request
        .numerical_tolerances
        .is_some_and(|t| t != tolerances)
    {
        return Err("Score numericalTolerances differ from the frozen plan.".into());
    }
    if request.infrastructure_valid != Some(true) {
        reasons.push("W1 requires an affirmative infrastructure verdict.".into());
    }
    for arm in &request.arms {
        if arm.graph_identity.as_ref() != plan.graph_identities.get(arm.arm.as_str()) {
            reasons.push(format!(
                "Arm '{}' differs from its frozen graph identity.",
                arm.arm.as_str()
            ));
        }
        if arm.arm != ArmKind::OriginalDense
            && !arm
                .numerical_check
                .is_some_and(|c| within_frozen_tolerances(c, tolerances))
        {
            reasons.push(format!(
                "Arm '{}' lacks passing measured parity under the frozen tolerances.",
                arm.arm.as_str()
            ));
        }
    }
    // Use the predeclared task/order multiplicities, including repeats.
    let mut remaining = BTreeMap::new();
    let mut coverage: BTreeMap<&str, [usize; 6]> = BTreeMap::new();
    let mut expected_order = Vec::new();
    let mut seen_captures = BTreeSet::new();
    for task_id in &plan.splits.heldout {
        let task = &assessment.tasks[task_id];
        coverage.entry(&task.category).or_default()[0] += plan.pair_orderings.len();
        for order in &plan.pair_orderings {
            expected_order.push((task_id.as_str(), order.as_str()));
            *remaining
                .entry((task_id.as_str(), order.as_str()))
                .or_insert(0_usize) += 1;
        }
    }
    let mut expected_order = expected_order.into_iter();
    for pair in &request.pairs {
        let task_id = pair
            .task_sha256
            .as_deref()
            .ok_or("W1 observation missing taskSha256.")?;
        let count = remaining
            .get_mut(&(task_id, pair.ordering.as_str()))
            .ok_or("W1 observation outside its frozen held-out task/order.")?;
        *count = count
            .checked_sub(1)
            .ok_or("Duplicate W1 observation beyond its planned repeat count.")?;
        if !expected_order.any(|entry| entry == (task_id, pair.ordering.as_str())) {
            return Err(
                "W1 observations do not follow the frozen held-out task/order sequence.".into(),
            );
        }
        let task = &assessment.tasks[task_id];
        if pair.category != task.category
            || pair.group_id != task.group_id
            || (pair.baseline_arm, pair.candidate_arm)
                != (ArmKind::OriginalDense, ArmKind::EditedSparse)
        {
            return Err(
                "W1 observation differs from its frozen task, group, category or end-to-end arm."
                    .into(),
            );
        }
        let row = coverage
            .get_mut(pair.category.as_str())
            .ok_or("Missing W1 category.")?;
        row[1] += usize::from(pair.baseline_complete);
        row[2] += usize::from(pair.candidate_complete);
        let capture_digests = [
            pair.baseline_capture_sha256.as_deref(),
            pair.candidate_capture_sha256.as_deref(),
            pair.middle_control
                .as_ref()
                .map(|middle| middle.capture_sha256.as_str()),
        ];
        for digest in capture_digests {
            if let Some(digest) = digest {
                require_sha256(digest, "W1 captureSha256")?;
                if !seen_captures.insert(digest) {
                    return Err(
                        "W1 capture digest reused across distinct task/order/arm invocations."
                            .into(),
                    );
                }
            } else {
                reasons.push(format!(
                    "Pair '{}' lacks an exact arm capture digest.",
                    pair.pair_id
                ));
            }
        }
        let mut middle_reviewed = pair.middle_control.as_ref().is_some_and(|middle| {
            row[4] += usize::from(middle.complete);
            middle.complete
                && middle
                    .answer_sha256
                    .as_deref()
                    .is_some_and(|d| super::is_lower_hex(d, 64))
                && middle
                    .review_sha256
                    .as_deref()
                    .is_some_and(|d| super::is_lower_hex(d, 64))
                && middle.mandatory_checks_passed.is_some()
                && middle.objective_checks_passed.is_some()
                && middle.ratings.keys().collect::<BTreeSet<_>>()
                    == task.dimensions.iter().collect()
        });
        if middle_reviewed && let Some(middle) = &pair.middle_control {
            middle_reviewed = typed_review_matches(
                assessment,
                task,
                middle.review_evidence.as_ref(),
                middle.answer_sha256.as_deref(),
                &middle.ratings,
                middle.objective_checks_passed,
                middle.mandatory_checks_passed,
            )?;
        }
        if middle_reviewed {
            row[5] += 1;
        } else {
            reasons.push(format!(
                "Pair '{}' lacks a complete typed independently reviewed edited-dense control or reviewers disagree.",
                pair.pair_id
            ));
        }
        let dimensions: BTreeSet<_> = pair.rubric_ratings.iter().map(|r| &r.dimension).collect();
        let mut reviewed = dimensions == task.dimensions.iter().collect()
            && pair.mandatory_checks_passed.is_some()
            && pair.objective_baseline_passed.is_some()
            && pair.objective_candidate_passed.is_some()
            && [
                &pair.review_sha256,
                &pair.baseline_answer_sha256,
                &pair.candidate_answer_sha256,
            ]
            .iter()
            .all(|digest| {
                digest
                    .as_deref()
                    .is_some_and(|d| super::is_lower_hex(d, 64))
            });
        if reviewed {
            let baseline_ratings = pair
                .rubric_ratings
                .iter()
                .map(|rating| (rating.dimension.clone(), rating.baseline_score))
                .collect();
            let candidate_ratings = pair
                .rubric_ratings
                .iter()
                .map(|rating| (rating.dimension.clone(), rating.candidate_score))
                .collect();
            reviewed = typed_review_matches(
                assessment,
                task,
                pair.baseline_review_evidence.as_ref(),
                pair.baseline_answer_sha256.as_deref(),
                &baseline_ratings,
                pair.objective_baseline_passed,
                None,
            )? && typed_review_matches(
                assessment,
                task,
                pair.candidate_review_evidence.as_ref(),
                pair.candidate_answer_sha256.as_deref(),
                &candidate_ratings,
                pair.objective_candidate_passed,
                pair.mandatory_checks_passed,
            )?;
        }
        if !reviewed {
            reasons.push(format!("Pair '{}' lacks its complete typed answer/review identities, objective checks or frozen ratings, or reviewers disagree.", pair.pair_id));
        }
        if pair.baseline_complete && pair.candidate_complete && reviewed {
            row[3] += 1;
        }
        if pair.baseline_peak_private_bytes.unwrap_or(0) == 0
            || pair.candidate_peak_private_bytes.unwrap_or(0) == 0
        {
            reasons.push(format!(
                "Pair '{}' lacks its own sampled process private-byte peaks.",
                pair.pair_id
            ));
        }
    }
    if remaining.values().any(|&count| count != 0) {
        reasons.push("Missing observations from frozen W1 held-out task/order denominator.".into());
    }
    Ok(coverage
        .into_iter()
        .map(
            |(
                category,
                [
                    planned,
                    baseline_complete,
                    candidate_complete,
                    scored,
                    middle_complete,
                    middle_reviewed,
                ],
            )| {
                (
                    category.to_owned(),
                    json!({"planned":planned, "baselineComplete":baseline_complete,
            "candidateComplete":candidate_complete,"scored":scored,"missingScores":planned-scored,
            "editedDenseComplete":middle_complete,"editedDenseReviewed":middle_reviewed}),
                )
            },
        )
        .collect::<serde_json::Map<_, _>>()
        .into())
}
