//! W8.4 offline screening of normal and equal-resource complete answers.
use super::{
    AcStatus, AggregatePower, ArmKind, CATEGORY_MAX_LATENCY_RATIO, ComparisonFamily,
    MAX_CATEGORY_MEAN_PAIRED_LOSS, MAX_PAIRED_LOSS_CAP, OrderingMode, PlanRequest, PowerSnapshot,
    RUBRIC_FLOOR, count_as_f64, median_f64, median_i128, require_nonempty_token, require_sha256,
    schedule_for_ordering, validate_plan, validate_power_snapshot,
};
use crate::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

const CATEGORIES: [&str; 5] = [
    "facts",
    "reasoning",
    "instructions",
    "creative-output",
    "intended-adapter-behavior",
];
const MIN_SAVINGS: u64 = 512 * 1024 * 1024;

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Task {
    category: String,
    group_sha256: String,
    equal_time_limit_ms: u64,
    equal_private_limit_bytes: u64,
    // Optional only to keep historical plan identities replayable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    dimensions: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    objective_policy_sha256: Option<String>,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Assessment {
    sealed_packet_sha256: String,
    rubric_sha256: String,
    normal_effort_sha256: String,
    original_equal_effort_sha256: String,
    compensated_equal_effort_sha256: String,
    tasks: BTreeMap<String, Task>,
}

impl Assessment {
    pub(super) fn validate(&self, plan: &PlanRequest, family: ComparisonFamily) -> Result<()> {
        if family != ComparisonFamily::W8OmittedFfn
            || plan.ordering_mode != OrderingMode::Counterbalanced
            || plan.arms != [ArmKind::Original, ArmKind::Omitted, ArmKind::Compensated]
            || plan
                .graph_identities
                .values()
                .collect::<BTreeSet<_>>()
                .len()
                != 3
            || plan.pins.checker_sha256.is_none()
            || plan.pins.runtime_sha256.is_none()
        {
            return Err("W8 assessment requires counterbalanced original/omitted/compensated arms, distinct graph identities and runtime/checker pins.".into());
        }
        for digest in [
            &self.sealed_packet_sha256,
            &self.rubric_sha256,
            &self.normal_effort_sha256,
            &self.original_equal_effort_sha256,
            &self.compensated_equal_effort_sha256,
        ] {
            require_sha256(digest, "W8 rubric or effort policy")?;
        }
        let mut groups = BTreeMap::new();
        let mut count = 0;
        for (split, ids) in [
            ("fit", &plan.splits.fit),
            ("development", &plan.splits.development),
            ("heldout", &plan.splits.heldout),
        ] {
            let mut per_category: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
            for id in ids {
                let task = self.tasks.get(id).ok_or("Missing frozen W8 split task.")?;
                require_sha256(&task.group_sha256, "groupSha256")?;
                let assignment = (split, task.category.as_str());
                if !CATEGORIES.contains(&task.category.as_str())
                    || groups
                        .insert(&task.group_sha256, assignment)
                        .is_some_and(|prior| prior != assignment)
                    || task.equal_time_limit_ms == 0
                    || task.equal_private_limit_bytes == 0
                {
                    return Err("W8 task groups must be disjoint across splits/categories, with positive shared ceilings.".into());
                }
                if let Some(dimensions) = &task.dimensions {
                    let unique: BTreeSet<_> = dimensions.iter().map(String::as_str).collect();
                    if unique.is_empty() || unique.len() != dimensions.len() {
                        return Err("W8 task dimensions must be nonempty and distinct.".into());
                    }
                    for dimension in dimensions {
                        require_nonempty_token(dimension, "W8 task dimension")?;
                    }
                    if task.category == "creative-output"
                        && !["prose", "continuity", "task-completion"]
                            .iter()
                            .all(|dimension| unique.contains(dimension))
                    {
                        return Err("W8 creative tasks require separate prose, continuity and task-completion dimensions.".into());
                    }
                }
                if let Some(digest) = &task.objective_policy_sha256 {
                    require_sha256(digest, "W8 objectivePolicySha256")?;
                }
                per_category
                    .entry(&task.category)
                    .or_default()
                    .insert(&task.group_sha256);
                count += 1;
            }
            if CATEGORIES
                .iter()
                .any(|c| per_category.get(*c).is_none_or(|g| g.len() < 4))
            {
                return Err(format!(
                    "W8 {split} needs four distinct groups per category."
                ));
            }
        }
        if count != self.tasks.len() {
            return Err("W8 task inventory contains tasks outside frozen splits.".into());
        }
        Ok(())
    }
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Run {
    arm: ArmKind,
    graph_identity: String,
    effort_sha256: String,
    capture_sha256: String,
    answer_sha256: Option<String>,
    review_sha256: Option<String>,
    rubric_sha256: String,
    // Each capture accounts for all attempts and verification through the terminal outcome.
    total_ms: u64,
    serving_private_bytes: u64,
    complete: bool,
    score: Option<u8>,
    mandatory_checks_passed: Option<bool>,
    objective_checks_passed: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    objective_evidence: Option<ObjectiveEvidence>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    dimension_reviews: Option<Vec<DimensionReview>>,
    power: AggregatePower,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ObjectiveEvidence {
    policy_sha256: String,
    answer_sha256: String,
    receipt_sha256: String,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
enum ReviewMethod {
    IndependentAgent,
    IndependentHuman,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct DimensionReview {
    review_method: ReviewMethod,
    reviewer_id: String,
    answer_sha256: String,
    rubric_sha256: String,
    decision_sha256: String,
    ratings: BTreeMap<String, Rating>,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Rating {
    score: u8,
    reason: String,
    supporting_passage: String,
}

// These are receipt-consistency checks, not reviewer authentication or an
// independent replay of the source answer bytes.
fn reviewed_dimensions(task: &Task, run: &Run) -> Result<Option<BTreeMap<String, u8>>> {
    let (Some(dimensions), Some(policy), Some(objective), Some(reviews), Some(answer)) = (
        &task.dimensions,
        &task.objective_policy_sha256,
        &run.objective_evidence,
        &run.dimension_reviews,
        &run.answer_sha256,
    ) else {
        return Ok(None);
    };
    require_sha256(&objective.receipt_sha256, "W8 objective receiptSha256")?;
    if &objective.policy_sha256 != policy || &objective.answer_sha256 != answer {
        return Err(
            "W8 objective evidence differs from the frozen policy or complete answer.".into(),
        );
    }
    if reviews.len() != 2 {
        return Err(
            "W8 requires exactly two independently frozen dimension reviews per complete answer."
                .into(),
        );
    }
    let mut reviewer_ids = BTreeSet::new();
    let mut decisions = BTreeSet::new();
    let expected: BTreeSet<_> = dimensions.iter().collect();
    let mut agreed = None;
    for review in reviews {
        require_nonempty_token(&review.reviewer_id, "W8 reviewerId")?;
        require_sha256(&review.decision_sha256, "W8 review decisionSha256")?;
        if !reviewer_ids.insert(&review.reviewer_id)
            || !decisions.insert(&review.decision_sha256)
            || &review.answer_sha256 != answer
            || review.rubric_sha256 != run.rubric_sha256
            || review.ratings.keys().collect::<BTreeSet<_>>() != expected
        {
            return Err(
                "W8 reviews must be distinct and bind the exact answer, rubric and dimensions."
                    .into(),
            );
        }
        let mut ratings = BTreeMap::new();
        for (dimension, rating) in &review.ratings {
            if rating.score > 4
                || rating.reason.trim().is_empty()
                || rating.supporting_passage.trim().is_empty()
            {
                return Err(
                    "W8 dimension review requires a 0..=4 rating, reason and supporting passage."
                        .into(),
                );
            }
            ratings.insert(dimension.clone(), rating.score);
        }
        if agreed.as_ref().is_some_and(|first| first != &ratings) {
            // A disagreement leaves the new review gate pending, rather than
            // resolving it in the candidate's favor using a scalar average.
            return Ok(None);
        }
        agreed = Some(ratings);
    }
    Ok(agreed)
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Block {
    ordering: String,
    normal: Vec<Run>,
    equal_resource: Vec<Run>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Screen {
    frozen_plan: Box<PlanRequest>,
    plan_sha256: String,
    #[serde(default)]
    expected_observations_sha256: Option<String>,
    aggregate_power: AggregatePower,
    infrastructure_valid: Option<bool>,
    observations: BTreeMap<String, Vec<Block>>,
}

struct Power {
    ac: AcStatus,
    saver: Option<bool>,
    matched: bool,
}

impl Power {
    fn observe(&mut self, snap: PowerSnapshot) -> Result<()> {
        validate_power_snapshot(&snap, "W8 power")?;
        self.matched &= snap.ac_status != AcStatus::Unknown && snap.ac_status == self.ac;
        if let Some(saver) = snap.battery_saver {
            self.matched &= self.saver.is_none_or(|previous| previous == saver);
            self.saver = Some(saver);
        }
        Ok(())
    }
}

pub(super) fn score(screen: Screen) -> Result<Value> {
    let plan = &screen.frozen_plan;
    let validated = validate_plan(plan)?;
    let assessment = plan
        .w8_assessment
        .as_ref()
        .ok_or("Missing frozen w8Assessment.")?;
    if validated.plan_sha256 != screen.plan_sha256
        || screen.observations.keys().collect::<BTreeSet<_>>()
            != plan.splits.heldout.iter().collect()
    {
        return Err("W8 observations differ from the frozen plan or held-out denominator.".into());
    }
    let mut power = Power {
        ac: screen.aggregate_power.before.ac_status,
        saver: None,
        matched: true,
    };
    power.observe(screen.aggregate_power.before)?;
    power.observe(screen.aggregate_power.after)?;
    let mut seen = BTreeSet::new();
    let mut by_order: BTreeMap<&str, (Vec<f64>, Vec<i128>)> = BTreeMap::new();
    let mut stage_resources: BTreeMap<(&str, &str), (Vec<f64>, Vec<i128>)> = BTreeMap::new();
    let mut by_category: BTreeMap<&str, [i64; 5]> = BTreeMap::new();
    let mut coverage: BTreeMap<&str, [[usize; 3]; 5]> = BTreeMap::new();
    let mut group_points: BTreeMap<(&str, &str), ([i64; 5], usize)> = BTreeMap::new();
    let mut dimension_groups: BTreeMap<(&str, &str, &str), ([i64; 5], usize)> = BTreeMap::new();
    let mut reviewed_groups: BTreeMap<(&str, &str), ([f64; 5], usize)> = BTreeMap::new();
    let mut missing_review_evidence = Vec::new();
    let mut category_order_ratios: BTreeMap<(&str, &str), Vec<f64>> = BTreeMap::new();
    let mut quality_failures = Vec::new();
    let mut normal_quality_pass = true;
    let mut equal_quality_pass = true;
    let mut failures = Vec::new();
    let evidence = serde_json::to_vec(&(
        &screen.plan_sha256,
        &screen.aggregate_power,
        screen.infrastructure_valid,
        &screen.observations,
    ))
    .map_err(|e| e.to_string())?;
    let observations_sha256 =
        super::hash_domain_bytes(b"bonsai-w8-reviewed-observations-v2\0", &evidence)?;
    if let Some(expected) = &screen.expected_observations_sha256 {
        require_sha256(expected, "expectedObservationsSha256")?;
        if expected != &observations_sha256 {
            return Err("W8 observations differ from their independently retained digest.".into());
        }
    }
    for (id, blocks) in &screen.observations {
        let task = &assessment.tasks[id];
        if blocks.len() != plan.pair_orderings.len() {
            return Err("Missing or extra repetitions for a W8 task.".into());
        }
        for (repeat, block) in blocks.iter().enumerate() {
            let order = &plan.pair_orderings[repeat];
            let normal = schedule_for_ordering(&plan.arms, order)?;
            let equal: Vec<_> = normal
                .iter()
                .copied()
                .filter(|&a| a != ArmKind::Omitted)
                .collect();
            if &block.ordering != order
                || block.normal.iter().map(|r| r.arm).ne(normal)
                || block.equal_resource.iter().map(|r| r.arm).ne(equal)
            {
                return Err("W8 observations do not follow their frozen normal and equal-resource arm order.".into());
            }
            let points = by_category.entry(&task.category).or_default();
            let coverage_row = coverage.entry(&task.category).or_default();
            let group = group_points
                .entry((&task.category, &task.group_sha256))
                .or_default();
            group.1 += 1;
            let mut block_dimensions: [Option<BTreeMap<String, u8>>; 5] =
                std::array::from_fn(|_| None);
            let reviewed_group = reviewed_groups
                .entry((&task.category, &task.group_sha256))
                .or_default();
            reviewed_group.1 += 1;
            let mut objective = [None; 5];
            let mut mandatory = [None; 5];
            for (equal_effort, runs) in [(false, &block.normal), (true, &block.equal_resource)] {
                for run in runs {
                    let (slot, effort) = match (equal_effort, run.arm) {
                        (false, ArmKind::Original) => (0, &assessment.normal_effort_sha256),
                        (false, ArmKind::Omitted) => (1, &assessment.normal_effort_sha256),
                        (false, ArmKind::Compensated) => (2, &assessment.normal_effort_sha256),
                        (true, ArmKind::Original) => (3, &assessment.original_equal_effort_sha256),
                        (true, ArmKind::Compensated) => {
                            (4, &assessment.compensated_equal_effort_sha256)
                        }
                        _ => return Err("Invalid W8 arm.".into()),
                    };
                    coverage_row[slot][0] += 1;
                    require_sha256(&run.capture_sha256, "captureSha256")?;
                    if !seen.insert(&run.capture_sha256)
                        || plan.graph_identities.get(run.arm.as_str()) != Some(&run.graph_identity)
                        || &run.effort_sha256 != effort
                        || run.rubric_sha256 != assessment.rubric_sha256
                        || run.serving_private_bytes == 0
                        || run.total_ms == 0
                    {
                        return Err("W8 capture, graph, effort, rubric or resource observation differs from the plan or is invalid.".into());
                    }
                    power.observe(run.power.before)?;
                    power.observe(run.power.after)?;
                    let over_budget = equal_effort
                        && (run.total_ms > task.equal_time_limit_ms
                            || run.serving_private_bytes > task.equal_private_limit_bytes);
                    if run.complete {
                        coverage_row[slot][1] += 1;
                        require_sha256(
                            run.answer_sha256
                                .as_deref()
                                .ok_or("Missing complete W8 answer digest.")?,
                            "answerSha256",
                        )?;
                        require_sha256(
                            run.review_sha256
                                .as_deref()
                                .ok_or("Missing independent W8 review digest.")?,
                            "reviewSha256",
                        )?;
                        if run.score.is_some_and(|score| score > 4) {
                            return Err("Expected historical W8 scalar score in 0..=4.".into());
                        }
                        let ratings = reviewed_dimensions(task, run)?;
                        if ratings.is_none() {
                            missing_review_evidence.push(json!({"taskSha256":id,
                                "repeat":repeat,"arm":run.arm,"equalResource":equal_effort,
                                "reason":"missing typed objective/reviewer provenance or unresolved dimension disagreement"}));
                        } else if run.mandatory_checks_passed.is_none()
                            || run.objective_checks_passed.is_none()
                        {
                            missing_review_evidence.push(json!({"taskSha256":id,
                                "repeat":repeat,"arm":run.arm,"equalResource":equal_effort,
                                "reason":"missing mandatory or objective verdict"}));
                        } else {
                            coverage_row[slot][2] += 1;
                        }
                        // The minimum dimension is a conservative scalar summary,
                        // retained for report readers; it is not the quality gate.
                        let score = ratings
                            .as_ref()
                            .and_then(|ratings| ratings.values().min().copied())
                            .or(run.score)
                            .filter(|&s| s <= 4);
                        if let Some(score) = score {
                            points[slot] += i64::from(score);
                            group.0[slot] += i64::from(score);
                        }
                        if let Some(ratings) = &ratings {
                            let sum = ratings.values().map(|&score| f64::from(score)).sum::<f64>();
                            reviewed_group.0[slot] += sum / count_as_f64(ratings.len())?;
                        }
                        block_dimensions[slot] = ratings;
                        objective[slot] = run.objective_checks_passed;
                        mandatory[slot] = run.mandatory_checks_passed;
                    }
                    if !run.complete || over_budget {
                        failures.push(json!({"taskSha256":id,"repeat":repeat,"arm":run.arm,"equalResource":equal_effort,
                            "complete":run.complete,"budgetExceeded":over_budget,"captureSha256":run.capture_sha256}));
                    }
                }
            }
            // Do not let improvement elsewhere conceal an individual regression.
            // A scalar-only historical record is still reportable, but cannot
            // satisfy the current independent per-dimension gate.
            for (candidate, reference) in [(2, 0), (2, 1), (4, 3), (4, 2)] {
                let passing = block_dimensions[candidate]
                    .as_ref()
                    .zip(block_dimensions[reference].as_ref())
                    .is_some_and(|(c, r)| {
                        c.iter().all(|(dimension, &rating)| {
                            rating >= RUBRIC_FLOOR
                                && r.get(dimension).is_some_and(|&baseline| {
                                    i32::from(baseline) - i32::from(rating) <= MAX_PAIRED_LOSS_CAP
                                })
                        })
                    })
                    && mandatory[candidate] == Some(true)
                    && mandatory[reference].is_some()
                    && objective[candidate].is_some()
                    && objective[reference].is_some()
                    && !(objective[reference] == Some(true) && objective[candidate] != Some(true));
                if !passing {
                    if candidate == 4 {
                        equal_quality_pass = false;
                    } else {
                        normal_quality_pass = false;
                    }
                    quality_failures.push(json!({"taskSha256":id,"repeat":repeat,"equalResource":candidate == 4,
                        "reference":match reference {1=>"omitted",2=>"compensated-normal",_=>"original"},
                        "reason":"missing review/objective evidence, required check failure or paired score regression"}));
                }
            }
            if let Some(dimensions) = &task.dimensions {
                for dimension in dimensions {
                    let row = dimension_groups
                        .entry((&task.category, &task.group_sha256, dimension))
                        .or_default();
                    row.1 += 1;
                    for (slot, ratings) in block_dimensions.iter().enumerate() {
                        if let Some(score) = ratings.as_ref().and_then(|r| r.get(dimension)) {
                            row.0[slot] += i64::from(*score);
                        }
                    }
                }
            }
            let original = block
                .normal
                .iter()
                .find(|r| r.arm == ArmKind::Original)
                .ok_or("Missing original.")?;
            let candidate = block
                .normal
                .iter()
                .find(|r| r.arm == ArmKind::Compensated)
                .ok_or("Missing compensated.")?;
            let omitted = block
                .normal
                .iter()
                .find(|r| r.arm == ArmKind::Omitted)
                .ok_or("Missing omitted.")?;
            for (stage, baseline, next) in [
                ("omission", original, omitted),
                ("compensation", omitted, candidate),
            ] {
                let entry = stage_resources.entry((order, stage)).or_default();
                entry.0.push(
                    super::i128_to_f64(i128::from(next.total_ms))
                        / super::i128_to_f64(i128::from(baseline.total_ms)),
                );
                entry.1.push(
                    i128::from(baseline.serving_private_bytes)
                        - i128::from(next.serving_private_bytes),
                );
            }
            let (ratios, savings) = by_order.entry(order).or_default();
            let ratio = super::i128_to_f64(i128::from(candidate.total_ms))
                / super::i128_to_f64(i128::from(original.total_ms));
            ratios.push(ratio);
            category_order_ratios
                .entry((&task.category, order))
                .or_default()
                .push(ratio);
            savings.push(
                i128::from(original.serving_private_bytes)
                    - i128::from(candidate.serving_private_bytes),
            );
        }
    }
    let mut resources_pass = true;
    let orders: BTreeMap<_,_> = by_order.into_iter().map(|(order,(ratios,savings))| {
        let ratio = median_f64(&ratios);
        let saved = median_i128(&savings);
        resources_pass &= ratio.is_some_and(|r| r <= 0.90) && saved.is_some_and(|s| s >= super::i128_to_f64(i128::from(MIN_SAVINGS)));
        (order,json!({"pairedUses": ratios.len(), "medianLatencyRatio":ratio, "medianServingPrivateBytesSaved":saved}))
    }).collect();
    let mut stages_by_order = BTreeMap::new();
    for ((order, stage), (ratios, savings)) in stage_resources {
        stages_by_order
            .entry(order)
            .or_insert_with(BTreeMap::new)
            .insert(
                stage,
                json!({"pairedUses":ratios.len(),"medianLatencyRatio":median_f64(&ratios),
                "medianServingPrivateBytesSaved":median_i128(&savings)}),
            );
    }
    let mut category_resources = BTreeMap::new();
    let mut category_cap_passed = true;
    for ((category, order), ratios) in category_order_ratios {
        let med = median_f64(&ratios);
        let pass = med.is_some_and(|r| r <= CATEGORY_MAX_LATENCY_RATIO);
        category_cap_passed &= pass;
        category_resources
            .entry(category)
            .or_insert_with(BTreeMap::new)
            .insert(order, json!({"medianLatencyRatio":med,"withinCap":pass}));
    }
    resources_pass &= category_cap_passed;

    // Average variants and repetitions within each content group first.
    let mut category_groups: BTreeMap<&str, ([f64; 5], usize)> = BTreeMap::new();
    for ((category, _), (scores, count)) in group_points {
        let divisor = count_as_f64(count)?;
        let entry = category_groups.entry(category).or_default();
        for (sum, score) in entry.0.iter_mut().zip(scores) {
            *sum += super::i128_to_f64(i128::from(score)) / divisor;
        }
        entry.1 += 1;
    }
    let mut means = BTreeMap::new();
    for (category, (sums, count)) in category_groups {
        let divisor = count_as_f64(count)?;
        means.insert(category, sums.map(|s| s / divisor));
    }
    // Equal weight to each content group within each category AND dimension.
    let mut dimension_sums: BTreeMap<(&str, &str), ([f64; 5], usize)> = BTreeMap::new();
    for ((category, _, dimension), (scores, count)) in dimension_groups {
        let divisor = count_as_f64(count)?;
        let entry = dimension_sums.entry((category, dimension)).or_default();
        for (sum, score) in entry.0.iter_mut().zip(scores) {
            *sum += super::i128_to_f64(i128::from(score)) / divisor;
        }
        entry.1 += 1;
    }
    let mut dimension_means: BTreeMap<&str, BTreeMap<&str, [f64; 5]>> = BTreeMap::new();
    for ((category, dimension), (sums, count)) in dimension_sums {
        let divisor = count_as_f64(count)?;
        dimension_means
            .entry(category)
            .or_default()
            .insert(dimension, sums.map(|sum| sum / divisor));
    }
    let mut reviewed_sums: BTreeMap<&str, ([f64; 5], usize)> = BTreeMap::new();
    for ((category, _), (scores, count)) in reviewed_groups {
        let divisor = count_as_f64(count)?;
        let entry = reviewed_sums.entry(category).or_default();
        for (sum, score) in entry.0.iter_mut().zip(scores) {
            *sum += score / divisor;
        }
        entry.1 += 1;
    }
    let mut reviewed_means = BTreeMap::new();
    for (category, (sums, count)) in reviewed_sums {
        let divisor = count_as_f64(count)?;
        reviewed_means.insert(category, sums.map(|sum| sum / divisor));
    }
    let quality_nonregression = |candidate: usize, reference: usize| {
        !dimension_means.is_empty()
            && reviewed_means
                .values()
                .all(|p| p[candidate] >= p[reference])
            && dimension_means
                .values()
                .flat_map(BTreeMap::values)
                .all(|p| p[reference] - p[candidate] <= MAX_CATEGORY_MEAN_PAIRED_LOSS)
    };
    let quality_gain = |candidate: usize, reference: usize| {
        quality_nonregression(candidate, reference)
            && reviewed_means.values().any(|p| p[candidate] > p[reference])
    };
    let quality_pass = normal_quality_pass && quality_gain(2, 0);
    let compensation_preserved_omitted = quality_nonregression(2, 1);
    let equal_pass = equal_quality_pass && quality_gain(4, 3) && quality_gain(4, 2);
    let decision = if screen.infrastructure_valid != Some(true) {
        "ineligible-infrastructure"
    } else if !power.matched {
        "ineligible-power"
    } else if !resources_pass || !failures.is_empty() {
        "no-go"
    } else if !missing_review_evidence.is_empty() {
        "pending-review-evidence"
    } else if failures.is_empty()
        && resources_pass
        && quality_pass
        && compensation_preserved_omitted
        && equal_pass
    {
        "passed-screen"
    } else {
        "no-go"
    };
    Ok(
        json!({"operation":"w8-screen","planSha256":screen.plan_sha256,"decision":decision,
        "observationsSha256":observations_sha256,
        "observationsPinMatched":screen.expected_observations_sha256.is_some(),
        "powerMatched":power.matched,"infrastructureValid":screen.infrastructure_valid,"normalResourceThresholdsMet":resources_pass,
        "categoryLatencyCapPassed":category_cap_passed,"byCategoryAndOrdering":category_resources,
        "normalReviewedGain":quality_pass, "compensationPreservedOmitted":compensation_preserved_omitted,
        "compensationImprovedOmitted":quality_gain(2,1), "equalResourceReviewedGain":equal_pass, "byOrdering": orders,
        "normalStageResourcesByOrdering":stages_by_order,
        "coverageColumns":["planned","complete","reviewed"],"coverageByCategory":coverage,
        "scoreTotalOrder":["original","omitted","compensated","original-equal","compensated-equal"],
        "scoreTotalsByCategory":by_category,"groupMeanScoresByCategory":means,
        "reviewedGroupMeanScoresByCategory":reviewed_means,
        "groupMeanScoresByCategoryAndDimension":dimension_means,
        "missingReviewEvidence":missing_review_evidence,"reviewAuthenticityVerified":false,
        "qualityFailures":quality_failures,
        "incompleteOrOverBudget":failures,"promotionQualified":false}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weight_edit_eval::run;

    #[test]
    fn w8_screen_separates_absolute_and_equal_resource_outcomes() -> Result<()> {
        let sha = |s: &str| crate::identity::sha256(s.as_bytes());
        let power = json!({"before":{"acStatus":"connected"},"after":{"acStatus":"connected"}});
        let mut plan = json!({
            "operation":"plan", "schemaVersion":1, "comparisonFamily":"w8-omitted-ffn",
            "pins":{"baseSha256":sha("model"),"parentSha256":sha("omit"),"candidateSha256":sha("fit"),
                "checkerSha256":sha("checker"),"runtimeSha256":sha("runtime")},
            "arms":["original","omitted","compensated"], "orderingMode":"counterbalanced", "pairOrderings":["ABC","CBA"],
            "graphIdentities":{"original":"g-original","omitted":"g-omitted","compensated":"g-compensated"},
            "splits":{"fit":[],"development":[],"heldout":[]},
            "w8Assessment":{"sealedPacketSha256":sha("sealed"),"rubricSha256":sha("rubric"),"normalEffortSha256":sha("normal"),
                "originalEqualEffortSha256":sha("equal"),"compensatedEqualEffortSha256":sha("equal"),"tasks":{}}
        });
        let mut observations = json!({});
        for split in ["fit", "development", "heldout"] {
            let mut ids = Vec::new();
            for category in CATEGORIES {
                for n in 0..4 {
                    let id = if split == "heldout" && n == 0 {
                        sha(category)
                    } else {
                        sha(&format!("{split}-{category}-{n}"))
                    };
                    plan["w8Assessment"]["tasks"][&id] = json!({"category":category,"groupSha256":sha(&id),
                        "equalTimeLimitMs":150,"equalPrivateLimitBytes":2_000_000_000,
                        "dimensions":if category=="creative-output" {vec!["prose","continuity","task-completion"]} else {vec!["correctness"]},
                        "objectivePolicySha256":sha(&format!("{id}-objective-policy"))});
                    ids.push(id);
                }
            }
            plan["splits"][split] = json!(ids);
        }
        let heldout = plan["splits"]["heldout"]
            .as_array()
            .ok_or("fixture split")?
            .clone();
        for key in heldout {
            let id = key.as_str().ok_or("fixture ID")?.to_owned();
            let dimensions = plan["w8Assessment"]["tasks"][&id]["dimensions"]
                .as_array()
                .ok_or("fixture dimensions")?
                .iter()
                .map(|dimension| {
                    dimension
                        .as_str()
                        .ok_or_else(|| "fixture dimension".to_owned())
                })
                .collect::<Result<Vec<_>>>()?;
            let mut blocks = Vec::new();
            for (order, arms) in [
                ("ABC", ["original", "omitted", "compensated"]),
                ("CBA", ["compensated", "omitted", "original"]),
            ] {
                let observation = |arm: &str, equal: bool| {
                    let score = match (arm, equal) {
                        ("compensated", true) => 4,
                        ("compensated", false) | ("original", true) => 3,
                        ("original", false) => 2,
                        _ => 1,
                    };
                    let answer = sha(&format!("{id}-{score}"));
                    let ratings: BTreeMap<_,_> = dimensions.iter()
                        .map(|&dimension|(dimension,json!({"score":score,"reason":"Independent fixture rating","supportingPassage":"Fixture answer"})))
                        .collect();
                    let reviews = ["reviewer-a","reviewer-b"].map(|reviewer| json!({
                        "reviewMethod":"independent-agent","reviewerId":reviewer,"answerSha256":answer,
                        "rubricSha256":sha("rubric"),"decisionSha256":sha(&format!("{id}-{order}-{arm}-{equal}-{reviewer}")),
                        "ratings":ratings
                    }));
                    json!({"arm":arm,"graphIdentity":format!("g-{arm}"),"effortSha256":sha(if equal {"equal"} else {"normal"}),
                        "captureSha256":sha(&format!("{id}-{order}-{arm}-{equal}")), "answerSha256":answer,
                        "reviewSha256":sha("review"),"rubricSha256":sha("rubric"),"totalMs":if equal {140} else if arm=="original"{100}else{85},
                        "servingPrivateBytes":if arm=="original"{2_000_000_000}else{1_400_000_000},"complete":true,"score":score,"mandatoryChecksPassed":true,"objectiveChecksPassed":true,
                        "objectiveEvidence":{"policySha256":sha(&format!("{id}-objective-policy")),"answerSha256":answer,"receiptSha256":sha(&format!("{id}-{order}-{arm}-{equal}-objective"))},
                        "dimensionReviews":reviews,"power":power})
                };
                blocks.push(json!({"ordering":order,"normal":arms.map(|arm|observation(arm,false)),
                    "equalResource":arms.iter().filter(|&&arm|arm!="omitted").map(|arm|observation(arm,true)).collect::<Vec<_>>()}));
            }
            observations[&id] = json!(blocks);
        }
        let pin = run(plan.clone())?["planSha256"].clone();
        let mut overlap = plan.clone();
        let fit_id = overlap["splits"]["fit"][0]
            .as_str()
            .ok_or("fixture fit ID")?
            .to_owned();
        let group = overlap["w8Assessment"]["tasks"][&fit_id]["groupSha256"].clone();
        overlap["w8Assessment"]["tasks"][sha("facts")]["groupSha256"] = group;
        assert!(run(overlap).is_err());
        let screen = json!({"operation":"w8-screen","frozenPlan":plan,"planSha256":pin,
            "aggregatePower":power,"infrastructureValid":true,"observations":observations});
        let scored = run(screen.clone())?;
        assert_eq!(scored["decision"], "passed-screen");
        assert_eq!(scored["reviewAuthenticityVerified"], false);
        assert_eq!(
            scored["groupMeanScoresByCategoryAndDimension"]["creative-output"]["continuity"],
            json!([2.0, 1.0, 3.0, 3.0, 4.0])
        );
        let mut pinned = screen.clone();
        pinned["expectedObservationsSha256"] = scored["observationsSha256"].clone();
        assert_eq!(run(pinned.clone())?["observationsPinMatched"], true);
        pinned["observations"][sha("facts")][0]["normal"][1]["totalMs"] = json!(86);
        assert!(run(pinned).is_err());
        let mut changed_order = screen.clone();
        changed_order["frozenPlan"]["splits"]["heldout"]
            .as_array_mut()
            .ok_or("Expected heldout")?
            .swap(0, 1);
        assert!(run(changed_order).is_err());
        let mut over = screen.clone();
        over["observations"][sha("facts")][0]["equalResource"][1]["totalMs"] = json!(151);
        let failed = run(over)?;
        assert_eq!(failed["decision"], "no-go");
        assert_eq!(failed["normalResourceThresholdsMet"], true);
        assert_eq!(failed["incompleteOrOverBudget"][0]["budgetExceeded"], true);
        let mut missing = screen.clone();
        missing["observations"][sha("facts")] = json!([]);
        assert!(run(missing).is_err());
        let mut regression = screen.clone();
        for reviewer in 0..2 {
            regression["observations"][sha("creative-output")][0]["normal"][2]["dimensionReviews"]
                [reviewer]["ratings"]["continuity"]["score"] = json!(1);
        }
        let failed = run(regression)?;
        assert_eq!(failed["decision"], "no-go");
        assert_eq!(failed["normalReviewedGain"], false);
        let mut dimension_loss = screen.clone();
        for n in 0..4 {
            let id = if n == 0 {
                sha("creative-output")
            } else {
                sha(&format!("heldout-creative-output-{n}"))
            };
            for (order, original) in [(0, 0), (1, 2)] {
                for reviewer in 0..2 {
                    dimension_loss["observations"][&id][order]["normal"][original]["dimensionReviews"]
                        [reviewer]["ratings"]["continuity"]["score"] = json!(4);
                }
            }
        }
        let failed = run(dimension_loss)?;
        // The candidate improves the category mean but loses a full continuity point.
        assert_eq!(failed["decision"], "no-go");
        assert_eq!(failed["normalReviewedGain"], false);
        let mut legacy = screen.clone();
        legacy["observations"][sha("facts")][0]["normal"][2]
            .as_object_mut()
            .ok_or("fixture run")?
            .remove("dimensionReviews");
        assert_eq!(run(legacy)?["decision"], "pending-review-evidence");
        let mut disagreement = screen.clone();
        disagreement["observations"][sha("facts")][0]["normal"][2]["dimensionReviews"][1]["ratings"]
            ["correctness"]["score"] = json!(2);
        assert_eq!(run(disagreement)?["decision"], "pending-review-evidence");
        let mut duplicate_reviewer = screen.clone();
        duplicate_reviewer["observations"][sha("facts")][0]["normal"][2]["dimensionReviews"][1]["reviewerId"] =
            json!("reviewer-a");
        assert!(run(duplicate_reviewer).is_err());
        let mut mismatched_oracle = screen.clone();
        mismatched_oracle["observations"][sha("facts")][0]["normal"][2]["objectiveEvidence"]["policySha256"] =
            json!(sha("other-policy"));
        assert!(run(mismatched_oracle).is_err());
        let mut objective = screen.clone();
        objective["observations"][sha("facts")][0]["normal"][2]["objectiveChecksPassed"] =
            json!(false);
        assert_eq!(run(objective)?["decision"], "no-go");
        let mut slow_category = screen.clone();
        for n in 0..4 {
            let id = if n == 0 {
                sha("facts")
            } else {
                sha(&format!("heldout-facts-{n}"))
            };
            slow_category["observations"][&id][0]["normal"][2]["totalMs"] = json!(110);
        }
        assert_eq!(run(slow_category)?["categoryLatencyCapPassed"], false);
        let mut infrastructure = screen.clone();
        infrastructure["infrastructureValid"] = json!(false);
        assert_eq!(
            run(infrastructure)?["decision"],
            "ineligible-infrastructure"
        );
        let mut unknown = screen;
        unknown["aggregatePower"]["before"]["acStatus"] = json!("unknown");
        assert_eq!(run(unknown)?["decision"], "ineligible-power");
        Ok(())
    }
}
