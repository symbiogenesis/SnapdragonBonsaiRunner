//! W8.4 offline screening of normal and equal-resource complete answers.
use super::{
    AcStatus, AggregatePower, ArmKind, ComparisonFamily, OrderingMode, PlanRequest, PowerSnapshot,
    median_f64, median_i128, require_sha256, schedule_for_ordering, validate_plan,
    validate_power_snapshot,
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
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Assessment {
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
            &self.rubric_sha256,
            &self.normal_effort_sha256,
            &self.original_equal_effort_sha256,
            &self.compensated_equal_effort_sha256,
        ] {
            require_sha256(digest, "W8 rubric or effort policy")?;
        }
        if self.tasks.keys().collect::<BTreeSet<_>>() != plan.splits.heldout.iter().collect() {
            return Err("W8 task inventory differs from the frozen held-out split.".into());
        }
        if self
            .tasks
            .values()
            .map(|t| t.category.as_str())
            .collect::<BTreeSet<_>>()
            != CATEGORIES.into_iter().collect()
        {
            return Err("W8 assessment requires all five task categories.".into());
        }
        let mut groups = BTreeMap::new();
        for task in self.tasks.values() {
            require_sha256(&task.group_sha256, "groupSha256")?;
            if groups
                .insert(&task.group_sha256, &task.category)
                .is_some_and(|c| c != &task.category)
                || task.equal_time_limit_ms == 0
                || task.equal_private_limit_bytes == 0
            {
                return Err(
                    "W8 tasks require a consistent group category and positive shared ceilings."
                        .into(),
                );
            }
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
    power: AggregatePower,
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
    aggregate_power: AggregatePower,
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
        || screen.observations.keys().ne(assessment.tasks.keys())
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
    let mut by_category: BTreeMap<&str, [i64; 5]> = BTreeMap::new();
    let mut failures = Vec::new();
    let evidence = serde_json::to_vec(&(&screen.aggregate_power, &screen.observations))
        .map_err(|e| e.to_string())?;
    let observations_sha256 =
        super::hash_domain_bytes(b"bonsai-w8-reviewed-observations-v1\0", &evidence)?;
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
                        points[slot] += i64::from(
                            run.score
                                .filter(|&s| s <= 4)
                                .ok_or("Expected reviewed W8 score in 0..=4.")?,
                        );
                    }
                    if !run.complete || over_budget {
                        failures.push(json!({"taskSha256":id,"repeat":repeat,"arm":run.arm,"equalResource":equal_effort,
                            "complete":run.complete,"budgetExceeded":over_budget,"captureSha256":run.capture_sha256}));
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
            let (ratios, savings) = by_order.entry(order).or_default();
            ratios.push(
                super::i128_to_f64(i128::from(candidate.total_ms))
                    / super::i128_to_f64(i128::from(original.total_ms)),
            );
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
    let quality_gain = |candidate: usize, reference: usize| {
        by_category.values().all(|p| p[candidate] >= p[reference])
            && by_category.values().any(|p| p[candidate] > p[reference])
    };
    let quality_pass = quality_gain(2, 0);
    let compensation_preserved_omitted = by_category.values().all(|points| points[2] >= points[1]);
    let equal_pass = quality_gain(4, 3) && quality_gain(4, 2);
    let decision = if !power.matched {
        "ineligible-power"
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
        "powerMatched":power.matched,"normalResourceThresholdsMet":resources_pass,
        "normalReviewedGain":quality_pass, "compensationPreservedOmitted":compensation_preserved_omitted,
        "compensationImprovedOmitted":quality_gain(2,1), "equalResourceReviewedGain":equal_pass, "byOrdering": orders,
        "scoreTotalOrder":["original","omitted","compensated","original-equal","compensated-equal"],
        "scoreTotalsByCategory":by_category,"incompleteOrOverBudget":failures,"promotionQualified":false}),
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
            "splits":{"fit":[sha("fit-group")],"development":[sha("dev-group")],"heldout":CATEGORIES.map(sha)},
            "w8Assessment":{"rubricSha256":sha("rubric"),"normalEffortSha256":sha("normal"),
                "originalEqualEffortSha256":sha("equal"),"compensatedEqualEffortSha256":sha("equal"),"tasks":{}}
        });
        let mut observations = json!({});
        for category in CATEGORIES {
            let id = sha(category);
            plan["w8Assessment"]["tasks"][&id] = json!({"category":category,"groupSha256":sha(&id),
                "equalTimeLimitMs":150,"equalPrivateLimitBytes":2_000_000_000});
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
                    json!({"arm":arm,"graphIdentity":format!("g-{arm}"),"effortSha256":sha(if equal {"equal"} else {"normal"}),
                        "captureSha256":sha(&format!("{id}-{order}-{arm}-{equal}")), "answerSha256":sha(&format!("{id}-{score}")),
                        "reviewSha256":sha("review"),"rubricSha256":sha("rubric"),"totalMs":if equal {140} else if arm=="original"{100}else{85},
                        "servingPrivateBytes":if arm=="original"{2_000_000_000}else{1_400_000_000},"complete":true,"score":score,"power":power})
                };
                blocks.push(json!({"ordering":order,"normal":arms.map(|arm|observation(arm,false)),
                    "equalResource":arms.iter().filter(|&&arm|arm!="omitted").map(|arm|observation(arm,true)).collect::<Vec<_>>()}));
            }
            observations[&id] = json!(blocks);
        }
        let pin = run(plan.clone())?["planSha256"].clone();
        let screen = json!({"operation":"w8-screen","frozenPlan":plan,"planSha256":pin,
            "aggregatePower":power,"observations":observations});
        assert_eq!(run(screen.clone())?["decision"], "passed-screen");
        let mut over = screen.clone();
        over["observations"][sha("facts")][0]["equalResource"][1]["totalMs"] = json!(151);
        let failed = run(over)?;
        assert_eq!(failed["decision"], "no-go");
        assert_eq!(failed["normalResourceThresholdsMet"], true);
        assert_eq!(failed["incompleteOrOverBudget"][0]["budgetExceeded"], true);
        let mut missing = screen.clone();
        missing["observations"][sha("facts")] = json!([]);
        assert!(run(missing).is_err());
        let mut unknown = screen;
        unknown["aggregatePower"]["before"]["acStatus"] = json!("unknown");
        assert_eq!(run(unknown)?["decision"], "ineligible-power");
        Ok(())
    }
}
