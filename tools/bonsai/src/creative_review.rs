//! Objective scoring for the Q1 timed skill exchange pair.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::identity::Hasher;

const TASK: &str = "timed-skill-exchange-v1";
const MAX_ANSWER_BYTES: usize = 768 * 1024;
const SCHEDULE_MINUTES: u32 = 120;
const WORD_RANGE: std::ops::RangeInclusive<usize> = 120..=180;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Request {
    schema_version: u32,
    task: String,
    baseline: Capture,
    candidate: Capture,
}

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
enum Outcome {
    Complete,
    Truncated,
    Interrupted,
    ReasoningOnly,
    InfrastructureFailure,
    Missing,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Capture {
    outcome: Outcome,
    answer: Option<String>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Score {
    outcome: Outcome,
    answer_sha256: Option<String>,
    word_count: Option<WordCount>,
    schedule: Option<Schedule>,
}

#[derive(Serialize)]
struct WordCount {
    count: usize,
    passed: bool,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Schedule {
    total_minutes: Option<u32>,
    status: ScheduleStatus,
}

#[derive(PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
enum ScheduleStatus {
    Pass,
    WrongTotal,
    InvalidFormat,
}

fn is_fence(line: &str) -> bool {
    let line = line.trim_start();
    line.starts_with("```") || line.starts_with("~~~")
}

fn total_schedule_minutes(answer: &str) -> Option<u32> {
    let mut lines = answer.lines();
    if lines.by_ref().find(|line| is_fence(line))?.trim_end() != "```schedule" {
        return None;
    }

    let mut total = 0_u32;
    while let Some(line) = lines.next() {
        if line.trim_end() == "```" {
            return (total > 0 && lines.all(|rest| rest.trim().is_empty())).then_some(total);
        }
        if is_fence(line) {
            return None;
        }
        let (minutes, activity) = line.split_once(" | ")?;
        if !minutes.bytes().all(|byte| byte.is_ascii_digit()) || activity.trim().is_empty() {
            return None;
        }
        let minutes: u32 = minutes.parse().ok()?;
        if minutes == 0 {
            return None;
        }
        total = total.checked_add(minutes)?;
    }
    None
}

fn score(capture: &Capture) -> crate::Result<Score> {
    let answer = capture.answer.as_deref();
    if answer.is_some_and(|text| text.len() > MAX_ANSWER_BYTES) {
        return Err("Creative review answer exceeds 768 KiB.".into());
    }
    if matches!(capture.outcome, Outcome::ReasoningOnly | Outcome::Missing) && answer.is_some() {
        return Err("A reasoning-only or missing capture cannot supply final answer bytes.".into());
    }
    let answer_sha256 = answer
        .map(|text| {
            let mut hash = Hasher::new()?;
            hash.update(text.as_bytes())?;
            hash.finalize_hex()
        })
        .transpose()?;
    let mut result = Score {
        outcome: capture.outcome,
        answer_sha256,
        word_count: None,
        schedule: None,
    };
    if matches!(capture.outcome, Outcome::Complete) {
        let text = answer
            .filter(|text| !text.trim().is_empty())
            .ok_or("A complete creative review capture requires a nonblank final answer.")?;
        let count = text.split_whitespace().count();
        result.word_count = Some(WordCount {
            count,
            passed: WORD_RANGE.contains(&count),
        });
        let total_minutes = total_schedule_minutes(text);
        result.schedule = Some(Schedule {
            total_minutes,
            status: match total_minutes {
                Some(SCHEDULE_MINUTES) => ScheduleStatus::Pass,
                Some(_) => ScheduleStatus::WrongTotal,
                None => ScheduleStatus::InvalidFormat,
            },
        });
    }
    Ok(result)
}

fn change(baseline: Option<bool>, candidate: Option<bool>) -> &'static str {
    match (baseline, candidate) {
        (Some(false), Some(true)) => "fixed",
        (Some(true), Some(false)) => "regressed",
        (Some(true), Some(true)) => "unchanged-pass",
        (Some(false), Some(false)) => "unchanged-fail",
        _ => "not-comparable",
    }
}

/// Scores two captured responses offline and reports changes in the objective checks.
///
/// # Errors
/// Rejects unsupported tasks, malformed requests, invalid captures and hashing failures.
pub fn run(request: Value) -> crate::Result<Value> {
    if !request["baseline"].is_object() || !request["candidate"].is_object() {
        return Err("Creative review requires baseline and candidate capture objects.".into());
    }
    let request: Request = serde_json::from_value(request)
        .map_err(|_| "Invalid creative review request or capture fields.")?;
    if request.schema_version != 1 || request.task != TASK {
        return Err(
            "Creative review requires schemaVersion 1 and task timed-skill-exchange-v1.".into(),
        );
    }
    let baseline = score(&request.baseline)?;
    let candidate = score(&request.candidate)?;
    let captures = [&baseline, &candidate];
    let completed = captures
        .iter()
        .filter(|capture| matches!(capture.outcome, Outcome::Complete))
        .count();
    let scored = captures
        .iter()
        .filter(|capture| capture.word_count.is_some() && capture.schedule.is_some())
        .count();
    let missing = captures
        .iter()
        .filter(|capture| matches!(capture.outcome, Outcome::Missing))
        .count();
    let words = |score: &Score| {
        score
            .word_count
            .as_ref()
            .map(|word_count| word_count.passed)
    };
    let schedule = |score: &Score| {
        score
            .schedule
            .as_ref()
            .map(|schedule| schedule.status == ScheduleStatus::Pass)
    };
    Ok(json!({
        "schemaVersion": 1,
        "task": TASK,
        "captureCounts": {
            "planned": captures.len(),
            "completed": completed,
            "scored": scored,
            "missing": missing,
        },
        "comparison": {
            "wordCount": change(words(&baseline), words(&candidate)),
            "schedule": change(schedule(&baseline), schedule(&candidate)),
        },
        "baseline": baseline,
        "candidate": candidate,
    }))
}

#[cfg(test)]
mod tests;
