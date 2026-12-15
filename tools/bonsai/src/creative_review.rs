//! Paired objective checks for the fixed Q1 creative writing packet.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::identity::Hasher;

mod calibration;
pub use calibration::{blind_packet, calibrate};

const TIMED_TASK: &str = "timed-skill-exchange-v1";
const MAX_ANSWER_BYTES: usize = 768 * 1024;
const SCHEDULE_MINUTES: u32 = 120;

struct Policy {
    words: std::ops::RangeInclusive<usize>,
    prompt_sha256: &'static str,
    fenced_schedule: bool,
}

impl Policy {
    fn for_task(task: &str) -> crate::Result<Self> {
        let (words, prompt_sha256) = match task {
            "scene-v1" => (
                120..=170,
                "d10ad0f099cbe08c60bcb78d1f3cfdd3ab2b35ad6dd180e0bf86c76432cf2299",
            ),
            "continuity-v1" => (
                120..=170,
                "2b6fc40d126557748a5f5a73e11f7042189edf58f1fd3c093beb8975712e4658",
            ),
            "revision-v1" => (
                90..=130,
                "b1b2bbf5a8fdea799258f9b36801bc52983ff5253534135844c12a14503d0c2b",
            ),
            "practical-ideation-v1" => (
                120..=180,
                "6c5e078669d8c0883158ca350ca8670bfdb19af161da35dec05999ffa01bb0ff",
            ),
            TIMED_TASK => (
                120..=180,
                "edb41f7043553614fbe58e26bf286d25b418c500290c56fb7e9c7a4b4ba262fa",
            ),
            _ => return Err("Unknown creative review task.".into()),
        };
        Ok(Self {
            words,
            prompt_sha256,
            fenced_schedule: task == TIMED_TASK,
        })
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Request {
    schema_version: u32,
    task: String,
    baseline: Capture,
    candidate: Capture,
}

#[derive(Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
enum Outcome {
    Complete,
    Truncated,
    Interrupted,
    ReasoningOnly,
    ModelFailure,
    InfrastructureFailure,
    Missing,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Capture {
    outcome: Outcome,
    answer: Option<String>,
    prompt_sha256: Option<String>,
    expected_answer_sha256: Option<String>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Score {
    outcome: Outcome,
    prompt_sha256: Option<&'static str>,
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

fn hash_bytes(bytes: &[u8]) -> crate::Result<String> {
    let mut hash = Hasher::new()?;
    hash.update(bytes)?;
    hash.finalize_hex()
}

struct ValidatedCapture<'a> {
    outcome: Outcome,
    prompt_sha256: Option<&'static str>,
    answer: Option<&'a str>,
    answer_sha256: Option<String>,
}

fn validate_capture<'a>(
    capture: &'a Capture,
    policy: &Policy,
    require_complete_answer: bool,
) -> crate::Result<ValidatedCapture<'a>> {
    if capture
        .prompt_sha256
        .as_deref()
        .is_some_and(|hash| hash != policy.prompt_sha256)
    {
        return Err("Captured creative review prompt differs from the fixed task.".into());
    }
    let answer = capture.answer.as_deref();
    if answer.is_some_and(|text| text.len() > MAX_ANSWER_BYTES) {
        return Err("Creative review answer exceeds 768 KiB.".into());
    }
    if matches!(capture.outcome, Outcome::ReasoningOnly | Outcome::Missing) && answer.is_some() {
        return Err("A reasoning-only or missing capture cannot supply final answer bytes.".into());
    }
    let answer_sha256 = answer.map(|text| hash_bytes(text.as_bytes())).transpose()?;
    if let Some(expected) = &capture.expected_answer_sha256
        && answer_sha256.as_ref() != Some(expected)
    {
        return Err("Captured creative review answer differs from its expected SHA-256.".into());
    }
    if require_complete_answer && matches!(capture.outcome, Outcome::Complete) {
        let _ = answer
            .filter(|text| !text.trim().is_empty())
            .ok_or("A complete creative review capture requires a nonblank final answer.")?;
    }
    Ok(ValidatedCapture {
        outcome: capture.outcome,
        prompt_sha256: capture.prompt_sha256.as_ref().map(|_| policy.prompt_sha256),
        answer,
        answer_sha256,
    })
}

fn score(capture: &Capture, policy: &Policy) -> crate::Result<Score> {
    let validated = validate_capture(capture, policy, true)?;
    let mut result = Score {
        outcome: validated.outcome,
        prompt_sha256: validated.prompt_sha256,
        answer_sha256: validated.answer_sha256,
        word_count: None,
        schedule: None,
    };
    if matches!(validated.outcome, Outcome::Complete)
        && let Some(text) = validated.answer
    {
        let count = text.split_whitespace().count();
        result.word_count = Some(WordCount {
            count,
            passed: policy.words.contains(&count),
        });
        result.schedule = policy.fenced_schedule.then(|| {
            let total_minutes = total_schedule_minutes(text);
            Schedule {
                total_minutes,
                status: match total_minutes {
                    Some(SCHEDULE_MINUTES) => ScheduleStatus::Pass,
                    Some(_) => ScheduleStatus::WrongTotal,
                    None => ScheduleStatus::InvalidFormat,
                },
            }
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

/// Scores two captured responses offline or runs U5 blinding and anchor-calibration controls.
///
/// # Errors
/// Rejects unsupported tasks or operations, malformed requests, invalid captures and hashing failures.
pub fn run(request: Value) -> crate::Result<Value> {
    if let Some(operation) = request.get("operation") {
        let Some(operation) = operation.as_str() else {
            return Err("Creative review operation must be a string.".into());
        };
        return match operation {
            "blind-packet" => blind_packet(request),
            "u5-calibrate" => calibrate(request),
            _ => Err("Unsupported creative review operation.".into()),
        };
    }
    if !request["baseline"].is_object() || !request["candidate"].is_object() {
        return Err("Creative review requires baseline and candidate capture objects.".into());
    }
    let request: Request = serde_json::from_value(request)
        .map_err(|_| "Invalid creative review request or capture fields.")?;
    if request.schema_version != 1 {
        return Err("Creative review requires schemaVersion 1.".into());
    }
    let policy = Policy::for_task(&request.task)?;
    let baseline = score(&request.baseline, &policy)?;
    let candidate = score(&request.candidate, &policy)?;
    let captures = [&baseline, &candidate];
    let completed = captures
        .iter()
        .filter(|capture| matches!(capture.outcome, Outcome::Complete))
        .count();
    let scored = captures
        .iter()
        .filter(|capture| {
            capture.word_count.is_some() && (!policy.fenced_schedule || capture.schedule.is_some())
        })
        .count();
    let missing = captures
        .iter()
        .filter(|capture| matches!(capture.outcome, Outcome::Missing))
        .count();
    let model_failures = captures
        .iter()
        .filter(|capture| matches!(capture.outcome, Outcome::ModelFailure))
        .count();
    let infrastructure_failures = captures
        .iter()
        .filter(|capture| matches!(capture.outcome, Outcome::InfrastructureFailure))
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
        "task": request.task,
        "objectivePolicy": {
            "promptSha256": policy.prompt_sha256,
            "scorerSourceSha256": hash_bytes(include_bytes!("creative_review.rs"))?,
            "wordTokenizer": "rust-str-split-whitespace",
            "minimumWords": policy.words.start(),
            "maximumWords": policy.words.end(),
            "fencedScheduleMinutes": policy.fenced_schedule.then_some(SCHEDULE_MINUTES),
        },
        "captureCounts": {
            "planned": captures.len(),
            "completed": completed,
            "scored": scored,
            "missing": missing,
        },
        "failureCounts": {
            "modelFailures": model_failures,
            "infrastructureFailures": infrastructure_failures,
        },
        "comparison": {
            "wordCount": change(words(&baseline), words(&candidate)),
            "schedule": policy.fenced_schedule.then(|| change(schedule(&baseline), schedule(&candidate))),
        },
        "baseline": baseline,
        "candidate": candidate,
    }))
}

#[cfg(test)]
mod tests;
