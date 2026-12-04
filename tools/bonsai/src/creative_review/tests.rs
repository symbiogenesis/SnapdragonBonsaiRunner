//! Known-answer and capture-status controls for the Q1 scorer.

use serde_json::json;

use super::{TIMED_TASK, run, total_schedule_minutes};

#[test]
fn duration_counts_only_complete_unambiguous_schedule_rows() {
    assert_eq!(
        total_schedule_minutes(
            "120 minutes total.\r\n```schedule\r\n30 | Welcome\r\n60 | Teach 3 skills\r\n30 | Practice\r\n```\r\n"
        ),
        Some(120)
    );
    assert_eq!(
        total_schedule_minutes("120 minutes total.\n```schedule\n30 | Welcome\n60 | Practice\n```"),
        Some(90)
    );
    for answer in [
        "The plan takes 120 minutes.",
        "```schedule\n120 | Practice",
        "```schedule\n120 | \n```",
        "```schedule\n1.5 | Welcome\n120 | Practice\n```",
        "```schedule\n0 | Welcome\n120 | Practice\n```",
        "```schedule\n4294967295 | Welcome\n1 | Practice\n```",
        "```schedule\n120 | Practice\n```\n```schedule\n120 | Other\n```",
        "~~~~\n```schedule\n120 | Practice\n```",
        "```schedule\n120 | Practice\n```\n10 extra minutes for cleanup.",
    ] {
        assert_eq!(total_schedule_minutes(answer), None, "{answer:?}");
    }
}

#[test]
fn assessment_counts_unicode_whitespace_and_reports_independent_changes() -> crate::Result<()> {
    let body = "Practice\u{00a0}".repeat(115);
    let result = run(json!({
        "schemaVersion": 1,
        "task": TIMED_TASK,
        "baseline": {"outcome": "complete", "answer": format!("{body}\n```schedule\n119 | Practice will work\n```")},
        "candidate": {"outcome": "complete", "answer": "```schedule\n120 | Practice\n```"},
    }))?;
    assert_eq!(
        result["baseline"]["wordCount"],
        json!({"count": 122, "passed": true})
    );
    assert_eq!(result["baseline"]["schedule"]["status"], "wrong-total");
    assert_eq!(result["candidate"]["schedule"]["totalMinutes"], 120);
    assert_eq!(result["candidate"]["schedule"]["status"], "pass");
    assert_eq!(
        result["captureCounts"],
        json!({"planned": 2, "completed": 2, "scored": 2, "missing": 0})
    );
    assert_eq!(
        result["comparison"],
        json!({"wordCount": "regressed", "schedule": "fixed"})
    );
    Ok(())
}

#[test]
fn incomplete_and_unavailable_outcomes_are_never_scored() -> crate::Result<()> {
    for outcome in [
        "truncated",
        "interrupted",
        "reasoning-only",
        "model-failure",
        "infrastructure-failure",
        "missing",
    ] {
        for (task, schedule) in [
            (TIMED_TASK, json!("not-comparable")),
            ("scene-v1", json!(null)),
        ] {
            let result = run(json!({
                "schemaVersion": 1,
                "task": task,
                "baseline": {"outcome": "complete", "answer": "```schedule\n120 | Practice\n```"},
                "candidate": {"outcome": outcome},
            }))?;
            assert_eq!(result["candidate"]["outcome"], outcome);
            assert!(result["candidate"]["schedule"].is_null());
            assert!(result["candidate"]["wordCount"].is_null());
            assert_eq!(result["comparison"]["wordCount"], "not-comparable");
            assert_eq!(result["comparison"]["schedule"], schedule);
            assert_eq!(
                result["captureCounts"],
                json!({"planned": 2, "completed": 1, "scored": 1, "missing": u8::from(outcome == "missing")})
            );
        }
    }
    Ok(())
}

#[test]
fn malformed_capture_rejects_the_pair() {
    for invalid in [
        json!({"outcome": "complete", "answer": " \t\n"}),
        json!({"outcome": "complete"}),
        json!({"outcome": "complete", "answer": 120}),
        json!({"outcome": "complete", "answer": "text", "unknown": true}),
        json!({"outcome": "unknown"}),
        json!({"outcome": "reasoning-only", "answer": "text"}),
        json!({"outcome": "missing", "answer": "text"}),
    ] {
        assert!(
            run(json!({
                "schemaVersion": 1,
                "task": TIMED_TASK,
                "baseline": {"outcome": "complete", "answer": "```schedule\n120 | Practice\n```"},
                "candidate": invalid,
            }))
            .is_err(),
            "{invalid:?}"
        );
    }
}
