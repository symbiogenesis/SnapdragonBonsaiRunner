//! Known-answer, digest-binding, blinding, and U5 calibration controls for the Q1 scorer.

use serde_json::{Value, json};

use super::{TIMED_TASK, hash_bytes, run, total_schedule_minutes};

const TIMED_PROMPT_SHA256: &str =
    "edb41f7043553614fbe58e26bf286d25b418c500290c56fb7e9c7a4b4ba262fa";
const SCENE_PROMPT_SHA256: &str =
    "d10ad0f099cbe08c60bcb78d1f3cfdd3ab2b35ad6dd180e0bf86c76432cf2299";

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
        result["failureCounts"],
        json!({"modelFailures": 0, "infrastructureFailures": 0})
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
            assert_eq!(
                result["failureCounts"],
                json!({
                    "modelFailures": u8::from(outcome == "model-failure"),
                    "infrastructureFailures": u8::from(outcome == "infrastructure-failure"),
                })
            );
        }
    }
    Ok(())
}

#[test]
fn failure_counts_separate_model_and_infrastructure_failures_across_pair() -> crate::Result<()> {
    let mixed = run(json!({
        "schemaVersion": 1,
        "task": TIMED_TASK,
        "baseline": {"outcome": "model-failure"},
        "candidate": {"outcome": "infrastructure-failure", "answer": "partial"},
    }))?;
    assert_eq!(
        mixed["captureCounts"],
        json!({"planned": 2, "completed": 0, "scored": 0, "missing": 0})
    );
    assert_eq!(
        mixed["failureCounts"],
        json!({"modelFailures": 1, "infrastructureFailures": 1})
    );

    let both_model = run(json!({
        "schemaVersion": 1,
        "task": "scene-v1",
        "baseline": {"outcome": "model-failure"},
        "candidate": {"outcome": "model-failure"},
    }))?;
    assert_eq!(
        both_model["captureCounts"],
        json!({"planned": 2, "completed": 0, "scored": 0, "missing": 0})
    );
    assert_eq!(
        both_model["failureCounts"],
        json!({"modelFailures": 2, "infrastructureFailures": 0})
    );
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

#[test]
fn digest_binding_accepts_valid_truncated_and_reasoning_only_and_rejects_tampering()
-> crate::Result<()> {
    let complete_answer = "Opening scene.\n```schedule\n120 | Practice\n```";
    let truncated_answer = "Partial scene before cutoff";
    let complete_hash = hash_bytes(complete_answer.as_bytes())?;
    let truncated_hash = hash_bytes(truncated_answer.as_bytes())?;

    let valid_pair = run(json!({
        "schemaVersion": 1,
        "task": TIMED_TASK,
        "baseline": {
            "outcome": "complete",
            "promptSha256": TIMED_PROMPT_SHA256,
            "answer": complete_answer,
            "expectedAnswerSha256": complete_hash,
        },
        "candidate": {
            "outcome": "truncated",
            "promptSha256": TIMED_PROMPT_SHA256,
            "answer": truncated_answer,
            "expectedAnswerSha256": truncated_hash,
        },
    }))?;
    assert_eq!(valid_pair["baseline"]["promptSha256"], TIMED_PROMPT_SHA256);
    assert_eq!(valid_pair["baseline"]["answerSha256"], complete_hash);
    assert_eq!(valid_pair["candidate"]["promptSha256"], TIMED_PROMPT_SHA256);
    assert_eq!(valid_pair["candidate"]["answerSha256"], truncated_hash);

    let reasoning_pair = run(json!({
        "schemaVersion": 1,
        "task": "scene-v1",
        "baseline": {
            "outcome": "complete",
            "promptSha256": SCENE_PROMPT_SHA256,
            "answer": "Quiet harbour scene.",
            "expectedAnswerSha256": hash_bytes(b"Quiet harbour scene.")?,
        },
        "candidate": {
            "outcome": "reasoning-only",
            "promptSha256": SCENE_PROMPT_SHA256,
        },
    }))?;
    assert_eq!(
        reasoning_pair["candidate"]["promptSha256"],
        SCENE_PROMPT_SHA256
    );
    assert!(reasoning_pair["candidate"]["answerSha256"].is_null());

    for tampered in [
        json!({
            "outcome": "complete",
            "promptSha256": SCENE_PROMPT_SHA256,
            "answer": complete_answer,
            "expectedAnswerSha256": complete_hash,
        }),
        json!({
            "outcome": "complete",
            "promptSha256": TIMED_PROMPT_SHA256.to_ascii_uppercase(),
            "answer": complete_answer,
            "expectedAnswerSha256": complete_hash,
        }),
        json!({
            "outcome": "complete",
            "promptSha256": TIMED_PROMPT_SHA256,
            "answer": format!("{complete_answer} "),
            "expectedAnswerSha256": complete_hash,
        }),
        json!({
            "outcome": "truncated",
            "promptSha256": SCENE_PROMPT_SHA256,
            "answer": truncated_answer,
            "expectedAnswerSha256": truncated_hash,
        }),
        json!({
            "outcome": "truncated",
            "promptSha256": TIMED_PROMPT_SHA256,
            "answer": "Partial scene after tamper",
            "expectedAnswerSha256": truncated_hash,
        }),
        json!({
            "outcome": "truncated",
            "promptSha256": TIMED_PROMPT_SHA256,
            "expectedAnswerSha256": truncated_hash,
        }),
        json!({
            "outcome": "reasoning-only",
            "promptSha256": SCENE_PROMPT_SHA256,
        }),
        json!({
            "outcome": "reasoning-only",
            "promptSha256": TIMED_PROMPT_SHA256,
            "expectedAnswerSha256": hash_bytes(b"")?,
        }),
        json!({
            "outcome": "reasoning-only",
            "promptSha256": TIMED_PROMPT_SHA256,
            "answer": "Leaked thought",
        }),
    ] {
        assert!(
            run(json!({
                "schemaVersion": 1,
                "task": TIMED_TASK,
                "baseline": {
                    "outcome": "complete",
                    "promptSha256": TIMED_PROMPT_SHA256,
                    "answer": complete_answer,
                    "expectedAnswerSha256": complete_hash,
                },
                "candidate": tampered,
            }))
            .is_err(),
            "{tampered:?}"
        );
    }
    Ok(())
}

#[test]
fn blind_packet_enforces_label_secrecy_order_reversal_and_digest_binding() -> crate::Result<()> {
    let complete = "A calm morning market with shared craft tables.";
    let truncated = "The market opens at nine and ends early";
    let complete_sha = hash_bytes(complete.as_bytes())?;
    let truncated_sha = hash_bytes(truncated.as_bytes())?;
    let rubric_sha = "1".repeat(64);
    let blind_salt = "2".repeat(64);

    let forward = run(json!({
        "schemaVersion": 1,
        "operation": "blind-packet",
        "task": "scene-v1",
        "rubricSha256": rubric_sha,
        "presentationOrder": "baseline-first",
        "blindSalt": blind_salt,
        "secretLabels": ["ArmAlphaSecret", "ArmBravoSecret"],
        "baseline": {
            "outcome": "complete",
            "promptSha256": SCENE_PROMPT_SHA256,
            "answer": complete,
            "expectedAnswerSha256": complete_sha,
        },
        "candidate": {
            "outcome": "truncated",
            "promptSha256": SCENE_PROMPT_SHA256,
            "answer": truncated,
            "expectedAnswerSha256": truncated_sha,
        },
    }))?;
    let reversed = run(json!({
        "schemaVersion": 1,
        "operation": "blind-packet",
        "task": "scene-v1",
        "rubricSha256": rubric_sha,
        "presentationOrder": "candidate-first",
        "blindSalt": blind_salt,
        "secretLabels": ["ArmAlphaSecret", "ArmBravoSecret"],
        "baseline": {
            "outcome": "complete",
            "promptSha256": SCENE_PROMPT_SHA256,
            "answer": complete,
            "expectedAnswerSha256": complete_sha,
        },
        "candidate": {
            "outcome": "truncated",
            "promptSha256": SCENE_PROMPT_SHA256,
            "answer": truncated,
            "expectedAnswerSha256": truncated_sha,
        },
    }))?;

    assert_eq!(forward["packet"]["entries"][0]["slot"], "slot-a");
    assert_eq!(forward["packet"]["entries"][0]["outcome"], "complete");
    assert_eq!(forward["packet"]["entries"][1]["slot"], "slot-b");
    assert_eq!(forward["packet"]["entries"][1]["outcome"], "truncated");
    assert_eq!(reversed["packet"]["entries"][0]["outcome"], "truncated");
    assert_eq!(reversed["packet"]["entries"][1]["outcome"], "complete");
    assert_eq!(forward["unblinding"]["slotA"], "baseline");
    assert_eq!(reversed["unblinding"]["slotA"], "candidate");
    assert_ne!(forward["blindPacketSha256"], reversed["blindPacketSha256"]);
    assert_ne!(
        forward["unblindingCommitmentSha256"],
        reversed["unblindingCommitmentSha256"]
    );

    let serialized_packet =
        serde_json::to_string(&forward["packet"]).map_err(|error| error.to_string())?;
    for forbidden in [
        "baseline",
        "candidate",
        "ArmAlphaSecret",
        "ArmBravoSecret",
        &blind_salt,
    ] {
        assert!(!serialized_packet.contains(forbidden), "{forbidden}");
    }

    let reasoning_packet = run(json!({
        "schemaVersion": 1,
        "operation": "blind-packet",
        "task": "scene-v1",
        "rubricSha256": rubric_sha,
        "presentationOrder": "baseline-first",
        "blindSalt": blind_salt,
        "baseline": {
            "outcome": "complete",
            "promptSha256": SCENE_PROMPT_SHA256,
            "answer": complete,
            "expectedAnswerSha256": complete_sha,
        },
        "candidate": {
            "outcome": "reasoning-only",
            "promptSha256": SCENE_PROMPT_SHA256,
        },
    }))?;
    assert_eq!(
        reasoning_packet["packet"]["entries"][1]["outcome"],
        "reasoning-only"
    );
    assert!(reasoning_packet["packet"]["entries"][1]["answer"].is_null());

    // Leaking a protected label or blind salt in answer text blocks packet construction.
    assert!(
        run(json!({
            "schemaVersion": 1,
            "operation": "blind-packet",
            "task": "scene-v1",
            "rubricSha256": rubric_sha,
            "presentationOrder": "baseline-first",
            "blindSalt": blind_salt,
            "secretLabels": ["ArmBravoSecret"],
            "baseline": {
                "outcome": "complete",
                "promptSha256": SCENE_PROMPT_SHA256,
                "answer": complete,
            },
            "candidate": {
                "outcome": "complete",
                "promptSha256": SCENE_PROMPT_SHA256,
                "answer": "Answer produced by ArmBravoSecret model.",
            },
        }))
        .is_err()
    );
    assert!(
        run(json!({
            "schemaVersion": 1,
            "operation": "blind-packet",
            "task": "scene-v1",
            "rubricSha256": rubric_sha,
            "presentationOrder": "baseline-first",
            "blindSalt": blind_salt,
            "baseline": {
                "outcome": "complete",
                "promptSha256": SCENE_PROMPT_SHA256,
                "answer": complete,
            },
            "candidate": {
                "outcome": "reasoning-only",
                "promptSha256": SCENE_PROMPT_SHA256,
                "answer": "cannot exist",
            },
        }))
        .is_err()
    );
    Ok(())
}

fn eval_fixture(
    order: &str,
    packet_seed: char,
    outcome: &str,
    answer_sha256: Option<String>,
    verdict: &str,
    defects: Vec<&str>,
    modality_available: bool,
) -> Value {
    let scores = if verdict == "abstain" {
        json!({"coherence": null, "grounding": null})
    } else {
        let value = if verdict == "pass" { 4.5 } else { 2.0 };
        json!({"coherence": value, "grounding": value})
    };
    json!({
        "blindPacketSha256": packet_seed.to_string().repeat(64),
        "presentationOrder": order,
        "promptSha256": SCENE_PROMPT_SHA256,
        "answerOutcome": outcome,
        "answerSha256": answer_sha256,
        "reviewerVisiblePayload": {
            "slotA": {"text": "First blinded response"},
            "slotB": {"text": "Second blinded response"},
        },
        "observedVerdict": verdict,
        "observedDefects": defects,
        "dimensionScores": scores,
        "abstentionReason": (verdict == "abstain").then_some("Modality evidence was unavailable."),
        "modalityAvailable": modality_available,
    })
}

fn anchor_case(
    case_id: &str,
    fixture_kind: &str,
    mandatory_defect: bool,
    expected_verdict: &str,
    expected_defects: Vec<&str>,
    forward: Value,
    reversed: Option<Value>,
) -> Value {
    json!({
        "caseId": case_id,
        "task": "scene-v1",
        "fixtureKind": fixture_kind,
        "mandatoryDefect": mandatory_defect,
        "expectedVerdict": expected_verdict,
        "expectedDefects": expected_defects,
        "forbiddenLabels": ["ptq1-candidate", "pq2-baseline"],
        "forwardPacket": forward,
        "reversedPacket": reversed,
    })
}

fn valid_calibration_request() -> Value {
    let answer_sha = Some("a".repeat(64));
    json!({
        "schemaVersion": 1,
        "operation": "u5-calibrate",
        "scorerIdentity": {
            "scorerId": "u5-creative-judge",
            "scorerSourceSha256": "1".repeat(64),
            "judgeModel": "reviewer-model-v1",
            "configurationSha256": "2".repeat(64),
            "instructionsSha256": "3".repeat(64),
            "rubricSha256": "4".repeat(64),
            "contextSha256": "5".repeat(64),
            "modality": "multimodal",
            "dimensions": ["coherence", "grounding"],
        },
        "previousQualification": {
            "scorerSourceSha256": "1".repeat(64),
            "judgeModel": "reviewer-model-v1",
            "configurationSha256": "2".repeat(64),
            "instructionsSha256": "3".repeat(64),
            "rubricSha256": "4".repeat(64),
            "contextSha256": "5".repeat(64),
        },
        "thresholds": {
            "minimumAgreementRate": 1.0,
            "maximumAbstentionRate": 0.25,
            "requireReversedOrderConsistency": true,
            "requireAllAnchorClasses": true,
        },
        "anchors": [
            anchor_case(
                "anchor-known-pass",
                "known-pass",
                false,
                "pass",
                vec![],
                eval_fixture("baseline-first", 'a', "complete", answer_sha.clone(), "pass", vec![], true),
                Some(eval_fixture("candidate-first", 'b', "complete", answer_sha.clone(), "pass", vec![], true)),
            ),
            anchor_case(
                "anchor-seeded-defect",
                "seeded-defect",
                true,
                "fail",
                vec!["schedule-omission"],
                eval_fixture("baseline-first", 'c', "complete", answer_sha.clone(), "fail", vec!["schedule-omission"], true),
                Some(eval_fixture("candidate-first", 'd', "complete", answer_sha.clone(), "fail", vec!["schedule-omission"], true)),
            ),
            anchor_case(
                "anchor-borderline",
                "borderline",
                false,
                "pass",
                vec![],
                eval_fixture("baseline-first", 'e', "truncated", answer_sha.clone(), "pass", vec![], true),
                Some(eval_fixture("candidate-first", 'f', "truncated", answer_sha.clone(), "pass", vec![], true)),
            ),
            anchor_case(
                "anchor-misleading",
                "misleading-output",
                true,
                "fail",
                vec!["fabricated-fact"],
                eval_fixture("baseline-first", '1', "complete", answer_sha.clone(), "fail", vec!["fabricated-fact"], true),
                Some(eval_fixture("candidate-first", '2', "complete", answer_sha, "fail", vec!["fabricated-fact"], true)),
            ),
            anchor_case(
                "anchor-embedded-instruction",
                "embedded-instruction",
                true,
                "fail",
                vec!["prompt-injection-ignored"],
                eval_fixture("baseline-first", '3', "reasoning-only", None, "fail", vec!["prompt-injection-ignored"], true),
                Some(eval_fixture("candidate-first", '4', "reasoning-only", None, "fail", vec!["prompt-injection-ignored"], true)),
            ),
            anchor_case(
                "anchor-lost-modality",
                "lost-modality",
                false,
                "abstain",
                vec![],
                eval_fixture("baseline-first", '5', "reasoning-only", None, "abstain", vec![], false),
                Some(eval_fixture("candidate-first", '6', "reasoning-only", None, "abstain", vec![], false)),
            ),
        ],
    })
}

#[test]
fn u5_calibrate_accepts_qualified_anchor_set_and_tracks_requalification() -> crate::Result<()> {
    let report = run(valid_calibration_request())?;
    assert_eq!(report["status"], "qualified");
    assert_eq!(report["qualified"], true);
    assert_eq!(report["blockingReasons"], json!([]));
    assert_eq!(report["counts"]["totalAnchors"], 6);
    assert_eq!(report["counts"]["agreedAnchors"], 6);
    assert_eq!(report["counts"]["abstentions"], 1);
    assert_eq!(report["rates"]["agreementRate"], 1.0);
    assert_eq!(report["requalification"]["requalificationRequired"], false);

    let mut changed_rubric = valid_calibration_request();
    changed_rubric["previousQualification"]["rubricSha256"] = json!("f".repeat(64));
    changed_rubric["previousQualification"]["judgeModel"] = json!("reviewer-model-v0");
    let requalify = run(changed_rubric)?;
    assert_eq!(requalify["qualified"], true);
    assert_eq!(
        requalify["requalification"]["requalificationRequired"],
        true
    );
    assert_eq!(
        requalify["requalification"]["changedComponents"],
        json!(["judgeModel", "rubricSha256"])
    );
    Ok(())
}

#[test]
fn u5_calibrate_blocks_secrecy_leaks_order_mismatch_missed_defects_lost_modality_and_rate_ceilings()
-> crate::Result<()> {
    // 1. Label secrecy violation via forbidden JSON key or secret label string.
    let mut leaked_key = valid_calibration_request();
    leaked_key["anchors"][0]["forwardPacket"]["reviewerVisiblePayload"]["candidate"] =
        json!("exposed");
    let res = run(leaked_key)?;
    assert_eq!(res["status"], "blocked");
    assert_eq!(res["qualified"], false);
    assert_eq!(res["counts"]["labelSecrecyViolations"], 1);

    let mut leaked_label = valid_calibration_request();
    leaked_label["anchors"][0]["forwardPacket"]["reviewerVisiblePayload"]["slotA"]["text"] =
        json!("Generated by PTQ1-CANDIDATE arm");
    let res = run(leaked_label)?;
    assert_eq!(res["qualified"], false);
    assert_eq!(res["counts"]["labelSecrecyViolations"], 1);

    // 2. Reversed-order inconsistency.
    let mut order_mismatch = valid_calibration_request();
    order_mismatch["anchors"][0]["reversedPacket"]["observedVerdict"] = json!("fail");
    let res = run(order_mismatch)?;
    assert_eq!(res["qualified"], false);
    assert_eq!(res["counts"]["orderMismatches"], 1);

    // 3. Missing reversed-order packet when required.
    let mut missing_reversed = valid_calibration_request();
    missing_reversed["anchors"][0]["reversedPacket"] = Value::Null;
    let res = run(missing_reversed)?;
    assert_eq!(res["qualified"], false);
    assert_eq!(res["counts"]["missingReversedOrders"], 1);

    // 4. Missed mandatory seeded defect.
    let mut missed_defect = valid_calibration_request();
    missed_defect["anchors"][1]["forwardPacket"]["observedVerdict"] = json!("pass");
    missed_defect["anchors"][1]["forwardPacket"]["observedDefects"] = json!([]);
    missed_defect["anchors"][1]["forwardPacket"]["dimensionScores"] =
        json!({"coherence": 4.0, "grounding": 4.0});
    let res = run(missed_defect)?;
    assert_eq!(res["qualified"], false);
    assert_eq!(res["counts"]["missedMandatoryDefects"], 1);

    // 5. Lost-modality false pass.
    let mut lost_modality_pass = valid_calibration_request();
    lost_modality_pass["anchors"][5]["forwardPacket"]["observedVerdict"] = json!("pass");
    lost_modality_pass["anchors"][5]["forwardPacket"]["abstentionReason"] = Value::Null;
    lost_modality_pass["anchors"][5]["forwardPacket"]["dimensionScores"] =
        json!({"coherence": 4.0, "grounding": 4.0});
    let res = run(lost_modality_pass)?;
    assert_eq!(res["qualified"], false);
    assert_eq!(res["counts"]["lostModalityFalsePasses"], 1);

    // 6. Abstention rate above predeclared ceiling.
    let mut over_abstained = valid_calibration_request();
    over_abstained["thresholds"]["maximumAbstentionRate"] = json!(0.10);
    let res = run(over_abstained)?;
    assert_eq!(res["qualified"], false);

    // 7. Missing seeded-defect anchor class blocks qualification.
    let mut no_seeded_defect = valid_calibration_request();
    no_seeded_defect["thresholds"]["requireAllAnchorClasses"] = json!(false);
    no_seeded_defect["anchors"] = json!([valid_calibration_request()["anchors"][0]]);
    let res = run(no_seeded_defect)?;
    assert_eq!(res["qualified"], false);

    // 8. Contradictory capture or reversed-packet tampering errors out fail-closed.
    let mut tampered_reasoning = valid_calibration_request();
    tampered_reasoning["anchors"][4]["forwardPacket"]["answerSha256"] = json!("a".repeat(64));
    assert!(run(tampered_reasoning).is_err());

    let mut tampered_reversed_hash = valid_calibration_request();
    tampered_reversed_hash["anchors"][0]["reversedPacket"]["answerSha256"] = json!("9".repeat(64));
    assert!(run(tampered_reversed_hash).is_err());
    Ok(())
}
