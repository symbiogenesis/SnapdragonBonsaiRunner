use super::*;

#[test]
fn capacity_projection_charges_affine_metadata_and_rollback_at_equal_occupancy() -> crate::Result<()>
{
    let projection =
        |tokens| run(json!({"operation":"capacity-projection", "occupiedTokens":tokens}));
    let report = projection(65_536)?;
    assert_eq!(report["status"], "payload-projection-only");
    assert_eq!(report["k4v4"]["oneCopyBytes"], 1_107_296_256_u64);
    assert_eq!(report["k4v3"]["oneCopyBytes"], 973_078_528_u64);
    let affine = &report["k4AffineV2Head256F32MinStep"];
    assert_eq!(affine["bytesPerToken"], 13_056);
    assert_eq!(affine["oneCopyBytes"], 855_638_016_u64);
    assert_eq!(affine["twoCopyBytes"], 1_711_276_032_u64);
    assert!(projection(0).is_err());
    assert!(projection(MODEL_CONTEXT_TOKENS + 1).is_err());
    Ok(())
}

fn fixture() -> crate::Result<(Value, Value, Value)> {
    let prompts = [
        "Find the archive key.",
        "Follow the format.",
        "Continue the scene.",
    ];
    let ids = json!({"runnerRevision": "a".repeat(40), "prismRevision": "b".repeat(40),
        "runtimeSha256": "c".repeat(64),
        "modelSha256": "103a11c94324029d8bae3f8152f30bba414730064cfb77438f8589db72e1aa85",
        "adapterProfile": "adapter-free", "adapterSha256": null, "templateSha256": "f".repeat(64),
        "compilerIdentity": "nightly-2026-11-29 aarch64-pc-windows-msvc",
        "deviceIdentity": "owner-device-1", "processorName": "Snapdragon X2 Elite Extreme",
        "driverIdentity": "reviewed-driver-1", "codecIdentity": "1".repeat(64),
        "samplerSha256": "2".repeat(64), "adapterScale": null, "seed": 42,
        "contextTokens": 8192, "maxCompletionTokens": 256, "rowWorkers": 4,
        "projectionBackend": "cpu"});
    let names = ["deep-retrieval", "instructions", "creative-continuation"];
    let declaration = json!({"identities": ids, "candidateAuthorId": "author", "captureProducerId": "producer", "workloads": names.iter().zip(prompts)
        .map(|(id, prompt)| json!({"id": id, "promptSha256": sha256(prompt.as_bytes()),
            "rubricSha256": sha256(format!("Frozen rubric for {id}").as_bytes()),
            "objectiveChecks": ["task-completed"]})).collect::<Vec<_>>()});
    let plan = run(json!({"operation": "plan", "declaration": declaration}))?;
    let arm = |profile: &str, input_tokens: u32, private: u64, kv: u64, milliseconds: u32| {
        let answer = if profile == "f16" {
            "The answer is amber."
        } else {
            "Amber is the answer."
        };
        json!({
        "identities": ids, "kvCache": profile,
        "graphIdentity": format!("model:swift-graph:kv-{profile}:gdn-f32"),
        "inputTokens": input_tokens, "generatedTokens": 16, "occupiedTokens": input_tokens + 16,
        "complete": true, "answer": answer, "answerSha256": sha256(answer.as_bytes()),
        "peakPrivateBytes": private, "peakKvBytes": kv, "kvObservationTokens": input_tokens, "extraFailedOrRetriedRequests": 0, "endToEndMilliseconds": milliseconds,
        "powerBefore": {"acConnected": true, "batterySaver": false, "batteryPercent": 80},
        "powerAfter": {"acConnected": true, "batterySaver": false, "batteryPercent": 80},
        "uninterruptedPowerObserved": true})
    };
    let pairs = names.iter().zip(prompts).map(|(id, prompt)| json!({
        "id": id, "prompt": prompt,
        "baseline": arm("f16", if *id == "deep-retrieval" {7200} else {100},
            8_u64 << 30, 450_u64 << 20, 1000),
        "candidate": arm("rsq4", if *id == "deep-retrieval" {7200} else {100},
            (8_u64 << 30) - (256_u64 << 20), 120_u64 << 20, 1050),
        "quality": [],
        "objectiveChecks": [{"id": "task-completed", "baselinePassed": true, "candidatePassed": true}]
    })).collect::<Vec<_>>();
    let mut evidence = json!({"planSha256": plan["planSha256"],
        "controls": {"exactPackedRestore": true, "cancellationRecovery": true,
            "editedPrefixRecovery": true, "adapterScaleRecovery": true,
            "explicitF16Rollback": true, "ownedCleanup": true, "noFullHistoryMirror": true, "comparableWholeTaskMemoryCoverage": true}, "pairs": pairs});
    let mut pins = Vec::new();
    for index in 0..3 {
        let pair = &mut evidence["pairs"][index];
        let rubric = declaration["workloads"][index]["rubricSha256"].clone();
        let mut assessments = Vec::new();
        let mut pair_pins = Vec::new();
        for (reviewer, [first, second]) in [
            ("reviewer-1", ["baseline", "candidate"]),
            ("reviewer-2", ["candidate", "baseline"]),
        ] {
            let answers = [first, second].map(|arm| {
                json!({
                    "answer": pair[arm]["answer"],
                    "answerSha256": pair[arm]["answerSha256"]
                })
            });
            let packet = run(json!({"operation": "blind-packet", "packet": {
                "planSha256": plan["planSha256"], "workloadId": pair["id"], "prompt": pair["prompt"],
                "rubricSha256": rubric, "answers": answers}}))?;
            let assessment = json!({"reviewMethod": "independent-agent", "reviewerId": reviewer,
            "reviewerModel": "test-review-agent", "reviewerConfigurationSha256": "a".repeat(64),
            "rubricSha256": rubric, "blindPacketSha256": packet["blindPacketSha256"],
            "answers": answers.map(|answer| json!({
                "answerSha256": answer["answerSha256"], "judgment": {
                    "status": "scored", "usefulness": 4, "materialDefect": false,
                    "observation": "Task completed.", "supportingPassage": answer["answer"]
                }
            }))});
            let decision = run(json!({"operation": "review-identity", "assessment": assessment}))?;
            pair_pins.push(
                json!({"firstArm": first, "blindPacketSha256": packet["blindPacketSha256"],
                "decisionSha256": decision["decisionSha256"]}),
            );
            assessments.push(assessment);
        }
        pair["quality"] = json!(assessments);
        pins.push(pair_pins);
    }
    Ok((declaration, evidence, json!(pins)))
}

#[test]
fn comparison_plan_keeps_active_pq2_compositions_separate() -> crate::Result<()> {
    let (mut declaration, _, _) = fixture()?;
    let plan = |value| run(json!({"operation": "plan", "declaration": value}));
    let adapter_free = plan(declaration.clone())?;
    declaration["identities"]["adapterProfile"] = json!("daisyrose");
    assert!(plan(declaration.clone()).is_err());
    declaration["identities"]["adapterSha256"] =
        json!("ba307a5f60372c69c2f4b773cc04771933a5db16b09aa5bc754b05743a7bc5d0");
    declaration["identities"]["adapterScale"] = json!(1.0);
    let daisyrose = plan(declaration.clone())?;
    assert_ne!(daisyrose["planSha256"], adapter_free["planSha256"]);
    declaration["identities"]["adapterScale"] = json!(1.3);
    assert!(plan(declaration.clone()).is_err());
    declaration["identities"]["adapterScale"] = json!(1.0);
    declaration["identities"]["modelSha256"] = json!("d".repeat(64));
    assert!(plan(declaration).is_err());
    Ok(())
}

// Synthetic losing/abstaining decisions are frozen independently for each test.
// Tamper tests deliberately retain the original pins.
fn refrozen_pins(evidence: &Value, mut pins: Value) -> crate::Result<Value> {
    for pair in 0..3 {
        for reviewer in 0..2 {
            let decision = run(json!({"operation": "review-identity",
                "assessment": evidence["pairs"][pair]["quality"][reviewer]}))?;
            pins[pair][reviewer]["decisionSha256"] = decision["decisionSha256"].clone();
        }
    }
    Ok(pins)
}

#[test]
fn review_retains_no_go_results_and_rejects_tampered_or_incomplete_pairs() -> crate::Result<()> {
    let (declaration, evidence, pins) = fixture()?;
    let evaluate = |value, review_pins| {
        run(json!({"operation": "review", "declaration": declaration,
        "evidence": value, "reviewPins": review_pins}))
    };
    let result = evaluate(evidence.clone(), pins.clone())?;
    assert_eq!(result["status"], "packet-gates-met");
    assert_eq!(result["promotionApplied"], false);
    for (pointer, value) in [
        ("/controls/exactPackedRestore", json!(false)),
        ("/pairs/0/candidate/peakPrivateBytes", json!(8_u64 << 30)),
        ("/pairs/0/candidate/peakKvBytes", json!(400_u64 << 20)),
        ("/pairs/1/candidate/endToEndMilliseconds", json!(1101)),
        ("/pairs/2/objectiveChecks/0/candidatePassed", json!(false)),
    ] {
        let mut losing = evidence.clone();
        *losing
            .pointer_mut(pointer)
            .ok_or("Missing fixture field.")? = value;
        let result = evaluate(losing, pins.clone())?;
        assert_eq!(result["status"], "no-go", "{pointer}");
        assert_eq!(result["pairs"].as_array().map(Vec::len), Some(3));
    }
    for (pointer, value) in [
        ("/planSha256", json!("0".repeat(64))),
        ("/pairs/0/prompt", json!("different input")),
        ("/pairs/0/candidate/answer", json!("changed bytes")),
        (
            "/pairs/0/candidate/identities/modelSha256",
            json!("0".repeat(64)),
        ),
        ("/pairs/0/candidate/complete", json!(false)),
        ("/pairs/0/candidate/inputTokens", json!(u32::MAX)),
        ("/pairs/0/candidate/inputTokens", json!(8000)),
        ("/pairs/0/candidate/kvObservationTokens", json!(7199)),
        ("/pairs/0/candidate/extraFailedOrRetriedRequests", json!(1)),
        (
            "/pairs/0/quality/0/answers/1/answerSha256",
            json!("0".repeat(64)),
        ),
        ("/pairs/0/quality/0/answers/1/judgment/usefulness", json!(5)),
        ("/pairs/0/quality/0/reviewerId", json!("producer")),
        (
            "/pairs/0/objectiveChecks/0/id",
            json!("different criterion"),
        ),
    ] {
        let mut invalid = evidence.clone();
        *invalid
            .pointer_mut(pointer)
            .ok_or("Missing fixture field.")? = value;
        assert!(evaluate(invalid, pins.clone()).is_err(), "{pointer}");
    }
    let mut capacity_only = evidence;
    capacity_only["pairs"][0]["candidate"]["powerAfter"]["acConnected"] = Value::Null;
    capacity_only["pairs"][0]["candidate"]["endToEndMilliseconds"] = json!(2000);
    let result = evaluate(capacity_only, pins)?;
    assert_eq!(result["status"], "pending");
    assert_eq!(result["responsivenessEvidencePending"], true);
    assert_eq!(result["pairs"][0]["qualifiedLatencyPassed"], Value::Null);
    assert_eq!(result["pairs"][0]["cacheMemoryPassed"], true);
    assert_eq!(result["pairs"][0]["qualityPassed"], true);
    Ok(())
}

#[test]
fn blinded_reviews_require_both_verdicts_and_independent_frozen_provenance() -> crate::Result<()> {
    let (declaration, evidence, pins) = fixture()?;
    let evaluate = |value, review_pins| {
        run(json!({"operation": "review", "declaration": declaration,
        "evidence": value, "reviewPins": review_pins}))
    };
    for (field, bad) in [("usefulness", json!(2)), ("materialDefect", json!(true))] {
        let mut losing = evidence.clone();
        losing["pairs"][1]["quality"][0]["answers"][1]["judgment"][field] = bad.clone();
        let disagree = evaluate(losing.clone(), refrozen_pins(&losing, pins.clone())?)?;
        assert_eq!(disagree["status"], "pending");
        losing["pairs"][1]["quality"][1]["answers"][0]["judgment"][field] = bad;
        assert_eq!(
            evaluate(losing.clone(), refrozen_pins(&losing, pins.clone())?)?["status"],
            "no-go"
        );
    }
    let mut losing_mean = evidence.clone();
    for pair in 0..2 {
        losing_mean["pairs"][pair]["quality"][0]["answers"][1]["judgment"]["usefulness"] = json!(3);
        losing_mean["pairs"][pair]["quality"][1]["answers"][0]["judgment"]["usefulness"] = json!(3);
    }
    assert_eq!(
        evaluate(
            losing_mean.clone(),
            refrozen_pins(&losing_mean, pins.clone())?
        )?["status"],
        "no-go"
    );
    let mut abstained = evidence.clone();
    abstained["pairs"][1]["quality"][0]["answers"][1]["judgment"] =
        json!({"status": "abstained", "reason": "Insufficient context."});
    assert_eq!(
        evaluate(abstained.clone(), refrozen_pins(&abstained, pins.clone())?)?["status"],
        "pending"
    );

    let mut missing = evidence.clone();
    missing["pairs"][0]["quality"] = json!([]);
    let mut missing_pins = pins.clone();
    missing_pins[0] = json!([]);
    assert_eq!(evaluate(missing, missing_pins)?["status"], "pending");

    let mut duplicate = evidence.clone();
    for pair in 0..3 {
        duplicate["pairs"][pair]["quality"][1]["reviewerId"] = json!("reviewer-1");
    }
    assert!(evaluate(duplicate.clone(), refrozen_pins(&duplicate, pins.clone())?).is_err());
    let mut same_order = pins.clone();
    same_order[0][1]["firstArm"] = json!("baseline");
    assert!(evaluate(evidence.clone(), same_order).is_err());
    let mut wrong_rubric = evidence.clone();
    wrong_rubric["pairs"][0]["quality"][0]["rubricSha256"] = json!("0".repeat(64));
    assert!(
        evaluate(
            wrong_rubric.clone(),
            refrozen_pins(&wrong_rubric, pins.clone())?
        )
        .is_err()
    );
    let mut ungrounded = evidence.clone();
    ungrounded["pairs"][0]["quality"][0]["answers"][1]["judgment"]["supportingPassage"] =
        json!("invented passage");
    assert!(
        evaluate(
            ungrounded.clone(),
            refrozen_pins(&ungrounded, pins.clone())?
        )
        .is_err()
    );
    let mut producer = evidence;
    for pair in 0..3 {
        producer["pairs"][pair]["quality"][1]["reviewerId"] = json!("author");
    }
    assert!(evaluate(producer.clone(), refrozen_pins(&producer, pins)?).is_err());
    Ok(())
}
