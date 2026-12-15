use super::*;

fn identify(rendered_input: &str, token_ids: &[u32]) -> crate::Result<Value> {
    run(json!({
        "schemaVersion": 1,
        "operation": "identify",
        "renderedInput": rendered_input,
        "tokenIds": token_ids
    }))
}

pub(super) fn fixture() -> crate::Result<Value> {
    let mut cases = Vec::new();
    for (group, split) in ["fit", "development", "held-out"].into_iter().enumerate() {
        for (index, category) in ["dialogue", "creative-prose", "instructions"]
            .into_iter()
            .enumerate()
        {
            let token = u32::try_from(group * 3 + index).map_err(|error| error.to_string())?;
            let identity = identify(&format!("Unicode input {token} 日本語"), &[token, 11])?;
            cases.push(json!({
                "sampleId": format!("s{token}"),
                "groupId": format!("g{token}"),
                "split": split,
                "category": category,
                "renderedInputSha256": identity["renderedInputSha256"],
                "tokenIdsSha256": identity["tokenIdsSha256"],
                "tokenCount": identity["tokenCount"],
                "containsUnicode": identity["containsUnicode"],
                "historyTurns": index,
                "enableThinking": index == 1,
                "reasoningEffort": if index == 1 { Some("xhigh") } else { None }
            }));
        }
    }
    Ok(json!({
        "schemaVersion": 1,
        "operation": "plan",
        "source": {
            "modelSha256": "103a11c94324029d8bae3f8152f30bba414730064cfb77438f8589db72e1aa85",
            "runtimeSha256": "b".repeat(64),
            "runtimeSourceCommit": "c".repeat(40),
            "templateSha256": "d".repeat(64),
            "tokenizerMetadataSha256": "e".repeat(64),
            "adapterSha256": null,
            "adapterScaleBits": "00000000",
            "graphIdentity": "w8-test-graph",
            "executionProfile": EXECUTION_PROFILE
        },
        "heldOutPacketSha256": "f".repeat(64),
        "cases": cases,
        "capture": {
            "layer": 15,
            "omittedGroups": [2, 3],
            "sequences": [
                {"sampleId": "s0", "groupId": "g0", "split": "fit",
                    "tokenIds": [0, 11], "captureTokenIndices": [0, 1]},
                {"sampleId": "s3", "groupId": "g3", "split": "development",
                    "tokenIds": [3, 11], "captureTokenIndices": [1]}
            ]
        }
    }))
}

#[test]
fn schema_two_binds_explicit_representation_adapter_and_scale() -> crate::Result<()> {
    let mut plan = fixture()?;
    let lock: Value = serde_json::from_str(BONSAI_25_MODEL_LOCK).map_err(|e| e.to_string())?;
    plan["schemaVersion"] = json!(2);
    for variant in ["pq2", "ptq1"] {
        let entry = &lock["variants"][variant];
        plan["source"]["weightRepresentation"] = entry["representation"].clone();
        plan["source"]["modelSha256"] = entry["sha256"].clone();
        plan["source"]["adapterSha256"] = json!("a".repeat(64));
        plan["source"]["adapterScaleBits"] = json!("3f800000");
        assert_eq!(
            run(plan.clone())?["weightRepresentation"],
            entry["representation"]
        );
        let mut wrong = plan.clone();
        wrong["source"]["modelSha256"] = json!("0".repeat(64));
        assert!(run(wrong).is_err());
        for bits in ["3f80", "7f800000", "40400000"] {
            let mut wrong = plan.clone();
            wrong["source"]["adapterScaleBits"] = json!(bits);
            assert!(run(wrong).is_err());
        }
    }
    plan["schemaVersion"] = json!(1);
    assert!(run(plan).is_err());
    Ok(())
}

#[test]
fn rejects_positional_calibration_plan_records() -> crate::Result<()> {
    let request = fixture()?;
    for (record_path, fields) in [
        (
            "/source",
            &[
                "modelSha256",
                "runtimeSha256",
                "runtimeSourceCommit",
                "templateSha256",
                "tokenizerMetadataSha256",
                "adapterSha256",
                "adapterScaleBits",
                "graphIdentity",
                "executionProfile",
            ][..],
        ),
        (
            "/cases/0",
            &[
                "sampleId",
                "groupId",
                "split",
                "category",
                "renderedInputSha256",
                "tokenIdsSha256",
                "tokenCount",
                "historyTurns",
                "containsUnicode",
                "enableThinking",
                "reasoningEffort",
            ][..],
        ),
        ("/capture", &["layer", "omittedGroups", "sequences"][..]),
        (
            "/capture/sequences/0",
            &[
                "sampleId",
                "groupId",
                "split",
                "tokenIds",
                "captureTokenIndices",
            ][..],
        ),
    ] {
        let mut positional = request.clone();
        let record = positional
            .pointer_mut(record_path)
            .ok_or("Missing calibration fixture record.")?;
        *record = Value::Array(fields.iter().map(|&field| record[field].clone()).collect());
        assert!(
            matches!(run(positional), Err(error) if error == "Calibration plan records must use named object fields."),
            "{record_path}"
        );
    }
    Ok(())
}

#[test]
fn admits_one_bounded_capture_and_rejects_split_leaks() -> crate::Result<()> {
    let request = fixture()?;
    let receipt = run(request.clone())?;
    assert_eq!(receipt["capture"]["evaluatedTokens"], 8);
    assert_eq!(receipt["capture"]["retainedRows"], 3);
    assert_eq!(receipt, run(request.clone())?);
    assert!(!receipt.to_string().contains("tokenIds"));
    assert!(!receipt.to_string().contains("Unicode input"));
    assert_eq!(run(request.clone())?["caseCount"], 9);
    let mut different = request.clone();
    different["source"]["templateSha256"] = json!("4".repeat(64));
    assert_ne!(receipt["manifestSha256"], run(different)?["manifestSha256"]);
    for field in ["groupId", "renderedInputSha256", "tokenIdsSha256"] {
        let mut leaked = request.clone();
        leaked["cases"][6][field] = request["cases"][0][field].clone();
        assert!(run(leaked).is_err(), "{field}");
    }
    for (pointer, value) in [
        ("/source/adapterScaleBits", json!("3f800000")),
        ("/cases/8/category", json!("dialogue")),
        ("/cases/8/reasoningEffort", json!("xhigh")),
        ("/capture/sequences/0/groupId", json!("g1")),
        ("/capture/sequences/0/split", json!("development")),
        ("/capture/sequences/0/tokenIds", json!([1, 11])),
        ("/capture/sequences/0/captureTokenIndices", json!([0, 2])),
        ("/capture/sequences/1/sampleId", json!("s6")),
        ("/capture/omittedGroups", json!([3, 2])),
    ] {
        let mut unsafe_request = request.clone();
        *unsafe_request
            .pointer_mut(pointer)
            .ok_or("Missing fixture field.")? = value;
        assert!(run(unsafe_request).is_err(), "{pointer}");
    }
    let mut at_limit = request.clone();
    let count = 64_u32;
    for (slot, case, start) in [(0_usize, 0_usize, 0_u32), (1, 3, 100)] {
        let token_ids = (start..start + count).collect::<Vec<_>>();
        at_limit["capture"]["sequences"][slot]["tokenIds"] = json!(token_ids);
        at_limit["cases"][case]["tokenCount"] = json!(count);
        at_limit["cases"][case]["tokenIdsSha256"] = json!(token_digest(&token_ids)?);
    }
    assert_eq!(run(at_limit.clone())?["capture"]["evaluatedTokens"], 256);
    let token_ids = (100_u32..165).collect::<Vec<_>>();
    at_limit["capture"]["sequences"][1]["tokenIds"] = json!(token_ids);
    at_limit["cases"][3]["tokenCount"] = json!(65);
    at_limit["cases"][3]["tokenIdsSha256"] = json!(token_digest(&token_ids)?);
    assert!(run(at_limit).is_err());
    let mut shared_prefix = request;
    shared_prefix["cases"][3]["tokenIdsSha256"] = json!(token_digest(&[0, 12])?);
    shared_prefix["capture"]["sequences"][1]["tokenIds"] = json!([0, 12]);
    shared_prefix["capture"]["sequences"][1]["captureTokenIndices"] = json!([0]);
    assert!(run(shared_prefix).is_err());
    let identity = identify("é", &[248_319, 0])?;
    assert_eq!(identity["containsUnicode"], true);
    assert_ne!(
        identity["renderedInputSha256"],
        identify("e\u{301}", &[248_319, 0])?["renderedInputSha256"]
    );
    assert_ne!(
        identity["tokenIdsSha256"],
        identify("é", &[0, 248_319])?["tokenIdsSha256"]
    );
    assert!(identify("a", &[248_320]).is_err());
    let duplicate = r#"{"operation":"identify","schemaVersion":1,"renderedInput":"a","renderedInput":"b","tokenIds":[1]}"#;
    assert!(
        crate::cli::request("calibration-manifest", &["--json".into(), duplicate.into()]).is_err()
    );
    Ok(())
}

fn enriched_fixture_with_texts(texts: [&str; 9]) -> crate::Result<(Value, Vec<Value>)> {
    let mut plan = fixture()?;
    let mut identities = Vec::new();
    for (index, text) in texts.iter().enumerate() {
        let token = u32::try_from(index).map_err(|error| error.to_string())?;
        let identity = identify(text, &[token, 11])?;
        plan["cases"][index]["renderedInputSha256"] = identity["renderedInputSha256"].clone();
        plan["cases"][index]["normalizedInputSha256"] = identity["normalizedInputSha256"].clone();
        plan["cases"][index]["lexicalShingleSha256s"] = identity["lexicalShingleSha256s"].clone();
        plan["cases"][index]["tokenIdsSha256"] = identity["tokenIdsSha256"].clone();
        plan["cases"][index]["tokenCount"] = identity["tokenCount"].clone();
        plan["cases"][index]["containsUnicode"] = identity["containsUnicode"].clone();
        identities.push(identity);
    }
    Ok((plan, identities))
}

#[test]
fn normalized_digest_folds_unicode_case_whitespace_and_punctuation() -> crate::Result<()> {
    let a = identify("  Hello,   WORLD!! \n", &[1, 2])?;
    let b = identify("hello world", &[3, 4])?;
    assert_ne!(a["renderedInputSha256"], b["renderedInputSha256"]);
    assert_eq!(a["normalizedInputSha256"], b["normalizedInputSha256"]);
    assert_eq!(a["lexicalShingleSha256s"], b["lexicalShingleSha256s"]);

    let german_lower = identify("Straßenbahn — Über 日本語!", &[5, 6])?;
    let german_upper = identify("STRASSENBAHN über, 日本語", &[7, 8])?;
    assert_ne!(
        german_lower["renderedInputSha256"],
        german_upper["renderedInputSha256"]
    );
    assert_eq!(
        german_lower["normalizedInputSha256"],
        german_upper["normalizedInputSha256"]
    );

    let combining = identify("Cafe\u{0301}s", &[9, 10])?;
    let plain = identify("CAFES", &[11, 12])?;
    assert_eq!(
        combining["normalizedInputSha256"],
        plain["normalizedInputSha256"]
    );

    let punctuation_only = identify("---   !!! ???", &[13, 14])?;
    assert_eq!(punctuation_only["lexicalShingleSha256s"], json!([]));
    Ok(())
}

#[test]
fn rejects_cross_split_normalized_duplicates_and_preserves_legacy_plans() -> crate::Result<()> {
    // Legacy schema-1 and schema-2 plans without normalized/shingle fields stay valid.
    let legacy = fixture()?;
    let legacy_receipt = run(legacy)?;
    assert_eq!(legacy_receipt["normalizedInputsVerified"], false);
    assert_eq!(legacy_receipt["lexicalShinglesVerified"], false);
    assert_eq!(legacy_receipt["semanticOverlapStatus"], "not-assessed");

    let disjoint_texts = [
        "Fit dialogue alpha harbor lantern 日本語",
        "Fit prose cedar canyon sparrow 日本語",
        "Fit instructions wrench gasket valve 日本語",
        "Development dialogue velvet compass orchard 日本語",
        "Development prose granite comet thistle 日本語",
        "Development instructions copper solder relay 日本語",
        "Heldout dialogue saffron glacier beacon 日本語",
        "Heldout prose cobalt meadow falcon 日本語",
        "Heldout instructions timber chisel plumb 日本語",
    ];
    let (clean_plan, _) = enriched_fixture_with_texts(disjoint_texts)?;
    let clean_receipt = run(clean_plan.clone())?;
    assert_eq!(clean_receipt["normalizedInputsVerified"], true);
    assert_eq!(clean_receipt["lexicalShinglesVerified"], true);
    assert_eq!(clean_receipt["semanticOverlapStatus"], "clear");

    // Partial omission of normalizedInputSha256 or lexicalShingleSha256s is rejected.
    for field in ["normalizedInputSha256", "lexicalShingleSha256s"] {
        let mut partial = clean_plan.clone();
        partial["cases"][4]
            .as_object_mut()
            .ok_or("Missing fixture case.")?
            .remove(field);
        assert!(run(partial).is_err(), "{field}");
    }

    // Cross-split normalized duplicate (case + punctuation + whitespace difference) is rejected
    // across fit/development, fit/held-out, and development/held-out, even with an overlap review.
    for (source_idx, target_idx) in [(0_usize, 3_usize), (0, 6), (3, 6)] {
        let mutated = format!(
            "  {}!! ",
            disjoint_texts[source_idx]
                .to_uppercase()
                .replace(' ', ",  ")
        );
        let mut texts = disjoint_texts;
        texts[target_idx] = &mutated;
        let (mut leaked, _) = enriched_fixture_with_texts(texts)?;
        assert!(
            run(leaked.clone()).is_err(),
            "cross-split normalized duplicate ({source_idx}, {target_idx})"
        );
        leaked["semanticOverlapReview"] = json!({
            "disposition": "resolved-disjoint",
            "reviewerId": "reviewer-a",
            "rationale": "Attempted waiver of normalized duplicate must fail."
        });
        assert!(run(leaked).is_err());
    }
    Ok(())
}

#[test]
fn lexical_shingle_overlap_requires_explicit_resolved_semantic_overlap_review() -> crate::Result<()>
{
    let overlapping_texts = [
        "Summarize the quarterly financial report for ACME Corp and note risks 日本語",
        "Fit prose cedar canyon sparrow river 日本語",
        "Fit instructions wrench gasket valve meter 日本語",
        "Development dialogue velvet compass orchard harbor 日本語",
        "Development prose granite comet thistle meadow 日本語",
        "Development instructions copper solder relay gauge 日本語",
        "Inspect the quarterly financial report for ACME Corp with key controls 日本語",
        "Heldout prose cobalt falcon beacon summit 日本語",
        "Heldout instructions timber chisel plumb level 日本語",
    ];
    let (base_plan, identities) = enriched_fixture_with_texts(overlapping_texts)?;

    let s0_shingles: Vec<String> =
        serde_json::from_value(identities[0]["lexicalShingleSha256s"].clone())
            .map_err(|error| error.to_string())?;
    let s6_shingles: Vec<String> =
        serde_json::from_value(identities[6]["lexicalShingleSha256s"].clone())
            .map_err(|error| error.to_string())?;
    let shared: Vec<String> = s0_shingles
        .into_iter()
        .filter(|digest| s6_shingles.contains(digest))
        .collect();
    assert!(!shared.is_empty());

    // Without review disposition, cross-split lexical shingle overlap is rejected.
    assert!(run(base_plan.clone()).is_err());

    // Unresolved, rejected, or contradicting "no-overlap-observed" dispositions are rejected.
    for bad_review in [
        json!({"disposition": "unresolved", "reviewerId": "reviewer-1", "rationale": "Pending."}),
        json!({"disposition": "rejected-overlap", "reviewerId": "reviewer-1", "rationale": "Leaked."}),
        json!({"disposition": "no-overlap-observed", "reviewerId": "reviewer-1", "rationale": "Missed overlap."}),
        json!({
            "disposition": "resolved-disjoint",
            "reviewerId": "reviewer-1",
            "rationale": "Missing resolvedPairs entry."
        }),
        json!({
            "disposition": "resolved-disjoint",
            "reviewerId": "reviewer-1",
            "rationale": "Incomplete shingle binding.",
            "resolvedPairs": [{
                "sampleIds": ["s0", "s6"],
                "sharedShingleSha256s": [&shared[0]],
                "disposition": "resolved-disjoint",
                "reviewerId": "reviewer-1",
                "rationale": "Only cited one of the shared shingles."
            }]
        }),
        json!({
            "disposition": "resolved-disjoint",
            "reviewerId": "reviewer-1",
            "rationale": "Pair itself marked unresolved.",
            "resolvedPairs": [{
                "sampleIds": ["s0", "s6"],
                "sharedShingleSha256s": shared,
                "disposition": "unresolved",
                "reviewerId": "reviewer-1",
                "rationale": "Needs follow-up."
            }]
        }),
    ] {
        let mut invalid = base_plan.clone();
        invalid["semanticOverlapReview"] = bad_review;
        assert!(run(invalid).is_err());
    }

    // Explicit resolved-disjoint disposition binding the exact overlapping pair & shingles passes.
    let mut resolved = base_plan;
    resolved["semanticOverlapReview"] = json!({
        "disposition": "resolved-disjoint",
        "reviewerId": "reviewer-1",
        "rationale": "Reviewed shared boilerplate; underlying company/period questions are distinct.",
        "resolvedPairs": [{
            "sampleIds": ["s6", "s0"],
            "sharedShingleSha256s": shared,
            "disposition": "resolved-disjoint",
            "reviewerId": "reviewer-1",
            "rationale": "Confirmed distinct tasks and answers despite shared 4-word frame."
        }]
    });
    let receipt = run(resolved.clone())?;
    assert_eq!(receipt["semanticOverlapStatus"], "resolved-disjoint");
    assert_eq!(receipt["lexicalShinglesVerified"], true);

    // Positional semanticOverlapReview array is rejected with the named-object-fields error.
    let mut positional = resolved;
    positional["semanticOverlapReview"] = json!(["resolved-disjoint", "reviewer-1", "rationale"]);
    assert!(
        matches!(run(positional), Err(error) if error == "Calibration plan records must use named object fields.")
    );

    // Manual semanticOverlapReview on a legacy plan: no-overlap-observed passes, unresolved fails.
    let mut manual_ok = fixture()?;
    manual_ok["semanticOverlapReview"] = json!({
        "disposition": "no-overlap-observed",
        "reviewerId": "reviewer-2",
        "rationale": "Independent human review confirmed no cross-split semantic overlap."
    });
    assert_eq!(
        run(manual_ok)?["semanticOverlapStatus"],
        "no-overlap-observed"
    );

    let mut manual_unresolved = fixture()?;
    manual_unresolved["semanticOverlapReview"] = json!({
        "disposition": "unresolved",
        "reviewerId": "reviewer-2",
        "rationale": "Pending review."
    });
    assert!(run(manual_unresolved).is_err());
    Ok(())
}
