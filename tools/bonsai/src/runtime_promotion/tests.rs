use super::*;

fn policy_fixture() -> crate::Result<Value> {
    policy(&"a".repeat(40), 1, None, WeightRepresentation::OriginalPq2)
}

fn evidence(policy: &Value) -> crate::Result<Value> {
    Ok(
        json!({"schemaVersion": 2, "policySha256": sha256(&serde_json::to_vec(policy).map_err(|error| error.to_string())?), "identities": policy["identities"], "gates": []}),
    )
}

fn bind_service(input: &mut Value, policy: &Value) -> crate::Result<()> {
    let record = input["gates"]
        .as_array_mut()
        .and_then(|records| {
            records
                .iter_mut()
                .find(|record| record["id"] == SERVICE_GATE)
        })
        .ok_or("Missing released service test record.")?;
    record["execution"]["revision"] = policy["identities"]["serviceHarnessRevision"].clone();
    record["testedRuntime"] = tested_runtime(policy);
    record["harness"] = json!({
        "workflowPath": ".github/workflows/private-service-acceptance.yml",
        "artifactId": "456",
        "artifactName": format!("private-service-check-{}-123-1", policy["identities"]["serviceHarnessRevision"].as_str().ok_or("Missing harness revision.")?),
        "package": record["report"]
    });
    Ok(())
}

#[test]
fn missing_evidence_stays_pending_and_policy_binds_standard_profile() -> crate::Result<()> {
    let policy = policy_fixture()?;
    let result = score(evidence(&policy)?, &policy, &std::env::temp_dir())?;
    assert_eq!(result["status"], "pending");
    assert_eq!(result["promotionReady"], false);
    assert_eq!(result["gates"].as_array().map(Vec::len), Some(GATES.len()));
    assert_eq!(result["profile"], policy["profile"]);
    assert_eq!(result["identities"], policy["identities"]);
    assert_eq!(result["policySha256"], evidence(&policy)?["policySha256"]);
    assert_eq!(
        result["gateCounts"],
        json!({"passed": 0, "pending": GATES.len(), "rejected": 0})
    );
    assert_eq!(result["deviceFamily"], Value::Null);
    assert_eq!(policy["identities"]["adapterScale"], 1.3);
    assert_eq!(policy["identities"]["contextTokens"], 8192);
    assert_eq!(policy["identities"]["maxCompletionTokens"], 4096);
    assert_eq!(policy["identities"]["nativeRowWorkers"], 1);
    assert_eq!(
        policy["identities"]["servingStatePolicy"],
        "reset-every-request"
    );
    assert!(
        policy["identities"]["adapterSha256"]
            .as_str()
            .is_some_and(|id| is_lower_hex(id, 64))
    );
    let plan = run(json!({"operation": "plan", "runnerRevision": "a".repeat(40)}))?;
    assert_eq!(plan["policy"], policy);
    assert_eq!(
        score(
            plan["evidenceTemplate"].clone(),
            &policy,
            &std::env::temp_dir()
        )?["status"],
        "pending"
    );
    Ok(())
}

#[test]
fn ptq1_plan_binds_export_rollback_and_all_independent_gates() -> crate::Result<()> {
    let pq2 = policy_fixture()?;
    let explicit_pq2 = run(json!({
        "operation": "plan", "runnerRevision": "a".repeat(40),
        "weightRepresentation": "original-PQ2_0"
    }))?;
    assert_eq!(explicit_pq2["policy"], pq2);
    let plan = run(json!({
        "operation": "plan", "runnerRevision": "a".repeat(40),
        "weightRepresentation": "current-repacked-PTQ1_0"
    }))?;
    let ptq1 = &plan["policy"];
    assert_eq!(ptq1["profile"], "swift-ptq1-standard-lora-1.3");
    assert_eq!(
        ptq1["identities"]["modelSha256"],
        "e658f0f0736a03a4549535a439f9b07254ebf8ab88ae27cbe6e52d098ca5d1f5"
    );
    assert_eq!(ptq1["identities"]["modelBytes"], 5_946_648_928_u64);
    assert_eq!(
        ptq1["identities"]["ptq1ExportReceiptSha256"],
        sha256(include_bytes!("../../../../config/swift.ptq1-export.json"))
    );
    assert_eq!(
        ptq1["identities"]["rollback"]["modelSha256"],
        pq2["identities"]["modelSha256"]
    );
    assert_eq!(
        ptq1["identities"]["rollback"]["modelBytes"],
        7_206_168_928_u64
    );
    for field in [
        "runtimeLockSha256",
        "adapterSha256",
        "adapterScale",
        "nativeRowWorkers",
        "servingStatePolicy",
        "placement",
        "projectionBackend",
        "kvCache",
    ] {
        assert_eq!(
            ptq1["identities"]["rollback"][field],
            pq2["identities"][field]
        );
    }
    for field in [
        "admissionBytes",
        "jobCommitLimitBytes",
        "physicalReserveBytes",
    ] {
        assert_eq!(ptq1["identities"][field], pq2["identities"][field]);
    }
    let gates = ptq1["requiredGates"]
        .as_array()
        .ok_or("Missing PTQ1 gates.")?;
    assert_eq!(gates.len(), GATES.len() + PTQ1_GATES.len());
    for gate in GATES.iter().chain(PTQ1_GATES) {
        assert!(gates.iter().any(|entry| entry["id"] == gate.id));
    }
    let result = score(
        plan["evidenceTemplate"].clone(),
        ptq1,
        &std::env::temp_dir(),
    )?;
    assert_eq!(result["status"], "pending");
    assert_eq!(result["promotionReady"], false);
    assert_eq!(result["profile"], ptq1["profile"]);
    assert_eq!(result["policySha256"], plan["policySha256"]);
    assert_eq!(result["identities"], ptq1["identities"]);
    assert_eq!(
        result["gateCounts"],
        json!({"passed": 0, "pending": GATES.len() + PTQ1_GATES.len(), "rejected": 0})
    );
    for (verdict, requirement) in result["gates"]
        .as_array()
        .ok_or("Missing scored PTQ1 gates.")?
        .iter()
        .zip(gates)
    {
        for field in [
            "id",
            "repository",
            "requirement",
            "snapdragonRequired",
            "humanReviewRequired",
        ] {
            assert_eq!(verdict[field], requirement[field], "{field}");
        }
        assert_eq!(
            verdict["note"],
            "Evidence has not yet been collected and reviewed."
        );
        assert_eq!(verdict["reviewerId"], Value::Null);
        assert_eq!(verdict["humanReviewed"], false);
    }
    assert!(score(evidence(&pq2)?, ptq1, &std::env::temp_dir()).is_err());
    assert!(score(evidence(ptq1)?, &pq2, &std::env::temp_dir()).is_err());
    Ok(())
}

#[test]
fn ptq1_changed_identities_and_ambiguous_representation_reject() -> crate::Result<()> {
    let ptq1 = policy(
        &"a".repeat(40),
        1,
        None,
        WeightRepresentation::CurrentRepackedPtq1,
    )?;
    for pointer in [
        "/identities/modelSha256",
        "/identities/ptq1ExportReceiptSha256",
        "/identities/rollback/modelSha256",
        "/identities/rollback/runtimeLockSha256",
    ] {
        let mut changed = evidence(&ptq1)?;
        *changed
            .pointer_mut(pointer)
            .ok_or("Missing PTQ1 identity.")? = json!("0".repeat(64));
        assert!(
            score(changed, &ptq1, &std::env::temp_dir()).is_err(),
            "{pointer}"
        );
    }
    for invalid in [
        json!("PTQ1"),
        json!("original-PTQ1_0"),
        json!(true),
        json!(1),
        Value::Null,
    ] {
        assert!(
            run(
                json!({"operation": "plan", "runnerRevision": "a".repeat(40),
            "weightRepresentation": invalid})
            )
            .is_err()
        );
    }
    Ok(())
}

#[test]
fn ptq1_export_requires_exact_original_and_complete_lossless_controls() -> crate::Result<()> {
    let export: Value =
        serde_json::from_str(include_str!("../../../../config/swift.ptq1-export.json"))
            .map_err(|error| error.to_string())?;
    let reference: Value = serde_json::from_str(include_str!(
        "../../../../config/swift-assessment.lock.json"
    ))
    .map_err(|error| error.to_string())?;
    validate_ptq1_export(&export, &reference)?;
    for (field, value) in [
        ("SourceSha256", json!("0".repeat(64))),
        ("SourceBytes", json!(5_946_648_928_u64)),
        ("SourceRevision", json!("a".repeat(40))),
        ("SourceRepository", json!("other/model")),
        ("SourceFilename", json!("other.gguf")),
        ("CodecCommit", json!("b".repeat(40))),
        ("OutputBytes", json!(0)),
        ("OutputBytes", json!(u64::MAX)),
        ("OutputSha256", json!("invalid")),
        ("OutputFilename", json!("published-original-PTQ1.gguf")),
        ("ConvertedTensorCount", json!(401)),
        ("ConvertedBlocks", json!(209_919_999)),
        ("ExactPq2ReconstructionVerified", json!(false)),
        ("NonPq2TensorBytesCopiedVerbatim", json!(false)),
        ("SavingBytes", json!(0)),
    ] {
        let mut changed = export.clone();
        changed[field] = value;
        assert!(
            validate_ptq1_export(&changed, &reference).is_err(),
            "{field}"
        );
    }
    Ok(())
}

fn assert_ptq1_requires_additional_gates(input: &Value, directory: &Path) -> crate::Result<()> {
    let ptq1 = policy(
        &"a".repeat(40),
        1,
        None,
        WeightRepresentation::CurrentRepackedPtq1,
    )?;
    let mut selected = evidence(&ptq1)?;
    selected["gates"] = input["gates"].clone();
    let scored = score(selected, &ptq1, directory)?;
    assert_eq!(scored["promotionReady"], false);
    let verdicts = scored["gates"].as_array().ok_or("Missing PTQ1 verdicts.")?;
    assert_eq!(
        verdicts
            .iter()
            .filter(|gate| gate["status"] == "pending")
            .count(),
        PTQ1_GATES.len()
    );
    for gate in PTQ1_GATES {
        assert!(
            verdicts
                .iter()
                .any(|entry| entry["id"] == gate.id && entry["status"] == "pending")
        );
    }
    Ok(())
}

#[test]
fn row_worker_evidence_cannot_qualify_a_different_execution_policy() -> crate::Result<()> {
    let single = policy_fixture()?;
    let parallel = policy(&"a".repeat(40), 4, None, WeightRepresentation::OriginalPq2)?;
    let plan = run(json!({
        "operation": "plan", "runnerRevision": "a".repeat(40), "nativeRowWorkers": 4
    }))?;
    assert_eq!(plan["policy"], parallel);
    assert_eq!(parallel["identities"]["nativeRowWorkers"], 4);
    assert!(score(evidence(&single)?, &parallel, &std::env::temp_dir()).is_err());
    assert!(score(evidence(&parallel)?, &single, &std::env::temp_dir()).is_err());
    for workers in [8_u8, 12] {
        let parallel_workers = policy(
            &"a".repeat(40),
            workers,
            None,
            WeightRepresentation::OriginalPq2,
        )?;
        assert_eq!(parallel_workers["identities"]["nativeRowWorkers"], workers);
    }
    for value in [
        json!(0),
        json!(2),
        json!(5),
        json!(16),
        json!(256),
        json!(-1),
        json!("4"),
        Value::Null,
    ] {
        assert!(
            run(json!({
                "operation": "plan", "runnerRevision": "a".repeat(40), "nativeRowWorkers": value
            }))
            .is_err()
        );
    }
    let mut reused = evidence(&parallel)?;
    reused["identities"]["servingStatePolicy"] = json!("same-session-live-prefix");
    assert!(score(reused, &parallel, &std::env::temp_dir()).is_err());
    Ok(())
}

#[test]
fn ptq1_parallel_evidence_cannot_qualify_single_worker_or_original_pq2() -> crate::Result<()> {
    let parallel = policy(
        &"a".repeat(40),
        4,
        None,
        WeightRepresentation::CurrentRepackedPtq1,
    )?;
    assert_eq!(parallel["identities"]["nativeRowWorkers"], 4);
    assert_eq!(
        parallel["identities"]["weightRepresentation"],
        "current-repacked-PTQ1_0"
    );
    for (workers, representation) in [
        (1, WeightRepresentation::CurrentRepackedPtq1),
        (4, WeightRepresentation::OriginalPq2),
    ] {
        let control = policy(&"a".repeat(40), workers, None, representation)?;
        assert!(score(evidence(&control)?, &parallel, &std::env::temp_dir()).is_err());
        assert!(score(evidence(&parallel)?, &control, &std::env::temp_dir()).is_err());
    }
    assert_eq!(
        score(evidence(&parallel)?, &parallel, &std::env::temp_dir())?["promotionReady"],
        false
    );
    Ok(())
}

#[test]
fn ptq1_reference_evidence_cannot_qualify_other_placement_cache_or_reuse() -> crate::Result<()> {
    let policy = policy(
        &"a".repeat(40),
        4,
        None,
        WeightRepresentation::CurrentRepackedPtq1,
    )?;
    for (field, expected) in [
        ("placement", "cpu"),
        ("projectionBackend", "cpu"),
        ("kvCache", "f16"),
        ("servingStatePolicy", "reset-every-request"),
    ] {
        assert_eq!(policy["identities"][field], expected);
        assert_eq!(policy["identities"]["rollback"][field], expected);
    }
    for (field, value) in [
        ("placement", "auto"),
        ("projectionBackend", "native-q2"),
        ("kvCache", "rsq4"),
        ("servingStatePolicy", "same-session-live-prefix"),
    ] {
        for pointer in [
            format!("/identities/{field}"),
            format!("/identities/rollback/{field}"),
        ] {
            let mut changed = evidence(&policy)?;
            *changed
                .pointer_mut(&pointer)
                .ok_or("Missing execution-policy identity.")? = json!(value);
            assert!(
                score(changed, &policy, &std::env::temp_dir()).is_err(),
                "{pointer}"
            );
        }
    }
    assert_eq!(
        score(evidence(&policy)?, &policy, &std::env::temp_dir())?["promotionReady"],
        false
    );
    Ok(())
}

#[test]
fn stale_artifacts_unknown_duplicate_and_array_records_reject() -> crate::Result<()> {
    let policy = policy_fixture()?;
    let mut input = evidence(&policy)?;
    input["identities"]["adapterScale"] = json!(1);
    assert!(score(input, &policy, &std::env::temp_dir()).is_err());
    for records in [
        json!([[]]),
        json!([{"id":"unknown", "status":"pending", "note":"pending"}]),
        json!([{"id":"runner-foundation", "status":"pending", "note":"pending"},{"id":"runner-foundation", "status":"pending", "note":"pending"}]),
    ] {
        let mut input = evidence(&policy)?;
        input["gates"] = records;
        assert!(score(input, &policy, &std::env::temp_dir()).is_err());
    }
    Ok(())
}

#[test]
fn pending_attachments_do_not_advertise_unverified_provenance_or_retrieval_paths()
-> crate::Result<()> {
    let policy = policy_fixture()?;
    let mut input = evidence(&policy)?;
    input["gates"] = json!([{
        "id": SERVICE_GATE, "status": "pending", "note": "Capture and review remain pending.",
        "report": {"file": "../uncollected.json", "sha256": "0".repeat(64)},
        "execution": {"repository": "unreviewed/repository", "revision": "unreviewed",
            "gitRef": "unreviewed", "runId": "0", "runAttempt": 0, "architecture": "unknown",
            "deviceModel": "unknown", "processorName": "unreviewed", "selfHosted": false},
        "reviewerId": "unreviewed", "humanReviewed": true,
        "testedRuntime": {"revision": "unreviewed"},
        "harness": {"workflowPath": "unreviewed", "artifactId": "0", "artifactName": "pending",
            "package": {"file": "../uncollected.zip", "sha256": "0".repeat(64)}}
    }]);
    let scored = score(input, &policy, &std::env::temp_dir())?;
    assert_eq!(scored["promotionReady"], false);
    assert_eq!(scored["gateCounts"]["passed"], 0);
    for field in [
        "reviewerId",
        "runUrl",
        "executionRepository",
        "executionRevision",
        "deviceModel",
        "processorName",
        "reportFile",
        "reportSha256",
        "testedRuntime",
        "harness",
    ] {
        assert_eq!(scored["gates"][16][field], Value::Null, "{field}");
    }
    assert_eq!(scored["gates"][16]["humanReviewed"], false);
    assert_eq!(
        scored["gates"][16]["note"],
        "Capture and review remain pending."
    );
    Ok(())
}

#[test]
fn whitespace_only_reports_cannot_support_completed_gates() -> crate::Result<()> {
    let directory =
        std::env::temp_dir().join(format!("Promotion-Blank-Report-{}", std::process::id()));
    std::fs::create_dir(&directory).map_err(|error| error.to_string())?;
    let path = directory.join("report.json");
    let result = (|| {
        for bytes in [
            b" \r\n\t".as_slice(),
            "\u{a0}\u{2003}".as_bytes(),
            "\u{feff}".as_bytes(),
            "\u{feff}\r\n\t\u{a0}\u{2003}".as_bytes(),
        ] {
            std::fs::write(&path, bytes).map_err(|error| error.to_string())?;
            let report = Report {
                file: "report.json".into(),
                sha256: sha256(bytes),
            };
            assert!(validate_report(&report, &directory, RetainedKind::Report).is_err());
            // Binary harness packages retain byte integrity without a text-content gate.
            validate_report(&report, &directory, RetainedKind::Harness)?;
        }
        let bytes = b"\xef\xbb\xbf{\"passed\":false}";
        std::fs::write(&path, bytes).map_err(|error| error.to_string())?;
        validate_report(
            &Report {
                file: "report.json".into(),
                sha256: sha256(bytes),
            },
            &directory,
            RetainedKind::Report,
        )?;
        Ok(())
    })();
    std::fs::remove_file(path).map_err(|error| error.to_string())?;
    std::fs::remove_dir(directory).map_err(|error| error.to_string())?;
    result
}

fn assert_service_rejections(input: &Value, policy: &Value, directory: &Path) -> crate::Result<()> {
    let harness = &input["gates"][0]["harness"];
    let package = &harness["package"];
    for (pointer, value) in [
        ("/schemaVersion", json!(1)),
        ("/gates/0/testedRuntime", Value::Null),
        (
            "/gates/0/testedRuntime/revision",
            policy["identities"]["serviceHarnessRevision"].clone(),
        ),
        ("/gates/0/testedRuntime/workerSha256", json!("c".repeat(64))),
        ("/gates/0/testedRuntime/serverSha256", json!("c".repeat(64))),
        (
            "/gates/0/testedRuntime/archiveSha256",
            json!("c".repeat(64)),
        ),
        ("/gates/0/testedRuntime/version", json!("0.0.0")),
        ("/gates/0/harness", Value::Null),
        (
            "/gates/0/harness",
            json!([
                harness["workflowPath"],
                harness["artifactId"],
                harness["artifactName"],
                package
            ]),
        ),
        (
            "/gates/0/harness/workflowPath",
            json!(".github/workflows/work.yml"),
        ),
        ("/gates/0/harness/artifactId", json!("0")),
        ("/gates/0/harness/artifactName", json!("unbound-harness")),
        (
            "/gates/0/harness/package",
            json!([package["file"], package["sha256"]]),
        ),
        ("/gates/0/harness/package/file", json!("../harness.zip")),
        ("/gates/0/harness/package/sha256", json!("c".repeat(64))),
        (
            "/gates/0/execution/revision",
            policy["identities"]["runtimeRevision"].clone(),
        ),
        ("/gates/0/execution/gitRef", json!("refs/heads/candidate")),
        ("/gates/0/reviewerId", Value::Null),
    ] {
        let mut changed = input.clone();
        *changed
            .pointer_mut(pointer)
            .ok_or("Missing service provenance fixture field.")? = value;
        assert!(score(changed, policy, directory).is_err(), "{pointer}");
    }
    for gate in ["runtime-foundation", "runtime-conformance"] {
        let mut changed = input.clone();
        changed["gates"][0]["id"] = json!(gate);
        let _ = changed["gates"][0]
            .as_object_mut()
            .ok_or("Missing gate.")?
            .remove("testedRuntime");
        let _ = changed["gates"][0]
            .as_object_mut()
            .ok_or("Missing gate.")?
            .remove("harness");
        assert!(score(changed.clone(), policy, directory).is_err());
        changed["gates"][0]["execution"]["revision"] =
            policy["identities"]["runtimeRevision"].clone();
        assert_eq!(score(changed, policy, directory)?["status"], "pending");
    }
    Ok(())
}

#[test]
fn later_service_harness_preserves_exact_release_and_retained_package() -> crate::Result<()> {
    let harness_revision = "b".repeat(40);
    let policy = policy(
        &"a".repeat(40),
        1,
        Some(&harness_revision),
        WeightRepresentation::OriginalPq2,
    )?;
    let plan = run(
        json!({"operation": "plan", "runnerRevision": "a".repeat(40), "serviceHarnessRevision": harness_revision}),
    )?;
    assert_eq!(plan["policy"], policy);
    for invalid in [
        json!(""),
        json!("B".repeat(40)),
        json!("b".repeat(39)),
        json!(1),
    ] {
        assert!(run(json!({"operation": "plan", "runnerRevision": "a".repeat(40), "serviceHarnessRevision": invalid})).is_err());
    }
    assert_ne!(
        policy["identities"]["serviceHarnessRevision"],
        policy["identities"]["runtimeRevision"]
    );
    let directory =
        std::env::temp_dir().join(format!("Prism-Service-Provenance-{}", std::process::id()));
    std::fs::create_dir(&directory).map_err(|error| error.to_string())?;
    let report = b"reviewed released service capture";
    let package = b"retained hosted harness package";
    std::fs::write(directory.join("report.json"), report).map_err(|error| error.to_string())?;
    std::fs::write(directory.join("harness.zip"), package).map_err(|error| error.to_string())?;
    let result = (|| {
        let mut input = evidence(&policy)?;
        input["gates"] = json!([{
            "id": SERVICE_GATE, "status": "passed", "note": "Independent release/harness review.",
            "report": {"file": "report.json", "sha256": sha256(report)},
            "execution": {"repository": PRISM, "revision": harness_revision,
                "gitRef": "refs/heads/main", "runId": "123", "runAttempt": 1,
                "architecture": "ARM64", "deviceModel": "Snapdragon X Elite", "selfHosted": true},
            "reviewerId": "independent-reviewer"
        }]);
        bind_service(&mut input, &policy)?;
        input["gates"][0]["harness"]["package"] =
            json!({"file": "harness.zip", "sha256": sha256(package)});
        let scored = score(input.clone(), &policy, &directory)?;
        assert_eq!(scored["status"], "pending");
        assert_eq!(scored["gateCounts"]["passed"], 1);
        assert_eq!(scored["gateCounts"]["pending"], GATES.len() - 1);
        assert_eq!(scored["gateCounts"]["rejected"], 0);
        assert_eq!(scored["deviceFamily"], "Snapdragon X Elite");
        assert_eq!(scored["gates"][16]["status"], "passed");
        assert_eq!(
            scored["gates"][16]["note"],
            "Independent release/harness review."
        );
        assert_eq!(scored["gates"][16]["reviewerId"], "independent-reviewer");
        assert_eq!(scored["gates"][16]["executionRevision"], harness_revision);
        assert_eq!(
            scored["gates"][16]["testedRuntime"],
            tested_runtime(&policy)
        );
        assert_eq!(
            scored["gates"][16]["harness"]["packageSha256"],
            sha256(package)
        );
        assert_eq!(scored["gates"][16]["reportFile"], "report.json");
        assert_eq!(scored["gates"][16]["harness"]["packageFile"], "harness.zip");
        assert_service_rejections(&input, &policy, &directory)?;
        std::fs::write(directory.join("harness.zip"), b"changed")
            .map_err(|error| error.to_string())?;
        assert!(score(input, &policy, &directory).is_err());
        Ok(())
    })();
    for name in ["report.json", "harness.zip"] {
        std::fs::remove_file(directory.join(name)).map_err(|error| error.to_string())?;
    }
    std::fs::remove_dir(&directory).map_err(|error| error.to_string())?;
    result
}

#[test]
fn runner_service_harness_requires_its_exact_repository_workflow_and_package() -> crate::Result<()>
{
    let policy = policy(
        &"a".repeat(40),
        4,
        Some(&"b".repeat(40)),
        WeightRepresentation::CurrentRepackedPtq1,
    )?;
    let directory =
        std::env::temp_dir().join(format!("Runner-Service-Provenance-{}", std::process::id()));
    std::fs::create_dir(&directory).map_err(|error| error.to_string())?;
    let report = b"independently reviewed Runner released-service evidence";
    let package = b"retained source-bound Runner hosted harness package";
    std::fs::write(directory.join("report.json"), report).map_err(|error| error.to_string())?;
    std::fs::write(directory.join("harness.zip"), package).map_err(|error| error.to_string())?;
    let result = (|| {
        let mut input = evidence(&policy)?;
        input["gates"] = json!([{
            "id":SERVICE_GATE,"status":"passed","note":"Independent exact released-service acceptance review.",
            "report":{"file":"report.json","sha256":sha256(report)},
            "execution":{"repository":RUNNER,"revision":"b".repeat(40),"gitRef":"refs/heads/main",
                "runId":"123","runAttempt":1,"architecture":"ARM64","deviceModel":"Snapdragon X2 Elite Extreme",
                "processorName":"Snapdragon(R) X2 Elite Extreme - X2E94100 - Qualcomm Oryon(TM) CPU","selfHosted":true},
            "reviewerId":"independent-reviewer","testedRuntime":tested_runtime(&policy),
            "harness":{"workflowPath":".github/workflows/native-runtime-acceptance.yml",
                "artifactId":"456","artifactName":"native-acceptance-bin-123-1",
                "package":{"file":"harness.zip","sha256":sha256(package)}}
        }]);
        let scored = score(input.clone(), &policy, &directory)?;
        assert_eq!(scored["gateCounts"]["passed"], 1);
        assert_eq!(
            scored["gateCounts"]["pending"],
            GATES.len() + PTQ1_GATES.len() - 1
        );
        assert_eq!(scored["promotionReady"], false);
        assert_eq!(scored["gates"][16]["executionRepository"], RUNNER);
        assert_eq!(scored["gates"][16]["executionRevision"], "b".repeat(40));
        assert_eq!(policy["identities"]["runnerRevision"], "a".repeat(40));
        assert_runner_service_rejections(&input, &policy, &directory)?;
        std::fs::write(directory.join("harness.zip"), b"changed")
            .map_err(|error| error.to_string())?;
        assert!(score(input, &policy, &directory).is_err());
        Ok(())
    })();
    for name in ["report.json", "harness.zip"] {
        std::fs::remove_file(directory.join(name)).map_err(|error| error.to_string())?;
    }
    std::fs::remove_dir(directory).map_err(|error| error.to_string())?;
    result
}

fn assert_runner_service_rejections(
    input: &Value,
    policy: &Value,
    directory: &Path,
) -> crate::Result<()> {
    for (pointer, value) in [
        ("/gates/0/execution/repository", json!(PRISM)),
        (
            "/gates/0/execution/repository",
            json!("unrelated/repository"),
        ),
        (
            "/gates/0/execution/revision",
            policy["identities"]["runnerRevision"].clone(),
        ),
        (
            "/gates/0/harness/workflowPath",
            json!(".github/workflows/private-service-acceptance.yml"),
        ),
        (
            "/gates/0/harness/artifactName",
            json!(format!("private-service-check-{}-123-1", "b".repeat(40))),
        ),
        (
            "/gates/0/harness/artifactName",
            json!("native-acceptance-bin-124-1"),
        ),
        (
            "/gates/0/harness/artifactName",
            json!("native-acceptance-bin-123-2"),
        ),
        ("/gates/0/harness/artifactId", json!("0")),
        ("/gates/0/harness/package/sha256", json!("0".repeat(64))),
        ("/gates/0/harness/package/file", json!("../harness.zip")),
        ("/gates/0/harness/package", Value::Null),
        ("/gates/0/testedRuntime", Value::Null),
        ("/gates/0/testedRuntime/archiveSha256", Value::Null),
        ("/gates/0/testedRuntime/workerSha256", Value::Null),
        ("/gates/0/testedRuntime/serverSha256", Value::Null),
    ] {
        let mut changed = input.clone();
        *changed
            .pointer_mut(pointer)
            .ok_or("Missing Runner service fixture field.")? = value;
        assert!(
            score(changed, policy, directory).is_err(),
            "Accepted {pointer}"
        );
    }
    let mut prism = input.clone();
    prism["gates"][0]["execution"]["repository"] = json!(PRISM);
    prism["gates"][0]["harness"]["workflowPath"] =
        json!(".github/workflows/private-service-acceptance.yml");
    prism["gates"][0]["harness"]["artifactName"] =
        json!(format!("private-service-check-{}-123-1", "b".repeat(40)));
    assert_eq!(
        score(prism.clone(), policy, directory)?["gateCounts"]["passed"],
        1
    );
    prism["gates"][0]["execution"]["repository"] = json!(RUNNER);
    assert!(score(prism, policy, directory).is_err());
    Ok(())
}

#[test]
fn reviewed_pass_requires_report_device_main_and_human_identity() -> crate::Result<()> {
    let policy = policy_fixture()?;
    let directory = std::env::temp_dir().join(format!(
        "Prism-Promotion-Test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|error| error.to_string())?
            .as_nanos()
    ));
    std::fs::create_dir(&directory).map_err(|error| error.to_string())?;
    let report = b"retained reviewed report";
    std::fs::write(directory.join("report.json"), report).map_err(|error| error.to_string())?;
    let mut input = evidence(&policy)?;
    input["gates"] = json!(GATES.iter().map(|gate| json!({"id":gate.id, "status":"passed", "note":"Review checked the exact retained report and required scope.", "report":{"file":"report.json","sha256":sha256(report)}, "execution":{"repository":gate.repository,"revision":if gate.repository == PRISM {policy["identities"]["runtimeRevision"].clone()} else {policy["identities"]["runnerRevision"].clone()},"gitRef":"refs/heads/main","runId":"123","runAttempt":1,"architecture":"ARM64","deviceModel":"Snapdragon X Elite","selfHosted":true},"reviewerId":"external-reviewer","humanReviewed":gate.human})).collect::<Vec<_>>());
    bind_service(&mut input, &policy)?;
    let result = (|| {
        assert_eq!(
            score(input.clone(), &policy, &directory)?["status"],
            "passed"
        );
        assert_ptq1_requires_additional_gates(&input, &directory)?;
        let mut x2 = input.clone();
        for record in x2["gates"]
            .as_array_mut()
            .ok_or("Missing promotion gates.")?
        {
            if GATES
                .iter()
                .any(|gate| gate.device && record["id"] == gate.id)
            {
                record["execution"]["deviceModel"] = json!("Snapdragon X2 Elite Extreme");
                record["execution"]["processorName"] =
                    json!("Snapdragon(R) X2 Elite Extreme - X2E-96-100");
            }
        }
        let x2_result = score(x2.clone(), &policy, &directory)?;
        assert_eq!(x2_result["status"], "passed");
        assert_eq!(
            x2_result["gateCounts"],
            json!({"passed": GATES.len(), "pending": 0, "rejected": 0})
        );
        assert_eq!(x2_result["deviceFamily"], "Snapdragon X2 Elite Extreme");
        assert_eq!(x2_result["gates"][10]["humanReviewRequired"], true);
        assert_eq!(x2_result["gates"][10]["humanReviewed"], true);
        assert_eq!(
            x2_result["gates"][4]["deviceModel"],
            "Snapdragon X2 Elite Extreme"
        );
        x2["gates"][4]["execution"] = input["gates"][4]["execution"].clone();
        assert!(
            score(x2, &policy, &directory).is_err(),
            "Mixed X1/X2 device evidence was accepted."
        );
        let mut mislabeled = input.clone();
        mislabeled["gates"][4]["execution"]["processorName"] = json!("Snapdragon X2 Elite Extreme");
        assert!(score(mislabeled, &policy, &directory).is_err());
        let manifest = directory.join("promotion.json");
        std::fs::write(
            &manifest,
            serde_json::to_vec(&input).map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        assert_file_score_input_identity(&manifest, &input)?;
        for (pointer, value) in [
            (
                "/gates/4/execution/deviceModel",
                json!("generic hosted ARM64"),
            ),
            ("/gates/4/execution/gitRef", json!("refs/heads/work")),
            ("/gates/4/reviewerId", Value::Null),
            ("/gates/10/humanReviewed", json!(false)),
            ("/gates/4/report/file", json!("../report.json")),
            ("/gates/4/report/sha256", json!("0".repeat(64))),
        ] {
            let mut changed = input.clone();
            *changed.pointer_mut(pointer).ok_or("Missing test field.")? = value;
            assert!(score(changed, &policy, &directory).is_err(), "{pointer}");
        }
        input["gates"][4]["status"] = json!("rejected");
        input["gates"][5]["status"] = json!("pending");
        let rejected = score(input, &policy, &directory)?;
        assert_eq!(rejected["status"], "rejected");
        assert_eq!(rejected["promotionReady"], false);
        assert_eq!(
            rejected["gateCounts"],
            json!({"passed": GATES.len() - 2, "pending": 1, "rejected": 1})
        );
        Ok(())
    })();
    std::fs::remove_file(directory.join("report.json")).map_err(|error| error.to_string())?;
    std::fs::remove_file(directory.join("promotion.json")).map_err(|error| error.to_string())?;
    std::fs::remove_dir(&directory).map_err(|error| error.to_string())?;
    result
}

fn assert_file_score_input_identity(manifest: &Path, input: &Value) -> crate::Result<()> {
    let bytes = serde_json::to_vec(input).map_err(|error| error.to_string())?;
    let digest = sha256(&bytes);
    let score_file = |expected: Option<&str>| {
        run(
            json!({"operation": "file-score", "runnerRevision": "a".repeat(40),
            "evidencePath": manifest, "evidenceSha256": expected}),
        )
    };
    let scored = score_file(Some(&digest))?;
    assert_eq!(scored["promotionReady"], true);
    assert_eq!(scored["evidenceManifest"]["sha256"], digest);
    assert_eq!(scored["evidenceManifest"]["bytes"], bytes.len());
    assert_eq!(scored["gates"][0]["reportFile"], "report.json");
    // Equivalent JSON with different exact bytes must identify a different input.
    let mut spaced = bytes;
    spaced.push(b'\n');
    std::fs::write(manifest, &spaced).map_err(|error| error.to_string())?;
    assert_eq!(
        score_file(Some(&digest)).err().as_deref(),
        Some("Promotion manifest differs from its independently retained SHA-256.")
    );
    let rescored = score_file(None)?;
    assert_eq!(rescored["gates"], scored["gates"]);
    assert_eq!(rescored["promotionReady"], true);
    assert_eq!(rescored["evidenceManifest"]["sha256"], sha256(&spaced));
    assert_eq!(rescored["evidenceManifest"]["bytes"], spaced.len());
    assert_ne!(rescored["evidenceManifest"], scored["evidenceManifest"]);

    let mut prefixed = b"\xef\xbb\xbf".to_vec();
    prefixed.extend_from_slice(&spaced);
    std::fs::write(manifest, &prefixed).map_err(|error| error.to_string())?;
    let prefixed_digest = sha256(&prefixed);
    assert!(score_file(Some(&sha256(&spaced))).is_err());
    let rescored = score_file(Some(&prefixed_digest))?;
    assert_eq!(rescored["gates"], scored["gates"]);
    assert_eq!(rescored["evidenceManifest"]["sha256"], prefixed_digest);
    assert_eq!(rescored["evidenceManifest"]["bytes"], prefixed.len());

    // A correct digest must not allow ambiguous keys to disappear during JSON projection.
    let ambiguous = [&spaced[..1], b"\"schemaVersion\":1,", &spaced[1..]].concat();
    std::fs::write(manifest, &ambiguous).map_err(|error| error.to_string())?;
    assert!(score_file(Some(&sha256(&ambiguous))).is_err());
    Ok(())
}
