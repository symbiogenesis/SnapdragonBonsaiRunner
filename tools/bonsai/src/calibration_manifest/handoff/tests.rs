use super::{Path, Value, json, prefix_sha256, sha256};
use crate::calibration_manifest::{run, tests::fixture};

#[test]
fn w8_handoff_preserves_the_original_owner_clock_and_cleanup_reserve() -> crate::Result<()> {
    use super::{check_deadline, owner_deadline, remaining_handoff_seconds};
    use std::time::Instant;

    assert_eq!(
        remaining_handoff_seconds(301_000, 1_000, 1_000, 1_000)?,
        285
    );
    assert_eq!(remaining_handoff_seconds(47_999, 1_000, 1_000, 1_000)?, 31);
    // No retry may supply a different frequency or extend the 15-minute
    // aggregate allowance. The reserved cleanup interval is not fit time.
    for deadline in [1_000, 900, 16_999, 901_001] {
        assert!(remaining_handoff_seconds(deadline, 1_000, 1_000, 1_000).is_err());
    }
    assert!(remaining_handoff_seconds(301_000, 999, 1_000, 1_000).is_err());
    assert!(remaining_handoff_seconds(301_000, 0, 1_000, 0).is_err());
    assert!(owner_deadline(None, Some(1000)).is_err());
    assert!(owner_deadline(Some(301_000), None).is_err());
    assert!(check_deadline(Some(Instant::now())).is_err());
    assert!(owner_deadline(None, None)?.is_none());
    Ok(())
}

fn write(path: &Path, value: &Value) -> crate::Result<String> {
    let bytes = serde_json::to_vec(value).map_err(|e| e.to_string())?;
    std::fs::write(path, &bytes).map_err(|e| e.to_string())?;
    Ok(sha256(&bytes))
}

#[cfg(windows)]
#[test]
fn sensitivity_omission_activates_only_frozen_rank_zero_sites() -> crate::Result<()> {
    use bonsai_cpu_policy::chat_startup::weight_edits::{Pin, Role};
    let scratch = crate::bounded_input::ScratchDir::new("W8-omission")?;
    let input_path = scratch.join("sites.json");
    let request_path = scratch.join("activate.json");
    let site = |layer, groups: &[u32]| {
        json!({
            "layer":layer,"role":"ffn","magnitudeScore":1.0,"branchMagnitude":1.0,
            "logitDeltaL2":0.1,"residualDrift":0.1,
            "candidates":[{"omittedGroups":groups,"recoveryRank":0,"expectedKlLoss":0.0}]
        })
    };
    let mut sensitivity = json!({
        "schemaVersion":2,"weightRepresentation":"Bonsai-2.5-PTQ1_0","maxRecoveryFactorBytes":0,
        "fitPromptSha256s":["a".repeat(64)],"devPromptSha256s":["b".repeat(64)],
        "heldoutPromptSha256s":["c".repeat(64)],"sites":[site(7,&[0,2]),site(1,&[])]
    });
    let receipt = crate::ffn_plan::run(sensitivity.clone())?;
    let mut request = json!({
        "schemaVersion":1,"operation":"activate-omission","dataDirectory":scratch.path(),
        "sensitivityPath":input_path,"selectionInputSha256":receipt["selectionInputSha256"],
        "frozenSelectionSha256":receipt["frozenSelectionSha256"]
    });
    write(&input_path, &sensitivity)?;
    write(&request_path, &request)?;
    let installed = run(crate::cli::request(
        "calibration-manifest",
        &["--request".into(), request_path.into_os_string()],
    )?)?;
    assert_eq!(installed["activation"]["activated"], true);
    assert_eq!(installed["activation"]["bonsai25Variant"], "ptq1");
    assert_eq!(installed["siteCount"], 1);
    let stack = &installed["activation"]["stack"];
    assert!(stack["recovery"].is_null() && stack["primary"].is_null());
    let pin: Pin = serde_json::from_value(stack["plan"].clone()).map_err(|e| e.to_string())?;
    assert_eq!(installed["compactedPlanSha256"], pin.sha256);
    let bytes = std::fs::read(pin.path(scratch.path(), Role::Plan)?).map_err(|e| e.to_string())?;
    assert_eq!(
        super::decode(&bytes)?,
        json!({
            "schemaVersion":1,"weightRepresentation":"current-repacked-PTQ1_0",
            "sites":[{"layer":7,"omittedGroups":[0,2],"recoveryRank":0}]
        })
    );
    assert_eq!(
        run(request.clone())?["activation"]["reason"],
        "selection-exists"
    );
    request["replaceExisting"] = json!(true);
    let mut forged = request.clone();
    forged["frozenSelectionSha256"] = json!("0".repeat(64));
    assert!(run(forged).is_err());
    sensitivity["heldoutPromptSha256s"] = json!(["d".repeat(64)]);
    write(&input_path, &sensitivity)?;
    assert!(run(request.clone()).is_err());
    sensitivity["sites"][0]["candidates"][0]["recoveryRank"] = json!(1);
    sensitivity["maxRecoveryFactorBytes"] = json!(40960);
    write(&input_path, &sensitivity)?;
    let ranked = crate::ffn_plan::run(sensitivity)?;
    request["selectionInputSha256"] = ranked["selectionInputSha256"].clone();
    request["frozenSelectionSha256"] = ranked["frozenSelectionSha256"].clone();
    assert!(run(request).is_err_and(|err| err.contains("zero recovery ranks")));
    Ok(())
}

fn vector(first: f32) -> Vec<f32> {
    let mut row = vec![0.0; 5120];
    row[0] = first;
    row
}

// Reconstruct the producer's policy from the reviewed sequence inventory.
fn seal_policy(manifest: &Value, packet: &mut Value, recovery: &str) -> crate::Result<()> {
    let sequences = manifest["capture"]["sequences"]
        .as_array()
        .ok_or("Missing sequences.")?
        .iter()
        .map(|sequence| {
            json!({
                "sampleId":sequence["sampleId"],"groupId":sequence["groupId"],
                "split":sequence["split"],"tokenIds":sequence["tokenIds"],
            })
        })
        .collect::<Vec<_>>();
    let policy = json!({
        "graphIdentity":packet["studentExecution"]["graphIdentity"],
        "executionProfile":packet["studentExecution"]["executionProfile"],
        "omittedGroups":packet["omission"]["omittedGroups"],
        "recovery":recovery,
        "rollout":"fixed-token-ids-teacher-forced","reset":"before-each-sequence",
        "sequences":sequences,
    });
    let mut bytes = b"prism-ffn-student-prefix-policy-v1\0".to_vec();
    bytes.extend(serde_json::to_vec(&policy).map_err(|e| e.to_string())?);
    packet["studentExecution"]["prefixPolicySha256"] = json!(sha256(&bytes));
    Ok(())
}

fn packet(manifest: &Value) -> crate::Result<Value> {
    let mut source = manifest["source"].clone();
    let fields = source.as_object_mut().ok_or("Missing source.")?;
    fields.remove("templateSha256");
    fields.remove("tokenizerMetadataSha256");
    source["weightRepresentation"] = json!("Bonsai-2.5-PQ2_0");
    let mut rows = Vec::new();
    for (sample, group, split, tokens, first) in [
        ("s0", "g0", "fit", vec![0], 1.0_f32),
        ("s0", "g0", "fit", vec![0, 11], 2.0),
        ("s3", "g3", "development", vec![3, 11], 3.0),
    ] {
        let input = vector(first);
        let bytes: Vec<_> = input.iter().flat_map(|f| f.to_le_bytes()).collect();
        rows.push(
            json!({"sampleId":sample,"groupId":group,"split":split,"tokenIndex":tokens.len()-1,
            "input":input,"teacherTarget":vector(10.0+first),"retainedBranch":vector(10.0),
            "originalPrefixTeacherTarget":vector(10.0+first),"sharedInputSha256":sha256(&bytes),
            "studentPrefixSha256":prefix_sha256("omitted",&tokens)?,
            "originalPrefixSha256":prefix_sha256("w8-test-graph",&tokens)?}),
        );
    }
    let mut packet = json!({"schemaVersion":2,"source":source,"site":{"layer":15,"inputBasis":"original-ffn-normalized-input",
        "targetBasis":"teacher-minus-retained-ffn-branch","inputWidth":5120,"outputWidth":5120},
        "omission":{"groupWidth":1024,"originalHiddenWidth":17408,"omittedGroups":[2,3],
        "transform":"independent-contiguous-1024-signed-hadamard-v1",
        "retainedAdapterPolicy":"zero-omitted-original-hidden-before-standard-adapter",
        "signIdentity":{"fullSignsSha256":"a".repeat(64),"downSignOffset":11264,"downSignCount":17408}},
        "studentExecution":{"executionProfile":"experimental-ffn-group-omission-cpu-scalar-unfused-v1","graphIdentity":"omitted",
        "prefixPolicySha256":"b".repeat(64)},"captureSha256":"c".repeat(64),"rows":rows});
    seal_policy(manifest, &mut packet, "none")?;
    Ok(packet)
}

fn compensated_packet(mut replay: Value, manifest: &Value, fitted: &Value) -> crate::Result<Value> {
    replay["schemaVersion"] = json!(3);
    replay["studentExecution"]["graphIdentity"] = json!("compensated");
    replay["studentExecution"]["executionProfile"] =
        json!("experimental-ffn-group-compensation-cpu-scalar-unfused-v1");
    replay["kind"] = json!("experimental-structured-ffn-compensated-replay-v1");
    replay["recoveryArtifactSha256"] = fitted["artifactSha256"].clone();
    replay["factorApplicationArithmetic"] = fitted["factorApplicationArithmetic"].clone();
    seal_policy(
        manifest,
        &mut replay,
        fitted["artifactSha256"]
            .as_str()
            .ok_or("Missing recovery digest.")?,
    )?;
    let coefficient = |key: &str| -> crate::Result<f32> {
        serde_json::from_value(fitted["artifact"]["factors"][key][0][0].clone())
            .map_err(|e| e.to_string())
    };
    let a = coefficient("a")?;
    let b = coefficient("b")?;
    for (idx, (input, tokens)) in [(1.0_f32, vec![0]), (2.0, vec![0, 11]), (3.0, vec![3, 11])]
        .into_iter()
        .enumerate()
    {
        replay["rows"][idx]["studentPrefixSha256"] = json!(prefix_sha256("compensated", &tokens)?);
        let dot = a * input;
        replay["rows"][idx]["compensatedBranch"] = json!(vector(10.0 + dot * b));
    }
    Ok(replay)
}

#[test]
fn compose_recovery_replays_each_site_and_binds_the_exact_mixed_plan() -> crate::Result<()> {
    let scratch = crate::bounded_input::ScratchDir::new("W8-compose")?;
    let plan_path = scratch.join("compacted.json");
    let output_path = scratch.join("set.json");
    let sites = json!([
        {"layer":15,"omittedGroups":[2,3],"recoveryRank":1},
        {"layer":16,"omittedGroups":[4],"recoveryRank":0},
        {"layer":17,"omittedGroups":[2,3],"recoveryRank":1},
    ]);
    let mut plan = json!({"schemaVersion":1,"weightRepresentation":"PQ2_0","sites":sites});
    let plan_sha256 = write(&plan_path, &plan)?;
    let mut replays = Vec::new();
    for layer in [15, 17] {
        let manifest_path = scratch.join(format!("manifest-{layer}.json"));
        let capture_path = scratch.join(format!("capture-{layer}.json"));
        let artifact_path = scratch.join(format!("recovery-{layer}.json"));
        let replay_path = scratch.join(format!("replay-{layer}.json"));
        let mut manifest = fixture()?;
        manifest["capture"]["layer"] = json!(layer);
        write(&manifest_path, &manifest)?;
        let manifest_sha = run(manifest.clone())?["manifestSha256"].clone();
        let mut capture = packet(&manifest)?;
        capture["site"]["layer"] = json!(layer);
        let capture_sha = write(&capture_path, &capture)?;
        let mut fit = json!({"schemaVersion":1,"operation":"plan-fit","manifestPath":manifest_path,
            "manifestSha256":manifest_sha,"planRepresentation":"PQ2_0","selectedSites":sites,
            "controls":{"rank":1,"ridge":0.001,"timeBudgetMilliseconds":5000,"method":"reduced-rank-ridge-v1"}});
        let fit_sha = run(fit.clone())?["fitPlanSha256"].clone();
        fit["operation"] = json!("fit-capture");
        fit["fitPlanSha256"] = fit_sha.clone();
        fit["capturePath"] = json!(capture_path);
        fit["captureFileSha256"] = json!(capture_sha);
        fit["outputPath"] = json!(artifact_path);
        let fitted = run(fit)?;
        let replay = compensated_packet(capture, &manifest, &fitted)?;
        replays.push(json!({"schemaVersion":1,"operation":"check-replay",
            "manifestPath":manifest_path,"manifestSha256":manifest_sha,
            "capturePath":replay_path,"captureFileSha256":write(&replay_path,&replay)?,
            "fitPlanSha256":fit_sha,"planRepresentation":"PQ2_0","selectedSites":sites,
            "uncompensatedCapturePath":capture_path,"uncompensatedCaptureFileSha256":capture_sha,
            "recoveryArtifactPath":artifact_path,"recoveryArtifactSha256":fitted["artifactSha256"]}));
    }
    let compose = json!({"schemaVersion":1,"operation":"compose-recovery",
        "compactedPlanPath":plan_path,"compactedPlanSha256":plan_sha256,
        "replays":replays,"outputPath":output_path});
    let mut invalid = compose.clone();
    invalid["replays"][1]["captureFileSha256"] = json!("0".repeat(64));
    assert!(run(invalid).is_err());
    let mut reversed = compose.clone();
    reversed["replays"] = json!([replays[1], replays[0]]);
    assert!(run(reversed).is_err());
    let mut substituted = compose.clone();
    let mut altered = plan.clone();
    altered["sites"][1]["omittedGroups"] = json!([7]);
    substituted["compactedPlanSha256"] = json!(write(&plan_path, &altered)?);
    assert!(run(substituted).is_err_and(|error| error.contains("physical inventory")));
    write(&plan_path, &plan)?;
    let mut inconsistent = compose.clone();
    inconsistent["replays"][1]["selectedSites"][0]["recoveryRank"] = json!(2);
    assert!(run(inconsistent).is_err_and(|error| error.contains("physical inventory")));
    assert!(!output_path.exists());
    let receipt = run(compose.clone())?;
    assert_eq!(receipt["status"], "independent-site-replays-verified");
    assert_eq!(receipt["changedPrefixDriftRecoveryQualified"], false);
    assert!(run(compose).is_err());
    let stack = json!({"operation":"plan","dataDirectory":scratch.path(),
        "compactedFfnPath":plan_path,"ffnCompensationPath":output_path});
    let report = crate::adapter_stack::run(stack.clone())?;
    assert_eq!(
        report["ffnCompensation"]["sha256"],
        receipt["recoverySetSha256"]
    );
    assert_eq!(report["ffnCompensation"]["siteCount"], 2);
    assert_eq!(report["ffnCompensation"]["factorPayloadBytes"], 81920);
    assert_eq!(report["compactedFfn"]["siteCount"], 3);
    assert_eq!(
        report["compactedFfn"]["researchLauncherFlagsEligible"],
        bonsai_cpu_policy::chat_startup::pinned_prism_version_supports_v0_1_55()
    );
    #[cfg(windows)]
    {
        let activation = run(json!({
            "schemaVersion":1,"operation":"activate-recovery","dataDirectory":scratch.path(),
            "replay":{"schemaVersion":1,"operation":"compose-recovery","compactedPlanPath":plan_path,
                "compactedPlanSha256":plan_sha256,"replays":replays}
        }));
        if bonsai_cpu_policy::chat_startup::pinned_prism_version_supports_v0_1_55() {
            let installed = activation?;
            assert_eq!(installed["activation"]["activated"], true);
            assert_eq!(
                installed["activation"]["stack"]["plan"]["sha256"],
                plan_sha256
            );
            assert_eq!(
                installed["activation"]["stack"]["recovery"]["sha256"],
                receipt["recoverySetSha256"]
            );
        } else {
            assert!(activation.is_err_and(|err| err.contains("0.1.55")));
        }
    }
    // Even a change at an uncorrected site changes the composition.
    plan["sites"][1]["omittedGroups"] = json!([7]);
    write(&plan_path, &plan)?;
    assert!(crate::adapter_stack::run(stack).is_err());
    Ok(())
}

#[test]
fn manifest_bound_fit_and_replay_export_consumable_single_site_plan() -> crate::Result<()> {
    let scratch = crate::bounded_input::ScratchDir::new("W8-handoff")?;
    let manifest = fixture()?;
    let manifest_path = scratch.join("manifest.json");
    let capture_path = scratch.join("capture.json");
    let uncompensated_path = scratch.join("uncompensated.json");
    let recovery_path = scratch.join("recovery.json");
    write(&manifest_path, &manifest)?;
    let identity = run(manifest.clone())?["manifestSha256"].clone();
    let controls = json!({"rank":1,"ridge":0.001,"timeBudgetMilliseconds":5000,"method":"reduced-rank-ridge-v1"});
    let fit_plan = json!({"schemaVersion":1,"operation":"plan-fit",
        "manifestPath":manifest_path,"manifestSha256":identity,
        "selectedSites":[{"layer":15,"omittedGroups":[2,3],"recoveryRank":1}],
        "planRepresentation":"PQ2_0","controls":controls});
    let plan_receipt = run(fit_plan.clone())?;
    assert_eq!(plan_receipt["approved"], false);
    let fit_plan_sha = plan_receipt["fitPlanSha256"].clone();
    let mut legacy = fit_plan.clone();
    assert!(
        legacy["controls"]
            .as_object_mut()
            .ok_or("Missing controls.")?
            .remove("method")
            .is_some()
    );
    let legacy_identity = run(legacy.clone())?["fitPlanSha256"].clone();
    assert_ne!(legacy_identity, fit_plan_sha);
    legacy["controls"]["method"] = json!("pivoted-ridge-v1");
    assert_eq!(run(legacy)?["fitPlanSha256"], legacy_identity);
    let mut changed_controls = fit_plan.clone();
    changed_controls["controls"]["ridge"] = json!(0.002);
    assert_ne!(run(changed_controls)?["fitPlanSha256"], fit_plan_sha);
    let mut bad_controls = fit_plan;
    bad_controls["controls"] = json!({"rank":1,"ridge":0.001});
    assert!(run(bad_controls).is_err());
    let check_probe = json!({"schemaVersion":1,"operation":"check-probe","manifestPath":manifest_path,
        "manifestSha256":identity,"planRepresentation":"PQ2_0","rank":1,
        "controls":controls,"fitPlanSha256":fit_plan_sha,
        "selectedSites":[{"layer":15,"omittedGroups":[2,3],"recoveryRank":1}],
        "probe":{"schemaVersion":1,"captureKind":"ffn-group-omission","runtimeSourceCommit":"c".repeat(40),
            "weightRepresentation":"Bonsai-2.5-PQ2_0","adapterPath":null,"adapterScaleBits":"00000000",
            "layer":15,"omittedGroups":[2,3],"sequences":manifest["capture"]["sequences"]}});
    let probe = run(check_probe.clone())?;
    assert_eq!(probe["status"], "probe-plan-matched");
    let mut changed = check_probe.clone();
    changed["controls"]["ridge"] = json!(0.002);
    assert!(run(changed).is_err());
    let mut malformed = check_probe.clone();
    malformed["selectedSites"]
        .as_array_mut()
        .ok_or("Missing sites.")?
        .extend([
            json!({"layer":14,"omittedGroups":[1],"recoveryRank":0}),
            json!({"layer":14,"omittedGroups":[],"recoveryRank":0}),
        ]);
    assert!(run(malformed).is_err());
    let mut malformed = check_probe.clone();
    malformed["selectedSites"]
        .as_array_mut()
        .ok_or("Missing sites.")?
        .push(json!({"layer":14,"omittedGroups":[17],"recoveryRank":0}));
    assert!(run(malformed).is_err());
    let mut mismatched = check_probe;
    mismatched["selectedSites"][0]["recoveryRank"] = json!(2);
    assert!(run(mismatched).is_err());
    let capture = packet(&manifest)?;
    let mut fit = json!({"schemaVersion":1,"operation":"fit-capture","manifestPath":manifest_path,
        "manifestSha256":identity,"capturePath":capture_path,"captureFileSha256":"0".repeat(64),
        "outputPath":recovery_path,"controls":controls,"fitPlanSha256":fit_plan_sha,
        "planRepresentation":"PQ2_0",
        "selectedSites":[{"layer":15,"omittedGroups":[2,3],"recoveryRank":1}]});
    let mut wrong = capture.clone();
    wrong["rows"][2]["originalPrefixSha256"] = json!("f".repeat(64));
    let wrong_digest = write(&capture_path, &wrong)?;
    assert!(matches!(run(fit.clone()), Err(e) if e.contains("probe receipt")));
    fit["captureFileSha256"] = json!(wrong_digest);
    assert!(matches!(run(fit.clone()), Err(e) if e.contains("prefix differs")));
    wrong = capture.clone();
    wrong["studentExecution"]["prefixPolicySha256"] = json!("f".repeat(64));
    fit["captureFileSha256"] = json!(write(&capture_path, &wrong)?);
    assert!(matches!(run(fit.clone()), Err(e) if e.contains("prefix policy differs")));
    wrong = capture.clone();
    wrong["outputPath"] = json!(scratch.join("injected-destination.json"));
    fit["captureFileSha256"] = json!(write(&capture_path, &wrong)?);
    assert!(run(fit.clone()).is_err());
    assert!(!scratch.join("injected-destination.json").exists());
    fit["captureFileSha256"] = json!(write(&capture_path, &capture)?);
    let uncompensated_digest = write(&uncompensated_path, &capture)?;
    let mut unpinned = fit.clone();
    unpinned["captureFileSha256"] = Value::Null;
    assert!(run(unpinned).is_err());
    let mut wrong_rank = fit.clone();
    wrong_rank["controls"]["rank"] = json!(2);
    assert!(run(wrong_rank).is_err());
    let mut wrong_ridge = fit.clone();
    wrong_ridge["controls"]["ridge"] = json!(0.002);
    assert!(matches!(run(wrong_ridge), Err(e) if e.contains("pinned fit plan")));
    assert!(!recovery_path.exists());
    let fitted = run(fit)?;
    assert_eq!(fitted["published"], true);
    assert_eq!(fitted["calibrationManifestSha256"], identity);
    assert_eq!(
        fitted["selectedGeometrySha256"],
        probe["selectedGeometrySha256"]
    );
    let mut replay = compensated_packet(capture, &manifest, &fitted)?;
    let coefficient = |key: &str| -> crate::Result<f32> {
        serde_json::from_value(fitted["artifact"]["factors"][key][0][0].clone())
            .map_err(|e| e.to_string())
    };
    let a = coefficient("a")?;
    let b = coefficient("b")?;
    let mut check = json!({"schemaVersion":1,"operation":"check-replay","manifestPath":manifest_path,
        "manifestSha256":identity,"capturePath":capture_path,"captureFileSha256":write(&capture_path,&replay)?,
        "fitPlanSha256":fit_plan_sha,"planRepresentation":"PQ2_0",
        "selectedSites":[{"layer":15,"omittedGroups":[2,3],"recoveryRank":1}],
        "uncompensatedCapturePath":uncompensated_path,
        "uncompensatedCaptureFileSha256":uncompensated_digest,
        "recoveryArtifactPath":recovery_path,"recoveryArtifactSha256":fitted["artifactSha256"]});
    let plan_path = scratch.join("compacted-plan.json");
    check["compactedPlanOutputPath"] = json!(plan_path);
    let verified = run(check.clone())?;
    assert_eq!(verified["bitwiseVerifiedCompensatedRows"], 3);
    assert_eq!(verified["bitwiseVerifiedOriginalPrefixRows"], 3);
    assert_eq!(verified["verifiedFitInputSha256"], fitted["fitInputSha256"]);
    assert_eq!(verified["developmentScreen"]["passed"], true);
    let budget =
        crate::adapter_stack::run(json!({"operation":"plan","dataDirectory":scratch.path(),
        "compactedFfnPath":plan_path,"ffnCompensationPath":recovery_path}))?;
    assert_eq!(
        budget["compactedFfn"]["sha256"],
        verified["compactedPlanSha256"]
    );
    assert_eq!(
        budget["ffnCompensation"]["sha256"],
        fitted["artifactSha256"]
    );
    assert_eq!(budget["compactedFfn"]["siteCount"], 1);
    assert_eq!(budget["compactedFfn"]["omittedGroupCount"], 2);
    assert_eq!(budget["compactedFfn"]["plannedRecoveryFactorBytes"], 40_960);
    assert_eq!(budget["ffnCompensation"]["factorPayloadBytes"], 40_960);
    assert_eq!(
        budget["compactedFfn"]["runtimeFactorInventoryMatched"],
        true
    );
    #[cfg(windows)]
    {
        let mut automatic = json!({"schemaVersion":1,"operation":"activate-recovery",
            "dataDirectory":scratch.path(),"replay":check});
        assert!(run(automatic.clone()).is_err());
        automatic["replay"]["compactedPlanOutputPath"] = Value::Null;
        automatic["replay"]["ownerDeadlineTick"] = json!(1000);
        assert!(run(automatic.clone()).is_err());
        automatic["replay"]["ownerDeadlineTick"] = Value::Null;
        let installed = run(automatic.clone())?;
        assert_eq!(installed["activation"]["activated"], true);
        assert_eq!(
            installed["activation"]["stack"]["plan"]["sha256"],
            verified["compactedPlanSha256"]
        );
        assert_eq!(
            installed["activation"]["stack"]["recovery"]["sha256"],
            fitted["artifactSha256"]
        );
        assert_eq!(installed["activation"]["appliesOnNextLaunch"], true);
        assert_eq!(run(automatic)?["activation"]["reason"], "selection-exists");
        assert!(
            std::fs::read_dir(scratch.path())
                .map_err(|e| e.to_string())?
                .all(|entry| entry
                    .is_ok_and(|item| !item.file_name().to_string_lossy().starts_with(".ffn-")))
        );
    }
    let stack_request = json!({"operation":"plan","dataDirectory":scratch.path(),
        "compactedFfnPath":plan_path,"ffnCompensationPath":recovery_path});
    let mut orphan = stack_request.clone();
    orphan["compactedFfnPath"] = Value::Null;
    assert!(crate::adapter_stack::run(orphan).is_err());
    // A geometry-only plan remains useful for exploration but cannot offer
    // executable compensated-profile flags without its exact factor bytes.
    let mut geometry_only = stack_request.clone();
    geometry_only["ffnCompensationPath"] = Value::Null;
    let unmaterialized = crate::adapter_stack::run(geometry_only)?;
    assert_eq!(
        unmaterialized["compactedFfn"]["runtimeFactorInventoryMatched"],
        false
    );
    let alternate_path = scratch.join("alternate-plan.json");
    let mut alternate_request = stack_request.clone();
    alternate_request["compactedFfnPath"] = json!(alternate_path);
    let same_plan = json!({"schemaVersion":1,"weightRepresentation":"PQ2_0",
        "sites":[{"layer":15,"omittedGroups":[2,3],"recoveryRank":1}]});
    for (pointer, value) in [
        ("/sites/0/layer", json!(14)),
        ("/sites/0/omittedGroups", json!([1, 3])),
        ("/sites/0/recoveryRank", json!(2)),
        ("/weightRepresentation", json!("current-repacked-PTQ1_0")),
    ] {
        let mut different = same_plan.clone();
        *different
            .pointer_mut(pointer)
            .ok_or("Missing test geometry.")? = value;
        write(&alternate_path, &different)?;
        assert!(
            crate::adapter_stack::run(alternate_request.clone()).is_err(),
            "{pointer}"
        );
    }
    let mut mixed = same_plan.clone();
    mixed["sites"]
        .as_array_mut()
        .ok_or("Missing sites.")?
        .push(json!({"layer":16,"omittedGroups":[1],"recoveryRank":0}));
    write(&alternate_path, &mixed)?;
    assert_eq!(
        crate::adapter_stack::run(alternate_request.clone())?["compactedFfn"]["runtimeFactorInventoryMatched"],
        true
    );
    mixed["sites"][1]["recoveryRank"] = json!(1);
    write(&alternate_path, &mixed)?;
    assert!(crate::adapter_stack::run(alternate_request).is_err());
    let alternate_artifact = scratch.join("alternate-artifact.json");
    let mut invalid_artifact = stack_request;
    invalid_artifact["ffnCompensationPath"] = json!(alternate_artifact);
    for (pointer, val) in [
        ("/factors/a/0", json!([1.0, 2.0])),
        ("/factors/b/0/0", json!(1e100)),
        ("/factors/bSha256", json!("f".repeat(64))),
        ("/modelBoundSignSha256", json!("f".repeat(64))),
        ("/source/modelSha256", json!("f".repeat(64))),
        (
            "/developmentScreen/maximumDevelopmentRelativeSquaredError",
            json!(0.5),
        ),
        (
            "/omission/retainedAdapterPolicy",
            json!("skip-all-standard-adapters"),
        ),
    ] {
        let mut corrupt = fitted["artifact"].clone();
        *corrupt
            .pointer_mut(pointer)
            .ok_or("Missing artifact fixture field.")? = val;
        write(&alternate_artifact, &corrupt)?;
        assert!(
            crate::adapter_stack::run(invalid_artifact.clone()).is_err(),
            "{pointer}"
        );
    }
    let rejected_path = scratch.join("rejected-plan.json");
    check["compactedPlanOutputPath"] = json!(rejected_path);
    let mut missing_original = check.clone();
    missing_original["uncompensatedCaptureFileSha256"] = Value::Null;
    assert!(run(missing_original).is_err());
    // Even independently pinned bytes are unacceptable if they do not
    // reconstruct the actual input of the frozen fit.
    let mut wrong_original = packet(&manifest)?;
    wrong_original["rows"][2]["retainedBranch"] = json!(vector(9.0));
    let mut wrong_derived = check.clone();
    wrong_derived["uncompensatedCaptureFileSha256"] =
        json!(write(&uncompensated_path, &wrong_original)?);
    assert!(matches!(run(wrong_derived), Err(e) if e.contains("fit-input identity")));
    write(&uncompensated_path, &packet(&manifest)?)?;
    let mut wrong_prefix_teacher = replay.clone();
    wrong_prefix_teacher["rows"][2]["originalPrefixTeacherTarget"] = json!(vector(12.0));
    check["captureFileSha256"] = json!(write(&capture_path, &wrong_prefix_teacher)?);
    assert!(matches!(run(check.clone()), Err(e) if e.contains("Original-prefix teacher differs")));
    let mut crossed = replay.clone();
    crossed["rows"][2]["input"] = json!(vector(1.0));
    crossed["rows"][2]["sharedInputSha256"] = crossed["rows"][0]["sharedInputSha256"].clone();
    crossed["rows"][2]["compensatedBranch"] = crossed["rows"][0]["compensatedBranch"].clone();
    // The fit replay's input changes too, so only the original fit's input
    // inventory proves this reuse crosses splits.
    crossed["rows"][0]["input"] = json!(vector(4.0));
    crossed["rows"][0]["sharedInputSha256"] = json!(sha256(
        &vector(4.0)
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect::<Vec<_>>()
    ));
    let dot = a * 4.0;
    crossed["rows"][0]["compensatedBranch"] = json!(vector(10.0 + dot * b));
    check["captureFileSha256"] = json!(write(&capture_path, &crossed)?);
    assert!(matches!(run(check.clone()), Err(e) if e.contains("crosses fit/development")));
    assert!(!rejected_path.exists());
    let mut bad_teacher = replay.clone();
    bad_teacher["rows"][2]["teacherTarget"] = json!([1.0]);
    check["captureFileSha256"] = json!(write(&capture_path, &bad_teacher)?);
    assert!(matches!(run(check.clone()), Err(e) if e.contains("vector width")));
    // The replay can be bitwise right yet worse than the uncompensated
    // branch on replay's changed-prefix development input. Keep the losing
    // diagnostics and do not publish a serving plan.
    bad_teacher["rows"][2]["teacherTarget"] = json!(vector(1.0));
    check["captureFileSha256"] = json!(write(&capture_path, &bad_teacher)?);
    let rejected = run(check.clone())?;
    assert_eq!(rejected["status"], "replay-development-rejected");
    assert_eq!(rejected["bitwiseVerifiedCompensatedRows"], 3);
    assert_eq!(rejected["developmentScreen"]["passed"], false);
    assert!(rejected["compactedPlanSha256"].is_null());
    assert!(!rejected_path.exists());
    #[cfg(windows)]
    {
        use bonsai_cpu_policy::{Bonsai25Variant, chat_startup::weight_edits};
        let path = weight_edits::selection_path(scratch.path(), Bonsai25Variant::Pq2);
        let saved = std::fs::read(&path).map_err(|e| e.to_string())?;
        let mut automatic = json!({"schemaVersion":1,"operation":"activate-recovery",
            "dataDirectory":scratch.path(),"replaceExisting":true,"replay":check});
        automatic["replay"]["compactedPlanOutputPath"] = Value::Null;
        let losing = run(automatic)?;
        assert_eq!(losing["replay"], rejected);
        assert_eq!(losing["activation"]["activated"], false);
        assert_eq!(std::fs::read(path).map_err(|e| e.to_string())?, saved);
    }
    replay["rows"][0]["compensatedBranch"][1] = json!(1.0);
    check["captureFileSha256"] = json!(write(&capture_path, &replay)?);
    assert!(matches!(run(check),Err(e) if e.contains("source-order F32")));
    assert!(!rejected_path.exists());
    Ok(())
}
