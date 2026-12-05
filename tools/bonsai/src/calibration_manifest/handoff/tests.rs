use super::{Path, Value, json, prefix_sha256, sha256};
use crate::calibration_manifest::{run, tests::fixture};

fn write(path: &Path, value: &Value) -> crate::Result<String> {
    let bytes = serde_json::to_vec(value).map_err(|e| e.to_string())?;
    std::fs::write(path, &bytes).map_err(|e| e.to_string())?;
    Ok(sha256(&bytes))
}

fn vector(first: f32) -> Vec<f32> {
    let mut row = vec![0.0; 5120];
    row[0] = first;
    row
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
    Ok(
        json!({"schemaVersion":2,"source":source,"site":{"layer":15,"inputBasis":"original-ffn-normalized-input",
        "targetBasis":"teacher-minus-retained-ffn-branch","inputWidth":5120,"outputWidth":5120},
        "omission":{"groupWidth":1024,"originalHiddenWidth":17408,"omittedGroups":[2,3],
        "transform":"independent-contiguous-1024-signed-hadamard-v1",
        "retainedAdapterPolicy":"zero-omitted-original-hidden-before-standard-adapter",
        "signIdentity":{"fullSignsSha256":"a".repeat(64),"downSignOffset":11264,"downSignCount":17408}},
        "studentExecution":{"executionProfile":"experimental-ffn-group-omission-cpu-scalar-unfused-v1","graphIdentity":"omitted",
        "prefixPolicySha256":"b".repeat(64)},"captureSha256":"c".repeat(64),"rows":rows}),
    )
}

#[test]
fn manifest_bound_fit_and_replay_export_consumable_single_site_plan() -> crate::Result<()> {
    let scratch = crate::bounded_input::ScratchDir::new("W8-handoff")?;
    let manifest = fixture()?;
    let manifest_path = scratch.join("manifest.json");
    let capture_path = scratch.join("capture.json");
    let recovery_path = scratch.join("recovery.json");
    write(&manifest_path, &manifest)?;
    let identity = run(manifest.clone())?["manifestSha256"].clone();
    let check_probe = json!({"schemaVersion":1,"operation":"check-probe","manifestPath":manifest_path,
        "manifestSha256":identity,"planRepresentation":"PQ2_0","rank":1,
        "selectedSites":[{"layer":15,"omittedGroups":[2,3],"recoveryRank":1}],
        "probe":{"schemaVersion":1,"captureKind":"ffn-group-omission","runtimeSourceCommit":"c".repeat(40),
            "weightRepresentation":"Bonsai-2.5-PQ2_0","adapterPath":null,"adapterScaleBits":"00000000",
            "layer":15,"omittedGroups":[2,3],"sequences":manifest["capture"]["sequences"]}});
    assert_eq!(run(check_probe.clone())?["status"], "probe-plan-matched");
    let mut mismatched = check_probe;
    mismatched["selectedSites"][0]["recoveryRank"] = json!(2);
    assert!(run(mismatched).is_err());
    let capture = packet(&manifest)?;
    let mut fit = json!({"schemaVersion":1,"operation":"fit-capture","manifestPath":manifest_path,
        "manifestSha256":identity,"capturePath":capture_path,"captureFileSha256":"0".repeat(64),
        "outputPath":recovery_path,"controls":{"rank":1,"ridge":0.001,"timeBudgetMilliseconds":5000}});
    let mut wrong = capture.clone();
    wrong["rows"][2]["originalPrefixSha256"] = json!("f".repeat(64));
    let wrong_digest = write(&capture_path, &wrong)?;
    assert!(matches!(run(fit.clone()), Err(e) if e.contains("probe receipt")));
    fit["captureFileSha256"] = json!(wrong_digest);
    assert!(matches!(run(fit.clone()), Err(e) if e.contains("prefix differs")));
    fit["captureFileSha256"] = json!(write(&capture_path, &capture)?);
    let fitted = run(fit)?;
    assert_eq!(fitted["published"], true);
    assert_eq!(fitted["calibrationManifestSha256"], identity);
    let mut replay = capture;
    replay["schemaVersion"] = json!(3);
    replay["studentExecution"]["graphIdentity"] = json!("compensated");
    replay["studentExecution"]["executionProfile"] =
        json!("experimental-ffn-group-compensation-cpu-scalar-unfused-v1");
    replay["kind"] = json!("experimental-structured-ffn-compensated-replay-v1");
    replay["recoveryArtifactSha256"] = fitted["artifactSha256"].clone();
    replay["factorApplicationArithmetic"] = fitted["factorApplicationArithmetic"].clone();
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
    let mut check = json!({"schemaVersion":1,"operation":"check-replay","manifestPath":manifest_path,
        "manifestSha256":identity,"capturePath":capture_path,"captureFileSha256":write(&capture_path,&replay)?,
        "recoveryArtifactPath":recovery_path,"recoveryArtifactSha256":fitted["artifactSha256"]});
    let plan_path = scratch.join("compacted-plan.json");
    check["compactedPlanOutputPath"] = json!(plan_path);
    let verified = run(check.clone())?;
    assert_eq!(verified["bitwiseVerifiedCompensatedRows"], 3);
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
    let rejected_path = scratch.join("rejected-plan.json");
    check["compactedPlanOutputPath"] = json!(rejected_path);
    replay["rows"][0]["compensatedBranch"][1] = json!(1.0);
    check["captureFileSha256"] = json!(write(&capture_path, &replay)?);
    assert!(matches!(run(check),Err(e) if e.contains("source-order F32")));
    assert!(!rejected_path.exists());
    Ok(())
}
