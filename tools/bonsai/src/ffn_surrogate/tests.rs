//! Whole-branch fitting, split isolation and bounded failure controls.

use super::*;

fn vector(first: f32, second: f32) -> Vec<f32> {
    let mut values = vec![0.0; WIDTH];
    values[0] = first;
    values[1] = second;
    values
}

fn fixture() -> Value {
    let source = json!({"modelSha256":"a".repeat(64),"runtimeSha256":"b".repeat(64),
        "runtimeSourceCommit":"c".repeat(40),"adapterSha256":null,
        "adapterScaleBits":"00000000","weightRepresentation":"PQ2_0",
        "executionProfile":PROFILE,"graphIdentity":"synthetic-unit-fixture"});
    let site = json!({"layer":15,"inputBasis":"original-ffn-normalized-input",
        "targetBasis":"complete-ffn-branch-delta","inputWidth":WIDTH,"outputWidth":WIDTH});
    let controls = json!({"rank":2,"ridge":0.000_001,"timeBudgetMilliseconds":5000});
    let rows = json!([
        {"sampleId":"fit-a","groupId":"fit-a-group","tokenIndex":0,"split":"fit",
            "input":vector(1.0,0.0),"target":vector(2.0,0.0)},
        {"sampleId":"fit-b","groupId":"fit-b-group","tokenIndex":0,"split":"fit",
            "input":vector(0.0,1.0),"target":vector(0.0,3.0)},
        {"sampleId":"dev","groupId":"dev-group","tokenIndex":0,"split":"development",
            "input":vector(1.0,1.0),"target":vector(2.0,3.0)}]);
    json!({"schemaVersion":1,"source":source,"site":site,"controls":controls,"rows":rows})
}

#[test]
fn recovers_linear_map_from_exported_factors_without_quality_claims() -> crate::Result<()> {
    let result = run(fixture())?;
    assert_eq!(result["status"], "fitted-unqualified");
    assert_eq!(result["effectiveRank"], 2);
    assert_eq!(result["factorPayloadBytes"], 81_920);
    let error = result["diagnostics"]["development"]["relativeSquaredError"]
        .as_f64()
        .ok_or("Missing development error.")?;
    assert!(error < 1e-10);
    for field in [
        "developmentUsedForFit",
        "finalHeldoutUsed",
        "sourceAuthenticated",
        "runtimeImplemented",
        "behaviorQualified",
        "performanceQualified",
        "processMemoryQualified",
        "installed",
    ] {
        assert_eq!(result[field], false, "{field}");
    }
    assert_eq!(
        result["artifact"]["composition"],
        "replace-complete-ffn-branch"
    );
    assert_eq!(result["artifact"]["applySkippedSiteAdapterAgain"], false);
    assert_eq!(result["artifact"]["enabled"], false);
    let a: Vec<Vec<f32>> = serde_json::from_value(result["artifact"]["factors"]["a"].clone())
        .map_err(|error| error.to_string())?;
    assert_eq!(result["artifact"]["factors"]["aSha256"], factor_hash(&a)?);
    Ok(())
}

#[test]
fn development_changes_neither_subspace_nor_regression() -> crate::Result<()> {
    let mut request = fixture();
    let first = run(request.clone())?;
    request["rows"][2]["input"] = json!(vector(-100.0, 100.0));
    request["rows"][2]["target"] = json!(vector(-500.0, -600.0));
    let second = run(request)?;
    assert_eq!(first["artifact"]["factors"], second["artifact"]["factors"]);
    assert_eq!(first["diagnostics"]["fit"], second["diagnostics"]["fit"]);
    assert_ne!(
        first["diagnostics"]["development"],
        second["diagnostics"]["development"]
    );
    Ok(())
}

#[test]
fn rank_deficient_targets_reduce_rank_and_duplicate_inputs_use_ridge() -> crate::Result<()> {
    let mut request = fixture();
    request["rows"][1]["input"] = json!(vector(1.0, 0.0));
    request["rows"][1]["target"] = json!(vector(2.0, 0.0));
    let result = run(request)?;
    assert_eq!(result["effectiveRank"], 1);
    assert_eq!(result["factorPayloadBytes"], 40_960);
    Ok(())
}

#[test]
fn reduced_rank_ridge_recovers_predictable_output_at_fixed_rank() -> crate::Result<()> {
    let mut request = fixture();
    request["controls"]["rank"] = json!(1);
    request["controls"]["ridge"] = json!(1.0);
    // Input +x and -x share the largest output. A linear predictor cannot
    // learn that component. Only the independent y direction has fit gain.
    request["rows"][0]["target"] = json!(vector(5.0, 0.0));
    request["rows"][1]["target"] = json!(vector(0.0, 2.0));
    let extra = json!({"sampleId":"extra","groupId":"extra","tokenIndex":0,"split":"fit",
        "input":vector(-1.0,0.0),"target":vector(5.0,0.0)});
    request["rows"]
        .as_array_mut()
        .ok_or("Missing rows.")?
        .push(extra);
    let legacy = run(request.clone())?;
    request["controls"]["method"] = json!("reduced-rank-ridge-v1");
    let reduced = run(request.clone())?;
    assert_eq!(reduced["effectiveRank"], 1);
    let fit_error = |result: &Value| result["diagnostics"]["fit"]["relativeSquaredError"].as_f64();
    assert!(
        fit_error(&reduced).ok_or("Missing reduced error.")?
            < fit_error(&legacy).ok_or("Missing legacy error.")?
    );
    let factors = &reduced["artifact"]["factors"];
    let a: Vec<Vec<f32>> =
        serde_json::from_value(factors["a"].clone()).map_err(|e| e.to_string())?;
    let b: Vec<Vec<f32>> =
        serde_json::from_value(factors["b"].clone()).map_err(|e| e.to_string())?;
    // With lambda=1, the exact ridge coefficient for y is 2/(1+1).
    assert!((a[0][1] * b[0][1] - 1.0).abs() < 1e-6);
    assert!(a[0][0].abs() < 1e-6 && b[0][0].abs() < 1e-6);
    request["rows"][2]["target"] = json!(vector(999.0, -999.0));
    assert_eq!(run(request)?["artifact"]["factors"], *factors);
    Ok(())
}

#[test]
fn rejects_final_holdout_and_sample_or_group_leakage() {
    for (field, value) in [
        ("split", "holdout"),
        ("sampleId", "fit-a"),
        ("groupId", "fit-a-group"),
    ] {
        let mut request = fixture();
        request["rows"][2][field] = json!(value);
        assert!(run(request).is_err(), "{field}");
    }
}

#[test]
fn input_split_isolation_survives_renamed_samples_and_groups() -> crate::Result<()> {
    let request: Request = serde_json::from_value(fixture()).map_err(|error| error.to_string())?;
    for fit_index in [0, 1] {
        let mut duplicate: Request =
            serde_json::from_value(fixture()).map_err(|error| error.to_string())?;
        duplicate.rows[2].input = duplicate.rows[fit_index].input.clone();
        assert_eq!(
            duplicate.validate().err().as_deref(),
            Some("An identical F32 input crosses fit/development splits.")
        );
    }
    let mut same_split = request;
    same_split.rows[1].input = same_split.rows[0].input.clone();
    same_split.validate()?;
    // Compare exact F32 inputs rather than introducing a numerical tolerance
    // into an admission guard: a one-bit change remains a distinct input.
    same_split.rows[2].input = same_split.rows[0].input.clone();
    same_split.rows[2].input[0] = f32::from_bits(1.0_f32.to_bits() + 1);
    same_split.validate()?;
    Ok(())
}

#[test]
fn rejects_wrong_basis_shapes_controls_and_nonfinite_values() -> crate::Result<()> {
    let mut request = fixture();
    request["site"]["inputBasis"] = json!("original-ffn-hidden");
    assert!(run(request).is_err());
    let mut request = fixture();
    request["rows"][0]["input"] = json!([1.0]);
    assert!(run(request).is_err());
    for (field, value) in [("rank", 17), ("rank", 3), ("timeBudgetMilliseconds", 0)] {
        let mut request = fixture();
        request["controls"][field] = json!(value);
        assert!(run(request).is_err());
    }
    let mut request: Request =
        serde_json::from_value(fixture()).map_err(|error| error.to_string())?;
    request.rows[0].target[0] = f32::NAN;
    assert!(request.validate().is_err());
    Ok(())
}

#[test]
fn rejects_zero_targets_and_expired_time_or_work() -> crate::Result<()> {
    let mut request = fixture();
    request["rows"][0]["target"] = json!(vector(0.0, 0.0));
    request["rows"][1]["target"] = json!(vector(0.0, 0.0));
    assert!(run(request).is_err());
    let request: Request = serde_json::from_value(fixture()).map_err(|error| error.to_string())?;
    let rows: Vec<_> = request
        .rows
        .iter()
        .filter(|row| row.split == Split::Fit)
        .collect();
    assert!(solver::fit(&rows, 2, 0.001, FitMethod::Pivoted, Instant::now()).is_err());
    let mut work = solver::MAX_WORK;
    assert!(solver::charge(&mut work, 1, Instant::now() + Duration::from_secs(1)).is_err());
    Ok(())
}

#[test]
fn fit_input_hash_and_receipt_omit_output_path_and_report_calibration_metrics() -> crate::Result<()>
{
    let baseline = run(fixture())?;
    assert_eq!(baseline["published"], false);
    assert!(
        baseline
            .as_object()
            .ok_or("Missing surrogate receipt object.")?
            .get("outputPath")
            .is_none()
    );
    let dev = &baseline["diagnostics"]["development"];
    assert!(
        dev["worstRowRelativeL2Error"]
            .as_f64()
            .is_some_and(|v| v < 1e-5)
    );
    assert!(
        dev["meanCosineSimilarity"]
            .as_f64()
            .is_some_and(|v| v > 0.999_999)
    );
    assert!(
        dev["minCosineSimilarity"]
            .as_f64()
            .is_some_and(|v| v > 0.999_999)
    );
    assert!(
        dev["meanOutputEnergyEntropy"]
            .as_f64()
            .is_some_and(|v| (0.0..=1.0).contains(&v))
    );
    assert!(
        dev["meanOutputCoordinateCoverage"]
            .as_f64()
            .is_some_and(|v| (0.0..=1.0).contains(&v))
    );

    let dir = std::env::temp_dir().join(format!(
        "bonsai-ffn-surrogate-pathfree-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).map_err(|error| error.to_string())?;
    let out_path = dir.join("surrogate.json");
    let mut with_output = fixture();
    with_output["outputPath"] = json!(out_path);
    let published = run(with_output);
    let _ = std::fs::remove_file(&out_path);
    let _ = std::fs::remove_dir(&dir);
    let published = published?;
    assert_eq!(published["published"], true);
    assert!(
        published
            .as_object()
            .ok_or("Missing published surrogate receipt object.")?
            .get("outputPath")
            .is_none()
    );
    assert_eq!(
        baseline["artifact"]["fitInputSha256"],
        published["artifact"]["fitInputSha256"]
    );
    assert_eq!(baseline["artifactSha256"], published["artifactSha256"]);
    Ok(())
}

#[test]
fn accepts_raw_ffn_probe_vector_stats_and_rejects_unknown_fields() -> crate::Result<()> {
    let lock: Value = serde_json::from_str(BONSAI_25_MODEL_LOCK).map_err(|e| e.to_string())?;
    let pq2_sha = lock["variants"]["pq2"]["sha256"]
        .as_str()
        .ok_or("Missing pq2 sha256 in lock")?;

    let mut probe = fixture();
    probe["source"]["modelSha256"] = json!(pq2_sha);
    probe["source"]["weightRepresentation"] = json!("Bonsai-2.5-PQ2_0");
    let row_stats = json!({
        "input": {"l2Norm": 1.0, "energyEntropy": 0.0, "coordinateCoverage": 1.0 / 5120.0},
        "target": {"l2Norm": 2.0, "energyEntropy": 0.0, "coordinateCoverage": 1.0 / 5120.0},
        "inputTargetCosine": 1.0
    });
    for idx in 0..3 {
        probe["rows"][idx]["vectorStats"] = if idx == 2 {
            json!({
                "input": {"l2Norm": 1.414, "energyEntropy": 0.693, "coordinateCoverage": 2.0 / 5120.0},
                "target": {"l2Norm": 3.605, "energyEntropy": 0.673, "coordinateCoverage": 2.0 / 5120.0},
                "inputTargetCosine": null
            })
        } else {
            row_stats.clone()
        };
    }
    probe["vectorStats"] = json!({
        "input": {"count": 3, "meanL2Norm": 1.138, "meanEnergyEntropy": 0.231, "meanCoordinateCoverage": 0.00026},
        "target": {"count": 3, "meanL2Norm": 2.868, "meanEnergyEntropy": 0.224, "meanCoordinateCoverage": 0.00026},
        "cosineSampleCount": 2,
        "meanInputTargetCosine": 1.0
    });

    let result = run(probe.clone())?;
    assert_eq!(result["status"], "fitted-unqualified");
    assert_eq!(result["effectiveRank"], 2);

    // Truly unknown fields on top-level request or row must still fail closed.
    let mut bad_req = probe.clone();
    bad_req["unexpectedTopField"] = json!(1);
    assert!(run(bad_req).is_err());

    let mut bad_row = probe;
    bad_row["rows"][0]["unexpectedRowField"] = json!("bad");
    assert!(run(bad_row).is_err());
    Ok(())
}

#[test]
fn source_adapter_target_count_round_trips_omitted_null_and_some() -> crate::Result<()> {
    let base_source = fixture()["source"].clone();

    let omitted: Source = serde_json::from_value(base_source.clone()).map_err(|e| e.to_string())?;
    assert_eq!(omitted.adapter_target_count, None);
    let omitted_json = serde_json::to_value(&omitted).map_err(|e| e.to_string())?;
    assert!(omitted_json.get("adapterTargetCount").is_none());

    let mut null_source = base_source.clone();
    null_source["adapterTargetCount"] = Value::Null;
    let from_null: Source = serde_json::from_value(null_source).map_err(|e| e.to_string())?;
    assert_eq!(from_null.adapter_target_count, None);
    let from_null_json = serde_json::to_value(&from_null).map_err(|e| e.to_string())?;
    assert!(from_null_json.get("adapterTargetCount").is_none());

    let mut some_source = base_source;
    some_source["adapterTargetCount"] = json!(128);
    let from_some: Source = serde_json::from_value(some_source).map_err(|e| e.to_string())?;
    assert_eq!(from_some.adapter_target_count, Some(128));
    let from_some_json = serde_json::to_value(&from_some).map_err(|e| e.to_string())?;
    assert_eq!(from_some_json["adapterTargetCount"], json!(128));
    Ok(())
}
