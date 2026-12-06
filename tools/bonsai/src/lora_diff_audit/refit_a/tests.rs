//! Unit tests for W4 direct `A`-factor refitting (`refit-a`).

use std::collections::BTreeMap;

use serde_json::{Value, json};

use super::super::gguf_adapter::{
    ExportDtype, ExportTensorPair, read_lora_gguf_pairs_with_dims, write_lora_gguf,
};
use super::super::{Request, run, validate_request};
use super::{
    RefitAMode, RefitCaptureReceiptPin, RefitRow, RefitSiteInput, RefitSplit, bytes_sha256,
    load_capture_rows, run_refit_a_with_dims, validate_cross_site_splits, validate_refit_rows,
};
use crate::bounded_input::ScratchDir;

fn toy_dims() -> BTreeMap<String, (usize, usize, &'static str)> {
    [
        ("blk.0.ffn_down.weight".to_owned(), (12, 8, "ffn_down")),
        ("blk.3.attn_k.weight".to_owned(), (10, 6, "attn_k")),
        ("blk.63.ffn_down.weight".to_owned(), (12, 8, "ffn_down")),
    ]
    .into_iter()
    .collect()
}

fn assert_path_free_receipt(receipt: &Value, scratch_str: &str) -> crate::Result<()> {
    let obj = receipt
        .as_object()
        .ok_or("refit-a receipt must be a JSON object")?;
    for forbidden in ["outputPath", "sourceAdapterPath", "rowsPath"] {
        assert!(
            !obj.contains_key(forbidden),
            "Receipt leaked forbidden path field '{forbidden}': {receipt}"
        );
    }
    let serialized = serde_json::to_string(receipt).map_err(|e| e.to_string())?;
    assert!(
        !serialized.contains(scratch_str),
        "Receipt leaked raw scratch path '{scratch_str}': {serialized}"
    );
    Ok(())
}

fn make_row(
    sample_id: &str,
    group_id: &str,
    token_index: u32,
    split: &str,
    label: Option<&str>,
    input: Vec<f32>,
) -> Value {
    let mut obj = json!({
        "sampleId": sample_id,
        "groupId": group_id,
        "tokenIndex": token_index,
        "split": split,
        "input": input,
    });
    if let Some(lbl) = label {
        obj["label"] = json!(lbl);
    }
    obj
}

#[test]
fn refit_capture_receipt_binds_original_artifact_and_parent() -> crate::Result<()> {
    let scratch = ScratchDir::new("refit-capture-pin")?;
    let path = scratch.join("rows.json");
    let receipt_path = scratch.join("capture-receipt.json");
    let rows = vec![
        make_row("one", "group-one", 0, "fit", None, vec![1.0, 0.0]),
        make_row("two", "group-two", 0, "fit", None, vec![0.0, 1.0]),
        make_row(
            "three",
            "group-three",
            0,
            "development",
            None,
            vec![1.0, 1.0],
        ),
    ];
    let bytes = serde_json::to_vec(&rows).map_err(|error| error.to_string())?;
    std::fs::write(&path, &bytes).map_err(|error| error.to_string())?;
    let parent = "ab".repeat(32);
    let target = "blk.63.ffn_down.weight";
    let site = RefitSiteInput {
        target: target.into(),
        ..Default::default()
    };
    let mut receipt = json!({
        "event": "ffn-probe-captured",
        "rows": 3,
        "captureArtifact": {
            "role": "refit-a-ffn-rows",
            "name": "rows.json",
            "bytes": bytes.len(),
            "sha256": bytes_sha256(&bytes)?,
        },
        "executionProfile": super::CAPTURE_EXECUTION_PROFILE,
        "adapterSha256": parent,
        "adapterScale": 1.0,
        "adapterScaleBits": "3f800000",
        "adapterTargetCount": 2,
        "qualification": "unqualified research capture",
        "captureKind": "refit-a-ffn",
        "target": target,
    });
    let receipt_bytes = serde_json::to_vec(&receipt).map_err(|error| error.to_string())?;
    std::fs::write(&receipt_path, &receipt_bytes).map_err(|error| error.to_string())?;
    let pin = RefitCaptureReceiptPin {
        receipt_path: receipt_path.clone(),
        expected_sha256: bytes_sha256(&receipt_bytes)?,
        producer_request: None,
    };
    let (admitted, binding) = load_capture_rows(&site, &path, &pin, &parent, 2)?;
    assert_eq!(admitted.len(), 3);
    assert_eq!(binding.rows_sha256, bytes_sha256(&bytes)?);
    assert!(load_capture_rows(&site, &path, &pin, &"cd".repeat(32), 2).is_err());
    assert!(load_capture_rows(&site, &path, &pin, &parent, 3).is_err());
    let mut changed = bytes.clone();
    changed.push(b' ');
    std::fs::write(&path, &changed).map_err(|error| error.to_string())?;
    assert!(load_capture_rows(&site, &path, &pin, &parent, 2).is_err());
    std::fs::write(&path, &bytes).map_err(|error| error.to_string())?;
    receipt["adapterScaleBits"] = json!("00000000");
    let altered = serde_json::to_vec(&receipt).map_err(|error| error.to_string())?;
    std::fs::write(&receipt_path, &altered).map_err(|error| error.to_string())?;
    assert!(load_capture_rows(&site, &path, &pin, &parent, 2).is_err());
    let altered_pin = RefitCaptureReceiptPin {
        receipt_path,
        expected_sha256: bytes_sha256(&altered)?,
        producer_request: None,
    };
    assert!(load_capture_rows(&site, &path, &altered_pin, &parent, 2).is_err());
    Ok(())
}

#[test]
fn refit_capture_request_replays_exact_rows_and_rejects_token_overlap() -> crate::Result<()> {
    let scratch = ScratchDir::new("refit-capture-request")?;
    let request_path = scratch.join("producer-request.json");
    let rows: Vec<RefitRow> = serde_json::from_value(json!([
        make_row("one", "group-one", 0, "fit", None, vec![1.0, 0.0]),
        make_row("one", "group-one", 1, "fit", None, vec![0.0, 1.0]),
        make_row("two", "group-two", 0, "development", None, vec![1.0, 1.0])
    ]))
    .map_err(|error| error.to_string())?;
    let receipt: super::CaptureReceipt = serde_json::from_value(json!({
        "event":"ffn-probe-captured","rows":3,
        "captureArtifact":{"role":"refit-a-ffn-rows","name":"rows.json","bytes":1024,"sha256":"a".repeat(64)},
        "executionProfile":super::CAPTURE_EXECUTION_PROFILE,"adapterSha256":"b".repeat(64),
        "adapterScale":1.0,"adapterScaleBits":"3f800000","adapterTargetCount":2,
        "qualification":"unqualified research capture","captureKind":"refit-a-ffn","target":"blk.63.ffn_down.weight"
    })).map_err(|error| error.to_string())?;
    let request = json!({"schemaVersion":1,"captureKind":"refit-a-ffn",
    "modelPath":scratch.join("model.gguf"),"adapterPath":scratch.join("adapter.gguf"),
    "adapterScaleBits":"3f800000","weightRepresentation":"Bonsai-2.5-PQ2_0","layer":63,
    "runtimeSourceCommit":"a".repeat(40),"absoluteDeadlineUnixMs":1000,"capturePath":scratch.join("rows.json"),
    "patchPath":null,"sequences":[
        {"sampleId":"one","groupId":"group-one","split":"fit","tokenIds":[25,26],"captureTokenIndices":[1,0]},
        {"sampleId":"two","groupId":"group-two","split":"development","tokenIds":[27],"captureTokenIndices":[0]}
    ]});
    let repin = |request: &Value| -> crate::Result<super::ProducerRequestPin> {
        let bytes = serde_json::to_vec(request).map_err(|error| error.to_string())?;
        std::fs::write(&request_path, &bytes).map_err(|error| error.to_string())?;
        Ok(super::ProducerRequestPin {
            path: request_path.clone(),
            expected_sha256: bytes_sha256(&bytes)?,
        })
    };
    let pin = repin(&request)?;
    let binding = super::load_producer_request(&pin, &receipt, &rows)?;
    assert_eq!(binding.request_sha256, pin.expected_sha256);
    assert_eq!(binding.samples.len(), 2);
    let mut reorder = rows.clone();
    reorder.swap(0, 1);
    assert!(super::load_producer_request(&pin, &receipt, &reorder).is_err());
    for (field, value) in [
        ("layer", json!(62)),
        ("adapterScaleBits", json!("00000000")),
    ] {
        let mut changed = request.clone();
        changed[field] = value;
        let new_pin = repin(&changed)?;
        assert!(super::load_producer_request(&pin, &receipt, &rows).is_err());
        assert!(super::load_producer_request(&new_pin, &receipt, &rows).is_err());
    }
    let mut overlap = request;
    overlap["sequences"][1]["tokenIds"] = json!([25, 26]);
    assert!(super::load_producer_request(&repin(&overlap)?, &receipt, &rows).is_err());
    Ok(())
}

#[test]
fn refit_capture_bindings_require_one_profile_and_distinct_receipts() {
    let binding = |receipt: String, scale: &str| super::CaptureBinding {
        receipt_sha256: receipt,
        rows_sha256: "aa".repeat(32),
        execution_profile: super::CAPTURE_EXECUTION_PROFILE.into(),
        adapter_scale_bits: scale.into(),
        producer_request: None,
    };
    let first = || binding("ab".repeat(32), "3f800000");
    let second = || binding("cd".repeat(32), "3f800000");
    assert!(super::validate_capture_bindings(&[Some(first()), Some(second())]).is_ok());
    assert!(super::validate_capture_bindings(&[Some(first()), None]).is_err());
    assert!(super::validate_capture_bindings(&[Some(first()), Some(first())]).is_err());
    assert!(
        super::validate_capture_bindings(&[
            Some(first()),
            Some(binding("cd".repeat(32), "3f000000")),
        ])
        .is_err()
    );
    assert!(super::validate_capture_bindings(&[None, None]).is_ok());
}

#[test]
fn refit_stored_f16_support_counts_rounded_zeros() -> crate::Result<()> {
    let (a, evaluated) = super::round_trip_a_factors(&[1e-10, 1.0, -1e-10, 0.0], ExportDtype::F16)?;
    assert_eq!(super::per_rank_nonzero_counts(&a, 1, 4), vec![1]);
    assert_eq!(
        evaluated,
        a.iter().copied().map(f64::from).collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
fn refit_split_guards_cover_joint_candidate_and_signed_zero() -> crate::Result<()> {
    let fixture = vec![
        make_row("sample-a", "group-a", 0, "fit", None, vec![1.0, 0.0]),
        make_row("sample-b", "group-b", 0, "fit", None, vec![0.0, 1.0]),
        make_row(
            "sample-c",
            "group-c",
            0,
            "development",
            None,
            vec![1.0, 1.0],
        ),
    ];
    let rows: Vec<RefitRow> =
        serde_json::from_value(json!(fixture)).map_err(|error| error.to_string())?;
    assert!(validate_cross_site_splits(&[rows.clone(), rows.clone()]).is_ok());
    let mut second = rows.clone();
    second[2].sample_id = "another-sample".into();
    second[2].group_id = "group-a".into();
    assert!(validate_cross_site_splits(&[rows.clone(), second]).is_err());
    let mut second = rows.clone();
    second[0].group_id = "other-group".into();
    assert!(validate_cross_site_splits(&[rows.clone(), second]).is_err());
    let mut zero_variant = rows;
    zero_variant[2].input = vec![1.0, -0.0];
    assert!(
        validate_refit_rows(
            &zero_variant,
            "synthetic",
            RefitAMode::ActivationWeightedRidge,
            false,
            None,
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn activation_weighted_ridge_refits_sparse_a_and_keeps_b_alpha_untouched() -> crate::Result<()> {
    let scratch = ScratchDir::new("refit-a-ridge")?;
    let scratch_str = scratch.path().to_string_lossy().to_string();
    let dims = toy_dims();
    let src = scratch.join("parent.gguf");
    let target = "blk.63.ffn_down.weight";
    let untouched = "blk.3.attn_k.weight";

    let mut a_old = vec![0.0_f32; 2 * 12];
    for r in 0..2 {
        for j in 0..12 {
            a_old[r * 12 + j] = if (j + r) % 3 == 0 { 0.8 } else { 0.15 };
        }
    }
    let mut b_old = vec![0.0_f32; 8 * 2];
    for o in 0..8 {
        b_old[o * 2] = if o < 4 { 0.7 } else { 0.1 };
        b_old[o * 2 + 1] = if o >= 4 { -0.6 } else { 0.2 };
    }
    let alpha = 4.0_f32;
    let src_pair = ExportTensorPair {
        gguf_base_name: target.to_owned(),
        in_features: 12,
        out_features: 8,
        rank: 2,
        lora_a_f32: a_old,
        lora_b_f32: b_old.clone(),
    };
    let untouched_a = vec![0.25_f32; 2 * 10];
    let untouched_b = vec![-0.375_f32; 6 * 2];
    let untouched_pair = ExportTensorPair {
        gguf_base_name: untouched.to_owned(),
        in_features: 10,
        out_features: 6,
        rank: 2,
        lora_a_f32: untouched_a.clone(),
        lora_b_f32: untouched_b.clone(),
    };
    let parent = write_lora_gguf(
        &src,
        ExportDtype::F32,
        alpha,
        &[("bonsai.composition.method", "ridge-parent")],
        &[untouched_pair, src_pair],
    )?;

    // Correlated input channels so refitting retained coordinates compensates for pruned ones.
    let make_x = |c0: f32, c1: f32, c2: f32| -> Vec<f32> {
        vec![
            c0,
            c0 * 0.9 + 0.05 * c1,
            c1,
            c1 * 0.85 + 0.05 * c2,
            c2,
            c2 * 0.8 + 0.05 * c0,
            c0 * 0.5 + c1 * 0.5,
            c1 * 0.5 - c2 * 0.5,
            c2 * 0.5 + c0 * 0.5,
            c0 * 0.3,
            c1 * 0.3,
            c2 * 0.3,
        ]
    };
    let rows = vec![
        make_row("fit-1", "fg-1", 0, "fit", None, make_x(1.2, -0.4, 0.7)),
        make_row("fit-2", "fg-2", 0, "fit", None, make_x(-0.8, 1.1, -0.3)),
        make_row("fit-3", "fg-3", 0, "fit", None, make_x(0.4, 0.9, 1.3)),
        make_row("fit-4", "fg-4", 0, "fit", None, make_x(-1.1, -0.7, 0.9)),
        make_row("fit-5", "fg-5", 0, "fit", None, make_x(0.6, -1.2, -0.5)),
        make_row(
            "dev-1",
            "dg-1",
            0,
            "development",
            None,
            make_x(0.9, 0.3, -0.8),
        ),
        make_row(
            "dev-2",
            "dg-2",
            0,
            "development",
            None,
            make_x(-0.5, 0.7, 1.0),
        ),
    ];

    // 1. Test primal Cholesky regime (maxNonzeroPerRank = 3 -> total_support = 6 <= dual_dim = 10)
    let out_primal = scratch.join("out-primal.gguf");
    let req_primal: Request = serde_json::from_value(json!({
        "schemaVersion": 1,
        "operation": "refit-a",
        "adapterPath": src,
        "outputPath": out_primal,
        "refitAConfig": {
            "mode": "activation-weighted-ridge",
            "expectedInputSha256": parent.sha256,
            "ridge": 1e-4,
            "maxNonzeroPerRank": 3,
            "diagnosticPromptSha256s": ["aa".repeat(32)],
            "sites": [{
                "target": target,
                "rows": rows
            }]
        }
    }))
    .map_err(|e| e.to_string())?;
    validate_request(&req_primal)?;
    let receipt = run_refit_a_with_dims(&req_primal, &dims)?;
    assert_path_free_receipt(&receipt, &scratch_str)?;
    assert_eq!(receipt["published"], true);
    assert_eq!(receipt["status"], "published-and-verified");
    assert_eq!(receipt["sourceAdapterSha256"], parent.sha256);
    assert_eq!(receipt["verification"]["verified"], true);

    let diag = &receipt["perSiteDiagnostics"][target];
    assert_eq!(diag["maxRankNonzero"], 3);
    let after_fit_mse = diag["afterFitMse"].as_f64().ok_or("missing afterFitMse")?;
    let before_fit_mse = diag["beforePrunedFitMse"]
        .as_f64()
        .ok_or("missing beforePrunedFitMse")?;
    let after_dev_mse = diag["afterDevelopmentMse"]
        .as_f64()
        .ok_or("missing afterDevelopmentMse")?;
    let before_dev_mse = diag["beforePrunedDevelopmentMse"]
        .as_f64()
        .ok_or("missing beforePrunedDevelopmentMse")?;
    assert!(
        after_fit_mse < before_fit_mse,
        "Expected fit MSE {after_fit_mse} < pruned baseline {before_fit_mse}"
    );
    assert!(
        after_dev_mse < before_dev_mse,
        "Expected dev MSE {after_dev_mse} < pruned baseline {before_dev_mse}"
    );

    let reloaded = read_lora_gguf_pairs_with_dims(&out_primal, &dims)?;
    assert_eq!(reloaded.alpha.to_bits(), alpha.to_bits());
    assert_eq!(reloaded.sha256, receipt["sha256"]);
    assert_eq!(reloaded.bytes, receipt["bytes"]);
    assert_eq!(reloaded.pairs.len(), 2);
    // Untouched site exact equality
    assert_eq!(reloaded.pairs[0].gguf_base_name, untouched);
    assert_eq!(reloaded.pairs[0].lora_a_f32, untouched_a);
    assert_eq!(reloaded.pairs[0].lora_b_f32, untouched_b);
    // Refitted site keeps B fixed and obeys final sparsity <= 3 per rank
    assert_eq!(reloaded.pairs[1].gguf_base_name, target);
    assert_eq!(reloaded.pairs[1].lora_b_f32, b_old);
    for r in 0..2 {
        let nnz = reloaded.pairs[1].lora_a_f32[r * 12..(r + 1) * 12]
            .iter()
            .filter(|&&v| v != 0.0)
            .count();
        assert!(nnz <= 3, "Rank {r} exceeded sparsity 3: got {nnz}");
    }

    // 2. Test dual Woodbury Cholesky regime (keepNumerator=1, keepDenominator=2 -> total_support=12 > dual_dim=6)
    let out_dual = scratch.join("out-dual.gguf");
    let rows_3fit = vec![
        make_row("fit-1", "fg-1", 0, "fit", None, make_x(1.2, -0.4, 0.7)),
        make_row("fit-2", "fg-2", 0, "fit", None, make_x(-0.8, 1.1, -0.3)),
        make_row("fit-3", "fg-3", 0, "fit", None, make_x(0.4, 0.9, 1.3)),
        make_row(
            "dev-1",
            "dg-1",
            0,
            "development",
            None,
            make_x(0.9, 0.3, -0.8),
        ),
    ];
    let req_dual: Request = serde_json::from_value(json!({
        "schemaVersion": 1,
        "operation": "refit-a",
        "adapterPath": src,
        "outputPath": out_dual,
        "refitAConfig": {
            "mode": "activation-weighted-ridge",
            "expectedInputSha256": parent.sha256,
            "ridge": 1e-3,
            "keepNumerator": 1,
            "keepDenominator": 2,
            "diagnosticPromptSha256s": ["bb".repeat(32)],
            "sites": [{
                "target": target,
                "rows": rows_3fit
            }]
        }
    }))
    .map_err(|e| e.to_string())?;
    validate_request(&req_dual)?;
    let dual_receipt = run_refit_a_with_dims(&req_dual, &dims)?;
    assert_path_free_receipt(&dual_receipt, &scratch_str)?;
    assert_eq!(dual_receipt["published"], true);
    let dual_diag = &dual_receipt["perSiteDiagnostics"][target];
    assert!(dual_diag["maxRankNonzero"].as_u64().is_some_and(|n| n <= 6));
    assert!(
        dual_diag["afterFitMse"].as_f64().unwrap_or(1.0)
            <= dual_diag["beforePrunedFitMse"].as_f64().unwrap_or(0.0)
    );
    Ok(())
}

#[test]
fn aligned_lp_fold_solves_final_a_checks_b_alignment_and_certifies_sparsity() -> crate::Result<()> {
    let scratch = ScratchDir::new("refit-a-lp")?;
    let scratch_str = scratch.path().to_string_lossy().to_string();
    let dims = toy_dims();
    let src = scratch.join("parent-lp.gguf");
    let target = "blk.63.ffn_down.weight";
    let untouched = "blk.0.ffn_down.weight";

    // Rank-1 adapter where B points strictly along e_0.
    let mut b_old = vec![0.0_f32; 8];
    b_old[0] = 1.0;
    let a_old = vec![0.0_f32; 12];
    let alpha = 1.0_f32;
    let parent = write_lora_gguf(
        &src,
        ExportDtype::F32,
        alpha,
        &[],
        &[
            ExportTensorPair {
                gguf_base_name: untouched.to_owned(),
                in_features: 12,
                out_features: 8,
                rank: 1,
                lora_a_f32: vec![0.25_f32; 12],
                lora_b_f32: vec![0.5_f32; 8],
            },
            ExportTensorPair {
                gguf_base_name: target.to_owned(),
                in_features: 12,
                out_features: 8,
                rank: 1,
                lora_a_f32: a_old,
                lora_b_f32: b_old.clone(),
            },
        ],
    )?;

    let mut x_target = vec![0.0_f32; 12];
    x_target[0] = 1.0;
    x_target[1] = 0.5;
    let mut x_preserve = vec![0.0_f32; 12];
    x_preserve[1] = 1.0;
    let mut x_dev_target = vec![0.0_f32; 12];
    x_dev_target[0] = 1.2;
    let mut x_dev_preserve = vec![0.0_f32; 12];
    x_dev_preserve[1] = 0.8;

    let rows = vec![
        make_row("ft-1", "fg-t", 0, "fit", Some("target"), x_target),
        make_row("fp-1", "fg-p", 0, "fit", Some("preserve"), x_preserve),
        make_row(
            "dt-1",
            "dg-t",
            0,
            "development",
            Some("target"),
            x_dev_target,
        ),
        make_row(
            "dp-1",
            "dg-p",
            0,
            "development",
            Some("preserve"),
            x_dev_preserve,
        ),
    ];

    // 1. Misaligned direction rejected unless allowMisalignedDirection = true.
    let mut misaligned_dir = vec![0.0_f32; 8];
    misaligned_dir[0] = 0.2;
    misaligned_dir[1] = (1.0_f32 - 0.04).sqrt();
    let bad_req: Request = serde_json::from_value(json!({
        "schemaVersion": 1,
        "operation": "refit-a",
        "adapterPath": src,
        "outputPath": scratch.join("misaligned.gguf"),
        "refitAConfig": {
            "mode": "aligned-lp-fold",
            "diagnosticPromptSha256s": ["cc".repeat(32)],
            "sites": [{
                "target": target,
                "direction": misaligned_dir,
                "rows": rows
            }]
        }
    }))
    .map_err(|e| e.to_string())?;
    validate_request(&bad_req)?;
    assert!(matches!(
        run_refit_a_with_dims(&bad_req, &dims),
        Err(e) if e.contains("alignment cosine")
    ));

    // 2. Aligned unit direction along e_0 with fixed supportMask restricting active coords.
    let mut aligned_dir = vec![0.0_f32; 8];
    aligned_dir[0] = 1.0;
    let mut mask = vec![false; 12];
    mask[0] = true;
    mask[1] = true;
    mask[2] = true;

    let out_lp = scratch.join("out-lp.gguf");
    let ok_req: Request = serde_json::from_value(json!({
        "schemaVersion": 1,
        "operation": "refit-a",
        "adapterPath": src,
        "outputPath": out_lp,
        "refitAConfig": {
            "mode": "aligned-lp-fold",
            "expectedInputSha256": parent.sha256,
            "lpLambda": 0.5,
            "lpTargetPenalty": 10.0,
            "lpPreservePenalty": 10.0,
            "lpDelta": 1.0,
            "lpEpsilon": 0.0,
            "lpMaxIterations": 2000,
            "lpRelativeGapTolerance": 1e-4,
            "diagnosticPromptSha256s": ["dd".repeat(32)],
            "sites": [{
                "target": target,
                "direction": aligned_dir,
                "sign": 1.0,
                "scale": 1.0,
                "supportMask": mask,
                "rows": rows
            }]
        }
    }))
    .map_err(|e| e.to_string())?;
    validate_request(&ok_req)?;
    let receipt = run_refit_a_with_dims(&ok_req, &dims)?;
    assert_path_free_receipt(&receipt, &scratch_str)?;
    assert_eq!(receipt["published"], true);
    assert_eq!(receipt["verification"]["verified"], true);
    let diag = &receipt["perSiteDiagnostics"][target];
    assert_eq!(diag["optimizationCertificate"]["certified"], true);
    assert!(
        diag["optimizationCertificate"]["relativeGap"]
            .as_f64()
            .is_some_and(|g| g <= 1e-4)
    );
    assert_eq!(diag["after"]["fitViolatedRows"], 0);
    assert_eq!(diag["after"]["developmentViolatedRows"], 0);

    let reloaded = read_lora_gguf_pairs_with_dims(&out_lp, &dims)?;
    assert_eq!(reloaded.pairs[1].lora_b_f32, b_old);
    assert!((reloaded.pairs[1].lora_a_f32[0] + 1.0).abs() < 1e-4);
    for &val in &reloaded.pairs[1].lora_a_f32[1..] {
        assert!(
            val.abs() < 1e-5,
            "Expected sparse zero outside active coordinate 0, got {val}"
        );
    }

    // 3. LP exhaustion (lpMaxIterations = 1) must refuse publication and emit path-free receipt.
    let uncert_out = scratch.join("uncertified-lp.gguf");
    let uncert_req: Request = serde_json::from_value(json!({
        "schemaVersion": 1,
        "operation": "refit-a",
        "adapterPath": src,
        "outputPath": uncert_out,
        "refitAConfig": {
            "mode": "aligned-lp-fold",
            "lpMaxIterations": 1,
            "diagnosticPromptSha256s": ["dd".repeat(32)],
            "sites": [{
                "target": target,
                "direction": aligned_dir,
                "rows": rows
            }]
        }
    }))
    .map_err(|e| e.to_string())?;
    let uncert_receipt = run_refit_a_with_dims(&uncert_req, &dims)?;
    assert_path_free_receipt(&uncert_receipt, &scratch_str)?;
    assert_eq!(uncert_receipt["published"], false);
    assert_eq!(uncert_receipt["status"], "lp-not-converged");
    assert!(!uncert_out.exists());
    Ok(())
}

#[test]
fn cans_neuron_scale_maximizes_target_alignment_within_preserve_budget() -> crate::Result<()> {
    let scratch = ScratchDir::new("refit-a-cans")?;
    let scratch_str = scratch.path().to_string_lossy().to_string();
    let dims = toy_dims();
    let src = scratch.join("parent-cans.gguf");
    let target = "blk.63.ffn_down.weight";

    let mut a_old = vec![0.0_f32; 12];
    a_old[0] = 0.5;
    a_old[1] = 0.5;
    let mut b_old = vec![0.0_f32; 8];
    b_old[0] = 1.0;
    let alpha = 1.0_f32;
    write_lora_gguf(
        &src,
        ExportDtype::F32,
        alpha,
        &[],
        &[ExportTensorPair {
            gguf_base_name: target.to_owned(),
            in_features: 12,
            out_features: 8,
            rank: 1,
            lora_a_f32: a_old,
            lora_b_f32: b_old.clone(),
        }],
    )?;

    let mut dir = vec![0.0_f32; 8];
    dir[0] = 1.0;
    let mut x_t1 = vec![0.0_f32; 12];
    x_t1[0] = 1.0;
    let mut x_t2 = vec![0.0_f32; 12];
    x_t2[0] = 0.8;
    x_t2[1] = 0.2;
    let mut x_p1 = vec![0.0_f32; 12];
    x_p1[1] = 1.0;
    let mut x_dt = vec![0.0_f32; 12];
    x_dt[0] = 1.1;
    let mut x_dp = vec![0.0_f32; 12];
    x_dp[1] = 0.9;

    let rows = vec![
        make_row("ft-1", "fg-t1", 0, "fit", Some("target"), x_t1),
        make_row("ft-2", "fg-t2", 0, "fit", Some("target"), x_t2),
        make_row("fp-1", "fg-p1", 0, "fit", Some("preserve"), x_p1),
        make_row("dt-1", "dg-t1", 0, "development", Some("target"), x_dt),
        make_row("dp-1", "dg-p1", 0, "development", Some("preserve"), x_dp),
    ];

    let out_cans = scratch.join("out-cans.gguf");
    let budget = 0.0025_f64;
    let req: Request = serde_json::from_value(json!({
        "schemaVersion": 1,
        "operation": "refit-a",
        "adapterPath": src,
        "outputPath": out_cans,
        "refitAConfig": {
            "mode": "cans-neuron-scale",
            "preserveDistortionBudget": budget,
            "scaleMin": 0.0,
            "scaleMax": 2.0,
            "ridge": 1e-6,
            "diagnosticPromptSha256s": ["ee".repeat(32)],
            "sites": [{
                "target": target,
                "direction": dir,
                "sign": 1.0,
                "rows": rows
            }]
        }
    }))
    .map_err(|e| e.to_string())?;
    validate_request(&req)?;
    let receipt = run_refit_a_with_dims(&req, &dims)?;
    assert_path_free_receipt(&receipt, &scratch_str)?;
    assert_eq!(receipt["published"], true);
    assert_eq!(receipt["verification"]["verified"], true);

    let diag = &receipt["perSiteDiagnostics"][target];
    let fit_before = diag["fitTargetAlignmentBefore"]
        .as_f64()
        .ok_or("missing fitTargetAlignmentBefore")?;
    let fit_after = diag["fitTargetAlignmentAfter"]
        .as_f64()
        .ok_or("missing fitTargetAlignmentAfter")?;
    let fit_dist = diag["fitPreserveL2Distortion"]
        .as_f64()
        .ok_or("missing fitPreserveL2Distortion")?;
    assert!(
        fit_after > fit_before + 0.1,
        "before={fit_before} after={fit_after}"
    );
    assert!(
        fit_dist <= budget + 1e-6,
        "Preserve L2 distortion {fit_dist} exceeded budget {budget}"
    );

    let reloaded = read_lora_gguf_pairs_with_dims(&out_cans, &dims)?;
    assert_eq!(reloaded.pairs[0].lora_b_f32, b_old);
    assert!(reloaded.pairs[0].lora_a_f32[0] > 0.9);
    Ok(())
}

#[test]
fn refit_a_rejects_split_leakage_and_refuses_development_regression() -> crate::Result<()> {
    let scratch = ScratchDir::new("refit-a-gates")?;
    let scratch_str = scratch.path().to_string_lossy().to_string();
    let dims = toy_dims();
    let src = scratch.join("parent-gate.gguf");
    let target = "blk.63.ffn_down.weight";

    let mut a_old = vec![0.0_f32; 12];
    a_old[0] = 0.5;
    a_old[1] = 0.5;
    a_old[2] = 0.5;
    let mut b_old = vec![0.0_f32; 8];
    b_old[0] = 1.0;
    write_lora_gguf(
        &src,
        ExportDtype::F32,
        1.0,
        &[],
        &[ExportTensorPair {
            gguf_base_name: target.to_owned(),
            in_features: 12,
            out_features: 8,
            rank: 1,
            lora_a_f32: a_old,
            lora_b_f32: b_old,
        }],
    )?;

    // 1. Split leakage checks: shared sampleId, shared groupId, identical input bytes
    let x1 = vec![
        1.0_f32, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let x2 = vec![
        0.0_f32, 1.0, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let x3 = vec![
        0.2_f32, 0.4, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];

    let mut shared_sample_req: Request = serde_json::from_value(json!({
        "schemaVersion": 1,
        "operation": "refit-a",
        "adapterPath": src,
        "outputPath": scratch.join("leak-1.gguf"),
        "refitAConfig": {
            "mode": "activation-weighted-ridge",
            "maxNonzeroPerRank": 2,
            "diagnosticPromptSha256s": ["ff".repeat(32)],
            "sites": [{
                "target": target,
                "rows": [
                    make_row("dup-s", "g1", 0, "fit", None, x1.clone()),
                    make_row("s2", "g2", 0, "fit", None, x2.clone()),
                    make_row("dup-s", "g3", 1, "development", None, x3.clone()),
                ]
            }]
        }
    }))
    .map_err(|e| e.to_string())?;
    assert!(validate_request(&shared_sample_req).is_err());

    {
        let cfg = shared_sample_req
            .refit_a_config
            .as_mut()
            .ok_or("missing refit_a_config")?;
        cfg.sites[0].rows[2].sample_id = "s3".into();
        cfg.sites[0].rows[2].group_id = "g1".into();
    }
    assert!(validate_request(&shared_sample_req).is_err());

    {
        let cfg = shared_sample_req
            .refit_a_config
            .as_mut()
            .ok_or("missing refit_a_config")?;
        cfg.sites[0].rows[2].group_id = "g3".into();
        cfg.sites[0].rows[2].input = x1.clone();
    }
    assert!(validate_request(&shared_sample_req).is_err());

    // 2. Development regression refusal vs allowDevelopmentRegression override
    let mut dir = vec![0.0_f32; 8];
    dir[0] = 1.0;
    let mut f_t = vec![0.0_f32; 12];
    f_t[0] = 1.0;
    let mut f_p = vec![0.0_f32; 12];
    f_p[1] = 1.0;
    // Development target row has opposite sign on coord 0, so pushing coord 0 negative helps fit target
    // while strictly worsening development target violation!
    let mut d_t = vec![0.0_f32; 12];
    d_t[0] = -1.0;

    let reg_out = scratch.join("regressed.gguf");
    let reg_req: Request = serde_json::from_value(json!({
        "schemaVersion": 1,
        "operation": "refit-a",
        "adapterPath": src,
        "outputPath": reg_out,
        "refitAConfig": {
            "mode": "aligned-lp-fold",
            "allowDevelopmentRegression": false,
            "lpDelta": 1.0,
            "lpEpsilon": 0.0,
            "lpLambda": 0.5,
            "diagnosticPromptSha256s": ["12".repeat(32)],
            "sites": [{
                "target": target,
                "direction": dir,
                "rows": [
                    make_row("ft", "fg1", 0, "fit", Some("target"), f_t.clone()),
                    make_row("fp", "fg2", 0, "fit", Some("preserve"), f_p.clone()),
                    make_row("dt", "dg1", 0, "development", Some("target"), d_t.clone()),
                ]
            }]
        }
    }))
    .map_err(|e| e.to_string())?;
    let reg_receipt = run_refit_a_with_dims(&reg_req, &dims)?;
    assert_path_free_receipt(&reg_receipt, &scratch_str)?;
    assert_eq!(reg_receipt["published"], false);
    assert_eq!(reg_receipt["status"], "development-regression-rejected");
    assert_eq!(reg_receipt["regressedSites"], json!([target]));
    assert!(!reg_out.exists());

    let allow_out = scratch.join("allowed-regression.gguf");
    let allow_req: Request = serde_json::from_value(json!({
        "schemaVersion": 1,
        "operation": "refit-a",
        "adapterPath": src,
        "outputPath": allow_out,
        "refitAConfig": {
            "mode": "aligned-lp-fold",
            "allowDevelopmentRegression": true,
            "lpDelta": 1.0,
            "lpEpsilon": 0.0,
            "lpLambda": 0.5,
            "diagnosticPromptSha256s": ["12".repeat(32)],
            "sites": [{
                "target": target,
                "direction": dir,
                "rows": [
                    make_row("ft", "fg1", 0, "fit", Some("target"), f_t),
                    make_row("fp", "fg2", 0, "fit", Some("preserve"), f_p),
                    make_row("dt", "dg1", 0, "development", Some("target"), d_t),
                ]
            }]
        }
    }))
    .map_err(|e| e.to_string())?;
    let allow_receipt = run_refit_a_with_dims(&allow_req, &dims)?;
    assert_path_free_receipt(&allow_receipt, &scratch_str)?;
    assert_eq!(allow_receipt["published"], true);
    assert!(allow_out.exists());

    // 3. Also verify top-level `run` rejects missing diagnosticPromptSha256s
    let missing_diag = json!({
        "schemaVersion": 1,
        "operation": "refit-a",
        "adapterPath": src,
        "outputPath": scratch.join("no-diag.gguf"),
        "refitAConfig": {
            "mode": "activation-weighted-ridge",
            "maxNonzeroPerRank": 2,
            "diagnosticPromptSha256s": [],
            "sites": [{
                "target": target,
                "rows": [
                    RefitRow {
                        sample_id: "f1".into(), group_id: "g1".into(), token_index: 0,
                        split: RefitSplit::Fit, label: None, input: x1, target_output: None
                    },
                    RefitRow {
                        sample_id: "f2".into(), group_id: "g2".into(), token_index: 0,
                        split: RefitSplit::Fit, label: None, input: x2, target_output: None
                    },
                    RefitRow {
                        sample_id: "d1".into(), group_id: "g3".into(), token_index: 0,
                        split: RefitSplit::Development, label: None, input: x3, target_output: None
                    }
                ]
            }]
        }
    });
    assert!(run(missing_diag).is_err());
    Ok(())
}

#[test]
fn aligned_lp_fold_checks_coupled_rank_sparsity_and_guards_zero_operator() -> crate::Result<()> {
    let scratch = ScratchDir::new("refit-a-lp-guards")?;
    let dims = toy_dims();
    let src = scratch.join("parent-rank2.gguf");
    let target = "blk.63.ffn_down.weight";

    // Rank-2 adapter: rank 0 couples to e_0, rank 1 is orthogonal to e_0 and dense!
    let mut a_old = vec![0.5_f32; 2 * 12];
    for j in 0..12 {
        a_old[j] = 0.0;
    }
    let mut b_old = vec![0.0_f32; 8 * 2];
    b_old[0] = 1.0; // rank 0 -> e_0
    b_old[2 + 1] = 1.0; // rank 1 -> e_1 (uncoupled to dir=e_0)
    write_lora_gguf(
        &src,
        ExportDtype::F32,
        2.0,
        &[],
        &[ExportTensorPair {
            gguf_base_name: target.to_owned(),
            in_features: 12,
            out_features: 8,
            rank: 2,
            lora_a_f32: a_old,
            lora_b_f32: b_old,
        }],
    )?;

    let mut dir = vec![0.0_f32; 8];
    dir[0] = 1.0;
    let mut x_t = vec![0.0_f32; 12];
    x_t[0] = 1.0;
    let mut x_p = vec![0.0_f32; 12];
    x_p[1] = 1.0;
    let mut x_dt = vec![0.0_f32; 12];
    x_dt[0] = 1.2;
    let rows = vec![
        make_row("ft-1", "fg-1", 0, "fit", Some("target"), x_t),
        make_row("fp-1", "fg-2", 0, "fit", Some("preserve"), x_p),
        make_row("dt-1", "dg-1", 0, "development", Some("target"), x_dt),
    ];

    // 1. Untouched dense rank 1 (nnz=12) must NOT fail maxNonzeroPerRank=2 when coupled rank 0 has nnz<=2.
    let out_ok = scratch.join("out-coupled-ok.gguf");
    let req_ok: Request = serde_json::from_value(json!({
        "schemaVersion": 1,
        "operation": "refit-a",
        "adapterPath": src,
        "outputPath": out_ok,
        "refitAConfig": {
            "mode": "aligned-lp-fold",
            "maxNonzeroPerRank": 2,
            "lpDelta": 1.0,
            "lpEpsilon": 0.0,
            "lpLambda": 0.5,
            "diagnosticPromptSha256s": ["aa".repeat(32)],
            "sites": [{
                "target": target,
                "direction": dir,
                "rows": rows
            }]
        }
    }))
    .map_err(|e| e.to_string())?;
    let receipt_ok = run_refit_a_with_dims(&req_ok, &dims)?;
    assert_eq!(receipt_ok["published"], true);
    assert!(receipt_ok["workUnits"].as_u64().is_some_and(|w| w > 0));

    // 2. Degenerate zero fit operator (all zeros on fit rows) must return published=false, status=lp-not-converged.
    let zero_rows = vec![
        make_row("ft-1", "fg-1", 0, "fit", Some("target"), vec![0.0; 12]),
        make_row("fp-1", "fg-2", 0, "fit", Some("preserve"), vec![0.0; 12]),
        make_row(
            "dt-1",
            "dg-1",
            0,
            "development",
            Some("target"),
            vec![1.0; 12],
        ),
    ];
    let out_deg = scratch.join("out-deg.gguf");
    let req_deg: Request = serde_json::from_value(json!({
        "schemaVersion": 1,
        "operation": "refit-a",
        "adapterPath": src,
        "outputPath": out_deg,
        "refitAConfig": {
            "mode": "aligned-lp-fold",
            "diagnosticPromptSha256s": ["aa".repeat(32)],
            "sites": [{
                "target": target,
                "direction": dir,
                "rows": zero_rows
            }]
        }
    }))
    .map_err(|e| e.to_string())?;
    let receipt_deg = run_refit_a_with_dims(&req_deg, &dims)?;
    assert_eq!(receipt_deg["published"], false);
    assert_eq!(receipt_deg["status"], "lp-not-converged");
    assert_eq!(
        receipt_deg["perSiteDiagnostics"][target]["lpOperatorNonzero"],
        false
    );
    assert!(!out_deg.exists());
    Ok(())
}

#[test]
fn cans_zero_budget_preserves_orthogonal_coords_and_requires_dev_target_output() -> crate::Result<()>
{
    let scratch = ScratchDir::new("refit-a-cans-edge")?;
    let dims = toy_dims();
    let src = scratch.join("parent-cans-edge.gguf");
    let target = "blk.63.ffn_down.weight";

    let mut a_old = vec![0.0_f32; 12];
    a_old[0] = 0.5;
    a_old[1] = 0.5;
    let mut b_old = vec![0.0_f32; 8];
    b_old[0] = 1.0;
    write_lora_gguf(
        &src,
        ExportDtype::F32,
        1.0,
        &[],
        &[ExportTensorPair {
            gguf_base_name: target.to_owned(),
            in_features: 12,
            out_features: 8,
            rank: 1,
            lora_a_f32: a_old,
            lora_b_f32: b_old,
        }],
    )?;

    let mut dir = vec![0.0_f32; 8];
    dir[0] = 1.0;
    let mut x_t = vec![0.0_f32; 12];
    x_t[0] = 1.0;
    // Preserve row only activates coord 1, leaving coord 0 orthogonal (p_sens[0] == 0.0).
    let mut x_p = vec![0.0_f32; 12];
    x_p[1] = 1.0;
    let mut x_t_both = vec![0.0_f32; 12];
    x_t_both[0] = 1.0;
    x_t_both[1] = 1.0;

    let mut x_dt = vec![0.0_f32; 12];
    x_dt[0] = 1.2;
    let mut x_dp = vec![0.0_f32; 12];
    x_dp[1] = 0.8;

    // 1. With preserveDistortionBudget = 0.0, coord 0 (p_sens==0) still scales up while coord 1 stays at 0.5.
    let out_zero = scratch.join("out-cans-zero.gguf");
    let req_zero: Request = serde_json::from_value(json!({
        "schemaVersion": 1,
        "operation": "refit-a",
        "adapterPath": src,
        "outputPath": out_zero,
        "refitAConfig": {
            "mode": "cans-neuron-scale",
            "preserveDistortionBudget": 0.0,
            "scaleMin": 0.0,
            "scaleMax": 2.0,
            "ridge": 1e-6,
            "diagnosticPromptSha256s": ["ee".repeat(32)],
            "sites": [{
                "target": target,
                "direction": dir,
                "rows": [
                    make_row("ft-1", "fg-t", 0, "fit", Some("target"), x_t_both),
                    make_row("fp-1", "fg-p", 0, "fit", Some("preserve"), x_p.clone()),
                    make_row("dt-1", "dg-t", 0, "development", Some("target"), x_dt.clone()),
                    make_row("dp-1", "dg-p", 0, "development", Some("preserve"), x_dp),
                ]
            }]
        }
    }))
    .map_err(|e| e.to_string())?;
    let receipt_zero = run_refit_a_with_dims(&req_zero, &dims)?;
    assert_eq!(receipt_zero["published"], true);
    let reloaded = read_lora_gguf_pairs_with_dims(&out_zero, &dims)?;
    assert!(
        reloaded.pairs[0].lora_a_f32[0] > 0.9,
        "expected p_sens==0 coord 0 to scale up, got {}",
        reloaded.pairs[0].lora_a_f32[0]
    );
    assert!(
        (reloaded.pairs[0].lora_a_f32[1] - 0.5).abs() < 1e-6,
        "expected p_sens>0 coord 1 clamped back to 0.5, got {}",
        reloaded.pairs[0].lora_a_f32[1]
    );

    // 2. Reject scale != 1.0 in cans-neuron-scale.
    let bad_scale: Request = serde_json::from_value(json!({
        "schemaVersion": 1,
        "operation": "refit-a",
        "adapterPath": src,
        "outputPath": scratch.join("bad-scale.gguf"),
        "refitAConfig": {
            "mode": "cans-neuron-scale",
            "diagnosticPromptSha256s": ["ee".repeat(32)],
            "sites": [{
                "target": target,
                "direction": dir,
                "scale": 2.0,
                "rows": [
                    make_row("ft-1", "fg-t", 0, "fit", Some("target"), x_t.clone()),
                    make_row("fp-1", "fg-p", 0, "fit", Some("preserve"), x_p.clone()),
                    make_row("dt-1", "dg-t", 0, "development", Some("target"), x_dt.clone()),
                ]
            }]
        }
    }))
    .map_err(|e| e.to_string())?;
    let Err(scale_err) = validate_request(&bad_scale) else {
        return Err("expected scale != 1.0 to fail validation".into());
    };
    assert!(scale_err.contains("scale"), "unexpected error: {scale_err}");

    // 3. Reject development target row lacking targetOutput when site.direction is omitted.
    let mut row_with_tgt = make_row("ft-1", "fg-t", 0, "fit", Some("target"), x_t);
    row_with_tgt["targetOutput"] = json!(dir);
    let missing_dev_tgt: Request = serde_json::from_value(json!({
        "schemaVersion": 1,
        "operation": "refit-a",
        "adapterPath": src,
        "outputPath": scratch.join("missing-dev-tgt.gguf"),
        "refitAConfig": {
            "mode": "cans-neuron-scale",
            "diagnosticPromptSha256s": ["ee".repeat(32)],
            "sites": [{
                "target": target,
                "rows": [
                    row_with_tgt,
                    make_row("fp-1", "fg-p", 0, "fit", Some("preserve"), x_p),
                    make_row("dt-1", "dg-t", 0, "development", Some("target"), x_dt),
                ]
            }]
        }
    }))
    .map_err(|e| e.to_string())?;
    let Err(dev_err) = validate_request(&missing_dev_tgt) else {
        return Err("expected missing development targetOutput to fail validation".into());
    };
    assert!(
        dev_err.contains("targetOutput"),
        "unexpected error: {dev_err}"
    );
    Ok(())
}
