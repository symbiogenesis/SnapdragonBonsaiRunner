use std::fs;
use std::path::Path;

use super::*;

fn write(path: &Path, bytes: &[u8]) -> crate::Result<()> {
    fs::write(path, bytes).map_err(|error| error.to_string())
}

fn stdout(arm: &mut Value, root: &Path, records: &[Value]) -> crate::Result<()> {
    let mut bytes = Vec::new();
    for record in records {
        serde_json::to_writer(&mut bytes, record).map_err(|error| error.to_string())?;
        bytes.push(b'\n');
    }
    write(&root.join("stdout.txt"), &bytes)?;
    arm["stdoutSha256"] = sha256(&bytes).into();
    Ok(())
}

fn snapshot(root: &Path, position: usize, diverges: bool) -> crate::Result<Value> {
    let name = format!("logits-{position}.f32le");
    let vocabulary = usize::try_from(LOGIT_COUNT).map_err(|error| error.to_string())?;
    let mut logits = (-100.0_f32).to_le_bytes().repeat(vocabulary);
    logits[..4].copy_from_slice(&(-0.0_f32).to_le_bytes());
    let other = if diverges { 4.0_f32 } else { 0.0_f32 };
    logits[4..8].copy_from_slice(&other.to_le_bytes());
    write(&root.join(&name), &logits)?;
    Ok(json!({
        "role": "logits-snapshot",
        "name": name,
        "bytes": LOGIT_BYTES,
        "sha256": sha256(&logits),
    }))
}

fn capture(root: &Path, model: &Value, attached: bool) -> crate::Result<Vec<Value>> {
    fs::create_dir(root).map_err(|error| error.to_string())?;
    let mut records = vec![json!({
        "event": "weights-loaded",
        "model_sha256": model["sha256"],
        "weight_representation": model["representation"],
        "model_bytes": model["bytes"],
    })];
    if attached {
        records.push(json!({
            "event": "multi-rank-adapter-loaded",
            "model_sha256": model["sha256"],
            "weight_representation": model["representation"],
            "multi_rank_adapter_sha256": "9".repeat(64),
            "multi_rank_scale_bits": "3f800000",
            "multi_rank_max_rank": 16,
        }));
    }
    for (position, token) in [248_045_u32, 22].into_iter().enumerate() {
        let diverges = attached && position == 1;
        let mut step = json!({
            "event": "forward-step",
            "position": position,
            "input_token": token,
            "greedy_token": u32::from(diverges),
            "logit_count": LOGIT_COUNT,
            "identity": format!("{}:fixture", text(model, "sha256")?),
            "backend_requested": "scalar",
            "row_workers": 1,
            "logits": snapshot(root, position, diverges)?,
        });
        if attached {
            step["multiRankAdapterSha256"] = json!("9".repeat(64));
            step["multiRankAdapterScaleBits"] = json!("3f800000");
            step["multiRankAdapterMaxRank"] = json!(16);
        }
        records.push(step);
    }
    Ok(records)
}

#[test]
fn teacher_forced_comparison_binds_steps_and_derives_metrics_from_retained_rows()
-> crate::Result<()> {
    let root = std::env::temp_dir().join(format!(
        "bonsai-teacher-forced-{}",
        crate::startup_process::unique()
    ));
    fs::create_dir(&root).map_err(|error| error.to_string())?;
    let _guard = crate::fs_guard::TempDirGuard::new(root.clone());
    let reference = root.join("reference");
    let candidate = root.join("candidate");
    let lock: Value = serde_json::from_str(MODEL_LOCK).map_err(|error| error.to_string())?;
    let reference_records = capture(&reference, &lock["variants"]["pq2"], false)?;
    let candidate_records = capture(&candidate, &lock["variants"]["ptq1"], true)?;
    let arm = |root: &Path, variant: &str| {
        json!({
            "directory": root,
            "checkerSha256": "a".repeat(64),
            "prismSourceCommit": "b".repeat(40),
            "variant": variant,
        })
    };
    let mut request = json!({
        "schemaVersion": 1,
        "sampleId": "u4.fixture",
        "category": "creative-prose",
        "renderedInputSha256": "c".repeat(64),
        "tokenizerMetadataSha256": "d".repeat(64),
        "templateSha256": "e".repeat(64),
        "tokenIds": [248_045, 22],
        "reference": arm(&reference, "pq2"),
        "candidate": arm(&candidate, "ptq1"),
    });
    stdout(&mut request["reference"], &reference, &reference_records)?;
    stdout(&mut request["candidate"], &candidate, &candidate_records)?;
    let observed = compare(request.clone())?;
    assert_eq!(observed["top1Agreements"], 1);
    assert_eq!(observed["tokenCount"], 2);
    assert_eq!(observed["positions"][0]["klNats"], 0.0);
    let kl = observed["positions"][1]["klNats"]
        .as_f64()
        .ok_or("Missing KL.")?;
    assert!((kl - 2.0_f64.cosh().ln()).abs() < 1e-12);
    assert_eq!(observed["candidate"]["adapter"]["scaleBits"], "3f800000");
    assert_eq!(
        observed["maximumKlNats"],
        observed["positions"][1]["klNats"]
    );
    assert!(observed.get("tokenIds").is_none());
    assert!(observed["reference"].get("directory").is_none());
    let mut positional = request.clone();
    let arm = &request["reference"];
    positional["reference"] = json!([
        arm["directory"],
        arm["stdoutSha256"],
        arm["checkerSha256"],
        arm["prismSourceCommit"],
        arm["variant"]
    ]);
    assert!(compare(positional).is_err());

    for (field, changed) in [
        ("input_token", json!(11)),
        ("position", json!(0)),
        ("identity", json!("changed-graph")),
        ("greedy_token", json!(0)),
        ("multiRankAdapterScaleBits", json!("00000000")),
    ] {
        let mut tampered = candidate_records.clone();
        tampered[3][field] = changed;
        let mut repinned = request.clone();
        stdout(&mut repinned["candidate"], &candidate, &tampered)?;
        assert!(compare(request.clone()).is_err(), "changed stdout: {field}");
        assert!(compare(repinned).is_err(), "repinned stdout: {field}");
    }
    let mut truncated = request.clone();
    stdout(
        &mut truncated["candidate"],
        &candidate,
        &candidate_records[..3],
    )?;
    assert!(compare(truncated).is_err());
    stdout(&mut request["candidate"], &candidate, &candidate_records)?;
    write(&candidate.join("logits-1.f32le"), &[0; 8])?;
    assert!(compare(request).is_err());
    let duplicate = r#"{"schemaVersion":1,"schemaVersion":1}"#;
    assert!(
        crate::cli::request(
            "teacher-forced-compare",
            &["--json".into(), duplicate.into()]
        )
        .is_err()
    );
    Ok(())
}

fn direction(root: &Path, v2: bool) -> crate::Result<(PathBuf, String, String)> {
    let mut bytes = Vec::new();
    let mut encoded = Vec::new();
    if v2 {
        bytes.extend_from_slice(b"SB2STR02");
        for word in [2_u32, 5120, 64, 1, 3, 12, 32] {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        bytes.extend_from_slice(&[8, 1, 0, 1]);
        for value in [0.0_f32, 1.0, 0.25] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        encoded.extend_from_slice(&26_u64.to_le_bytes());
        encoded.extend_from_slice(b"prism.residual_steering.v2");
    } else {
        encoded.extend_from_slice(&28_u64.to_le_bytes());
        encoded.extend_from_slice(b"prism.residual_projection.v1");
        encoded.extend_from_slice(&5120_u64.to_le_bytes());
    }
    bytes.extend_from_slice(&1.0_f32.to_le_bytes());
    bytes.resize(bytes.len() + 5119 * 4, 0);
    encoded.extend_from_slice(
        &u64::try_from(bytes.len())
            .map_err(|e| e.to_string())?
            .to_le_bytes(),
    );
    encoded.extend_from_slice(&bytes);
    let path = root.join("projection.bin");
    write(&path, &bytes)?;
    Ok((path, sha256(&bytes), sha256(&encoded)))
}

#[test]
fn steering_replays_v1_tau_and_v2_with_adapter_and_exact_zero_bypass() -> crate::Result<()> {
    let lock: Value = serde_json::from_str(MODEL_LOCK).map_err(|e| e.to_string())?;
    let model = &lock["variants"]["pq2"];
    for v2 in [false, true] {
        let root = std::env::temp_dir().join(format!(
            "steering-replay-{}",
            crate::startup_process::unique()
        ));
        fs::create_dir(&root).map_err(|e| e.to_string())?;
        let _guard = crate::fs_guard::TempDirGuard::new(root.clone());
        let reference = root.join("reference");
        let candidate = root.join("candidate");
        let (path, digest, identity) = direction(&root, v2)?;
        let baseline = capture(&reference, model, v2)?;
        let mut projected = capture(&candidate, model, v2)?;
        let arm = |dir: &Path| {
            json!({
                "directory": dir, "checkerSha256": "a".repeat(64), "prismSourceCommit": "b".repeat(40),
                "variant": "pq2"
            })
        };
        let mut request = json!({
            "schemaVersion": 1, "sampleId": "w9.parity", "category": "instructions",
            "renderedInputSha256": "c".repeat(64), "tokenizerMetadataSha256": "d".repeat(64),
            "templateSha256": "e".repeat(64), "tokenIds": [248_045, 22],
            "reference": arm(&reference), "candidate": arm(&candidate)
        });
        request["candidate"]["residualDirectionPath"] = json!(path);
        let index = 1 + usize::from(v2);
        projected.insert(index, json!({
            "event":"residual-projection-loaded", "model_sha256": model["sha256"],
            "weight_representation": model["representation"], "residual_direction_sha256": digest,
            "is_v2": v2, "alpha": 0.0, "alpha_bits": "00000000", "norm_preserving": true,
            "layer_min": 24, "layer_max": 47, "threshold": (!v2).then_some(0.5)
        }));
        let suffix = if v2 {
            format!(":residual-proj-v2:{identity}:00000000:8f:24:47")
        } else {
            format!(":residual-proj-v1:{identity}:00000000:8f:24:47:tau:0000003f")
        };
        for step in &mut projected[index + 1..] {
            step["identity"] = json!(format!("{}{}", text(step, "identity")?, suffix));
        }
        stdout(&mut request["reference"], &reference, &baseline)?;
        stdout(&mut request["candidate"], &candidate, &projected)?;
        let report = compare(request.clone())?;
        assert_eq!(report["candidate"]["residualProjection"]["sha256"], digest);
        assert_eq!(report["steeringComparison"]["zeroScaleBypassPassed"], true);
        let mut mismatched = request.clone();
        mismatched["candidate"]["checkerSha256"] = json!("f".repeat(64));
        assert!(compare(mismatched).is_err());
        for (field, value) in [
            ("norm_preserving", json!(false)),
            ("layer_max", json!(46)),
            ("alpha_bits", json!("3f800000")),
            ("threshold", json!(0.25)),
            ("is_v2", json!(!v2)),
            ("residual_direction_sha256", json!("0".repeat(64))),
        ] {
            let mut changed = projected.clone();
            changed[index][field] = value;
            let mut altered = request.clone();
            stdout(&mut altered["candidate"], &candidate, &changed)?;
            assert!(compare(altered).is_err(), "{field}");
        }
        let mut missing = projected.clone();
        missing.remove(index);
        let mut omitted = request.clone();
        stdout(&mut omitted["candidate"], &candidate, &missing)?;
        omitted["candidate"]["residualDirectionPath"] = Value::Null;
        assert!(compare(omitted).is_err());
        // Changing the sign of zero leaves argmax and KL unchanged, but is a failed bypass.
        let logits = candidate.join("logits-0.f32le");
        let mut bytes = fs::read(&logits).map_err(|e| e.to_string())?;
        bytes[..4].copy_from_slice(&0.0_f32.to_le_bytes());
        write(&logits, &bytes)?;
        projected[index + 1]["logits"]["sha256"] = json!(sha256(&bytes));
        stdout(&mut request["candidate"], &candidate, &projected)?;
        let drift = compare(request.clone())?;
        assert_eq!(drift["maximumKlNats"], 0.0);
        assert_eq!(drift["steeringComparison"]["zeroScaleBypassPassed"], false);
        projected[index]["alpha"] = json!(1.0);
        projected[index]["alpha_bits"] = json!("3f800000");
        for step in &mut projected[index + 1..] {
            step["identity"] =
                json!(text(step, "identity")?.replace(":00000000:8f:", ":3f800000:8f:"));
        }
        stdout(&mut request["candidate"], &candidate, &projected)?;
        let enabled = compare(request.clone())?;
        assert!(enabled["steeringComparison"]["zeroScaleBypassPassed"].is_null());
        write(&path, &[0; 8])?;
        assert!(compare(request).is_err());
    }
    Ok(())
}

fn trajectory_capture(
    root: &Path,
    model: &Value,
    prompt: &[u32],
    generated: [u32; 2],
) -> crate::Result<Vec<Value>> {
    fs::create_dir(root).map_err(|error| error.to_string())?;
    let mut records = vec![
        json!({
            "event": "trajectory-start", "prompt_token_ids": prompt, "prompt_tokens": prompt.len(),
            "greedy_steps": 2, "snapshot_count": 3, "context_tokens": 8192,
            "maximum_snapshot_payload_bytes": 8_589_934_592_u64,
            "stop_policy": "fixed-step raw greedy; special IDs are included",
        }),
        json!({
            "event": "weights-loaded", "model_sha256": model["sha256"],
            "weight_representation": model["representation"], "model_bytes": model["bytes"],
        }),
    ];
    let first = prompt.len() - 1;
    let mut payload_bytes = 0_u64;
    for (step, (input, next)) in [prompt[first], generated[0], generated[1]]
        .into_iter()
        .zip([generated[0], generated[1], 0])
        .enumerate()
    {
        let position = first + step;
        // Match the collector's actual writes: logits, each full block's K/V
        // at every committed token, and each recurrent block's two F32 arrays.
        let tokens = u64::try_from(position + 1).map_err(|e| e.to_string())?;
        payload_bytes += 4 * (248_320 + 16 * 2 * 1_024 * tokens + 48 * (30_720 + 786_432));
        records.push(json!({
            "event": "trajectory-step", "step": step, "position": position,
            "kind": if step == 0 { "prefix" } else { "generated" },
            "input_token": input, "greedy_token": next, "logit_count": LOGIT_COUNT,
            "identity": format!("{}:fixture", text(model, "sha256")?),
            "backend_requested": "scalar", "row_workers": 1,
            "logits": snapshot(root, position, next == 1)?,
            "snapshot_payload_bytes_written": payload_bytes,
        }));
    }
    records.push(json!({
        "event": "trajectory-complete", "prompt_token_ids": prompt, "prompt_tokens": prompt.len(),
        "generated_token_ids": generated, "generated_tokens": 2, "snapshot_payload_bytes_written": payload_bytes,
    }));
    Ok(records)
}

#[test]
fn greedy_trajectory_binds_long_prompt_and_stops_kl_after_feedback_diverges() -> crate::Result<()> {
    let root = std::env::temp_dir().join(format!(
        "bonsai-greedy-{}",
        crate::startup_process::unique()
    ));
    fs::create_dir(&root).map_err(|error| error.to_string())?;
    let _guard = crate::fs_guard::TempDirGuard::new(root.clone());
    let reference = root.join("reference");
    let candidate = root.join("candidate");
    let model: Value = serde_json::from_str(MODEL_LOCK).map_err(|error| error.to_string())?;
    let prompt = vec![248_045_u32; 8190];
    let reference_records =
        trajectory_capture(&reference, &model["variants"]["pq2"], &prompt, [0, 0])?;
    let mut candidate_records =
        trajectory_capture(&candidate, &model["variants"]["ptq1"], &prompt, [1, 0])?;
    let arm = |root: &Path, variant: &str| {
        json!({
            "directory": root, "checkerSha256": "a".repeat(64), "prismSourceCommit": "b".repeat(40),
            "variant": variant,
        })
    };
    let mut request = json!({
        "schemaVersion": 1, "sampleId": "u4.greedy", "category": "instructions",
        "renderedInputSha256": "c".repeat(64), "tokenizerMetadataSha256": "d".repeat(64),
        "templateSha256": "e".repeat(64), "tokenIds": prompt, "greedySteps": 2,
        "reference": arm(&reference, "pq2"), "candidate": arm(&candidate, "ptq1"),
    });
    stdout(&mut request["reference"], &reference, &reference_records)?;
    stdout(&mut request["candidate"], &candidate, &candidate_records)?;
    let observed = compare_greedy_trajectory(request.clone())?;
    assert_eq!(observed["promptTokens"], 8190);
    assert_eq!(
        observed["snapshotPayloadBytesPerArm"],
        candidate_records[5]["snapshot_payload_bytes_written"]
    );
    assert_eq!(observed["firstDivergentGeneratedIndex"], 0);
    assert_eq!(observed["commonPrefixLogitRows"], 1);
    assert_eq!(observed["positions"][0]["position"], 8189);
    assert!(
        observed["positions"][0]["klNats"]
            .as_f64()
            .is_some_and(|kl| kl > 0.0)
    );
    assert_eq!(observed["positions"][1]["top1Agrees"], true);
    assert!(observed["positions"][1]["klNats"].is_null());
    assert!(observed["positions"][2]["klNats"].is_null());
    assert!(observed.get("tokenIds").is_none());
    let mut positional = request.clone();
    let arm = &request["candidate"];
    positional["candidate"] = json!([
        arm["directory"],
        arm["stdoutSha256"],
        arm["checkerSha256"],
        arm["prismSourceCommit"],
        arm["variant"]
    ]);
    assert!(compare_greedy_trajectory(positional).is_err());

    let final_logits = candidate.join("logits-8191.f32le");
    write(&final_logits, &[0; 4])?;
    assert!(compare_greedy_trajectory(request.clone()).is_err());
    snapshot(&candidate, 8191, false)?;

    for (row, wrong_total) in [(2, LOGIT_BYTES), (3, 2 * LOGIT_BYTES), (5, 3 * LOGIT_BYTES)] {
        let mut tampered = candidate_records.clone();
        tampered[row]["snapshot_payload_bytes_written"] = json!(wrong_total);
        stdout(&mut request["candidate"], &candidate, &tampered)?;
        assert!(compare_greedy_trajectory(request.clone()).is_err());
    }
    let mut too_large = request.clone();
    too_large["tokenIds"] = json!(vec![248_045_u32; 8184]);
    too_large["greedySteps"] = json!(8);
    assert_eq!(
        compare_greedy_trajectory(too_large).err().as_deref(),
        Some("Greedy capture schedule exceeds the producer snapshot byte cap.")
    );
    candidate_records[3]["input_token"] = json!(0);
    stdout(&mut request["candidate"], &candidate, &candidate_records)?;
    assert!(compare_greedy_trajectory(request.clone()).is_err());
    request["greedySteps"] = json!(3);
    assert!(compare_greedy_trajectory(request).is_err());
    Ok(())
}
