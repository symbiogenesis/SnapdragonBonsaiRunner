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
        let name = format!("logits-{position}.f32le");
        let diverges = attached && position == 1;
        let vocabulary = usize::try_from(LOGIT_COUNT).map_err(|error| error.to_string())?;
        let mut logits = (-100.0_f32).to_le_bytes().repeat(vocabulary);
        logits[..4].copy_from_slice(&(-0.0_f32).to_le_bytes());
        let other = if diverges { 4.0_f32 } else { 0.0_f32 };
        logits[4..8].copy_from_slice(&other.to_le_bytes());
        write(&root.join(&name), &logits)?;
        let mut step = json!({
            "event": "forward-step",
            "position": position,
            "input_token": token,
            "greedy_token": u32::from(diverges),
            "logit_count": LOGIT_COUNT,
            "identity": format!("{}:fixture", text(model, "sha256")?),
            "backend_requested": "scalar",
            "row_workers": 1,
            "logits": {
                "role": "logits-snapshot",
                "name": name,
                "bytes": LOGIT_BYTES,
                "sha256": sha256(&logits),
            },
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
