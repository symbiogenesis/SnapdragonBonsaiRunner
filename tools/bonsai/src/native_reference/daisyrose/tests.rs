use std::{fs, path::Path};

use super::{
    GRAPH_CONTRACT, LOGITS, TOKEN, VOCABULARY, Value, decode, json, numerical_change, sha256,
    state_layout, text,
};

fn compare_with_layout(request: &Value, layout: &[(String, u64)]) -> crate::Result<Value> {
    super::compare_with_layout(request, layout, || Ok(()))
}

fn write(path: &Path, bytes: impl AsRef<[u8]>) -> crate::Result<()> {
    fs::write(path, bytes).map_err(|error| error.to_string())
}

fn write_arm(
    root: &Path,
    model: &Value,
    adapter: &Value,
    bits: Option<&str>,
    first: f32,
    backend: &str,
) -> crate::Result<()> {
    fs::create_dir(root).map_err(|error| error.to_string())?;
    let mut records = vec![
        json!({"event":"weights-loaded", "model_sha256":model["sha256"],
        "model_bytes":model["bytes"], "weight_representation":model["representation"]}),
    ];
    let mut identity = format!("{}:{GRAPH_CONTRACT}", text(model, "sha256")?);
    let mut logits = vec![0; usize::try_from(VOCABULARY * 4).map_err(|error| error.to_string())?];
    logits[..4].copy_from_slice(&first.to_le_bytes());
    let mut step = json!({"event":"forward-step", "position":0, "input_token":TOKEN,
        "logit_count":VOCABULARY, "greedy_token":0, "row_workers":1,
        "parallel_row_operations":0, "backend_requested":backend, "checkpoint_bytes":512,
        "logits":{"role":"logits-snapshot","name":LOGITS,"bytes":logits.len(),"sha256":sha256(&logits)}});
    if let Some(bits) = bits {
        records.push(json!({"event":"multi-rank-adapter-loaded", "model_sha256":model["sha256"],
            "weight_representation":model["representation"], "multi_rank_adapter_sha256":adapter["sha256"],
            "multi_rank_target_pairs":adapter["targetCount"], "multi_rank_max_rank":adapter["maxRank"],
            "multi_rank_scale_bits":bits}));
        identity.push_str(&format!(":multi-rank-lora-v1:{}:{bits}", "d".repeat(64)));
        step["multiRankAdapterSha256"] = adapter["sha256"].clone();
        step["multiRankAdapterMaxRank"] = adapter["maxRank"].clone();
        step["multiRankAdapterScaleBits"] = json!(bits);
    }
    step["identity"] = json!(identity);
    records.push(step);
    write(&root.join(LOGITS), logits)?;
    write(
        &root.join("stdout.txt"),
        records
            .iter()
            .map(Value::to_string)
            .collect::<Vec<_>>()
            .join("\n"),
    )
}

#[test]
fn daisyrose_replay_binds_current_source_arms_and_missing_or_changed_payloads() -> crate::Result<()>
{
    let root = std::env::temp_dir().join(format!(
        "daisyrose-replay-{}",
        crate::startup_process::unique()
    ));
    fs::create_dir(&root).map_err(|error| error.to_string())?;
    let result = (|| -> crate::Result<()> {
        let model_lock = decode(include_bytes!(
            "../../../../../config/bonsai-2-5-27b.lock.json"
        ))?;
        let model = &model_lock["variants"]["pq2"];
        let adapter = decode(include_bytes!(
            "../../../../../config/daisyrose-lora.lock.json"
        ))?;
        let runtime = decode(include_bytes!(
            "../../../../../config/prism-inference.lock.json"
        ))?;
        let revision = "b".repeat(40);
        let source = &runtime["Source"];
        let mut receipt = json!({"SchemaVersion":3,"RunnerRevision":revision,"BuildFeatures":["parallel-rows"],
            "CheckerFeatures":["parallel-rows"],"SupportedRowWorkers":[1,4],
            "RustSource":{"commit":source["Commit"],"url":source["Url"],"bytes":source["Bytes"],"sha256":source["Sha256"]},
            "Files":[{"Name":"swift_model_check.exe","Bytes":512,"Sha256":"c".repeat(64)},
                {"Name":"swift-ptq1-reference.exe","Bytes":256,"Sha256":"f".repeat(64)}]});
        let mut tools = receipt.to_string();
        let receipt_path = root.join("capture-tools.json");
        write(&receipt_path, &tools)?;
        let absent = root.join("absent");
        let zero = root.join("zero");
        let configured = root.join("configured");
        write_arm(&absent, model, &adapter, None, 1.0, "scalar")?;
        write_arm(&zero, model, &adapter, Some("00000000"), 1.0, "scalar")?;
        write_arm(
            &configured,
            model,
            &adapter,
            Some("3f800000"),
            1.125,
            "scalar",
        )?;
        let relative = "state-0/block-3-key-0.f32le";
        let layout = [(relative.into(), 1)];
        for arm in [&absent, &zero] {
            fs::create_dir(arm.join("state-0")).map_err(|error| error.to_string())?;
            write(&arm.join(relative), 0.0_f32.to_le_bytes())?;
        }
        let mut request = json!({"captureRunnerRevision":revision,"captureToolsSha256":sha256(tools.as_bytes()),
            "captureTools":receipt_path,"absent":absent,"loadedZero":zero,"configured":configured,
            "backend":"scalar","rowWorkers":1});
        let result = compare_with_layout(&request, &layout)?;
        assert_eq!(result["status"], "passed-fixed-step-cpu-replay");
        assert_eq!(result["writerBasisQualified"], false);
        assert_eq!(result["captureExecutionAuthenticated"], false);
        assert_eq!(state_layout("state-0/").len(), 128);

        receipt["SchemaVersion"] = json!(4);
        receipt["RustToolchain"] = json!(crate::native_qualification::CHANNEL);
        receipt["Compiler"] = json!({"RustcVerbose":crate::ptq1_capture::COMPILER_VERSION,
            "Sha256":"d".repeat(64),"LinkerSha256":"e".repeat(64)});
        receipt["Files"] = json!([receipt["Files"][0].clone()]);
        tools = receipt.to_string();
        write(&receipt_path, &tools)?;
        request["captureToolsSha256"] = json!(sha256(tools.as_bytes()));
        assert_eq!(
            compare_with_layout(&request, &layout)?["status"],
            result["status"]
        );
        check_owner_replay(&root, &request, &layout)?;
        check_backend_pair(&root, &request, &layout, model, &adapter)?;

        receipt["Files"]
            .as_array_mut()
            .ok_or("Missing checker inventory")?
            .push(json!({"Name":"swift-ptq1-reference.exe","Bytes":256,"Sha256":"f".repeat(64)}));
        tools = receipt.to_string();
        write(&receipt_path, &tools)?;
        request["captureToolsSha256"] = json!(sha256(tools.as_bytes()));
        assert!(compare_with_layout(&request, &layout).is_err());

        receipt["Files"] = json!([receipt["Files"][0].clone()]);
        tools = receipt.to_string();
        write(&receipt_path, &tools)?;
        request["captureToolsSha256"] = json!(sha256(tools.as_bytes()));

        write(&zero.join(relative), (-0.0_f32).to_le_bytes())?;
        let result = compare_with_layout(&request, &layout)?;
        assert_eq!(result["status"], "failed-fixed-step-cpu-replay");
        assert_eq!(result["loadedZeroBitExact"], false);
        assert_eq!(result["configuredFiniteLogitsChanged"], true);
        assert!(!numerical_change(
            &0.0_f32.to_le_bytes(),
            &(-0.0_f32).to_le_bytes()
        ));

        fs::remove_file(zero.join(relative)).map_err(|error| error.to_string())?;
        assert!(compare_with_layout(&request, &layout).is_err());
        write(&zero.join(relative), 0.0_f32.to_le_bytes())?;

        request["backend"] = json!("neon");
        assert!(compare_with_layout(&request, &layout).is_err());
        request["backend"] = json!("scalar");
        receipt["RustSource"]["commit"] = json!("e".repeat(40));
        tools = receipt.to_string();
        write(&receipt_path, &tools)?;
        assert!(compare_with_layout(&request, &layout).is_err());
        request["captureToolsSha256"] = json!(sha256(tools.as_bytes()));
        assert!(compare_with_layout(&request, &layout).is_err());
        Ok(())
    })();
    fs::remove_dir_all(root).map_err(|error| error.to_string())?;
    result
}

fn test_owner_receipt(request: &Value, layout: &[(String, u64)]) -> crate::Result<Value> {
    use bonsai_cpu_policy::power;

    let comparison = compare_with_layout(request, layout)?;
    let ac = power::observed_snapshot(Some(true), false, Some(56));
    let unknown = power::unknown_snapshot();
    let mut job = json!({"SchemaVersion":1,"Status":"completed","ModelProcessStarted":true,
        "ExitCode":0,"OwnedJobEmpty":true,"CleanupSucceeded":true,"WallMilliseconds":1000});
    let mut arms = Vec::new();
    for (lane, key, after) in [
        ("absent", "absent", &ac),
        ("loaded-zero", "loadedZero", &ac),
        ("configured", "configured", &unknown),
    ] {
        let path = super::path(request, key)?;
        job["EvidenceDirectory"] = json!(path);
        let bytes = job.to_string();
        write(&path.join("supervision.json"), &bytes)?;
        let stdout_bytes = fs::metadata(path.join("stdout.txt"))
            .map_err(|error| error.to_string())?
            .len();
        let mut arm = json!({"name":lane,"supervisionSha256":sha256(bytes.as_bytes()),
            "arguments":[path,request["backend"],TOKEN.to_string()],"stdoutBytes":stdout_bytes,
            "powerBefore":ac,"powerAfter":after,"powerConditions":power::compare_endpoints(&ac,after)});
        for field in super::owner::JOB_FIELDS {
            arm[field] = job[field].clone();
        }
        arms.push(arm);
    }
    Ok(
        json!({"schemaVersion":1,"status":comparison["status"],"operation":super::owner::FORWARD_CAPTURE,
        "captureExecutionAuthenticated":true,"comparison":comparison,"deviceModel":"Snapdragon X2 Elite Extreme",
        "captureRunnerRevision":request["captureRunnerRevision"],"captureToolsSha256":request["captureToolsSha256"],
        "checker":comparison["checker"],"clockFrequency":1000,"startedTick":100,
        "maximumBudgetSeconds":300,"deadlineTick":300100,"effectiveDeadlineTick":299100,
        "startedUtc":"2026-11-30T18:30:00.0000000Z","ownerWorkSeconds":300,"estimatedSeconds":285,
        "powerBefore":ac,"powerAfter":unknown,"powerConditions":power::compare_endpoints(&ac,&unknown),
        "armPowerConditions":power::compare_samples(&arms),"arms":arms}),
    )
}

fn pin_owner(request: &mut Value, owner: &Value) -> crate::Result<()> {
    let bytes = owner.to_string();
    write(&super::path(request, "ownerReceipt")?, &bytes)?;
    request["ownerReceiptSha256"] = json!(sha256(bytes.as_bytes()));
    Ok(())
}

fn check_owner_replay(root: &Path, request: &Value, layout: &[(String, u64)]) -> crate::Result<()> {
    let mut request = request.clone();
    let mut owner = test_owner_receipt(&request, layout)?;
    request["ownerReceipt"] = json!(root.join("owner.json"));
    assert!(super::replay_with_layout(&request, layout).is_err());
    pin_owner(&mut request, &owner)?;
    let result = super::replay_with_layout(&request, layout)?;
    assert_eq!(result["captureExecutionAuthenticated"], true);
    assert_eq!(result["performanceQualified"], false);
    assert_eq!(result["ownerExecution"]["clock"]["deadlineTick"], 300100);
    assert_eq!(
        result["ownerExecution"]["arms"][2]["stdoutSha256"],
        result["configured"]["stdoutSha256"]
    );
    assert_eq!(
        result["ownerExecution"]["powerAfter"],
        bonsai_cpu_policy::power::unknown_snapshot()
    );
    assert_eq!(
        result["ownerExecution"]["armPowerConditions"]["status"],
        "ineligible"
    );

    for (key, changed) in [
        ("operation", json!(super::owner::ROLLBACK_CAPTURE)),
        ("deviceModel", json!("unknown")),
        ("deadlineTick", json!(300101)),
        ("checker", Value::Null),
    ] {
        let mut altered = owner.clone();
        altered[key] = changed;
        pin_owner(&mut request, &altered)?;
        assert!(super::replay_with_layout(&request, layout).is_err());
    }
    for (key, changed) in [
        ("stdoutBytes", json!(0)),
        ("arguments", json!(["unrelated", "scalar", "248045"])),
    ] {
        let mut altered = owner.clone();
        altered["arms"][2][key] = changed;
        pin_owner(&mut request, &altered)?;
        assert!(super::replay_with_layout(&request, layout).is_err());
    }
    pin_owner(&mut request, &owner)?;

    let zero = super::path(&request, "loadedZero")?.join(&layout[0].0);
    write(&zero, (-0.0_f32).to_le_bytes())?;
    assert!(super::replay_with_layout(&request, layout).is_err());
    write(&zero, 0.0_f32.to_le_bytes())?;

    let job_path = super::path(&request, "configured")?.join("supervision.json");
    let mut failed = decode(&fs::read(&job_path).map_err(|error| error.to_string())?)?;
    failed["Status"] = json!("failed");
    let bytes = failed.to_string();
    write(&job_path, &bytes)?;
    assert!(super::replay_with_layout(&request, layout).is_err());
    owner["arms"][2]["supervisionSha256"] = json!(sha256(bytes.as_bytes()));
    pin_owner(&mut request, &owner)?;
    assert!(super::replay_with_layout(&request, layout).is_err());
    Ok(())
}

fn check_backend_pair(
    root: &Path,
    request: &Value,
    layout: &[(String, u64)],
    model: &Value,
    adapter: &Value,
) -> crate::Result<()> {
    let mut scalar = request.clone();
    scalar["ownerReceipt"] = json!(root.join("scalar-owner.json"));
    let owner = test_owner_receipt(&scalar, layout)?;
    pin_owner(&mut scalar, &owner)?;

    let make_neon = |name: &str, configured_logit| -> crate::Result<Value> {
        let path = root.join(name);
        fs::create_dir(&path).map_err(|error| error.to_string())?;
        let mut neon = request.clone();
        neon["backend"] = json!("neon");
        for (key, scale, logit) in [
            ("absent", None, 1.0005),
            ("loadedZero", Some("00000000"), 1.0005),
            ("configured", Some("3f800000"), configured_logit),
        ] {
            let arm = path.join(key);
            write_arm(&arm, model, adapter, scale, logit, "neon")?;
            if key != "configured" {
                fs::create_dir(arm.join("state-0")).map_err(|error| error.to_string())?;
                write(&arm.join(&layout[0].0), 0.0_f32.to_le_bytes())?;
            }
            neon[key] = json!(arm);
        }
        neon["ownerReceipt"] = json!(path.join("owner.json"));
        let owner = test_owner_receipt(&neon, layout)?;
        pin_owner(&mut neon, &owner)?;
        Ok(neon)
    };
    let neon = make_neon("neon", 1.1255)?;
    let mut paired = json!({"scalar":scalar,"neon":neon});
    let report = super::backends::compare(&paired, layout)?;
    assert_eq!(report["status"], "passed-fixed-step-cpu-backend-parity");
    assert_eq!(report["arms"][2]["logits"]["elements"], VOCABULARY);
    assert_eq!(report["arms"][2]["logits"]["byteExact"], false);
    assert_eq!(
        report["neon"]["execution"]["receiptSha256"],
        neon["ownerReceiptSha256"]
    );
    assert_eq!(report["performanceQualified"], false);
    paired["neon"]["ownerReceiptSha256"] = json!("e".repeat(64));
    assert!(super::backends::compare(&paired, layout).is_err());

    paired["neon"] = make_neon("neon-divergent", 1.2)?;
    let failed = super::backends::compare(&paired, layout)?;
    assert_eq!(failed["status"], "failed-fixed-step-cpu-backend-parity");
    assert_eq!(failed["arms"][2]["logits"]["failedElements"], 1);
    assert_eq!(failed["arms"][2]["greedyTokenMatches"], true);
    paired["neon"]["rowWorkers"] = json!(4);
    assert!(super::backends::compare(&paired, layout).is_err());
    Ok(())
}

fn push_gguf_str(buf: &mut Vec<u8>, text: &str) -> crate::Result<()> {
    let len = u64::try_from(text.len()).map_err(|e| e.to_string())?;
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(text.as_bytes());
    Ok(())
}

fn push_gguf_kv_header(buf: &mut Vec<u8>, key: &str, kind: u32) -> crate::Result<()> {
    push_gguf_str(buf, key)?;
    buf.extend_from_slice(&kind.to_le_bytes());
    Ok(())
}

fn build_synthetic_base_gguf(bad_sign: bool, inverse_on_target: bool) -> crate::Result<Vec<u8>> {
    let mut buf = Vec::new();
    let targets = [
        ("blk.3.ffn_down.weight", [16_u64, 8]),
        ("blk.3.attn_q.weight", [8, 12]),
        ("blk.3.attn_k.weight", [8, 4]),
        ("blk.3.attn_v.weight", [8, 4]),
        ("blk.3.attn_output.weight", [8, 8]),
        ("token_embd.weight", [8, 16]),
    ];
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3_u32.to_le_bytes());
    buf.extend_from_slice(
        &u64::try_from(targets.len())
            .map_err(|e| e.to_string())?
            .to_le_bytes(),
    );
    buf.extend_from_slice(&11_u64.to_le_bytes());

    // 1. general.architecture
    push_gguf_kv_header(&mut buf, "general.architecture", 8)?;
    push_gguf_str(&mut buf, "qwen35")?;
    // 2. Large tokenizer array (> 65_536) to prove streaming skip works without allocation.
    push_gguf_kv_header(&mut buf, "tokenizer.ggml.tokens", 9)?;
    buf.extend_from_slice(&8_u32.to_le_bytes());
    buf.extend_from_slice(&70_000_u64.to_le_bytes());
    for _ in 0..70_000 {
        push_gguf_str(&mut buf, "x")?;
    }
    // 3..11 prism.hadamard.*
    push_gguf_kv_header(&mut buf, "prism.hadamard.version", 4)?;
    buf.extend_from_slice(&1_u32.to_le_bytes());
    push_gguf_kv_header(&mut buf, "prism.hadamard.block_size", 4)?;
    buf.extend_from_slice(&4_u32.to_le_bytes());
    push_gguf_kv_header(&mut buf, "prism.hadamard.transform", 8)?;
    push_gguf_str(&mut buf, "normalized-sylvester-walsh-hadamard")?;
    push_gguf_kv_header(&mut buf, "prism.hadamard.axis", 8)?;
    push_gguf_str(&mut buf, "input-last-dimension")?;
    push_gguf_kv_header(&mut buf, "prism.hadamard.sign_mode", 8)?;
    push_gguf_str(&mut buf, "explicit")?;
    push_gguf_kv_header(&mut buf, "prism.hadamard.sign_widths", 9)?;
    buf.extend_from_slice(&4_u32.to_le_bytes());
    buf.extend_from_slice(&2_u64.to_le_bytes());
    buf.extend_from_slice(&8_u32.to_le_bytes());
    buf.extend_from_slice(&16_u32.to_le_bytes());
    push_gguf_kv_header(&mut buf, "prism.hadamard.sign_values", 9)?;
    buf.extend_from_slice(&1_u32.to_le_bytes());
    buf.extend_from_slice(&24_u64.to_le_bytes());
    for i in 0..24 {
        let sign: i8 = if bad_sign && i == 3 {
            0
        } else if i % 2 == 0 {
            1
        } else {
            -1
        };
        buf.push(sign.to_le_bytes()[0]);
    }
    push_gguf_kv_header(&mut buf, "prism.hadamard.weight_names", 9)?;
    buf.extend_from_slice(&8_u32.to_le_bytes());
    buf.extend_from_slice(&5_u64.to_le_bytes());
    for (name, _) in &targets[..5] {
        push_gguf_str(&mut buf, name)?;
    }
    push_gguf_kv_header(&mut buf, "prism.hadamard.inverse_weight_names", 9)?;
    buf.extend_from_slice(&8_u32.to_le_bytes());
    buf.extend_from_slice(&1_u64.to_le_bytes());
    push_gguf_str(
        &mut buf,
        if inverse_on_target {
            "blk.3.attn_output.weight"
        } else {
            "token_embd.weight"
        },
    )?;

    for (idx, (name, dims)) in targets.iter().enumerate() {
        push_gguf_str(&mut buf, name)?;
        buf.extend_from_slice(&2_u32.to_le_bytes());
        buf.extend_from_slice(&dims[0].to_le_bytes());
        buf.extend_from_slice(&dims[1].to_le_bytes());
        buf.extend_from_slice(&0_u32.to_le_bytes());
        let off = u64::try_from(idx * 32).map_err(|e| e.to_string())?;
        buf.extend_from_slice(&off.to_le_bytes());
    }
    let aligned = buf
        .len()
        .checked_next_multiple_of(32)
        .ok_or("Alignment overflow")?;
    buf.resize(aligned + 256, 0);
    Ok(buf)
}

fn build_synthetic_adapter_gguf(
    wrong_dim: bool,
    extra_ssm: bool,
    extra_composition_meta: &[(&str, &str)],
) -> crate::Result<Vec<u8>> {
    let mut specs = vec![
        ("blk.3.ffn_down.weight", 16_usize, 8_usize),
        ("blk.3.attn_q.weight", 8, 12),
        ("blk.3.attn_k.weight", 8, 4),
        ("blk.3.attn_v.weight", 8, 4),
        ("blk.3.attn_output.weight", 8, 8),
    ];
    if extra_ssm {
        specs.push(("blk.0.ssm_out.weight", 8, 8));
    }
    let rank = 2_usize;
    let mut tensors = Vec::new();
    for (idx, (name, in_f, out_f)) in specs.iter().enumerate() {
        let a_in = if wrong_dim && idx == 0 {
            in_f + 1
        } else {
            *in_f
        };
        let mut a_bytes = Vec::with_capacity(rank * *in_f * 2);
        for elem in 0..(rank * *in_f) {
            let bits: u16 = match elem % 3 {
                0 => 0x3c00, // 1.0
                1 => 0xb800, // -0.5
                _ => 0x3400, // 0.25
            };
            a_bytes.extend_from_slice(&bits.to_le_bytes());
        }
        let mut b_bytes = Vec::with_capacity(*out_f * rank * 2);
        for elem in 0..(*out_f * rank) {
            let bits: u16 = if elem % 2 == 0 { 0x3800 } else { 0xbc00 };
            b_bytes.extend_from_slice(&bits.to_le_bytes());
        }
        tensors.push((format!("{name}.lora_a"), [a_in, rank], a_bytes));
        tensors.push((format!("{name}.lora_b"), [rank, *out_f], b_bytes));
    }

    let mut header = Vec::new();
    header.extend_from_slice(b"GGUF");
    header.extend_from_slice(&3_u32.to_le_bytes());
    header.extend_from_slice(
        &u64::try_from(tensors.len())
            .map_err(|e| e.to_string())?
            .to_le_bytes(),
    );
    let meta_count = 7_usize
        .checked_add(extra_composition_meta.len())
        .ok_or("Metadata count overflow")?;
    header.extend_from_slice(
        &u64::try_from(meta_count)
            .map_err(|e| e.to_string())?
            .to_le_bytes(),
    );

    push_gguf_kv_header(&mut header, "general.architecture", 8)?;
    push_gguf_str(&mut header, "qwen35")?;
    push_gguf_kv_header(&mut header, "general.type", 8)?;
    push_gguf_str(&mut header, "adapter")?;
    push_gguf_kv_header(&mut header, "adapter.type", 8)?;
    push_gguf_str(&mut header, "lora")?;
    push_gguf_kv_header(&mut header, "adapter.lora.alpha", 6)?;
    header.extend_from_slice(&16.0_f32.to_le_bytes());
    push_gguf_kv_header(&mut header, "adapter.lora_alpha", 6)?;
    header.extend_from_slice(&16.0_f32.to_le_bytes());
    push_gguf_kv_header(&mut header, "general.alignment", 4)?;
    header.extend_from_slice(&32_u32.to_le_bytes());
    push_gguf_kv_header(&mut header, "bonsai.composition.method", 8)?;
    push_gguf_str(
        &mut header,
        if extra_composition_meta.is_empty() {
            "test-spectral-v1"
        } else {
            "rademacher-null-gavish-donoho-v1"
        },
    )?;
    for &(key, val) in extra_composition_meta {
        push_gguf_kv_header(&mut header, key, 8)?;
        push_gguf_str(&mut header, val)?;
    }

    let mut offset = 0_usize;
    for (name, dims, payload) in &tensors {
        push_gguf_str(&mut header, name)?;
        header.extend_from_slice(&2_u32.to_le_bytes());
        header.extend_from_slice(
            &u64::try_from(dims[0])
                .map_err(|e| e.to_string())?
                .to_le_bytes(),
        );
        header.extend_from_slice(
            &u64::try_from(dims[1])
                .map_err(|e| e.to_string())?
                .to_le_bytes(),
        );
        header.extend_from_slice(&1_u32.to_le_bytes()); // F16
        header.extend_from_slice(
            &u64::try_from(offset)
                .map_err(|e| e.to_string())?
                .to_le_bytes(),
        );
        offset += payload
            .len()
            .checked_next_multiple_of(32)
            .ok_or("Alignment overflow")?;
    }
    let header_len = header
        .len()
        .checked_next_multiple_of(32)
        .ok_or("Header alignment overflow")?;
    header.resize(header_len, 0);
    for (_, _, payload) in &tensors {
        header.extend_from_slice(payload);
        let padded = header
            .len()
            .checked_next_multiple_of(32)
            .ok_or("Payload alignment overflow")?;
        header.resize(padded, 0);
    }
    Ok(header)
}

#[test]
fn daisyrose_writer_basis_verifies_hadamard_signs_and_rejects_violations() -> crate::Result<()> {
    let scratch = crate::bounded_input::ScratchDir::new("Bonsai-DaisyRoseBasis")?;
    let base_bytes = build_synthetic_base_gguf(false, false)?;
    let adapter_bytes = build_synthetic_adapter_gguf(false, false, &[])?;
    let base_path = scratch.join("base.gguf");
    let adapter_path = scratch.join("adapter.gguf");
    write(&base_path, &base_bytes)?;
    write(&adapter_path, &adapter_bytes)?;

    let lock = super::basis::LockSpec {
        model_bytes: u64::try_from(base_bytes.len()).map_err(|e| e.to_string())?,
        model_sha256: sha256(&base_bytes),
        adapter_bytes: u64::try_from(adapter_bytes.len()).map_err(|e| e.to_string())?,
        adapter_sha256: sha256(&adapter_bytes),
        adapter_max_rank: 2,
        configured_scale: 1.0,
        configured_scale_bits: "3f800000".to_owned(),
        targets: vec![
            super::basis::TargetExpectation {
                name: "blk.3.ffn_down.weight".into(),
                family: "ffn_down",
                in_features: 16,
                out_features: 8,
            },
            super::basis::TargetExpectation {
                name: "blk.3.attn_q.weight".into(),
                family: "attn_q",
                in_features: 8,
                out_features: 12,
            },
            super::basis::TargetExpectation {
                name: "blk.3.attn_k.weight".into(),
                family: "attn_k",
                in_features: 8,
                out_features: 4,
            },
            super::basis::TargetExpectation {
                name: "blk.3.attn_v.weight".into(),
                family: "attn_v",
                in_features: 8,
                out_features: 4,
            },
            super::basis::TargetExpectation {
                name: "blk.3.attn_output.weight".into(),
                family: "attn_output",
                in_features: 8,
                out_features: 8,
            },
        ],
    };

    let report = super::basis::verify_with_contract(&base_path, &adapter_path, &lock)?;
    assert_eq!(report["status"], "passed-static-writer-basis-check");
    assert_eq!(report["staticBasisAndLineageVerified"], true);
    assert_eq!(report["writerBasisQualified"], false);
    assert_eq!(report["livePrismRuntimeParityQualified"], false);
    assert_eq!(report["donorTensorProvenanceVerified"], false);
    assert_eq!(report["defaultMayChange"], false);
    assert_eq!(report["adapterLineage"]["method"], "test-spectral-v1");
    let families = report["families"]
        .as_array()
        .ok_or("Expected families array")?;
    assert_eq!(families.len(), 5);
    for fam in families {
        assert_eq!(fam["passed"], true);
        assert_eq!(fam["zeroScaleBitExact"], true);
        assert_eq!(fam["hadamardInputFoldedCount"], 1);
        assert!(
            fam["maxBasisRoundtripError"]
                .as_f64()
                .is_some_and(|e| e < 1e-12)
        );
    }

    // Bad sign value in base GGUF must fail.
    let bad_sign_bytes = build_synthetic_base_gguf(true, false)?;
    let bad_sign_path = scratch.join("bad-sign.gguf");
    write(&bad_sign_path, &bad_sign_bytes)?;
    let mut bad_lock = super::basis::LockSpec {
        model_bytes: u64::try_from(bad_sign_bytes.len()).map_err(|e| e.to_string())?,
        model_sha256: sha256(&bad_sign_bytes),
        adapter_bytes: lock.adapter_bytes,
        adapter_sha256: lock.adapter_sha256.clone(),
        adapter_max_rank: lock.adapter_max_rank,
        configured_scale: lock.configured_scale,
        configured_scale_bits: lock.configured_scale_bits.clone(),
        targets: vec![super::basis::TargetExpectation {
            name: "blk.3.ffn_down.weight".into(),
            family: "ffn_down",
            in_features: 16,
            out_features: 8,
        }],
    };
    assert!(super::basis::verify_with_contract(&bad_sign_path, &adapter_path, &bad_lock).is_err());

    // Inverse Hadamard output on a target must fail.
    let inv_bytes = build_synthetic_base_gguf(false, true)?;
    let inv_path = scratch.join("inv.gguf");
    write(&inv_path, &inv_bytes)?;
    bad_lock.model_bytes = u64::try_from(inv_bytes.len()).map_err(|e| e.to_string())?;
    bad_lock.model_sha256 = sha256(&inv_bytes);
    bad_lock.targets = vec![super::basis::TargetExpectation {
        name: "blk.3.attn_output.weight".into(),
        family: "attn_output",
        in_features: 8,
        out_features: 8,
    }];
    assert!(super::basis::verify_with_contract(&inv_path, &adapter_path, &bad_lock).is_err());

    // Wrong adapter dimension must fail.
    let bad_dim_adapter = build_synthetic_adapter_gguf(true, false, &[])?;
    let bad_dim_path = scratch.join("bad-dim.gguf");
    write(&bad_dim_path, &bad_dim_adapter)?;
    let bad_dim_lock = super::basis::LockSpec {
        model_bytes: lock.model_bytes,
        model_sha256: lock.model_sha256.clone(),
        adapter_bytes: u64::try_from(bad_dim_adapter.len()).map_err(|e| e.to_string())?,
        adapter_sha256: sha256(&bad_dim_adapter),
        adapter_max_rank: 2,
        configured_scale: 1.0,
        configured_scale_bits: "3f800000".to_owned(),
        targets: vec![super::basis::TargetExpectation {
            name: "blk.3.ffn_down.weight".into(),
            family: "ffn_down",
            in_features: 16,
            out_features: 8,
        }],
    };
    assert!(super::basis::verify_with_contract(&base_path, &bad_dim_path, &bad_dim_lock).is_err());

    // Extra forbidden ssm_out tensor in adapter must fail.
    let ssm_adapter = build_synthetic_adapter_gguf(false, true, &[])?;
    let ssm_path = scratch.join("ssm-adapter.gguf");
    write(&ssm_path, &ssm_adapter)?;
    let ssm_lock = super::basis::LockSpec {
        model_bytes: lock.model_bytes,
        model_sha256: lock.model_sha256.clone(),
        adapter_bytes: u64::try_from(ssm_adapter.len()).map_err(|e| e.to_string())?,
        adapter_sha256: sha256(&ssm_adapter),
        adapter_max_rank: 2,
        configured_scale: 1.0,
        configured_scale_bits: "3f800000".to_owned(),
        targets: vec![super::basis::TargetExpectation {
            name: "blk.3.ffn_down.weight".into(),
            family: "ffn_down",
            in_features: 16,
            out_features: 8,
        }],
    };
    assert!(super::basis::verify_with_contract(&base_path, &ssm_path, &ssm_lock).is_err());

    Ok(())
}

fn synthetic_five_targets() -> Vec<super::basis::TargetExpectation> {
    vec![
        super::basis::TargetExpectation {
            name: "blk.3.ffn_down.weight".into(),
            family: "ffn_down",
            in_features: 16,
            out_features: 8,
        },
        super::basis::TargetExpectation {
            name: "blk.3.attn_q.weight".into(),
            family: "attn_q",
            in_features: 8,
            out_features: 12,
        },
        super::basis::TargetExpectation {
            name: "blk.3.attn_k.weight".into(),
            family: "attn_k",
            in_features: 8,
            out_features: 4,
        },
        super::basis::TargetExpectation {
            name: "blk.3.attn_v.weight".into(),
            family: "attn_v",
            in_features: 8,
            out_features: 4,
        },
        super::basis::TargetExpectation {
            name: "blk.3.attn_output.weight".into(),
            family: "attn_output",
            in_features: 8,
            out_features: 8,
        },
    ]
}

fn write_synthetic_safetensors_dir(
    dir: &Path,
    dtype: &str,
    transpose_shape: bool,
) -> crate::Result<String> {
    fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let specs = [
        (
            "model.language_model.layers.3.mlp.down_proj.weight",
            8_usize,
            16_usize,
        ),
        (
            "model.language_model.layers.3.self_attn.q_proj.weight",
            12,
            8,
        ),
        (
            "model.language_model.layers.3.self_attn.k_proj.weight",
            4,
            8,
        ),
        (
            "model.language_model.layers.3.self_attn.v_proj.weight",
            4,
            8,
        ),
        (
            "model.language_model.layers.3.self_attn.o_proj.weight",
            8,
            8,
        ),
    ];
    let elem_bytes = if dtype == "F32" { 4_usize } else { 2_usize };
    let mut header_map = serde_json::Map::new();
    let mut weight_map = serde_json::Map::new();
    let mut offset = 0_usize;
    for (hf_name, out_f, in_f) in specs {
        let shape = if transpose_shape {
            vec![in_f, out_f]
        } else {
            vec![out_f, in_f]
        };
        let byte_len = out_f * in_f * elem_bytes;
        header_map.insert(
            hf_name.to_owned(),
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, offset + byte_len],
            }),
        );
        weight_map.insert(
            hf_name.to_owned(),
            json!("model-00001-of-00001.safetensors"),
        );
        offset += byte_len;
    }
    let header_bytes = serde_json::to_vec(&Value::Object(header_map)).map_err(|e| e.to_string())?;
    let mut shard = Vec::with_capacity(8 + header_bytes.len() + offset);
    shard.extend_from_slice(
        &u64::try_from(header_bytes.len())
            .map_err(|e| e.to_string())?
            .to_le_bytes(),
    );
    shard.extend_from_slice(&header_bytes);
    shard.resize(shard.len() + offset, 0);
    write(&dir.join("model-00001-of-00001.safetensors"), shard)?;

    let index_bytes =
        serde_json::to_vec(&json!({ "weight_map": weight_map })).map_err(|e| e.to_string())?;
    let index_sha = sha256(&index_bytes);
    write(&dir.join("model.safetensors.index.json"), index_bytes)?;
    Ok(index_sha)
}

#[test]
fn daisyrose_writer_basis_verifies_local_donor_provenance_and_edit_parent() -> crate::Result<()> {
    let scratch = crate::bounded_input::ScratchDir::new("Bonsai-DaisyRoseProvenanceOk")?;
    let base_bytes = build_synthetic_base_gguf(false, false)?;
    let base_path = scratch.join("base.gguf");
    write(&base_path, &base_bytes)?;

    let cand_dir = scratch.join("candidate");
    let qwen_dir = scratch.join("qwen-base");
    let cand_idx_sha = write_synthetic_safetensors_dir(&cand_dir, "BF16", false)?;
    let qwen_idx_sha = write_synthetic_safetensors_dir(&qwen_dir, "BF16", false)?;

    let parent_bytes = b"synthetic-edit-parent-r32-gguf";
    let parent_path = scratch.join("parent.gguf");
    write(&parent_path, parent_bytes)?;
    let parent_sha = sha256(parent_bytes);

    let extra_meta = [
        (
            "bonsai.composition.candidate_repo",
            crate::lora_diff_audit::DAISYROSE_REPO,
        ),
        (
            "bonsai.composition.candidate_revision",
            crate::lora_diff_audit::DAISYROSE_REVISION,
        ),
        (
            "bonsai.composition.base_repo",
            crate::lora_diff_audit::QWEN38_REPO,
        ),
        (
            "bonsai.composition.base_revision",
            crate::lora_diff_audit::QWEN38_REVISION,
        ),
        ("bonsai.composition.candidate_index_sha256", &cand_idx_sha),
        ("bonsai.composition.base_index_sha256", &qwen_idx_sha),
        ("bonsai.composition.edit_parent_sha256", &parent_sha),
        (
            "bonsai.composition.edit_method",
            "algebraic-multi-rank-edit-v1",
        ),
    ];
    let adapter_bytes = build_synthetic_adapter_gguf(false, false, &extra_meta)?;
    let adapter_path = scratch.join("adapter.gguf");
    write(&adapter_path, &adapter_bytes)?;

    let lock = super::basis::LockSpec {
        model_bytes: u64::try_from(base_bytes.len()).map_err(|e| e.to_string())?,
        model_sha256: sha256(&base_bytes),
        adapter_bytes: u64::try_from(adapter_bytes.len()).map_err(|e| e.to_string())?,
        adapter_sha256: sha256(&adapter_bytes),
        adapter_max_rank: 2,
        configured_scale: 1.0,
        configured_scale_bits: "3f800000".to_owned(),
        targets: synthetic_five_targets(),
    };
    let req = json!({
        "donorProvenance": {
            "kind": "local-directories",
            "candidateDirectory": cand_dir,
            "baseDirectory": qwen_dir,
            "timeBudgetSeconds": 30,
            "editParentPath": parent_path,
        }
    });
    let parsed_req =
        super::provenance::parse_request(&req)?.ok_or("Expected parsed donorProvenance request")?;
    let report = super::basis::verify_with_contract_and_provenance(
        &base_path,
        &adapter_path,
        &lock,
        Some(&parsed_req),
    )?;
    assert_eq!(report["status"], "passed-static-writer-basis-check");
    assert_eq!(report["staticBasisAndLineageVerified"], true);
    assert_eq!(report["donorTensorProvenanceVerified"], true);
    assert_eq!(report["writerBasisQualified"], false);
    assert_eq!(report["livePrismRuntimeParityQualified"], false);
    assert_eq!(report["defaultMayChange"], false);
    assert_eq!(report["donorProvenance"]["verifiedTargetCount"], 5);
    assert_eq!(report["donorProvenance"]["editParentVerified"], true);
    assert_eq!(
        report["donorProvenance"]["candidateIndexSha256"],
        cand_idx_sha
    );
    assert_eq!(report["donorProvenance"]["baseIndexSha256"], qwen_idx_sha);
    Ok(())
}

#[test]
fn daisyrose_writer_basis_rejects_bad_donor_index_shape_dtype_and_edit_parent() -> crate::Result<()>
{
    let scratch = crate::bounded_input::ScratchDir::new("Bonsai-DaisyRoseProvenanceFail")?;
    let base_bytes = build_synthetic_base_gguf(false, false)?;
    let base_path = scratch.join("base.gguf");
    write(&base_path, &base_bytes)?;

    let cand_dir = scratch.join("candidate");
    let qwen_dir = scratch.join("qwen-base");
    let cand_idx_sha = write_synthetic_safetensors_dir(&cand_dir, "BF16", false)?;
    let qwen_idx_sha = write_synthetic_safetensors_dir(&qwen_dir, "BF16", false)?;

    let parent_bytes = b"expected-edit-parent-bytes";
    let parent_path = scratch.join("parent.gguf");
    write(&parent_path, parent_bytes)?;
    let parent_sha = sha256(parent_bytes);

    let extra_meta = [
        (
            "bonsai.composition.candidate_repo",
            crate::lora_diff_audit::DAISYROSE_REPO,
        ),
        (
            "bonsai.composition.candidate_revision",
            crate::lora_diff_audit::DAISYROSE_REVISION,
        ),
        (
            "bonsai.composition.base_repo",
            crate::lora_diff_audit::QWEN38_REPO,
        ),
        (
            "bonsai.composition.base_revision",
            crate::lora_diff_audit::QWEN38_REVISION,
        ),
        ("bonsai.composition.candidate_index_sha256", &cand_idx_sha),
        ("bonsai.composition.base_index_sha256", &qwen_idx_sha),
        ("bonsai.composition.edit_parent_sha256", &parent_sha),
        (
            "bonsai.composition.edit_method",
            "algebraic-multi-rank-edit-v1",
        ),
    ];
    let adapter_bytes = build_synthetic_adapter_gguf(false, false, &extra_meta)?;
    let adapter_path = scratch.join("adapter.gguf");
    write(&adapter_path, &adapter_bytes)?;
    let lock = super::basis::LockSpec {
        model_bytes: u64::try_from(base_bytes.len()).map_err(|e| e.to_string())?,
        model_sha256: sha256(&base_bytes),
        adapter_bytes: u64::try_from(adapter_bytes.len()).map_err(|e| e.to_string())?,
        adapter_sha256: sha256(&adapter_bytes),
        adapter_max_rank: 2,
        configured_scale: 1.0,
        configured_scale_bits: "3f800000".to_owned(),
        targets: synthetic_five_targets(),
    };

    // 1. Unknown key in donorProvenance must fail.
    let bad_req = json!({
        "donorProvenance": {
            "kind": "pinned-daisyrose",
            "unexpectedField": true,
        }
    });
    assert!(super::provenance::parse_request(&bad_req).is_err());

    // 2. Mismatched edit parent file must fail.
    let wrong_parent = scratch.join("wrong-parent.gguf");
    write(&wrong_parent, b"different-parent")?;
    let wrong_parent_req = super::provenance::parse_request(&json!({
        "donorProvenance": {
            "kind": "local-directories",
            "candidateDirectory": &cand_dir,
            "baseDirectory": &qwen_dir,
            "editParentPath": &wrong_parent,
        }
    }))?
    .ok_or("Expected parsed request")?;
    assert!(
        super::basis::verify_with_contract_and_provenance(
            &base_path,
            &adapter_path,
            &lock,
            Some(&wrong_parent_req),
        )
        .is_err()
    );

    // 3. Wrong donor shape (untransposed [in, out]) must fail even if index SHA matches.
    let bad_shape_dir = scratch.join("bad-shape");
    let bad_shape_idx = write_synthetic_safetensors_dir(&bad_shape_dir, "BF16", true)?;
    let bad_shape_meta = [
        (
            "bonsai.composition.candidate_repo",
            crate::lora_diff_audit::DAISYROSE_REPO,
        ),
        (
            "bonsai.composition.candidate_revision",
            crate::lora_diff_audit::DAISYROSE_REVISION,
        ),
        (
            "bonsai.composition.base_repo",
            crate::lora_diff_audit::QWEN38_REPO,
        ),
        (
            "bonsai.composition.base_revision",
            crate::lora_diff_audit::QWEN38_REVISION,
        ),
        ("bonsai.composition.candidate_index_sha256", &bad_shape_idx),
        ("bonsai.composition.base_index_sha256", &qwen_idx_sha),
        ("bonsai.composition.edit_parent_sha256", &parent_sha),
        (
            "bonsai.composition.edit_method",
            "algebraic-multi-rank-edit-v1",
        ),
    ];
    let bad_shape_adapter = build_synthetic_adapter_gguf(false, false, &bad_shape_meta)?;
    let bad_shape_adapter_path = scratch.join("bad-shape-adapter.gguf");
    write(&bad_shape_adapter_path, &bad_shape_adapter)?;
    let bad_shape_lock = super::basis::LockSpec {
        model_bytes: lock.model_bytes,
        model_sha256: lock.model_sha256.clone(),
        adapter_bytes: u64::try_from(bad_shape_adapter.len()).map_err(|e| e.to_string())?,
        adapter_sha256: sha256(&bad_shape_adapter),
        adapter_max_rank: 2,
        configured_scale: 1.0,
        configured_scale_bits: "3f800000".to_owned(),
        targets: synthetic_five_targets(),
    };
    let bad_shape_req = super::provenance::parse_request(&json!({
        "donorProvenance": {
            "kind": "local-directories",
            "candidateDirectory": &bad_shape_dir,
            "baseDirectory": &qwen_dir,
        }
    }))?
    .ok_or("Expected parsed request")?;
    assert!(
        super::basis::verify_with_contract_and_provenance(
            &base_path,
            &bad_shape_adapter_path,
            &bad_shape_lock,
            Some(&bad_shape_req),
        )
        .is_err()
    );

    // 4. Non-BF16 donor dtype (F32) must fail even if index SHA matches.
    let bad_dtype_dir = scratch.join("bad-dtype");
    let bad_dtype_idx = write_synthetic_safetensors_dir(&bad_dtype_dir, "F32", false)?;
    let bad_dtype_meta = [
        (
            "bonsai.composition.candidate_repo",
            crate::lora_diff_audit::DAISYROSE_REPO,
        ),
        (
            "bonsai.composition.candidate_revision",
            crate::lora_diff_audit::DAISYROSE_REVISION,
        ),
        (
            "bonsai.composition.base_repo",
            crate::lora_diff_audit::QWEN38_REPO,
        ),
        (
            "bonsai.composition.base_revision",
            crate::lora_diff_audit::QWEN38_REVISION,
        ),
        ("bonsai.composition.candidate_index_sha256", &bad_dtype_idx),
        ("bonsai.composition.base_index_sha256", &qwen_idx_sha),
        ("bonsai.composition.edit_parent_sha256", &parent_sha),
        (
            "bonsai.composition.edit_method",
            "algebraic-multi-rank-edit-v1",
        ),
    ];
    let bad_dtype_adapter = build_synthetic_adapter_gguf(false, false, &bad_dtype_meta)?;
    let bad_dtype_adapter_path = scratch.join("bad-dtype-adapter.gguf");
    write(&bad_dtype_adapter_path, &bad_dtype_adapter)?;
    let bad_dtype_lock = super::basis::LockSpec {
        model_bytes: lock.model_bytes,
        model_sha256: lock.model_sha256.clone(),
        adapter_bytes: u64::try_from(bad_dtype_adapter.len()).map_err(|e| e.to_string())?,
        adapter_sha256: sha256(&bad_dtype_adapter),
        adapter_max_rank: 2,
        configured_scale: 1.0,
        configured_scale_bits: "3f800000".to_owned(),
        targets: synthetic_five_targets(),
    };
    let bad_dtype_req = super::provenance::parse_request(&json!({
        "donorProvenance": {
            "kind": "local-directories",
            "candidateDirectory": &bad_dtype_dir,
            "baseDirectory": &qwen_dir,
        }
    }))?
    .ok_or("Expected parsed request")?;
    assert!(
        super::basis::verify_with_contract_and_provenance(
            &base_path,
            &bad_dtype_adapter_path,
            &bad_dtype_lock,
            Some(&bad_dtype_req),
        )
        .is_err()
    );

    // 5. Tampered index file (SHA mismatch against adapter lineage) must fail.
    write(
        &cand_dir.join("model.safetensors.index.json"),
        br#"{"weight_map":{}}"#,
    )?;
    let tampered_req = super::provenance::parse_request(&json!({
        "donorProvenance": {
            "kind": "local-directories",
            "candidateDirectory": &cand_dir,
            "baseDirectory": &qwen_dir,
        }
    }))?
    .ok_or("Expected parsed request")?;
    assert!(
        super::basis::verify_with_contract_and_provenance(
            &base_path,
            &adapter_path,
            &lock,
            Some(&tampered_req),
        )
        .is_err()
    );

    Ok(())
}
