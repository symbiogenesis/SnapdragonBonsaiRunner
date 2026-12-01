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
        "parallel_row_operations":0, "backend_requested":"scalar", "checkpoint_bytes":512,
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
        write_arm(&absent, model, &adapter, None, 1.0)?;
        write_arm(&zero, model, &adapter, Some("00000000"), 1.0)?;
        write_arm(&configured, model, &adapter, Some("3f800000"), 1.125)?;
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
        assert_eq!(state_layout().len(), 128);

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
