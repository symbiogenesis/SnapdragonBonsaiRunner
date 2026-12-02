use std::fs;

use bonsai_cpu_policy::power;

use super::*;

fn write(path: &Path, bytes: impl AsRef<[u8]>) -> crate::Result<()> {
    fs::write(path, bytes).map_err(|error| error.to_string())
}

fn snapshot(
    path: &Path,
    layout: &BTreeMap<String, u64>,
    tokens: &Value,
    state: f32,
) -> crate::Result<u64> {
    fs::create_dir_all(path).map_err(|error| error.to_string())?;
    let mut total = 0;
    let mut files = Vec::new();
    for (name, &count) in layout {
        let bytes: Vec<_> = if name == LOGITS {
            [0.0_f32, 1.0]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect()
        } else {
            state.to_le_bytes().into()
        };
        total += count * 4;
        files.push(json!({"file":name,"values":count,"bytes":bytes.len(),"sha256":sha256(&bytes)}));
        write(&path.join(name), bytes)?;
    }
    write(
        &path.join("capture.json"),
        json!({"tokens":tokens,"files":files}).to_string(),
    )?;
    Ok(total)
}

fn fixture(root: &Path, layouts: &[BTreeMap<String, u64>; 2]) -> crate::Result<(Value, Value)> {
    let model_lock = decode(include_bytes!(
        "../../../../../../config/bonsai-2-5-27b.lock.json"
    ))?;
    let model = &model_lock["variants"]["pq2"];
    let adapter = decode(include_bytes!(
        "../../../../../../config/daisyrose-lora.lock.json"
    ))?;
    let runtime = decode(include_bytes!(
        "../../../../../../config/prism-inference.lock.json"
    ))?;
    let source = &runtime["Source"];
    let revision = "b".repeat(40);
    let tools = json!({"SchemaVersion":4,"RunnerRevision":revision,"BuildFeatures":["parallel-rows"],
        "CheckerFeatures":["parallel-rows"],"SupportedRowWorkers":[1,4],
        "RustToolchain":crate::native_qualification::CHANNEL,
        "Compiler":{"RustcVerbose":crate::ptq1_capture::COMPILER_VERSION,
            "Sha256":"d".repeat(64),"LinkerSha256":"e".repeat(64)},
        "RustSource":{"commit":source["Commit"],"url":source["Url"],"bytes":source["Bytes"],"sha256":source["Sha256"]},
        "Files":[{"Name":"swift_model_check.exe","Bytes":512,"Sha256":"c".repeat(64)}]}).to_string();
    let tools_path = root.join("capture-tools.json");
    write(&tools_path, &tools)?;
    let directory = root.join(LANE);
    fs::create_dir(&directory).map_err(|error| error.to_string())?;
    let scale_bits = format!("{:08x}", configured_scale(&adapter)?.to_bits());
    let weights = json!({"event":"weights-loaded","model_sha256":model["sha256"],
        "model_bytes":model["bytes"],"weight_representation":model["representation"]});
    let loaded = json!({"event":"multi-rank-adapter-loaded","model_sha256":model["sha256"],
        "weight_representation":model["representation"],"multi_rank_adapter_sha256":adapter["sha256"],
        "multi_rank_target_pairs":adapter["targetCount"],"multi_rank_max_rank":adapter["maxRank"],
        "multi_rank_scale_bits":scale_bits});
    write(
        &directory.join("stdout.txt"),
        format!("{weights}\r\n{loaded}\r\n"),
    )?;
    let prompt = json!([TOKEN]);
    let continued = json!([TOKEN, 1]);
    let mut payload_bytes = 0;
    for (name, layout, tokens) in [
        ("before", &layouts[0], &prompt),
        ("restored", &layouts[0], &prompt),
        ("continuation", &layouts[1], &continued),
        ("fresh", &layouts[1], &continued),
    ] {
        payload_bytes += snapshot(&directory.join(name), layout, tokens, 0.0)?;
    }
    let receipt = json!({
        "schemaVersion":1,"status":"passed","scope":SCOPE,
        "identity":{"modelSha256":model["sha256"],"representation":model["representation"],
            "multiRankAdapterSha256":adapter["sha256"],"multiRankAdapterMaxRank":adapter["maxRank"],
            "multiRankAdapterScaleBits":scale_bits,"rowWorkers":4,"backendRequested":"neon","promptTokens":prompt},
        "snapshotPayloadBytesWritten":payload_bytes,"maximumSnapshotPayloadBytes":MAX_PAYLOAD_BYTES,
        "rollbackCheckpointBudgetBytes":CHECKPOINT_BYTES,"completedSteps":STEPS,
        "cancelledProvisionalToken":5,"continuationToken":1,"captureStopToken":0,
        "captureStopIsProductionSampler":false,
    });
    write(&directory.join("rollback.json"), receipt.to_string())?;
    let request = json!({"captureRunnerRevision":revision,"captureToolsSha256":sha256(tools.as_bytes()),
        "captureTools":tools_path,"rollback":directory,"backend":"neon","rowWorkers":4,
        "ownerReceipt":root.join("owner.json")});
    Ok((request, receipt))
}

fn pin_owner(request: &mut Value, owner: &Value) -> crate::Result<()> {
    let bytes = owner.to_string();
    write(&path(request, "ownerReceipt")?, &bytes)?;
    request["ownerReceiptSha256"] = json!(sha256(bytes.as_bytes()));
    Ok(())
}

#[test]
fn daisyrose_rollback_replays_complete_snapshots_and_authenticates_owner() -> crate::Result<()> {
    let root = std::env::temp_dir().join(format!(
        "daisyrose-rollback-{}",
        crate::startup_process::unique()
    ));
    fs::create_dir(&root).map_err(|error| error.to_string())?;
    let result = (|| {
        let fixed = snapshot_layouts();
        assert_eq!([fixed[0].len(), fixed[1].len()], [129, 161]);
        assert_eq!(fixed[1]["block-63-value-1.f32le"], 1_024);
        assert!(!fixed[0].contains_key("block-63-value-1.f32le"));
        let state = "block-3-value-0.f32le";
        let layouts = [
            BTreeMap::from([(LOGITS.into(), 2), (state.into(), 1)]),
            BTreeMap::from([
                (LOGITS.into(), 2),
                (state.into(), 1),
                ("block-3-value-1.f32le".into(), 1),
            ]),
        ];
        let (mut request, checker) = fixture(&root, &layouts)?;
        let lane = root.join(LANE);
        let comparison = compare_with_layouts(&request, &layouts, || Ok(()))?;
        assert_eq!(
            comparison["status"],
            "passed-configured-source-graph-rollback"
        );
        assert_eq!(comparison["configuredSourceGraphRollbackVerified"], false);
        let ac = power::observed_snapshot(Some(true), false, Some(56));
        let unknown = power::unknown_snapshot();
        let job = json!({"SchemaVersion":1,"Status":"completed","ModelProcessStarted":true,
            "EvidenceDirectory":lane,
            "ExitCode":0,"OwnedJobEmpty":true,"CleanupSucceeded":true,"WallMilliseconds":1000});
        let job_bytes = job.to_string();
        let job_path = lane.join("supervision.json");
        write(&job_path, &job_bytes)?;
        let stdout_bytes = fs::metadata(lane.join("stdout.txt"))
            .map_err(|error| error.to_string())?
            .len();
        let mut arm = json!({"name":LANE,"supervisionSha256":sha256(job_bytes.as_bytes()),
            "arguments":[lane,"neon",TOKEN.to_string()],"stdoutBytes":stdout_bytes,
            "powerBefore":ac,"powerAfter":unknown,"powerConditions":power::compare_endpoints(&ac,&unknown)});
        for field in owner::JOB_FIELDS {
            arm[field] = job[field].clone();
        }
        let mut receipt = json!({"schemaVersion":1,"status":comparison["status"],
            "operation":owner::ROLLBACK_CAPTURE,"captureExecutionAuthenticated":true,"comparison":comparison,
            "captureRunnerRevision":request["captureRunnerRevision"],"captureToolsSha256":request["captureToolsSha256"],
            "checker":comparison["checker"],"clockFrequency":1000,"startedTick":100,
            "maximumBudgetSeconds":300,"deadlineTick":300100,"effectiveDeadlineTick":299100,
            "startedUtc":"2026-11-30T18:30:00.0000000Z","ownerWorkSeconds":300,"estimatedSeconds":285,
            "deviceModel":"Snapdragon X2 Elite Extreme","powerBefore":ac,"powerAfter":unknown,
            "powerConditions":power::compare_endpoints(&ac,&unknown),"armPowerConditions":power::compare_samples(std::slice::from_ref(&arm)),"arms":[arm]});
        assert!(replay_with_layouts(&request, &layouts).is_err());
        pin_owner(&mut request, &receipt)?;
        let replay = replay_with_layouts(&request, &layouts)?;
        assert_eq!(replay["configuredSourceGraphRollbackVerified"], true);
        assert_eq!(replay["ownerExecution"]["powerAfter"], unknown);
        assert_eq!(
            replay["ownerExecution"]["armPowerConditions"]["status"],
            "ineligible"
        );
        assert_eq!(replay["defaultMayChange"], false);

        let mut altered = receipt.clone();
        altered["armPowerConditions"]["performanceComparisonEligible"] = json!(true);
        pin_owner(&mut request, &altered)?;
        assert!(replay_with_layouts(&request, &layouts).is_err());
        pin_owner(&mut request, &receipt)?;

        let restored = lane.join("restored");
        write(&restored.join(state), (-0.0_f32).to_le_bytes())?;
        assert!(replay_with_layouts(&request, &layouts).is_err());
        snapshot(&restored, &layouts[0], &json!([TOKEN]), -0.0)?;
        let altered = compare_with_layouts(&request, &layouts, || Ok(()))?;
        assert_eq!(altered["status"], "failed-configured-source-graph-rollback");
        assert_eq!(altered["restoredByteExact"], false);
        assert_eq!(altered["continuationByteExact"], true);
        assert!(replay_with_layouts(&request, &layouts).is_err());
        snapshot(&restored, &layouts[0], &json!([TOKEN]), 0.0)?;
        snapshot(&lane.join("fresh"), &layouts[1], &json!([TOKEN, 4]), 0.0)?;
        assert!(compare_with_layouts(&request, &layouts, || Ok(())).is_err());
        snapshot(&lane.join("fresh"), &layouts[1], &json!([TOKEN, 1]), 0.0)?;

        let mut wrong = checker.clone();
        wrong["completedSteps"][4] = json!("omitted-fresh-continuation");
        write(&lane.join("rollback.json"), wrong.to_string())?;
        assert!(compare_with_layouts(&request, &layouts, || Ok(())).is_err());
        write(&lane.join("rollback.json"), checker.to_string())?;
        assert!(compare_with_layouts(&request, &layouts, || Err("expired".into())).is_err());

        let mut failed = job;
        failed["OwnedJobEmpty"] = json!(false);
        let bytes = failed.to_string();
        write(&job_path, &bytes)?;
        receipt["arms"][0]["supervisionSha256"] = json!(sha256(bytes.as_bytes()));
        receipt["arms"][0]["OwnedJobEmpty"] = json!(false);
        pin_owner(&mut request, &receipt)?;
        assert!(replay_with_layouts(&request, &layouts).is_err());
        Ok(())
    })();
    fs::remove_dir_all(&root).map_err(|error| error.to_string())?;
    result
}
