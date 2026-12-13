//! Focused synthetic supervision regressions; no model or benchmark is executed.

use std::fs;
#[cfg(target_arch = "aarch64")]
use std::os::windows::process::CommandExt as _;
use std::path::PathBuf;
#[cfg(target_arch = "aarch64")]
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

#[path = "../support/windows.rs"]
mod windows;
use windows::caller_identity;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn check_memory_observations(receipt: &Value) -> Result<()> {
    let memory = &receipt["ProcessMemory"];
    assert_eq!(memory["NominalSamplingIntervalMilliseconds"], 1000);
    let samples = memory["Samples"]
        .as_u64()
        .ok_or("Missing memory sample count.")?;
    for field in [
        "SampledPeakPrivateBytes",
        "SampledPeakWorkingSetBytes",
        "LifetimePeakWorkingSetBytes",
    ] {
        if samples == 0 {
            assert!(memory[field].is_null());
        } else {
            assert!(memory[field].is_u64());
        }
    }
    Ok(())
}

fn fixture(name: &str) -> Result<(PathBuf, Value)> {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let lane = std::env::temp_dir().join(format!(
        "Bonsai-Supervision-{name}-{}-{nonce}",
        std::process::id()
    ));
    fs::create_dir(&lane)?;
    let probe = lane.join("bonsai-completion-test-probe.exe");
    let probe_source = env!("CARGO_BIN_EXE_bonsai-completion-test-probe");
    if fs::hard_link(probe_source, &probe).is_err() {
        fs::copy(probe_source, &probe)?;
    }
    let creation = caller_identity(&lane)?;
    let request = json!({
        // Owned completion workers prohibit Win32k calls. Use a native fixture:
        // Windows PowerShell initializes desktop DLLs before its script runs.
        "schemaVersion": 1, "executable": probe,
        "arguments": ["stdout", "bounded-response"],
        "workingDirectory": lane, "evidenceDirectory": lane, "artifacts": [],
        "memoryLimitBytes": 536_870_912, "requiredAvailableBytes": 0, "physicalReserveBytes": 0,
        "timeoutSeconds": 10, "stdoutLimitBytes": 4096, "stderrLimitBytes": 4096,
        "requireNonemptyStdout": true, "ciOnly": false,
        "parentProcessId": std::process::id(), "parentCreationTimeFileTime": creation,
    });
    Ok((lane, request))
}

#[test]
fn batch_preserves_outputs_and_retains_verified_inputs() -> Result<()> {
    let (lane, mut request) = fixture("batch")?;
    let artifact = lane.join("pinned.txt");
    fs::write(&artifact, b"abc")?;
    let mut samples = Vec::new();
    for id in ["first", "second"] {
        let evidence = lane.join(id);
        fs::create_dir(&evidence)?;
        samples.push(json!({"id": id, "evidenceDirectory": evidence,
            "arguments": ["retained-input"]}));
    }
    request["arguments"] = json!([]);
    request["samples"] = json!(samples);
    request["artifacts"] = json!([{"path": artifact, "bytes": 3,
        "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}]);
    let result = bonsai_tools::completion::run(request)?;
    assert_eq!(result["Status"], "completed");
    assert_eq!(result["Samples"].as_array().map(Vec::len), Some(2));
    assert_eq!(fs::read(&artifact)?, b"abc");
    for id in ["first", "second"] {
        assert_eq!(
            fs::read_to_string(lane.join(id).join("stdout.txt"))?,
            "retained-input"
        );
        let receipt: Value =
            serde_json::from_slice(&fs::read(lane.join(id).join("supervision.json"))?)?;
        assert_eq!(receipt["Status"], "completed");
        assert_eq!(receipt["ExitCode"], 0);
        check_memory_observations(&receipt)?;
        assert!(receipt.get("CpuConditions").is_none());
        assert!(!lane.join(id).join("capture.json").exists());
    }
    Ok(())
}

#[test]
fn aggregate_budget_refuses_a_sample_without_full_deadline_and_teardown_room() -> Result<()> {
    let (lane, mut request) = fixture("aggregate-budget")?;
    request["totalTimeoutSeconds"] = json!(20);
    let error = bonsai_tools::completion::run(request)
        .err()
        .ok_or("Expected budget rejection.")?;
    assert!(error.contains("budget is exhausted"));
    let receipt: Value = serde_json::from_slice(&fs::read(lane.join("supervision.json"))?)?;
    assert_eq!(receipt["Status"], "failed");
    assert_eq!(receipt["ModelProcessStarted"], false);
    assert_eq!(receipt["TotalTimeoutSeconds"], 20);
    assert!(!lane.join("stdout.txt").exists());
    Ok(())
}

#[test]
fn aggregate_budget_rejects_zero_and_over_owner_limit() -> Result<()> {
    let (lane, request) = fixture("invalid-aggregate-budget")?;
    for seconds in [0, 241] {
        let mut invalid = request.clone();
        invalid["totalTimeoutSeconds"] = json!(seconds);
        assert!(bonsai_tools::completion::run(invalid).is_err());
    }
    assert!(!lane.join("supervision.json").exists());
    Ok(())
}

#[test]
fn cpu_conditions_are_retained_per_sample_through_failed_sample() -> Result<()> {
    let (lane, mut request) = fixture("cpu-conditions")?;
    let mut samples = Vec::new();
    for (id, arguments) in [
        ("first", json!(["stdout", "first-response"])),
        ("second", json!(["stdout", "second-response"])),
        ("failed", json!(["partial-failure"])),
        ("missing", json!(["touch"])),
    ] {
        let evidence = lane.join(id);
        fs::create_dir(&evidence)?;
        samples.push(json!({"id": id, "evidenceDirectory": evidence,
            "arguments": arguments}));
    }
    request["arguments"] = json!([]);
    request["samples"] = json!(samples);
    request["observeCpuConditions"] = json!(true);
    let failure = bonsai_tools::completion::run(request)
        .err()
        .ok_or("Failed sample was accepted.")?;
    assert!(failure.contains("exit code 7"), "{failure}");
    let batch: Value = serde_json::from_slice(&fs::read(lane.join("supervision.json"))?)?;
    assert_eq!(batch["Samples"].as_array().map(Vec::len), Some(3));
    for (index, id) in ["first", "second", "failed"].into_iter().enumerate() {
        let receipt: Value =
            serde_json::from_slice(&fs::read(lane.join(id).join("supervision.json"))?)?;
        assert_eq!(receipt, batch["Samples"][index]);
        assert_eq!(receipt["ModelProcessStarted"], true);
        check_memory_observations(&receipt)?;
        assert!(receipt["WallMilliseconds"].is_u64());
        assert_eq!(
            receipt["Status"],
            if id == "failed" {
                "failed"
            } else {
                "completed"
            }
        );
        let conditions = &receipt["CpuConditions"];
        for boundary in ["Before", "After"] {
            assert_eq!(conditions[boundary]["schema_version"], 1);
            assert_eq!(
                conditions[boundary]["kind"],
                "runner-native-cpu-observations"
            );
        }
        let recomputed = bonsai_tools::cpu_evaluation::run(json!({
            "operation": "compare-conditions",
            "before": conditions["Before"], "after": conditions["After"],
        }))?;
        assert_eq!(conditions["Comparison"], recomputed);
    }
    assert!(!lane.join("missing").join("stdout.txt").exists());
    assert!(!lane.join("next-started.txt").exists());
    Ok(())
}

#[test]
fn exit_output_caps_fail_and_preserve_diagnostic_receipt() -> Result<()> {
    let (lane, mut request) = fixture("output-cap")?;
    request["stdoutLimitBytes"] = json!(1);
    let result = bonsai_tools::completion::run(request);
    assert!(result.is_err());
    let receipt: Value = serde_json::from_slice(&fs::read(lane.join("supervision.json"))?)?;
    assert_eq!(receipt["Status"], "failed");
    assert_eq!(receipt["ModelProcessStarted"], true);
    assert!(
        receipt["Failure"]
            .as_str()
            .is_some_and(|message| message.contains("output limit"))
    );
    assert_eq!(
        fs::read_to_string(lane.join("stdout.txt"))?,
        "bounded-response"
    );
    Ok(())
}

#[test]
fn unknown_request_fields_and_changed_artifacts_cannot_start_children() -> Result<()> {
    let (lane, mut request) = fixture("invalid-request")?;
    request["unknown"] = json!(true);
    assert!(bonsai_tools::completion::run(request.clone()).is_err());
    assert!(!lane.join("stdout.txt").exists());
    request
        .as_object_mut()
        .ok_or("Not an object.")?
        .remove("unknown");
    let artifact = lane.join("bad.txt");
    fs::write(&artifact, b"abd")?;
    request["artifacts"] = json!([{"path": artifact, "bytes": 3,
        "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}]);
    assert!(bonsai_tools::completion::run(request).is_err());
    assert!(!lane.join("stdout.txt").exists());
    Ok(())
}

#[test]
fn output_progress_requires_bounded_stdout_and_partitions_only_observed_samples() -> Result<()> {
    let (lane, mut request) = fixture("output-progress")?;
    request["observeOutputProgress"] = json!(true);
    request["stdoutLimitBytes"] = Value::Null;
    assert!(bonsai_tools::completion::run(request.clone()).is_err());
    assert!(!lane.join("stdout.txt").exists());
    request["stdoutLimitBytes"] = json!(4096);
    let receipt = bonsai_tools::completion::run(request)?;
    check_memory_observations(&receipt)?;
    let memory = &receipt["ProcessMemory"];
    let output = &memory["OutputProgress"];
    assert_eq!(output["AttributionOnly"], true);
    assert!(
        output["StdoutObservations"]
            .as_u64()
            .is_some_and(|n| n >= 1)
    );
    assert!(output["FirstNonemptyStdoutObservedMilliseconds"].is_u64());
    assert!(output["FirstNonemptyStdoutObservationAfterRootExit"].is_boolean());
    let mut samples = 0;
    for stage in [
        "BeforeFirstNonemptyStdout",
        "AfterFirstNonemptyStdout",
        "AfterRootExit",
    ] {
        let count = output[stage]["Samples"]
            .as_u64()
            .ok_or("Missing stage count.")?;
        samples += count;
        assert!(output[stage].get("LifetimePeakWorkingSetBytes").is_none());
        for field in ["SampledPeakPrivateBytes", "SampledPeakWorkingSetBytes"] {
            assert_eq!(output[stage][field].is_null(), count == 0);
        }
    }
    assert_eq!(memory["Samples"], samples);
    assert!(output.get("FirstTokenLatencyMilliseconds").is_none());
    Ok(())
}

#[cfg(target_arch = "aarch64")]
fn synthetic_ci_child(name: &str) -> Result<bool> {
    const CHILD: &str = "BONSAI_SYNTHETIC_CI_FIXTURE";
    if std::env::var_os(CHILD).is_none() {
        // Supply CI identity only to this synthetic subprocess. It executes no
        // model or performance workload, and preserves the inherited OS/profile.
        let directory = std::env::temp_dir();
        let name = format!("completion::{name}");
        let _launch = super::CHILD_LAUNCH.read()?;
        let output = Command::new(std::env::current_exe()?)
            .args(["--exact", &name, "--nocapture"])
            .env(CHILD, "1")
            .env("GITHUB_ACTIONS", "true")
            .env("GITHUB_REF", "refs/heads/main")
            .env("GITHUB_REPOSITORY", "symbiogenesis/SnapdragonBonsaiRunner")
            .env("RUNNER_ARCH", "ARM64")
            .env("GITHUB_RUN_ID", "1")
            .env("RUNNER_NAME", "synthetic-completion-fixture")
            .current_dir(directory)
            .creation_flags(0x0800_0000)
            .stdin(Stdio::null())
            .output()?;
        let stdout = std::str::from_utf8(&output.stdout)?;
        assert!(
            output.status.success()
                && stdout.lines().any(|line| {
                    line.starts_with("test result: ok. 1 passed; 0 failed; 0 ignored;")
                }),
            "Fixture {name} must pass exactly one test.\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        return Ok(false);
    }
    Ok(true)
}

#[cfg(target_arch = "aarch64")]
#[test]
fn malformed_first_capture_prevents_the_next_batch_sample() -> Result<()> {
    if !synthetic_ci_child("malformed_first_capture_prevents_the_next_batch_sample")? {
        return Ok(());
    }
    for (name, arguments, expected) in [
        ("empty", json!(["stdout", " "]), "no captured response"),
        ("utf8", json!(["invalid-utf8"]), "valid UTF-8"),
        ("timing", json!(["stdout", "response"]), "decode timing"),
    ] {
        let (lane, mut request) = fixture(name)?;
        let first = lane.join("first");
        let second = lane.join("second");
        fs::create_dir(&first)?;
        fs::create_dir(&second)?;
        request["arguments"] = json!([]);
        request["ciOnly"] = json!(true);
        request["samples"] = json!([
            {"id": "first", "evidenceDirectory": first,
                "arguments": arguments},
            {"id": "second", "evidenceDirectory": second,
                "arguments": ["touch"]},
        ]);
        let failure = bonsai_tools::completion::run(request)
            .err()
            .ok_or("Malformed capture was accepted.")?;
        assert!(failure.contains(expected), "{failure}");
        assert!(!lane.join("next-started.txt").exists());
        assert!(!second.join("stdout.txt").exists());
        let receipt: Value = serde_json::from_slice(&fs::read(first.join("supervision.json"))?)?;
        assert_eq!(receipt["Status"], "failed");
        assert!(!first.join("capture.json").exists());
    }
    Ok(())
}

#[cfg(target_arch = "aarch64")]
#[test]
fn completed_capture_survives_failed_and_missing_batch_samples() -> Result<()> {
    if !synthetic_ci_child("completed_capture_survives_failed_and_missing_batch_samples")? {
        return Ok(());
    }
    let (lane, mut request) = fixture("capture-recovery")?;
    let text = "\u{feff}caf\u{e9} \u{1f331} [end of text]\r\n\n";
    let mut samples = Vec::new();
    for (id, arguments) in [
        ("first", json!(["capture", text])),
        ("failed", json!(["partial-failure"])),
        ("missing", json!(["touch"])),
    ] {
        let evidence = lane.join(id);
        fs::create_dir(&evidence)?;
        samples.push(json!({"id": id, "evidenceDirectory": evidence,
            "arguments": arguments}));
    }
    request["arguments"] = json!([]);
    request["ciOnly"] = json!(true);
    request["samples"] = json!(samples);
    let failure = bonsai_tools::completion::run(request)
        .err()
        .ok_or("Failed batch was accepted.")?;
    assert!(failure.contains("exit code 7"), "{failure}");
    let first = lane.join("first");
    assert_eq!(fs::read(first.join("stdout.txt"))?, text.as_bytes());
    let captured: Value = serde_json::from_slice(&fs::read(first.join("capture.json"))?)?;
    let supervision: Value = serde_json::from_slice(&fs::read(first.join("supervision.json"))?)?;
    let diagnostics: Value = serde_json::from_slice(&fs::read(first.join("diagnostics.json"))?)?;
    assert_eq!(supervision["Status"], "completed");
    assert_eq!(captured["SchemaVersion"], 1);
    assert_eq!(captured["Text"], text);
    assert_eq!(
        captured["Sha256"],
        "df83f021218f20b60f48cbb5306a794f327336012fd749567bd1a8094531a0c1"
    );
    assert_eq!(captured["Diagnostics"], diagnostics);
    assert_eq!(
        diagnostics["WallMilliseconds"],
        supervision["WallMilliseconds"]
    );
    assert_eq!(diagnostics["PromptTokens"], 15);
    assert_eq!(diagnostics["PromptMilliseconds"], 100.5);
    assert_eq!(diagnostics["DecodeTokensPerSecond"], 15.0);
    assert_eq!(diagnostics["EogMarkerObserved"], true);
    assert_eq!(diagnostics["GeneratedSampledTokens"], 4);
    assert_eq!(diagnostics["LogitsAvailable"], false);
    assert!(supervision.get("Text").is_none());
    let failed = lane.join("failed");
    let receipt: Value = serde_json::from_slice(&fs::read(failed.join("supervision.json"))?)?;
    assert_eq!(receipt["Status"], "failed");
    assert_eq!(fs::read(failed.join("stdout.txt"))?, b"partial-response");
    assert!(!failed.join("capture.json").exists());
    let batch: Value = serde_json::from_slice(&fs::read(lane.join("supervision.json"))?)?;
    assert_eq!(batch["Status"], "failed");
    assert_eq!(batch["Samples"].as_array().map(Vec::len), Some(2));
    assert_eq!(batch["Samples"][0]["Status"], "completed");
    assert!(batch["Samples"][0].get("Text").is_none());
    for file in ["supervision.json", "stdout.txt", "capture.json"] {
        assert!(!lane.join("missing").join(file).exists());
    }
    assert!(!lane.join("next-started.txt").exists());
    Ok(())
}

#[cfg(target_arch = "aarch64")]
#[test]
fn capture_write_failure_cannot_publish_a_completed_sample() -> Result<()> {
    if !synthetic_ci_child("capture_write_failure_cannot_publish_a_completed_sample")? {
        return Ok(());
    }
    let (lane, mut request) = fixture("capture-write")?;
    let diagnostics = lane.join("diagnostics.json");
    fs::write(&diagnostics, b"retained-evidence")?;
    request["arguments"] = json!(["capture", "response\n"]);
    request["ciOnly"] = json!(true);
    assert!(bonsai_tools::completion::run(request).is_err());
    assert!(lane.join("capture.json").exists());
    assert_eq!(fs::read(diagnostics)?, b"retained-evidence");
    let receipt: Value = serde_json::from_slice(&fs::read(lane.join("supervision.json"))?)?;
    assert_eq!(receipt["Status"], "failed");
    Ok(())
}

#[cfg(target_arch = "aarch64")]
#[test]
fn packaged_supervisor_retains_parent_death_timeout_and_exit_code() -> Result<()> {
    use std::time::{Duration, Instant};
    let _launch = super::CHILD_LAUNCH.read()?;
    let poll_pause = |spin_until: Instant| {
        if Instant::now() < spin_until {
            std::thread::yield_now();
        } else {
            std::thread::sleep(Duration::from_millis(1));
        }
    };
    std::thread::scope(|scope| {
        let handles: Vec<_> = ["ParentDeath", "Timeout", "ExitCode"]
            .into_iter()
            .map(|mode| {
                scope.spawn(move || -> std::result::Result<(), String> {
                    let (lane, mut request) = fixture(mode).map_err(|e| e.to_string())?;
                    let marker = lane.join("child.json");
                    request["arguments"] = json!(["supervision", marker, mode]);
                    request["timeoutSeconds"] = if mode == "ParentDeath" { 120 } else { 1 }.into();
                    let request_path = lane.join("request.json");
                    fs::write(
                        &request_path,
                        serde_json::to_vec(&request).map_err(|e| e.to_string())?,
                    )
                    .map_err(|e| e.to_string())?;
                    if mode == "ParentDeath" {
                        let mut caller =
                            Command::new(env!("CARGO_BIN_EXE_bonsai-completion-test-probe"))
                                .arg("completion-owner")
                                .arg(env!("CARGO_BIN_EXE_bonsai-tools"))
                                .arg(&request_path)
                                .stdin(Stdio::null())
                                .stdout(Stdio::null())
                                .stderr(Stdio::null())
                                .creation_flags(0x0800_0000)
                                .spawn()
                                .map_err(|e| e.to_string())?;
                        let observed = (|| -> std::result::Result<(), String> {
                            let spin_until = Instant::now() + Duration::from_millis(5);
                            let deadline = Instant::now() + Duration::from_secs(15);
                            let id = loop {
                                if let Ok(bytes) = fs::read(&marker)
                                    && let Ok(value) = serde_json::from_slice::<Value>(&bytes)
                                    && let Some(id) = value["ProcessId"]
                                        .as_u64()
                                        .and_then(|id| u32::try_from(id).ok())
                                {
                                    break id;
                                }
                                if Instant::now() >= deadline {
                                    return Err("Synthetic completion child did not start.".into());
                                }
                                poll_pause(spin_until);
                            };
                            let child = bonsai_windows_process::ParentProcess::open(
                                id,
                                bonsai_windows_process::process_creation_file_time(id)
                                    .map_err(|e| e.to_string())?,
                            )
                            .map_err(|e| e.to_string())?;
                            caller.kill().map_err(|e| e.to_string())?;
                            caller.wait().map_err(|e| e.to_string())?;
                            let spin_until = Instant::now() + Duration::from_millis(5);
                            let deadline = Instant::now() + Duration::from_secs(10);
                            while child.ensure_alive().is_ok() {
                                if Instant::now() >= deadline {
                                    return Err(
                                        "Caller death left a completion child running.".into()
                                    );
                                }
                                poll_pause(spin_until);
                            }
                            Ok(())
                        })();
                        if caller.try_wait().map_err(|e| e.to_string())?.is_none() {
                            caller.kill().map_err(|e| e.to_string())?;
                            caller.wait().map_err(|e| e.to_string())?;
                        }
                        observed?;
                    } else {
                        let result = Command::new(env!("CARGO_BIN_EXE_bonsai-tools"))
                            .arg("completion")
                            .arg("--request")
                            .arg(&request_path)
                            .creation_flags(0x0800_0000)
                            .output()
                            .map_err(|e| e.to_string())?;
                        assert!(!result.status.success());
                    }
                    let spin_until = Instant::now() + Duration::from_millis(5);
                    let deadline = Instant::now() + Duration::from_secs(10);
                    let receipt: Value = loop {
                        if let Ok(bytes) = fs::read(lane.join("supervision.json"))
                            && let Ok(receipt) = serde_json::from_slice(&bytes)
                        {
                            break receipt;
                        }
                        if Instant::now() >= deadline {
                            return Err("Missing completion failure receipt.".into());
                        }
                        poll_pause(spin_until);
                    };
                    assert_eq!(receipt["Status"], "failed");
                    assert_eq!(receipt["ModelProcessStarted"], true);
                    match mode {
                        "ParentDeath" => assert!(
                            receipt["Failure"]
                                .as_str()
                                .is_some_and(|s| s.contains("caller process exited"))
                        ),
                        "Timeout" => assert!(
                            receipt["Failure"]
                                .as_str()
                                .is_some_and(|s| s.contains("timeout"))
                        ),
                        _ => assert_eq!(receipt["ExitCode"], 7),
                    }
                    Ok(())
                })
            })
            .collect();
        for handle in handles {
            handle.join().map_err(|_| -> Box<dyn std::error::Error> {
                "Completion supervision thread panicked.".into()
            })??;
        }
        Ok(())
    })
}
