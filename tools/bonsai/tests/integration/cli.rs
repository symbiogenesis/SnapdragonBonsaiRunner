//! Packaged JSON command discovery and compatibility with legacy scoring limits.
#![forbid(unsafe_code)]

use std::fs;
use std::io::Write as _;
use std::process::{Command, Output, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};

#[test]
fn packaged_launcher_exposes_application_commands_only() -> Result<(), Box<dyn std::error::Error>> {
    let launcher = env!("CARGO_BIN_EXE_bonsai-launcher");
    let output = Command::new(launcher).arg("--version").output()?;
    assert!(output.status.success());
    assert!(output.stderr.is_empty());
    let version: Value = serde_json::from_slice(&output.stdout)?;
    assert_eq!(version["Name"], "bonsai-tools");
    assert_eq!(
        version["Commands"],
        json!([
            "chat",
            "installed-chat",
            "bundled-chat",
            "chat-launch",
            "chat-prepare",
            "chat-package",
            "chat-bundle",
            "app-update",
            "startup-diagnostics"
        ])
    );
    let rejected = Command::new(launcher).arg("ffn-plan").output()?;
    assert!(!rejected.status.success());
    assert!(rejected.stdout.is_empty());
    assert_eq!(
        String::from_utf8(rejected.stderr)?.trim(),
        "Unknown maintenance command."
    );
    Ok(())
}

#[cfg(windows)]
#[test]
fn packaged_bundle_command_validates_caller_before_intake() -> Result<(), Box<dyn std::error::Error>>
{
    let created = bonsai_windows_process::current_process_creation_time()?;
    let inspect = |creation| {
        Command::new(env!("CARGO_BIN_EXE_bonsai-launcher"))
            .args([
                "chat-bundle",
                "--json",
                &json!({
                    "operation": "inspect",
                    "executablePath": "relative.exe",
                    "parentProcessId": std::process::id(),
                    "parentCreationTimeFileTime": creation,
                })
                .to_string(),
            ])
            .output()
    };

    let mismatched = inspect(created + 1)?;
    assert!(!mismatched.status.success());
    assert!(mismatched.stdout.is_empty());
    assert!(
        String::from_utf8(mismatched.stderr)?
            .starts_with("Startup caller identity could not be verified:")
    );

    let matched = inspect(created)?;
    assert!(!matched.status.success());
    assert!(matched.stdout.is_empty());
    assert_eq!(
        String::from_utf8(matched.stderr)?.trim(),
        bonsai_artifacts::ArtifactError::Path.to_string()
    );
    Ok(())
}

#[test]
fn ffn_plan_dispatches_without_model_or_request_files() -> Result<(), Box<dyn std::error::Error>> {
    let output = Command::new(env!("CARGO_BIN_EXE_bonsai-tools"))
        .args([
            "ffn-plan",
            "--json",
            r#"{"schemaVersion":1,"weightRepresentation":"PQ2_0","sites":[{"layer":15,"omittedGroups":[0,8,16],"recoveryRank":16}]}"#,
        ])
        .output()?;
    assert!(output.status.success());
    assert_eq!(output.stderr, Vec::<u8>::new());
    let plan: Value = serde_json::from_slice(&output.stdout)?;
    assert_eq!(plan["status"], "geometry-only");
    assert_eq!(plan["selectedSiteCount"], 1);
    assert_eq!(
        plan["aggregate"]["netPackedMinusFactorPayloadBytes"],
        11_878_400
    );
    assert_eq!(plan["selectiveLoadingImplemented"], false);
    Ok(())
}

#[cfg(windows)]
#[test]
fn evidence_archive_roundtrips_through_packaged_cli() -> Result<(), Box<dyn std::error::Error>> {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let scratch =
        std::env::temp_dir().join(format!("Bonsai-EvidenceCli-{}-{nonce}", std::process::id()));
    fs::create_dir(&scratch)?;
    let result = (|| -> Result<(), Box<dyn std::error::Error>> {
        let source = scratch.join("source");
        let archive = scratch.join("archive");
        let restored = scratch.join("restored");
        let run = |command: &str, option: &str, argument: &std::ffi::OsStr| {
            Command::new(env!("CARGO_BIN_EXE_bonsai-tools"))
                .args([command, option])
                .arg(argument)
                .current_dir(&scratch)
                .output()
        };
        let run_json = |command: &str, request: &Value| {
            run(
                command,
                "--json",
                std::ffi::OsStr::new(&request.to_string()),
            )
        };
        let read_receipt = |output: Output| -> Result<Value, Box<dyn std::error::Error>> {
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(output.stderr.is_empty());
            Ok(serde_json::from_slice(&output.stdout)?)
        };
        let revision = "a".repeat(40);
        let plan = read_receipt(run_json(
            "runtime-promotion",
            &json!({
                "operation": "plan", "runnerRevision": revision
            }),
        )?)?;
        let no_go = b"{\"passed\":false}\r\n";
        let changed_report = b"{\"passed\":true }\r\n";
        let report_digest = const_hex::encode(Sha256::digest(no_go));
        let report_path = "receipts/no-go.json";
        let mut evidence = plan["evidenceTemplate"].clone();
        evidence["gates"] = json!([{
            "id": "runner-foundation", "status": "rejected", "note": "Synthetic no-go control.",
            "report": {"file": report_path, "sha256": report_digest},
            "execution": {"repository": "symbiogenesis/SnapdragonBonsaiRunner", "revision": revision,
                "gitRef": "refs/heads/main", "runId": "1", "runAttempt": 1, "architecture": "ARM64",
                "deviceModel": "synthetic", "selfHosted": false}
        }]);
        let mut evidence_bytes = b"\xef\xbb\xbf".to_vec();
        serde_json::to_writer(&mut evidence_bytes, &evidence)?;
        let evidence_digest = const_hex::encode(Sha256::digest(&evidence_bytes));
        let score = |directory: &std::path::Path| {
            run_json(
                "runtime-promotion",
                &json!({
                    "operation": "file-score", "runnerRevision": revision,
                    "evidencePath": directory.join("promotion.json"),
                    "evidenceSha256": evidence_digest
                }),
            )
        };
        fs::create_dir_all(source.join("receipts"))?;
        fs::write(source.join(report_path), no_go)?;
        fs::write(source.join("promotion.json"), &evidence_bytes)?;
        fs::write(source.join("unselected.log"), b"not required by the scorer")?;
        let original_score = read_receipt(score(&source)?)?;
        assert_eq!(original_score["status"], "rejected");
        assert_eq!(original_score["promotionReady"], false);
        assert_eq!(original_score["gateCounts"]["rejected"], 1);
        assert_eq!(
            original_score["evidenceManifest"]["sha256"],
            evidence_digest
        );

        let request_path = scratch.join("seal.json");
        for unc in ["//server/share/logs", r"/\server/share/logs"] {
            let unc_identity = run_json(
                "evidence-archive",
                &json!({
                    "operation": "select", "sourceDirectory": source,
                    "credentialFreeSelectionReviewed": true,
                    "identities": {"result": "no-go", "note": unc},
                    "paths": ["promotion.json", report_path]
                }),
            )?;
            assert!(!unc_identity.status.success());
            assert!(unc_identity.stdout.is_empty());
            let identity_err = String::from_utf8(unc_identity.stderr)?;
            assert!(identity_err.contains("path-free capture identities"));
            assert!(!identity_err.contains("server"));

            let unc_source = run_json(
                "evidence-archive",
                &json!({
                    "operation": "select", "sourceDirectory": unc,
                    "credentialFreeSelectionReviewed": true,
                    "identities": {"result": "no-go", "fixture": "runtime-promotion"},
                    "paths": ["promotion.json", report_path]
                }),
            )?;
            assert!(!unc_source.status.success());
            assert!(unc_source.stdout.is_empty());
            let source_err = String::from_utf8(unc_source.stderr)?;
            assert!(!source_err.is_empty());
            assert!(!source_err.contains("server"));
        }
        let selection = read_receipt(run_json(
            "evidence-archive",
            &json!({
                "operation": "select", "sourceDirectory": source,
                "credentialFreeSelectionReviewed": true,
                "identities": {"result": "no-go", "repositoryRevision": revision, "fixture": "runtime-promotion"},
                "paths": ["promotion.json", report_path]
            }),
        )?)?;
        assert_eq!(selection["kind"], "bonsai-qualification-evidence-selection");
        assert_eq!(selection["bytes"], evidence_bytes.len() + no_go.len());
        assert_eq!(
            selection["files"],
            json!([
                {"path": "promotion.json", "bytes": evidence_bytes.len(), "sha256": evidence_digest},
                {"path": report_path, "bytes": no_go.len(), "sha256": report_digest}
            ])
        );
        assert!(!selection.to_string().contains("Bonsai-EvidenceCli-"));
        assert!(!archive.exists());
        let seal_request = json!({
            "operation": "seal", "sourceDirectory": source, "outputDirectory": archive,
            "credentialFreeSelectionReviewed": selection["credentialFreeSelectionReviewed"],
            "identities": selection["identities"], "files": selection["files"]
        })
        .to_string();
        let ambiguous =
            seal_request.replace(r#""result":"no-go""#, r#""result":"go","result":"no-go""#);
        assert_ne!(ambiguous, seal_request);
        fs::write(&request_path, ambiguous)?;
        let rejected = run("evidence-archive", "--request", request_path.as_os_str())?;
        assert!(!rejected.status.success());
        assert!(rejected.stdout.is_empty());
        assert!(String::from_utf8(rejected.stderr)?.contains("Invalid JSON command request"));
        assert!(!archive.exists());

        fs::write(&request_path, seal_request)?;
        fs::write(source.join(report_path), changed_report)?;
        let rejected = run("evidence-archive", "--request", request_path.as_os_str())?;
        assert!(!rejected.status.success());
        assert!(rejected.stdout.is_empty());
        assert!(String::from_utf8(rejected.stderr)?.contains("SHA-256 differs"));
        assert!(!archive.exists());
        fs::write(source.join(report_path), no_go)?;
        let receipt = read_receipt(run(
            "evidence-archive",
            "--request",
            request_path.as_os_str(),
        )?)?;
        let manifest = fs::read(archive.join("evidence-manifest.json"))?;
        let digest = const_hex::encode(Sha256::digest(&manifest));
        assert_eq!(receipt["manifestSha256"], digest);
        assert_eq!(receipt["integrityVerified"], true);
        assert_eq!(receipt["qualificationGranted"], false);
        assert!(!receipt.to_string().contains("Bonsai-EvidenceCli-"));

        fs::rename(&source, scratch.join("original-capture-unavailable"))?;
        let restore = |directory: &std::path::Path, output: &std::path::Path| {
            run_json(
                "evidence-archive",
                &json!({"operation": "restore", "directory": directory,
                "manifestSha256": digest, "outputDirectory": output}),
            )
        };
        assert_eq!(read_receipt(restore(&archive, &restored)?)?, receipt);
        assert_eq!(fs::read(restored.join("promotion.json"))?, evidence_bytes);
        assert_eq!(fs::read(restored.join(report_path))?, no_go);
        assert_eq!(fs::read(restored.join("evidence-manifest.json"))?, manifest);
        assert_eq!(read_receipt(score(&restored)?)?, original_score);

        fs::write(restored.join("promotion.json"), &evidence_bytes[3..])?;
        let rejected_manifest = score(&restored)?;
        assert!(!rejected_manifest.status.success());
        assert!(rejected_manifest.stdout.is_empty());
        assert!(
            String::from_utf8(rejected_manifest.stderr)?.contains("independently retained SHA-256")
        );
        fs::write(restored.join("promotion.json"), &evidence_bytes)?;

        fs::write(restored.join(report_path), changed_report)?;
        let rejected_score = score(&restored)?;
        assert!(!rejected_score.status.success());
        assert!(rejected_score.stdout.is_empty());
        assert!(String::from_utf8(rejected_score.stderr)?.contains("its digest does not match"));
        let rejected_restore = scratch.join("rejected-restore");
        let rejected = restore(&restored, &rejected_restore)?;
        assert!(!rejected.status.success());
        assert!(rejected.stdout.is_empty());
        let restore_error = String::from_utf8(rejected.stderr)?;
        assert!(restore_error.contains("SHA-256 differs"));
        assert!(!restore_error.contains("Bonsai-EvidenceCli-"));
        assert!(!rejected_restore.exists());
        let verify = json!({"operation": "verify", "directory": archive, "manifestSha256": digest});
        assert_eq!(
            read_receipt(run_json("evidence-archive", &verify)?)?,
            receipt
        );
        Ok(())
    })();
    let cleanup = fs::remove_dir_all(scratch);
    result?;
    cleanup?;
    Ok(())
}

fn creative_review(input: &[u8]) -> Result<Output, Box<dyn std::error::Error>> {
    let mut child = Command::new(env!("CARGO_BIN_EXE_bonsai-tools"))
        .args(["creative-review", "--request", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    child
        .stdin
        .take()
        .ok_or("Missing command stdin.")?
        .write_all(input)?;
    Ok(child.wait_with_output()?)
}

#[test]
fn creative_review_scores_the_published_writing_prompts() -> Result<(), Box<dyn std::error::Error>>
{
    let guide = include_str!("../../../../docs/daily-use-review.md");
    for (label, task, minimum, maximum) in [
        ("Scene", "scene-v1", 120, 170),
        ("Continuity", "continuity-v1", 120, 170),
        ("Revision", "revision-v1", 90, 130),
        ("Practical ideation", "practical-ideation-v1", 120, 180),
    ] {
        let prefix = format!("| {label} | ");
        let prompt = guide
            .lines()
            .find_map(|line| line.strip_prefix(&prefix))
            .and_then(|row| row.split_once(" | "))
            .ok_or("Missing fixed creative prompt.")?
            .0;
        let prompt_hash = const_hex::encode(Sha256::digest(prompt.as_bytes()));
        for (baseline_count, candidate_count) in [(minimum - 1, minimum), (maximum + 1, maximum)] {
            let request = json!({
                "schemaVersion": 1, "task": task,
                "baseline": {"outcome": "complete", "answer": "a ".repeat(baseline_count), "promptSha256": prompt_hash},
                "candidate": {"outcome": "complete", "answer": "é\u{2003}".repeat(candidate_count), "promptSha256": prompt_hash}
            });
            let output = creative_review(&serde_json::to_vec(&request)?)?;
            assert!(output.status.success(), "{:?}", output.stderr);
            assert!(output.stderr.is_empty());
            let report: Value = serde_json::from_slice(&output.stdout)?;
            assert_eq!(report["objectivePolicy"]["promptSha256"], prompt_hash);
            assert_eq!(
                report["objectivePolicy"]["scorerSourceSha256"],
                const_hex::encode(Sha256::digest(include_bytes!(
                    "../../src/creative_review.rs"
                )))
            );
            assert_eq!(report["objectivePolicy"]["minimumWords"], minimum);
            assert_eq!(report["objectivePolicy"]["maximumWords"], maximum);
            assert!(report["objectivePolicy"]["fencedScheduleMinutes"].is_null());
            assert_eq!(report["candidate"]["promptSha256"], prompt_hash);
            assert!(report["candidate"]["schedule"].is_null());
            assert_eq!(report["candidate"]["wordCount"]["count"], candidate_count);
            assert_eq!(
                report["comparison"],
                json!({"wordCount": "fixed", "schedule": null})
            );
            assert_eq!(report["captureCounts"]["scored"], 2);
        }
    }
    Ok(())
}

#[test]
fn creative_review_dispatches_and_hashes_exact_final_answer_bytes()
-> Result<(), Box<dyn std::error::Error>> {
    let answer = "Prose alone gives no schedule.\r\n```schedule\r\n120 | Practiqué\r\n```\r\n";
    let answer_hash = const_hex::encode(Sha256::digest(answer.as_bytes()));
    let request = json!({
        "schemaVersion": 1,
        "task": "timed-skill-exchange-v1",
        "baseline": {"outcome": "complete", "answer": "Total: 120 minutes."},
        "candidate": {"outcome": "complete", "answer": answer, "expectedAnswerSha256": answer_hash},
    });
    let output = creative_review(&serde_json::to_vec(&request)?)?;
    assert!(output.status.success(), "{:?}", output.stderr);
    assert!(output.stderr.is_empty());
    let score: Value = serde_json::from_slice(&output.stdout)?;
    let prompt = include_str!("../../../../docs/daily-use-review.md")
        .lines()
        .filter_map(|line| line.strip_prefix("> "))
        .find(|line| line.starts_with("Design an inexpensive "))
        .ok_or("Missing fixed timed skill exchange prompt.")?;
    assert_eq!(
        score["objectivePolicy"]["promptSha256"],
        const_hex::encode(Sha256::digest(prompt.as_bytes()))
    );
    assert_eq!(score["objectivePolicy"]["fencedScheduleMinutes"], 120);
    assert!(score["candidate"]["promptSha256"].is_null());
    assert_eq!(score["baseline"]["schedule"]["status"], "invalid-format");
    assert_eq!(score["candidate"]["schedule"]["totalMinutes"], 120);
    assert_eq!(score["candidate"]["answerSha256"], answer_hash);
    assert_eq!(score["comparison"]["schedule"], "fixed");
    assert_eq!(
        score["captureCounts"],
        json!({"planned": 2, "completed": 2, "scored": 2, "missing": 0})
    );
    assert!(!String::from_utf8(output.stdout)?.contains("Practiqué"));

    for candidate in [
        json!({"outcome": "complete", "answer": answer.replace("\r\n", "\n"), "expectedAnswerSha256": answer_hash}),
        json!({"outcome": "truncated", "expectedAnswerSha256": answer_hash}),
    ] {
        let mut rejected = request.clone();
        rejected["candidate"] = candidate;
        let output = creative_review(&serde_json::to_vec(&rejected)?)?;
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        assert!(String::from_utf8(output.stderr)?.contains("expected SHA-256"));
    }
    Ok(())
}

#[test]
fn creative_review_preserves_denominators_for_unavailable_captures()
-> Result<(), Box<dyn std::error::Error>> {
    let partial = "```schedule\r\n120 | Practiqué\r\n```\r\n";
    for (baseline, candidate, counts) in [
        (
            json!({"outcome": "complete", "answer": partial}),
            json!({"outcome": "truncated", "answer": partial}),
            json!({"planned": 2, "completed": 1, "scored": 1, "missing": 0}),
        ),
        (
            json!({"outcome": "missing"}),
            json!({"outcome": "infrastructure-failure", "answer": partial}),
            json!({"planned": 2, "completed": 0, "scored": 0, "missing": 1}),
        ),
        (
            json!({"outcome": "reasoning-only"}),
            json!({"outcome": "interrupted", "answer": partial}),
            json!({"planned": 2, "completed": 0, "scored": 0, "missing": 0}),
        ),
        (
            json!({"outcome": "model-failure"}),
            json!({"outcome": "infrastructure-failure", "answer": partial}),
            json!({"planned": 2, "completed": 0, "scored": 0, "missing": 0}),
        ),
    ] {
        let request = json!({
            "schemaVersion": 1,
            "task": "timed-skill-exchange-v1",
            "baseline": baseline,
            "candidate": candidate,
        });
        let output = creative_review(&serde_json::to_vec(&request)?)?;
        assert!(output.status.success(), "{:?}", output.stderr);
        assert!(output.stderr.is_empty());
        let report: Value = serde_json::from_slice(&output.stdout)?;
        assert_eq!(report["captureCounts"], counts);
        assert_eq!(
            report["baseline"]["outcome"],
            request["baseline"]["outcome"]
        );
        assert_eq!(
            report["candidate"]["outcome"],
            request["candidate"]["outcome"]
        );
        if counts["completed"] == 0 {
            assert!(report["baseline"]["answerSha256"].is_null());
            assert!(report["baseline"]["wordCount"].is_null());
            assert!(report["baseline"]["schedule"].is_null());
        }
        assert_eq!(
            report["candidate"]["answerSha256"],
            const_hex::encode(Sha256::digest(partial.as_bytes())),
        );
        assert!(report["candidate"]["wordCount"].is_null());
        assert!(report["candidate"]["schedule"].is_null());
        assert_eq!(
            report["comparison"],
            json!({"wordCount": "not-comparable", "schedule": "not-comparable"}),
        );
        assert!(!String::from_utf8(output.stdout)?.contains("Practiqué"));
    }
    Ok(())
}

#[test]
fn creative_review_rejects_ambiguous_capture_records() -> Result<(), Box<dyn std::error::Error>> {
    for candidate in [
        r#"{"outcome":"complete","answer":"Private marker","promptSha256":"incorrect"}"#,
        r#"{"outcome":"infrastructure-failure","out\u0063ome":"complete","answer":"Private marker"}"#,
        r#"{"outcome":"complete","answer":"Private marker","answer":"other"}"#,
        r#"["complete","Private marker"]"#,
    ] {
        let input = format!(
            r#"{{"schemaVersion":1,"task":"timed-skill-exchange-v1","baseline":{{"outcome":"missing"}},"candidate":{candidate}}}"#
        );
        let output = creative_review(input.as_bytes())?;
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        let error = String::from_utf8(output.stderr)?;
        assert!(!error.is_empty());
        assert!(!error.contains("Private marker"));
    }
    Ok(())
}

#[test]
fn version_advertises_policy_commands_and_compiled_inference_without_request_files()
-> Result<(), Box<dyn std::error::Error>> {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let scratch = std::env::temp_dir().join(format!(
        "Bonsai-CommandDiscovery-{}-{nonce}",
        std::process::id()
    ));
    fs::create_dir(&scratch)?;
    let output = Command::new(env!("CARGO_BIN_EXE_bonsai-tools"))
        .arg("--version")
        .current_dir(&scratch)
        .output()?;
    fs::remove_dir(scratch)?;
    assert!(output.status.success());
    assert_eq!(output.stderr, Vec::<u8>::new());
    let version: Value = serde_json::from_slice(&output.stdout)?;
    assert_eq!(version["Name"], "bonsai-tools");
    assert_eq!(version["ProtocolVersion"], 5);
    assert_eq!(version["StartupProtocolVersion"], 1);
    assert_eq!(version["ChatLaunchProtocolVersion"], 1);
    assert_eq!(version["BootstrapProtocolVersion"], 1);
    let inference: Value =
        serde_json::from_str(include_str!("../../../../config/prism-inference.lock.json"))?;
    assert_eq!(
        version["CompiledInference"],
        json!({
            "Version": inference["version"], "Commit": inference["commit"],
            "Target": inference["target"], "ArchiveSha256": inference["asset"]["sha256"]
        })
    );
    let commands = version["Commands"]
        .as_array()
        .ok_or("Missing command capabilities")?;
    for name in [
        "server-policy",
        "cpu-check-report",
        "cpu-check",
        "server-plan",
        "host-cpu",
        "host-gpu",
        "host-opencl",
        "cpu-evaluation",
        "runtime-stage",
        "runtime-verify",
        "runtime-promotion",
        "weight-patch",
        "ffn-plan",
        "ffn-surrogate",
        "adapter-edit",
        "adapter-stack",
        "lora-diff-audit",
        "steering-extract",
        "weight-edit-eval",
        "speech-models",
        "inference-lock",
        "inference-capabilities",
        "speech-build",
        "speech-lora",
        "source-build",
        "chat-launch",
        "chat-prepare",
        "chat-package",
        "gguf",
        "ptq1-capture",
        "native-qualification",
        "creative-review",
        "ptq1-packing",
        "host-capabilities",
        "native-acceptance-budget",
        "startup-diagnostics",
        "hexagon-policy",
    ] {
        assert!(commands.iter().any(|command| command == name));
    }
    for name in ["prism-source", "prism-baseline"] {
        assert!(!commands.iter().any(|command| command == name));
    }
    Ok(())
}

#[test]
fn startup_rejects_invalid_caller_identity_before_build_work()
-> Result<(), Box<dyn std::error::Error>> {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let scratch = std::env::temp_dir().join(format!(
        "Bonsai-StartupIdentity-{}-{nonce}",
        std::process::id()
    ));
    fs::create_dir(&scratch)?;
    let cases: Vec<(String, &'static str, Value)> = [
        json!({"parentProcessId": 1}),
        json!({"parentProcessId": 0, "parentCreationTimeFileTime": 1}),
        json!({"parentProcessId": 1, "parentCreationTimeFileTime": "invalid"}),
    ]
    .into_iter()
    .enumerate()
    .flat_map(|(i, identity)| {
        ["source-build", "chat-launch", "chat-package"]
            .into_iter()
            .enumerate()
            .map(move |(j, command)| {
                let mut payload = identity.clone();
                if command == "chat-package" {
                    payload["operation"] = "launch".into();
                }
                (format!("request-{i}-{j}.json"), command, payload)
            })
    })
    .collect();
    std::thread::scope(|scope| -> Result<(), Box<dyn std::error::Error>> {
        let handles: Vec<_> = cases
            .into_iter()
            .map(|(file_name, command, payload)| {
                let scratch = &scratch;
                scope.spawn(move || -> Result<(), String> {
                    let request = scratch.join(file_name);
                    fs::write(
                        &request,
                        serde_json::to_vec(&payload).map_err(|e| e.to_string())?,
                    )
                    .map_err(|e| e.to_string())?;
                    let output = Command::new(env!("CARGO_BIN_EXE_bonsai-tools"))
                        .args([command, "--request"])
                        .arg(&request)
                        .current_dir(scratch)
                        .output()
                        .map_err(|e| e.to_string())?;
                    assert!(!output.status.success());
                    assert_eq!(output.stdout, Vec::<u8>::new());
                    assert!(
                        String::from_utf8_lossy(&output.stderr).contains("startup caller identity")
                    );
                    Ok(())
                })
            })
            .collect();
        for handle in handles {
            handle
                .join()
                .map_err(|_| "CLI identity thread panicked.")??;
        }
        Ok(())
    })?;
    fs::remove_dir_all(scratch)?;
    Ok(())
}

#[test]
fn large_legacy_in_memory_evidence_remains_accepted()
-> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let golden: Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/lora-qualification-v1.json"
    ))?;
    let mut evidence = golden["scenarios"][0]["evidence"].clone();
    let mut review = golden["scenarios"][0]["review"].clone();
    let text = "x".repeat(750_000);
    let digest = const_hex::encode(Sha256::digest(text.as_bytes()));
    for sample in evidence["samples"]
        .as_array_mut()
        .ok_or("Missing samples")?
    {
        sample["responseText"] = text.clone().into();
        sample["responseSha256"] = digest.clone().into();
    }
    for record in review["reviews"].as_array_mut().ok_or("Missing reviews")? {
        record["responseSha256"] = digest.clone().into();
    }
    for check in evidence["zeroScaleChecks"]
        .as_array_mut()
        .ok_or("Missing zero-scale checks")?
    {
        check["baselineResponseSha256"] = digest.clone().into();
        check["zeroScaleResponseSha256"] = digest.clone().into();
    }
    let bytes = serde_json::to_vec(&json!({
        "operation": "score", "evidence": evidence, "review": review
    }))?;
    assert!(bytes.len() > 16 * 1024 * 1024);
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let scratch =
        std::env::temp_dir().join(format!("Bonsai-LargeScore-{}-{nonce}", std::process::id()));
    fs::create_dir(&scratch)?;
    let request = scratch.join("request.json");
    fs::write(&request, bytes)?;
    let output = Command::new(env!("CARGO_BIN_EXE_bonsai-tools"))
        .args(["qualification", "--request"])
        .arg(&request)
        .current_dir(&scratch)
        .output()?;
    assert!(
        output.status.success(),
        "Packaged score failed: {}. Evidence: {}",
        String::from_utf8_lossy(&output.stderr),
        scratch.display()
    );
    let result: Value = serde_json::from_slice(&output.stdout)?;
    assert_eq!(result["Status"], "accepted");
    fs::remove_file(request)?;
    fs::remove_dir(scratch)?;
    Ok(())
}

#[test]
fn qualification_file_score_binds_original_evidence_and_review_bytes()
-> Result<(), Box<dyn std::error::Error>> {
    let golden: Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/lora-qualification-v1.json"
    ))?;
    let scenario = &golden["scenarios"][0];
    let mut evidence = b"\xef\xbb\xbf".to_vec();
    serde_json::to_writer(&mut evidence, &scenario["evidence"])?;
    let mut review = serde_json::to_vec(&scenario["review"])?;
    review.extend_from_slice(b"\r\n");
    let evidence_digest = const_hex::encode(Sha256::digest(&evidence));
    let review_digest = const_hex::encode(Sha256::digest(&review));
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let scratch = std::env::temp_dir().join(format!(
        "Bonsai-QualificationReplay-{}-{nonce}",
        std::process::id()
    ));
    fs::create_dir(&scratch)?;
    let result = (|| -> Result<(), Box<dyn std::error::Error>> {
        let evidence_path = scratch.join("evidence.json");
        let review_path = scratch.join("review.json");
        fs::write(&evidence_path, &evidence)?;
        fs::write(&review_path, &review)?;
        let request = json!({
            "operation": "file-score", "evidencePath": evidence_path, "reviewPath": review_path,
            "evidenceSha256": evidence_digest, "reviewSha256": review_digest
        });
        let run = |request: &str| {
            Command::new(env!("CARGO_BIN_EXE_bonsai-tools"))
                .args(["qualification", "--json", request])
                .current_dir(&scratch)
                .output()
        };
        let output = run(&request.to_string())?;
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(output.stderr.is_empty());
        let mut score: Value = serde_json::from_slice(&output.stdout)?;
        let fields = score
            .as_object_mut()
            .ok_or("Expected a file score object.")?;
        assert_eq!(
            fields.remove("EvidenceFile"),
            Some(json!({
                "bytes": evidence.len(), "sha256": evidence_digest, "pinVerified": true
            }))
        );
        assert_eq!(
            fields.remove("ReviewFile"),
            Some(json!({
                "bytes": review.len(), "sha256": review_digest, "pinVerified": true
            }))
        );
        assert_eq!(score, scenario["expected"]);

        for (path, original, changed) in [
            (&evidence_path, evidence.as_slice(), &evidence[3..]),
            (&review_path, review.as_slice(), &review[..review.len() - 2]),
        ] {
            fs::write(path, changed)?;
            let rejected = run(&request.to_string())?;
            assert!(!rejected.status.success());
            assert!(rejected.stdout.is_empty());
            assert!(String::from_utf8(rejected.stderr)?.contains("independently retained SHA-256"));
            fs::write(path, original)?;
        }

        for (path, pin, original) in [
            (&evidence_path, "evidenceSha256", evidence.as_slice()),
            (&review_path, "reviewSha256", review.as_slice()),
        ] {
            let object_start = original
                .iter()
                .position(|&byte| byte == b'{')
                .ok_or("Expected an object in the retained fixture.")?;
            let (prefix, suffix) = original.split_at(object_start + 1);
            let mut ambiguous = prefix.to_vec();
            ambiguous.extend_from_slice(br#""contract\u0053ha256":"conflicting","#);
            ambiguous.extend_from_slice(suffix);
            fs::write(path, &ambiguous)?;
            let mut matching_request = request.clone();
            matching_request[pin] = json!(const_hex::encode(Sha256::digest(&ambiguous)));
            let rejected = run(&matching_request.to_string())?;
            assert!(!rejected.status.success());
            assert!(rejected.stdout.is_empty());
            assert!(String::from_utf8(rejected.stderr)?.contains("Invalid JSON command request"));
            fs::write(path, original)?;
        }

        let ambiguous = format!(
            r#"{{"evidenceSha256":"other",{}"#,
            &request.to_string()[1..]
        );
        let rejected = run(&ambiguous)?;
        assert!(!rejected.status.success());
        assert!(rejected.stdout.is_empty());
        assert!(String::from_utf8(rejected.stderr)?.contains("Invalid JSON command request"));
        Ok(())
    })();
    let cleanup = fs::remove_dir_all(scratch);
    result?;
    cleanup?;
    Ok(())
}

#[test]
fn inline_and_stdin_json_preserve_native_promotion_roundtrip()
-> Result<(), Box<dyn std::error::Error>> {
    let payload = json!({"operation": "plan", "runnerRevision": "a".repeat(40),
        "nativeRowWorkers": 4, "weightRepresentation": "current-repacked-PTQ1_0"});
    let text = serde_json::to_string(&payload)?;
    let output = Command::new(env!("CARGO_BIN_EXE_bonsai-tools"))
        .args(["runtime-promotion", "--json", &text])
        .output()?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let plan: Value = serde_json::from_slice(&output.stdout)?;
    assert_eq!(plan["policy"]["identities"]["nativeRowWorkers"], 4);
    assert_eq!(plan["policy"]["identities"]["adapterScale"], 1.3);
    let mut child = Command::new(env!("CARGO_BIN_EXE_bonsai-tools"))
        .args(["runtime-promotion", "--request", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    child
        .stdin
        .take()
        .ok_or("Missing command stdin.")?
        .write_all(text.as_bytes())?;
    let streamed = child.wait_with_output()?;
    assert!(streamed.status.success());
    assert_eq!(serde_json::from_slice::<Value>(&streamed.stdout)?, plan);
    let lane = std::env::temp_dir().join(format!(
        "Bonsai-NativePromotion-{}-{}",
        std::process::id(),
        SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
    ));
    fs::create_dir(&lane)?;
    let evidence = lane.join("evidence.json");
    let bytes = serde_json::to_vec(&plan["evidenceTemplate"])?;
    fs::write(&evidence, &bytes)?;
    let mut score_request = payload;
    score_request["operation"] = "file-score".into();
    score_request["evidencePath"] = serde_json::to_value(&evidence)?;
    let result = Command::new(env!("CARGO_BIN_EXE_bonsai-tools"))
        .args([
            "runtime-promotion",
            "--json",
            &serde_json::to_string(&score_request)?,
        ])
        .current_dir(&lane)
        .output()?;
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let score: Value = serde_json::from_slice(&result.stdout)?;
    assert_eq!(score["promotionReady"], false);
    assert_eq!(score["status"], "pending");
    assert_eq!(score["policySha256"], plan["policySha256"]);
    assert_eq!(score["identities"], plan["policy"]["identities"]);
    assert_eq!(score["evidenceManifest"]["bytes"], bytes.len());
    let gates = score["gates"].as_array().ok_or("Missing gates.")?;
    let requirements = plan["policy"]["requiredGates"]
        .as_array()
        .ok_or("Missing requirements.")?;
    assert_eq!(gates.len(), requirements.len());
    for (gate, requirement) in gates.iter().zip(requirements) {
        assert_eq!(gate["status"], "pending");
        for field in [
            "id",
            "repository",
            "requirement",
            "snapdragonRequired",
            "humanReviewRequired",
        ] {
            assert_eq!(gate[field], requirement[field]);
        }
        assert!(gate["reviewerId"].is_null());
        assert_eq!(gate["humanReviewed"], false);
    }
    fs::remove_file(evidence)?;
    fs::remove_dir(lane)?;
    for invalid in ["[]", "null", "{} trailing"] {
        let result = Command::new(env!("CARGO_BIN_EXE_bonsai-tools"))
            .args(["runtime-promotion", "--json", invalid])
            .output()?;
        assert!(!result.status.success());
        assert_eq!(result.stdout, Vec::<u8>::new());
    }
    Ok(())
}

#[test]
fn lora_diff_audit_plan_dispatches_without_network() -> Result<(), Box<dyn std::error::Error>> {
    let output = Command::new(env!("CARGO_BIN_EXE_bonsai-tools"))
        .args([
            "lora-diff-audit",
            "--json",
            r#"{"schemaVersion":1,"operation":"plan","source":{"kind":"pinned-daisyrose"}}"#,
        ])
        .output()?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(output.stderr, Vec::<u8>::new());
    let plan: Value = serde_json::from_slice(&output.stdout)?;
    assert_eq!(plan["status"], "planned-no-io");
    assert_eq!(plan["selectedTensorCount"], 50);
    assert_eq!(
        plan["source"]["candidate"]["revision"],
        "64a4ec665091bb0c1931babce4e97e686eef3c5c"
    );
    assert_eq!(
        plan["source"]["base"]["revision"],
        "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
    );

    let npu_output = Command::new(env!("CARGO_BIN_EXE_bonsai-tools"))
        .args([
            "lora-diff-audit",
            "--json",
            r#"{"schemaVersion":1,"operation":"plan","source":{"kind":"pinned-daisyrose"},"scope":{"layers":[0,3,31,63],"targetEnvelope":"npu-friendly"}}"#,
        ])
        .output()?;
    assert!(
        npu_output.status.success(),
        "{}",
        String::from_utf8_lossy(&npu_output.stderr)
    );
    let npu_plan: Value = serde_json::from_slice(&npu_output.stdout)?;
    assert_eq!(npu_plan["scope"]["targetEnvelope"], "npu-friendly");
    assert_eq!(npu_plan["selectedTensorCount"], 16);
    assert_eq!(npu_plan["estimatedBf16BytesPair"], 2_684_354_560_u64);
    Ok(())
}

#[test]
fn lora_diff_audit_dr_g2_plan_dispatches_without_network() -> Result<(), Box<dyn std::error::Error>>
{
    let output = Command::new(env!("CARGO_BIN_EXE_bonsai-tools"))
        .args([
            "lora-diff-audit",
            "--json",
            r#"{"schemaVersion":1,"operation":"dr-g2-plan"}"#,
        ])
        .output()?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(output.stderr, Vec::<u8>::new());
    let plan: Value = serde_json::from_slice(&output.stdout)?;
    assert_eq!(plan["status"], "planned-no-io");
    assert_eq!(plan["operation"], "dr-g2-plan");
    let contract_sha = plan["contractSha256"]
        .as_str()
        .ok_or("Missing contractSha256.")?;
    assert_eq!(contract_sha.len(), 64);
    assert!(
        contract_sha
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    );
    Ok(())
}

#[test]
fn lora_diff_audit_merge_and_edit_dispatch_cleanly_without_network()
-> Result<(), Box<dyn std::error::Error>> {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let scratch = std::env::temp_dir().join(format!(
        "Bonsai-MergeEditCli-{}-{nonce}",
        std::process::id()
    ));
    fs::create_dir(&scratch)?;
    let c0 = scratch.join("chunk0.gguf");
    let c1 = scratch.join("chunk1.gguf");
    let merged = scratch.join("merged.gguf");
    let edited = scratch.join("edited.gguf");

    std::thread::scope(|scope| -> Result<(), Box<dyn std::error::Error>> {
        let handles: Vec<_> = [(3_u32, 4_usize, &c0), (7_u32, 6_usize, &c1)]
            .into_iter()
            .map(|(layer, rank, path)| {
                scope.spawn(move || -> Result<(), String> {
                    let req = json!({
                        "schemaVersion": 1,
                        "operation": "generate-test-adapter",
                        "scope": {
                            "layers": [layer],
                            "targetEnvelope": "npu-friendly",
                            "exportDtype": "f16",
                            "maxRank": rank
                        },
                        "outputPath": path
                    });
                    let out = Command::new(env!("CARGO_BIN_EXE_bonsai-tools"))
                        .args(["lora-diff-audit", "--json", &req.to_string()])
                        .output()
                        .map_err(|e| e.to_string())?;
                    assert!(
                        out.status.success(),
                        "{}",
                        String::from_utf8_lossy(&out.stderr)
                    );
                    Ok(())
                })
            })
            .collect();
        for handle in handles {
            handle
                .join()
                .map_err(|_| "Adapter generation thread panicked.")??;
        }
        Ok(())
    })?;

    let merge_req = json!({
        "schemaVersion": 1,
        "operation": "merge-adapters",
        "inputPaths": [&c0, &c1],
        "outputPath": &merged
    });
    let merge_out = Command::new(env!("CARGO_BIN_EXE_bonsai-tools"))
        .args(["lora-diff-audit", "--json", &merge_req.to_string()])
        .output()?;
    assert!(
        merge_out.status.success(),
        "{}",
        String::from_utf8_lossy(&merge_out.stderr)
    );
    assert_eq!(merge_out.stderr, Vec::<u8>::new());
    let merge_json: Value = serde_json::from_slice(&merge_out.stdout)?;
    assert_eq!(merge_json["published"], true);
    assert_eq!(merge_json["pairCount"], 10);
    assert_eq!(merge_json["maxRank"], 6);
    assert_eq!(merge_json["alpha"], 6.0);

    let edit_req = json!({
        "schemaVersion": 1,
        "operation": "edit-adapter",
        "adapterPath": &merged,
        "outputPath": &edited,
        "editConfig": { "targetMaxRank": 3 }
    });
    let edit_out = Command::new(env!("CARGO_BIN_EXE_bonsai-tools"))
        .args(["lora-diff-audit", "--json", &edit_req.to_string()])
        .output()?;
    assert!(
        edit_out.status.success(),
        "{}",
        String::from_utf8_lossy(&edit_out.stderr)
    );
    assert_eq!(edit_out.stderr, Vec::<u8>::new());
    let edit_json: Value = serde_json::from_slice(&edit_out.stdout)?;
    assert_eq!(edit_json["published"], true);
    assert_eq!(edit_json["pairCount"], 10);
    assert_eq!(edit_json["maxRank"], 3);
    assert_eq!(edit_json["alpha"], 3.0);

    fs::remove_file(c0)?;
    fs::remove_file(c1)?;
    fs::remove_file(merged)?;
    fs::remove_file(edited)?;
    fs::remove_dir(scratch)?;
    Ok(())
}

#[test]
fn steering_extract_cli_roundtrips_and_rejects_duplicate_json_keys()
-> Result<(), Box<dyn std::error::Error>> {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let scratch =
        std::env::temp_dir().join(format!("Bonsai-SteeringCli-{}-{nonce}", std::process::id()));
    fs::create_dir(&scratch)?;
    let result = (|| -> Result<(), Box<dyn std::error::Error>> {
        let out_v2 = scratch.join("cli-bundle.sb2str02");
        let extract_req = json!({
            "operation": "extract",
            "rank": 2,
            "biproject": true,
            "inlineLayers": [{
                "layerIndex": 24,
                "positiveVectors": [
                    [1.0, 4.0, 2.0, 0.0],
                    [1.0, 4.0, -2.0, 0.0],
                    [1.0, 5.0, 1.0, 0.0]
                ],
                "negativeVectors": [
                    [2.0, 0.0, 0.0, 0.0],
                    [2.0, 0.0, 0.0, 0.0]
                ]
            }],
            "outputPath": &out_v2
        });
        let extract_out = Command::new(env!("CARGO_BIN_EXE_bonsai-tools"))
            .args(["steering-extract", "--json", &extract_req.to_string()])
            .output()?;
        assert!(
            extract_out.status.success(),
            "{}",
            String::from_utf8_lossy(&extract_out.stderr)
        );
        assert!(extract_out.stderr.is_empty());
        let receipt: Value = serde_json::from_slice(&extract_out.stdout)?;
        assert_eq!(receipt["format"], "SB2STR02");
        assert_eq!(receipt["rank"], 2);

        let inspect_req = json!({
            "operation": "inspect",
            "path": &out_v2,
            "expectedSha256": receipt["sha256"]
        });
        let inspect_out = Command::new(env!("CARGO_BIN_EXE_bonsai-tools"))
            .args(["steering-extract", "--json", &inspect_req.to_string()])
            .output()?;
        assert!(inspect_out.status.success());
        let summary: Value = serde_json::from_slice(&inspect_out.stdout)?;
        assert_eq!(summary["format"], "SB2STR02");
        assert_eq!(summary["entryCount"], 1);

        let dup = r#"{"operation":"plan","budgetSeconds":240,"budget\u0053econds":240,"freeMemoryGiB":24.0,"powerBefore":{"acStatus":"connected"},"powerAfter":{"acStatus":"connected"}}"#;
        let dup_out = Command::new(env!("CARGO_BIN_EXE_bonsai-tools"))
            .args(["steering-extract", "--json", dup])
            .output()?;
        assert!(!dup_out.status.success());
        assert!(dup_out.stdout.is_empty());
        assert!(String::from_utf8(dup_out.stderr)?.contains("Invalid JSON command request"));
        Ok(())
    })();
    let cleanup = fs::remove_dir_all(&scratch);
    result?;
    cleanup?;
    Ok(())
}

#[test]
fn adapter_stack_cli_roundtrips_audit_orthogonalize_and_plan()
-> Result<(), Box<dyn std::error::Error>> {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let scratch = std::env::temp_dir().join(format!(
        "Bonsai-AdapterStackCli-{}-{nonce}",
        std::process::id()
    ));
    fs::create_dir(&scratch)?;
    let result = (|| -> Result<(), Box<dyn std::error::Error>> {
        let data_dir = scratch.join("data");
        fs::create_dir(&data_dir)?;
        let a_path = scratch.join("a.gguf");
        let b_path = scratch.join("b.gguf");
        let ortho_path = scratch.join("b-ortho.gguf");

        let make_req = |out_path: &std::path::Path, layer: u32, rank: usize| {
            json!({
                "schemaVersion": 1,
                "operation": "generate-test-adapter",
                "scope": {
                    "layers": [layer],
                    "targetEnvelope": "npu-friendly",
                    "exportDtype": "f16",
                    "maxRank": rank
                },
                "outputPath": out_path
            })
        };
        for (p, rank) in [(&a_path, 2_usize), (&b_path, 2_usize)] {
            let gen_out = Command::new(env!("CARGO_BIN_EXE_bonsai-tools"))
                .args([
                    "lora-diff-audit",
                    "--json",
                    &make_req(p, 3, rank).to_string(),
                ])
                .output()?;
            assert!(
                gen_out.status.success(),
                "{}",
                String::from_utf8_lossy(&gen_out.stderr)
            );
        }

        let audit_out = Command::new(env!("CARGO_BIN_EXE_bonsai-tools"))
            .args([
                "adapter-stack",
                "audit",
                "--adapter",
                &a_path.display().to_string(),
                "--adapter",
                &b_path.display().to_string(),
                "--json",
            ])
            .output()?;
        assert!(
            audit_out.status.success(),
            "{}",
            String::from_utf8_lossy(&audit_out.stderr)
        );
        let audit_json: Value = serde_json::from_slice(&audit_out.stdout)?;
        assert_eq!(audit_json["adapterCount"], 2);
        assert_eq!(audit_json["allNpuFriendly"], true);

        let ortho_out = Command::new(env!("CARGO_BIN_EXE_bonsai-tools"))
            .args([
                "adapter-stack",
                "orthogonalize",
                "--primary",
                &a_path.display().to_string(),
                "--secondary",
                &b_path.display().to_string(),
                "--output",
                &ortho_path.display().to_string(),
                "--strength",
                "1.0",
            ])
            .output()?;
        assert!(
            ortho_out.status.success(),
            "{}",
            String::from_utf8_lossy(&ortho_out.stderr)
        );
        let ortho_json: Value = serde_json::from_slice(&ortho_out.stdout)?;
        assert_eq!(ortho_json["published"], true);
        assert!(
            ortho_json["meanPostFrobeniusOverlap"]
                .as_f64()
                .unwrap_or(1.0)
                < 1e-2
        );

        let plan_out = Command::new(env!("CARGO_BIN_EXE_bonsai-tools"))
            .args([
                "adapter-stack",
                "plan",
                "--data",
                &data_dir.display().to_string(),
                "--primary",
                &a_path.display().to_string(),
                "--extra",
                &ortho_path.display().to_string(),
                "--json",
            ])
            .output()?;
        assert!(
            plan_out.status.success(),
            "{}",
            String::from_utf8_lossy(&plan_out.stderr)
        );
        let plan_json: Value = serde_json::from_slice(&plan_out.stdout)?;
        let flags = plan_json["recommendedLauncherFlags"]
            .as_array()
            .ok_or("Missing recommendedLauncherFlags")?;
        assert_eq!(plan_json["launcherAdapterStackEligible"], cfg!(windows));
        assert_eq!(flags.iter().any(|f| f == "--daisyrose-lora"), cfg!(windows));
        assert_eq!(flags.iter().any(|f| f == "--extra-lora"), cfg!(windows));
        Ok(())
    })();
    let cleanup = fs::remove_dir_all(&scratch);
    result?;
    cleanup?;
    Ok(())
}
