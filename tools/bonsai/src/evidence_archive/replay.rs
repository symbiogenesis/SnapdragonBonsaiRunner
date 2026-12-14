//! Offline historical scorer replay from sealed evidence-archive manifests.

use std::{
    collections::BTreeMap,
    ffi::{OsStr, OsString},
    io::Seek as _,
    path::{Path, PathBuf},
    time::Duration,
};

use bonsai_artifacts::VerifiedFile;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::{
    fs_guard::TempDirGuard,
    identity::is_lower_hex,
    pe_format::{PeProbeError, read_pe_machine},
    startup_process::ProcessOutput,
};

const DEFAULT_TIMEOUT_SECONDS: u64 = 60;
const MAX_TIMEOUT_SECONDS: u64 = 300;
const MAX_REQUEST_BYTES: usize = 16 * 1024 * 1024;
const MAX_TEMPLATE_DEPTH: usize = 32;
const RESTORED_DIR_PLACEHOLDER: &str = "{{restoredDir}}";

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub(super) enum Consumer {
    QualificationFileScore,
    QualificationScreenFileScore,
    RuntimePromotionFileScore,
    CpuEvaluationBundleEvaluate,
}

impl Consumer {
    const fn subcommand(self) -> &'static str {
        match self {
            Self::QualificationFileScore | Self::QualificationScreenFileScore => "qualification",
            Self::RuntimePromotionFileScore => "runtime-promotion",
            Self::CpuEvaluationBundleEvaluate => "cpu-evaluation",
        }
    }

    const fn operation(self) -> &'static str {
        match self {
            Self::QualificationFileScore => "file-score",
            Self::QualificationScreenFileScore => "screen-file-score",
            Self::RuntimePromotionFileScore => "file-score",
            Self::CpuEvaluationBundleEvaluate => "bundle-evaluate",
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct OfflineReplayRequest {
    directory: PathBuf,
    manifest_sha256: String,
    consumer: Consumer,
    evaluator_path: PathBuf,
    expected_evaluator_bytes: u64,
    expected_evaluator_sha256: String,
    request_template: Value,
    expected_verdict: Value,
    mutated_input_path: Option<String>,
    timeout_seconds: Option<u64>,
}

fn is_path_key(key: &str) -> bool {
    matches!(
        key,
        "path" | "paths" | "file" | "files" | "dir" | "directory"
    ) || key.ends_with("Path")
        || key.ends_with("Paths")
        || key.ends_with("File")
        || key.ends_with("Files")
        || key.ends_with("Dir")
        || key.ends_with("Directory")
}

fn normalize_template_relative(raw: &str, allow_backslashes: bool) -> crate::Result<String> {
    if raw.is_empty()
        || raw.contains(['%', '\0', ':'])
        || raw.starts_with(['/', '\\'])
        || (!allow_backslashes && raw.contains('\\'))
    {
        return Err("Offline replay requestTemplate contains an unsafe archive path.".into());
    }
    let normalized = if allow_backslashes {
        if raw.contains("\\\\") || raw.contains("\\/") || raw.contains("/\\") {
            return Err("Offline replay requestTemplate contains an unsafe archive path.".into());
        }
        raw.replace('\\', "/")
    } else {
        raw.to_owned()
    };
    if !super::safe_name(&normalized) {
        return Err("Offline replay requestTemplate contains an unsafe archive path.".into());
    }
    Ok(normalized)
}

fn join_relative(restored_dir: &Path, normalized_rel: &str) -> crate::Result<PathBuf> {
    let mut resolved = restored_dir.to_path_buf();
    for segment in normalized_rel.split('/') {
        resolved.push(segment);
    }
    if !resolved.starts_with(restored_dir) {
        return Err("Offline replay path escaped the restored archive directory.".into());
    }
    super::external(&resolved)?;
    Ok(resolved)
}

fn resolve_template_string(
    raw: &str,
    in_path_field: bool,
    restored_dir: Option<&Path>,
) -> crate::Result<String> {
    if let Some(rest) = raw.strip_prefix(RESTORED_DIR_PLACEHOLDER) {
        if rest.contains(RESTORED_DIR_PLACEHOLDER) || rest.contains("{{") || rest.contains("}}") {
            return Err("Offline replay requestTemplate contains an invalid placeholder.".into());
        }
        if rest.is_empty() {
            return Ok(match restored_dir {
                Some(dir) => dir.to_string_lossy().into_owned(),
                None => raw.to_owned(),
            });
        }
        let Some(suffix) = rest.strip_prefix('/').or_else(|| rest.strip_prefix('\\')) else {
            return Err(
                "Offline replay requestTemplate placeholder must be followed by a path separator."
                    .into(),
            );
        };
        let normalized = normalize_template_relative(suffix, true)?;
        return Ok(match restored_dir {
            Some(dir) => join_relative(dir, &normalized)?
                .to_string_lossy()
                .into_owned(),
            None => raw.to_owned(),
        });
    }
    if raw.contains("{{") || raw.contains("}}") {
        return Err("Offline replay requestTemplate contains an unsupported placeholder.".into());
    }
    if in_path_field {
        let normalized = normalize_template_relative(raw, false)?;
        return Ok(match restored_dir {
            Some(dir) => join_relative(dir, &normalized)?
                .to_string_lossy()
                .into_owned(),
            None => raw.to_owned(),
        });
    }
    Ok(raw.to_owned())
}

fn walk_request_value(
    value: &Value,
    in_path_field: bool,
    depth: usize,
    restored_dir: Option<&Path>,
) -> crate::Result<Value> {
    if depth > MAX_TEMPLATE_DEPTH {
        return Err("Offline replay requestTemplate exceeds maximum JSON nesting depth.".into());
    }
    match value {
        Value::Null | Value::Bool(_) | Value::Number(_) => Ok(value.clone()),
        Value::String(text) => Ok(Value::String(resolve_template_string(
            text,
            in_path_field,
            restored_dir,
        )?)),
        Value::Array(items) => {
            let mut resolved = Vec::with_capacity(items.len());
            for item in items {
                resolved.push(walk_request_value(
                    item,
                    in_path_field,
                    depth + 1,
                    restored_dir,
                )?);
            }
            Ok(Value::Array(resolved))
        }
        Value::Object(map) => {
            let mut resolved = Map::new();
            for (key, item) in map {
                if key.contains("{{") || key.contains("}}") {
                    return Err(
                        "Offline replay requestTemplate keys must not contain placeholders.".into(),
                    );
                }
                resolved.insert(
                    key.clone(),
                    walk_request_value(item, is_path_key(key), depth + 1, restored_dir)?,
                );
            }
            Ok(Value::Object(resolved))
        }
    }
}

fn validate_request_template(template: &Value, consumer: Consumer) -> crate::Result<()> {
    let map = template
        .as_object()
        .ok_or("Offline replay requestTemplate must be a JSON object.")?;
    if super::contains_local_path(template) {
        return Err("Offline replay requestTemplate must not contain local paths.".into());
    }
    if let Some(op) = map.get("operation")
        && op.as_str() != Some(consumer.operation())
    {
        return Err(
            "Offline replay requestTemplate operation does not match the selected consumer.".into(),
        );
    }
    let _ = walk_request_value(template, false, 0, None)?;
    Ok(())
}

fn resolve_request_template(
    template: &Value,
    consumer: Consumer,
    restored_dir: &Path,
) -> crate::Result<Value> {
    let mut resolved = walk_request_value(template, false, 0, Some(restored_dir))?;
    let object = resolved
        .as_object_mut()
        .ok_or("Offline replay requestTemplate must be a JSON object.")?;
    if let Some(op) = object.get("operation") {
        if op.as_str() != Some(consumer.operation()) {
            return Err(
                "Offline replay requestTemplate operation does not match the selected consumer."
                    .into(),
            );
        }
    } else {
        object.insert(
            "operation".into(),
            Value::String(consumer.operation().into()),
        );
    }
    Ok(resolved)
}

fn validate_expected_verdict(expected: &Value) -> crate::Result<&Map<String, Value>> {
    let map = expected
        .as_object()
        .filter(|map| !map.is_empty())
        .ok_or("Offline replay expectedVerdict must be a non-empty JSON object.")?;
    if super::contains_local_path(expected) {
        return Err("Offline replay expectedVerdict must not contain local paths.".into());
    }
    Ok(map)
}

fn verify_evaluator(
    path: &Path,
    expected_bytes: u64,
    expected_sha256: &str,
) -> crate::Result<VerifiedFile> {
    super::external(path)?;
    let verified =
        VerifiedFile::verify(path, expected_bytes, expected_sha256).map_err(super::safe_error)?;
    let mut file = verified.file().ok_or("Missing verified evaluator file.")?;
    file.rewind().map_err(super::safe_error)?;
    let machine = read_pe_machine(&mut file, expected_bytes).map_err(|error| match error {
        PeProbeError::DosRead(io) | PeProbeError::Io(io) => super::safe_error(io),
        PeProbeError::DosSignature | PeProbeError::Offset => {
            "Retained evaluator executable has an invalid DOS or PE header.".to_owned()
        }
        PeProbeError::PeSignature => {
            "Retained evaluator executable has an invalid PE signature.".to_owned()
        }
    })?;
    if machine == 0 {
        return Err("Retained evaluator executable is missing a PE machine architecture.".into());
    }
    Ok(verified)
}

fn invoke_evaluator(
    executor: &mut impl FnMut(
        &OsStr,
        &[OsString],
        &Path,
        &BTreeMap<String, String>,
        Duration,
        &Path,
    ) -> crate::Result<ProcessOutput>,
    evaluator_path: &Path,
    consumer: Consumer,
    resolved_request: &Value,
    staging_dir: &Path,
    restored_dir: &Path,
    timeout: Duration,
) -> crate::Result<ProcessOutput> {
    let request_bytes = serde_json::to_vec(resolved_request).map_err(super::safe_error)?;
    if request_bytes.len() > MAX_REQUEST_BYTES {
        return Err("Offline replay request exceeds its byte bound.".into());
    }
    let request_file = staging_dir.join("replay-request.json");
    super::external(&request_file)?;
    crate::fs_guard::write_new_synced(&request_file, &request_bytes).map_err(super::safe_error)?;
    let args = [
        OsString::from(consumer.subcommand()),
        OsString::from("--request"),
        request_file.into_os_string(),
    ];
    let log = staging_dir.join("evaluator.log");
    super::external(&log)?;
    executor(
        evaluator_path.as_os_str(),
        &args,
        restored_dir,
        &BTreeMap::new(),
        timeout,
        &log,
    )
    .map_err(super::safe_error)
}

fn compare_verdict(expected: &Map<String, Value>, actual: &Value) -> crate::Result<()> {
    let actual_obj = actual
        .as_object()
        .ok_or("Offline replay evaluator output must be a JSON object.")?;
    for (key, expected_value) in expected {
        let Some(actual_value) = actual_obj.get(key) else {
            return Err(format!(
                "Offline replay evaluator output is missing expected verdict field '{key}'."
            ));
        };
        if actual_value != expected_value {
            return Err(format!(
                "Offline replay evaluator verdict field '{key}' did not match expected value."
            ));
        }
    }
    Ok(())
}

fn is_explicit_rejected_verdict(actual: &Value) -> bool {
    actual.as_object().is_some_and(|obj| {
        matches!(obj.get("Status").and_then(Value::as_str), Some("rejected"))
            || matches!(obj.get("status").and_then(Value::as_str), Some("rejected"))
    })
}

fn mutate_one_byte(restored_dir: &Path, relative_path: &str) -> crate::Result<()> {
    let target = join_relative(restored_dir, relative_path)?;
    let mut bytes = crate::bounded_input::read_regular_file(
        &target,
        super::FILE_LIMIT,
        "Mutated replay input exceeds the archive file byte bound.",
    )
    .map_err(super::safe_error)?;
    let first = bytes
        .first_mut()
        .ok_or("Mutated replay input file must contain at least one byte.")?;
    *first ^= 0x01;
    crate::fs_guard::write_atomic_tmp(&target, &bytes).map_err(super::safe_error)
}

fn cleanup_staging(mut guard: TempDirGuard) -> crate::Result<()> {
    let path = guard.to_path_buf();
    crate::fs_guard::remove_dir_all_with_retry(&path).map_err(super::safe_error)?;
    guard.disarm();
    Ok(())
}

pub(super) fn run(request: OfflineReplayRequest) -> crate::Result<Value> {
    run_with_executor(request, crate::startup_process::run)
}

fn run_with_executor(
    request: OfflineReplayRequest,
    mut executor: impl FnMut(
        &OsStr,
        &[OsString],
        &Path,
        &BTreeMap<String, String>,
        Duration,
        &Path,
    ) -> crate::Result<ProcessOutput>,
) -> crate::Result<Value> {
    let timeout_seconds = request.timeout_seconds.unwrap_or(DEFAULT_TIMEOUT_SECONDS);
    if !(1..=MAX_TIMEOUT_SECONDS).contains(&timeout_seconds) {
        return Err("Offline replay timeoutSeconds must be between 1 and 300.".into());
    }
    let timeout = Duration::from_secs(timeout_seconds);

    super::external(&request.directory)?;
    super::external(&request.evaluator_path)?;
    if !is_lower_hex(&request.manifest_sha256, 64) {
        return Err("The independently retained manifest SHA-256 is required.".into());
    }
    if !is_lower_hex(&request.expected_evaluator_sha256, 64) {
        return Err("The independently retained evaluator SHA-256 is required.".into());
    }
    validate_request_template(&request.request_template, request.consumer)?;
    let expected_verdict = validate_expected_verdict(&request.expected_verdict)?;
    if let Some(ref mutated) = request.mutated_input_path
        && !super::safe_name(mutated)
    {
        return Err("Mutated replay input path is unsafe.".into());
    }

    let _evaluator_guard = verify_evaluator(
        &request.evaluator_path,
        request.expected_evaluator_bytes,
        &request.expected_evaluator_sha256,
    )?;

    let primary_staging = TempDirGuard::staging("EvidenceReplay").map_err(super::safe_error)?;
    let restored_dir = primary_staging.join("restored");
    let manifest =
        super::restore_verified(&request.directory, &request.manifest_sha256, &restored_dir)?;

    if let Some(ref mutated_rel) = request.mutated_input_path {
        let entry = manifest
            .files
            .iter()
            .find(|entry| entry.path == *mutated_rel)
            .ok_or("Mutated replay input path does not exist in the evidence manifest.")?;
        if entry.bytes == 0 {
            return Err("Mutated replay input file must contain at least one byte.".into());
        }
    }

    let resolved_request =
        resolve_request_template(&request.request_template, request.consumer, &restored_dir)?;
    let primary_output = invoke_evaluator(
        &mut executor,
        &request.evaluator_path,
        request.consumer,
        &resolved_request,
        &primary_staging,
        &restored_dir,
        timeout,
    )?;
    if primary_output.code != 0 {
        return Err(format!(
            "Offline replay evaluator exited with code {} (0x{:08X}).",
            primary_output.code, primary_output.code
        ));
    }
    let actual_verdict = crate::strict_json::decode(primary_output.stdout.as_bytes())
        .map_err(|error| crate::cli::bounded_json_error(&error))?;
    compare_verdict(expected_verdict, &actual_verdict)?;
    cleanup_staging(primary_staging)?;

    let changed_input_rejected = if let Some(ref mutated_rel) = request.mutated_input_path {
        let mutated_staging =
            TempDirGuard::staging("EvidenceReplayMutated").map_err(super::safe_error)?;
        let mutated_restored = mutated_staging.join("restored");
        super::restore_verified(
            &request.directory,
            &request.manifest_sha256,
            &mutated_restored,
        )?;
        mutate_one_byte(&mutated_restored, mutated_rel)?;
        let mutated_request = resolve_request_template(
            &request.request_template,
            request.consumer,
            &mutated_restored,
        )?;
        let mutated_output = invoke_evaluator(
            &mut executor,
            &request.evaluator_path,
            request.consumer,
            &mutated_request,
            &mutated_staging,
            &mutated_restored,
            timeout,
        )?;
        if mutated_output.code == 0 {
            let mutated_verdict = crate::strict_json::decode(mutated_output.stdout.as_bytes())
                .map_err(|error| crate::cli::bounded_json_error(&error))?;
            if !is_explicit_rejected_verdict(&mutated_verdict)
                || compare_verdict(expected_verdict, &mutated_verdict).is_ok()
            {
                return Err(
                    "Offline replay failed closed: evaluator did not reject the mutated input."
                        .into(),
                );
            }
        }
        cleanup_staging(mutated_staging)?;
        Some(true)
    } else {
        None
    };

    let receipt = json!({
        "schemaVersion": 1,
        "kind": "bonsai-qualification-offline-replay",
        "operation": "offline-replay",
        "manifestSha256": request.manifest_sha256,
        "evaluatorBytes": request.expected_evaluator_bytes,
        "evaluatorSha256": request.expected_evaluator_sha256,
        "consumer": request.consumer,
        "verdictMatched": true,
        "changedInputRejected": changed_input_rejected,
        "verifiedFiles": {
            "count": manifest.files.len(),
            "files": manifest.files,
        },
        "identities": manifest.identities,
        "qualificationGranted": false,
        "defaultPromotionQualified": false,
    });
    if super::contains_local_path(&receipt) {
        return Err("Offline replay receipt must not disclose local paths.".into());
    }
    Ok(receipt)
}

#[cfg(all(test, windows))]
mod tests {
    use std::fs;

    use bonsai_artifacts::open_locked_file_sequential;

    use super::*;
    use crate::identity::{hash_reader_checked, sha256};

    fn current_exe_identity() -> crate::Result<(PathBuf, u64, String)> {
        let exe = std::env::current_exe().map_err(|error| error.to_string())?;
        let mut file = open_locked_file_sequential(&exe).map_err(|error| error.to_string())?;
        let bytes = file.metadata().map_err(|error| error.to_string())?.len();
        let (_, digest) = hash_reader_checked(&mut file, Some(bytes), None, &mut || Ok(()))?;
        Ok((exe, bytes, digest))
    }

    fn sealed_fixture(root: &Path) -> crate::Result<(PathBuf, String)> {
        let source = root.join("source");
        let archive = root.join("archive");
        fs::create_dir(&source).map_err(|error| error.to_string())?;
        fs::create_dir(source.join("observations")).map_err(|error| error.to_string())?;
        let evidence = b"{\"passed\":false,\"score\":0}\r\n";
        let review = b"{\"reviewerId\":\"independent-1\",\"reviewed\":true}\n";
        fs::write(source.join("observations/no-go.json"), evidence)
            .map_err(|error| error.to_string())?;
        fs::write(source.join("review.json"), review).map_err(|error| error.to_string())?;
        let report = super::super::run(json!({
            "operation": "seal",
            "sourceDirectory": source,
            "outputDirectory": archive,
            "credentialFreeSelectionReviewed": true,
            "identities": {
                "repositoryRevision": "frozen-source",
                "runUrl": "https://github.com/org/repo/actions/runs/1",
                "result": "no-go"
            },
            "files": [
                {
                    "path": "observations/no-go.json",
                    "bytes": evidence.len(),
                    "sha256": sha256(evidence)
                },
                {
                    "path": "review.json",
                    "bytes": review.len(),
                    "sha256": sha256(review)
                }
            ]
        }))?;
        let digest = report["manifestSha256"]
            .as_str()
            .ok_or("Missing manifest digest.")?
            .to_owned();
        // Remove the original capture directory so replay proves independence.
        fs::remove_dir_all(&source).map_err(|error| error.to_string())?;
        Ok((archive, digest))
    }

    #[test]
    fn offline_replay_verifies_manifest_evaluator_and_rejects_tamper() -> crate::Result<()> {
        let root = crate::bounded_input::ScratchDir::new("Bonsai-OfflineReplay")?;
        let (archive, manifest_digest) = sealed_fixture(root.path())?;
        let (exe, exe_bytes, exe_sha256) = current_exe_identity()?;

        // Reject non-PE evaluator payloads even with matching byte length and SHA-256.
        let fake_exe = root.join("not-a-pe.bin");
        let fake_bytes = b"not a portable executable payload";
        fs::write(&fake_exe, fake_bytes).map_err(|error| error.to_string())?;
        assert!(
            verify_evaluator(
                &fake_exe,
                u64::try_from(fake_bytes.len()).map_err(|error| error.to_string())?,
                &sha256(fake_bytes),
            )
            .is_err()
        );

        // Reject evaluator byte-count and SHA-256 drift against the real PE binary.
        assert!(verify_evaluator(&exe, exe_bytes.saturating_add(1), &exe_sha256).is_err());
        assert!(verify_evaluator(&exe, exe_bytes, &"0".repeat(64)).is_err());

        let base_request = json!({
            "operation": "offline-replay",
            "directory": archive,
            "manifestSha256": manifest_digest,
            "consumer": "qualification-file-score",
            "evaluatorPath": exe,
            "expectedEvaluatorBytes": exe_bytes,
            "expectedEvaluatorSha256": exe_sha256,
            "requestTemplate": {
                "qualificationProfile": "standard-scale-one",
                "evidencePath": "observations/no-go.json",
                "reviewPath": "{{restoredDir}}/review.json"
            },
            "expectedVerdict": {
                "Status": "rejected",
                "StandardProfileMayEnable": false
            },
            "mutatedInputPath": "observations/no-go.json",
            "timeoutSeconds": 30
        });

        let parsed: super::super::Request =
            serde_json::from_value(base_request.clone()).map_err(|error| error.to_string())?;
        let super::super::Request::OfflineReplay(typed_request) = parsed else {
            return Err("Expected OfflineReplay request variant.".into());
        };

        let mut observed_requests = Vec::new();
        let receipt = run_with_executor(
            typed_request,
            |executable, args, working, _env, timeout, _log| {
                assert_eq!(executable, exe.as_os_str());
                assert_eq!(timeout, Duration::from_secs(30));
                assert_ne!(working, archive.as_path());
                let [subcommand, flag, request_path] = args else {
                    return Err("Unexpected evaluator argument shape.".into());
                };
                assert_eq!(subcommand, "qualification");
                assert_eq!(flag, "--request");
                let req_bytes =
                    fs::read(Path::new(request_path)).map_err(|error| error.to_string())?;
                let req_json: Value =
                    serde_json::from_slice(&req_bytes).map_err(|error| error.to_string())?;
                assert_eq!(req_json["operation"], "file-score");
                let evidence_path = Path::new(
                    req_json["evidencePath"]
                        .as_str()
                        .ok_or("Missing resolved evidencePath.")?,
                );
                let review_path = Path::new(
                    req_json["reviewPath"]
                        .as_str()
                        .ok_or("Missing resolved reviewPath.")?,
                );
                assert!(evidence_path.starts_with(working));
                assert!(review_path.starts_with(working));
                observed_requests.push(working.to_path_buf());
                let bytes = fs::read(evidence_path).map_err(|error| error.to_string())?;
                if bytes == b"{\"passed\":false,\"score\":0}\r\n" {
                    Ok(ProcessOutput {
                        stdout: r#"{"Status":"rejected","StandardProfileMayEnable":false,"Scope":"replay"}"#
                            .into(),
                        stderr: String::new(),
                        code: 0,
                    })
                } else {
                    Ok(ProcessOutput {
                        stdout: String::new(),
                        stderr: "Invalid JSON evidence after tamper.".into(),
                        code: 1,
                    })
                }
            },
        )?;

        assert_eq!(observed_requests.len(), 2);
        assert_ne!(observed_requests[0], observed_requests[1]);
        assert_eq!(receipt["schemaVersion"], 1);
        assert_eq!(receipt["operation"], "offline-replay");
        assert_eq!(receipt["manifestSha256"], manifest_digest);
        assert_eq!(receipt["evaluatorBytes"], exe_bytes);
        assert_eq!(receipt["evaluatorSha256"], exe_sha256);
        assert_eq!(receipt["consumer"], "qualification-file-score");
        assert_eq!(receipt["verdictMatched"], true);
        assert_eq!(receipt["changedInputRejected"], true);
        assert_eq!(receipt["verifiedFiles"]["count"], 2);
        assert!(!super::super::contains_local_path(&receipt));

        // Fail closed when the evaluator fails to reject the 1-byte mutated copy.
        let mut accept_mutated = base_request.clone();
        accept_mutated["expectedVerdict"] = json!({"Status": "accepted"});
        let super::super::Request::OfflineReplay(fail_closed_req) =
            serde_json::from_value(accept_mutated).map_err(|error| error.to_string())?
        else {
            return Err("Expected OfflineReplay request variant.".into());
        };
        assert!(
            run_with_executor(fail_closed_req, |_, _, _, _, _, _| {
                Ok(ProcessOutput {
                    stdout: r#"{"Status":"accepted"}"#.into(),
                    stderr: String::new(),
                    code: 0,
                })
            })
            .is_err()
        );

        // Fail when manifestSha256 differs from the retained digest.
        let mut bad_digest = base_request.clone();
        bad_digest["manifestSha256"] = json!("0".repeat(64));
        let super::super::Request::OfflineReplay(bad_digest_req) =
            serde_json::from_value(bad_digest).map_err(|error| error.to_string())?
        else {
            return Err("Expected OfflineReplay request variant.".into());
        };
        assert!(
            run_with_executor(bad_digest_req, |_, _, _, _, _, _| {
                Err("Executor must not run when manifest digest mismatches.".into())
            })
            .is_err()
        );

        // Fail when expectedVerdict mismatches evaluator stdout.
        let mut bad_verdict = base_request;
        bad_verdict["expectedVerdict"] = json!({"Status": "accepted"});
        let super::super::Request::OfflineReplay(bad_verdict_req) =
            serde_json::from_value(bad_verdict).map_err(|error| error.to_string())?
        else {
            return Err("Expected OfflineReplay request variant.".into());
        };
        assert!(
            run_with_executor(bad_verdict_req, |_, _, _, _, _, _| {
                Ok(ProcessOutput {
                    stdout: r#"{"Status":"rejected"}"#.into(),
                    stderr: String::new(),
                    code: 0,
                })
            })
            .is_err()
        );

        // Verify all four consumer subcommand/operation mappings deserialize cleanly.
        for (consumer, expected_sub, expected_op) in [
            (
                Consumer::QualificationFileScore,
                "qualification",
                "file-score",
            ),
            (
                Consumer::QualificationScreenFileScore,
                "qualification",
                "screen-file-score",
            ),
            (
                Consumer::RuntimePromotionFileScore,
                "runtime-promotion",
                "file-score",
            ),
            (
                Consumer::CpuEvaluationBundleEvaluate,
                "cpu-evaluation",
                "bundle-evaluate",
            ),
        ] {
            assert_eq!(consumer.subcommand(), expected_sub);
            assert_eq!(consumer.operation(), expected_op);
        }

        Ok(())
    }

    #[test]
    fn offline_replay_rejects_local_paths_and_cleans_disposable_copies() -> crate::Result<()> {
        let root = crate::bounded_input::ScratchDir::new("Bonsai-OfflineReplay-Paths")?;
        let (archive, manifest_digest) = sealed_fixture(root.path())?;
        let (exe, exe_bytes, exe_sha256) = current_exe_identity()?;

        let make_req =
            |template: Value, verdict: Value, mutated: Option<&str>| OfflineReplayRequest {
                directory: archive.clone(),
                manifest_sha256: manifest_digest.clone(),
                consumer: Consumer::CpuEvaluationBundleEvaluate,
                evaluator_path: exe.clone(),
                expected_evaluator_bytes: exe_bytes,
                expected_evaluator_sha256: exe_sha256.clone(),
                request_template: template,
                expected_verdict: verdict,
                mutated_input_path: mutated.map(str::to_owned),
                timeout_seconds: Some(15),
            };

        // Reject local paths, path traversal, and unknown placeholders in requestTemplate.
        for bad_path in [
            r"C:\Users\alice\secret.json",
            r"\\server\share\secret.json",
            "//server/share/secret.json",
            "/Users/alice/secret.json",
            "file:///Users/alice/secret.json",
            "../outside.json",
            "{{restoredDir}}/../outside.json",
            "{{restoredDir}}/observations/../../outside.json",
            "{{unknownDir}}/observations/no-go.json",
            "observations/..\\no-go.json",
            ".git/config",
        ] {
            let err = run_with_executor(
                make_req(
                    json!({"preparationPath": bad_path, "ownerPath": "review.json"}),
                    json!({"status": "admitted"}),
                    None,
                ),
                |_, _, _, _, _, _| Err("Executor must not run for unsafe requestTemplate.".into()),
            )
            .err()
            .ok_or("Expected unsafe requestTemplate to fail.")?;
            assert!(!err.contains("alice"));
            assert!(!err.contains("secret.json"));
        }

        // Reject local paths in expectedVerdict.
        let verdict_err = run_with_executor(
            make_req(
                json!({"preparationPath": "observations/no-go.json", "ownerPath": "review.json"}),
                json!({"path": r"C:\Users\alice\leak.json"}),
                None,
            ),
            |_, _, _, _, _, _| Err("Executor must not run for local-path expectedVerdict.".into()),
        )
        .err()
        .ok_or("Expected local-path expectedVerdict to fail.")?;
        assert!(!verdict_err.contains("alice"));

        // Reject unknown mutatedInputPath before spawning mutated replay.
        assert!(
            run_with_executor(
                make_req(
                    json!({"preparationPath": "observations/no-go.json", "ownerPath": "review.json"}),
                    json!({"status": "admitted"}),
                    Some("../escape.json"),
                ),
                |_, _, _, _, _, _| Err("Executor must not run for unsafe mutatedInputPath.".into()),
            )
            .is_err()
        );

        // Verify disposable directories are cleaned up after both success and error exits.
        let mut staging_roots = Vec::new();
        let ok_receipt = run_with_executor(
            make_req(
                json!({"preparationPath": "observations/no-go.json", "ownerPath": "review.json"}),
                json!({"status": "admitted"}),
                Some("observations/no-go.json"),
            ),
            |_, _, working, _, _, _| {
                let staging = working
                    .parent()
                    .ok_or("Missing staging parent.")?
                    .to_path_buf();
                assert!(staging.exists());
                staging_roots.push(staging);
                let count = staging_roots.len();
                if count == 1 {
                    Ok(ProcessOutput {
                        stdout: r#"{"status":"admitted"}"#.into(),
                        stderr: String::new(),
                        code: 0,
                    })
                } else {
                    Ok(ProcessOutput {
                        stdout: String::new(),
                        stderr: "tamper rejected".into(),
                        code: 1,
                    })
                }
            },
        )?;
        assert_eq!(ok_receipt["verdictMatched"], true);
        assert_eq!(staging_roots.len(), 2);
        for staging in &staging_roots {
            assert!(!staging.exists(), "Staging directory was not cleaned up.");
        }

        let mut error_staging_roots = Vec::new();
        assert!(
            run_with_executor(
                make_req(
                    json!({"preparationPath": "observations/no-go.json", "ownerPath": "review.json"}),
                    json!({"status": "admitted"}),
                    Some("observations/no-go.json"),
                ),
                |_, _, working, _, _, _| {
                    let staging = working
                        .parent()
                        .ok_or("Missing staging parent.")?
                        .to_path_buf();
                    error_staging_roots.push(staging);
                    // Return matching verdict on mutated copy too, forcing fail-closed error.
                    Ok(ProcessOutput {
                        stdout: r#"{"status":"admitted"}"#.into(),
                        stderr: String::new(),
                        code: 0,
                    })
                },
            )
            .is_err()
        );
        assert_eq!(error_staging_roots.len(), 2);
        for staging in &error_staging_roots {
            assert!(
                !staging.exists(),
                "Staging directory was not cleaned up after failure."
            );
        }

        Ok(())
    }
}
