//! Check the Runner Foundation upload inventory independently of job conclusions.
//! A run's artifacts span attempts. Metadata can rule out a mismatched producer
//! window, but cannot authenticate the archive contents or replace a receipt.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, ErrorKind};
use std::path::Path;

use bonsai_native_hash::hash_reader;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{Coverage, Job, PrismRuntimePin, Result, Run};
use crate::command::candidate_attestation::audit_time_seconds;
use crate::command::release_prerequisites::{fetch_run_artifacts, named_job};
use crate::impact::workspace::{is_link, is_lower_hex};

#[derive(Deserialize)]
struct Origin {
    id: u64,
    head_sha: String,
    head_branch: String,
    run_attempt: Option<u64>,
}

#[derive(Deserialize)]
struct Upload {
    id: u64,
    name: String,
    expired: bool,
    size_in_bytes: u64,
    digest: Option<String>,
    created_at: String,
    workflow_run: Option<Origin>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Match {
    id: u64,
    job_id: u64,
    bytes: u64,
    digest: String,
    created_at: String,
}

#[derive(Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Metadata {
    matched: BTreeMap<String, Match>,
    missing: Vec<String>,
    failures: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    archive_verification: Option<ArchiveVerification>,
    #[serde(skip_serializing_if = "Option::is_none")]
    receipt_verification: Option<super::receipts::ArchiveReceiptVerification>,
}

impl Metadata {
    pub(super) fn complete(&self) -> bool {
        self.missing.is_empty()
            && self.failures.is_empty()
            && self
                .archive_verification
                .as_ref()
                .is_none_or(|report| report.complete)
            && self
                .receipt_verification
                .as_ref()
                .is_none_or(|report| report.complete)
    }
}

#[derive(Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct ArchiveVerification {
    pub(super) complete: bool,
    pub(super) verified: BTreeMap<String, u64>,
    pub(super) missing: BTreeMap<String, u64>,
    pub(super) failures: BTreeMap<String, String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) directory_error: Option<String>,
}

fn verify_archive(path: &Path, upload: &Match, buffer: &mut [u8]) -> io::Result<()> {
    let metadata = fs::symlink_metadata(path)?;
    if !metadata.is_file() || is_link(&metadata) {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            "Expected a plain archive file.",
        ));
    }
    let mut options = File::options();
    options.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt as _;
        options.share_mode(1).custom_flags(0x0020_0000); // FILE_FLAG_OPEN_REPARSE_POINT
    }
    let mut file = options.open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() || is_link(&metadata) || metadata.len() != upload.bytes {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            format!("Expected a plain archive of {} bytes.", upload.bytes),
        ));
    }
    let hash = hash_reader(&mut file, upload.bytes, buffer, &mut || Ok(()))?;
    if upload.digest.strip_prefix("sha256:") != Some(const_hex::encode(hash).as_str()) {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            "Archive SHA-256 differs from GitHub metadata.",
        ));
    }
    Ok(())
}

fn verify_archives(directory: &Path, metadata: &Metadata) -> ArchiveVerification {
    let mut report = ArchiveVerification::default();
    match fs::symlink_metadata(directory) {
        Ok(directory) if directory.is_dir() && !is_link(&directory) => {}
        Ok(_) => {
            report.directory_error = Some("Expected a plain archive directory.".into());
            return report;
        }
        Err(error) => {
            report.directory_error = Some(error.to_string());
            return report;
        }
    }
    let mut buffer = [0; 16 * 1024];
    for (name, upload) in &metadata.matched {
        let path = directory.join(format!("{}.zip", upload.id));
        match verify_archive(&path, upload, &mut buffer) {
            Ok(()) => {
                report.verified.insert(name.clone(), upload.id);
            }
            Err(error) if error.kind() == ErrorKind::NotFound => {
                report.missing.insert(name.clone(), upload.id);
            }
            Err(error) => {
                report.failures.insert(name.clone(), error.to_string());
            }
        }
    }
    report.complete =
        metadata.complete() && report.missing.is_empty() && report.failures.is_empty();
    report
}

// Full coverage requires every reviewed lane even when the planner chose
// fewer packages for a particular push. Manual runs do not stage releases.
fn expected(run: &Run, revision: &str) -> BTreeMap<String, String> {
    let mut names = BTreeMap::from([
        (
            format!("bonsai-ci-linux-arm64-{revision}"),
            "changes".into(),
        ),
        (
            format!("bonsai-tools-windows-arm64-{revision}"),
            "tools-package".into(),
        ),
        (
            format!("gguf-integration-{revision}"),
            "Native integration".into(),
        ),
    ]);
    for (lane, job, build) in [
        ("core-broker", "broker / core", false),
        ("ui-broker", "broker / ui", false),
        ("ui-broker", "broker / ui / build", true),
        ("maintenance-maintenance", "maintenance", false),
        ("tools-tools-package", "tools-package", true),
        ("tools-checked-tools", "checked-tools", false),
        ("asr-speech", "speech / asr / Foundation", false),
        ("tts-speech-tts", "speech / tts", false),
        ("asr-speech", "speech / asr / Native", true),
    ] {
        if job == "speech / asr / Native" && run.event != "push" {
            continue;
        }
        let suffix = if build { "-build" } else { "" };
        names.insert(
            format!("broker-checks-{lane}-{}{suffix}", run.id),
            job.into(),
        );
    }
    if run.event == "push" {
        for (lane, job) in [
            ("core", "broker / core"),
            ("ui", "broker / ui / build"),
            ("maintenance", "tools-package"),
            ("asr", "speech / asr / Native"),
            ("tts", "speech / tts"),
        ] {
            names.insert(format!("release-build-{lane}"), job.into());
        }
    }
    names
}

fn expected_prism(
    run: &Run,
    revision: &str,
    prism_version: Option<&str>,
) -> BTreeMap<String, String> {
    let mut names = BTreeMap::new();
    for target in ["aarch64-pc-windows-msvc", "x86_64-pc-windows-msvc"] {
        for lane in [
            "correctness-0",
            "correctness-1",
            "correctness-2",
            "correctness-3",
            "checks",
            "scalar",
            "parallel-rows",
            "build",
        ] {
            names.insert(
                format!("prism-checks-{target}-{lane}-{}", run.id),
                format!("windows / {target} / {lane}"),
            );
        }
        if let Some(version) = prism_version {
            names.insert(
                format!("prism-inference-{version}-{target}"),
                format!("windows / {target} / build"),
            );
        }
    }
    for target in [
        "aarch64-pc-windows-msvc",
        "x86_64-pc-windows-msvc",
        "aarch64-unknown-linux-gnu",
    ] {
        names.insert(
            format!("source-package-{target}-{}-{}", run.id, run.run_attempt),
            format!("package / {target}"),
        );
    }
    names.insert(
        format!("prism-mutations-aarch64-pc-windows-msvc-{}", run.id),
        "mutations".into(),
    );
    names.insert(
        format!("prism-runtime-regression-{revision}-{}", run.id),
        "rust-regression".into(),
    );
    names.insert(
        format!("prism-native-codec-{revision}-{}", run.id),
        "codec-native".into(),
    );
    names
}

fn verify(upload: Upload, job: &Job, run: &Run, revision: &str) -> Result<Match> {
    if upload.expired || upload.size_in_bytes == 0 {
        return Err("Expired or empty upload.".into());
    }
    let digest = upload
        .digest
        .filter(|value| {
            value
                .strip_prefix("sha256:")
                .is_some_and(|hash| is_lower_hex(hash, 64))
        })
        .ok_or("Missing or invalid SHA-256.")?;
    let origin = upload.workflow_run.ok_or("Missing workflow identity.")?;
    if origin.id != run.id
        || origin.head_branch != "main"
        || origin.head_sha != revision
        || origin
            .run_attempt
            .is_some_and(|attempt| attempt != run.run_attempt)
    {
        return Err("Upload belongs to another run, attempt or source.".into());
    }
    let start = job.started_at.as_deref().and_then(audit_time_seconds);
    let end = job.completed_at.as_deref().and_then(audit_time_seconds);
    let created = audit_time_seconds(&upload.created_at);
    if !matches!((start, created, end), (Some(a), Some(b), Some(c)) if a <= b && b <= c) {
        return Err("Upload cannot be placed within the selected producer job.".into());
    }
    Ok(Match {
        id: upload.id,
        job_id: job.id,
        bytes: upload.size_in_bytes,
        digest,
        created_at: upload.created_at,
    })
}

fn check_with(
    run: &Run,
    revision: &str,
    jobs: &[Job],
    report: &mut Coverage,
    mut required: BTreeMap<String, String>,
    archive_directory: Option<&Path>,
    mut fetch: impl FnMut(&str) -> Result<Value>,
    verify_receipts: impl FnOnce(
        &Path,
        &Run,
        &str,
        &ArchiveVerification,
    ) -> super::receipts::ArchiveReceiptVerification,
) -> Result<()> {
    let uploads = fetch_run_artifacts(run.id, &mut fetch, |upload: &Upload| upload.id)?;
    let mut metadata = Metadata::default();
    for upload in uploads {
        let name = upload.name.clone();
        let Some(producer) = required.remove(&name) else {
            metadata.matched.remove(&name);
            metadata
                .failures
                .push(format!("Unexpected or duplicate upload {name}."));
            continue;
        };
        if !report.passed.iter().any(|job| job == &producer) {
            metadata
                .failures
                .push(format!("{name} lacks a successful {producer} job."));
            continue;
        }
        match verify(upload, named_job(jobs, &producer)?, run, revision) {
            Ok(item) => {
                metadata.matched.insert(name, item);
            }
            Err(reason) => metadata.failures.push(format!("{name}: {reason}")),
        }
    }
    metadata.missing.extend(required.into_keys());
    if let Some(directory) = archive_directory {
        let archive_verification = verify_archives(directory, &metadata);
        let receipt_verification = verify_receipts(directory, run, revision, &archive_verification);
        metadata.archive_verification = Some(archive_verification);
        metadata.receipt_verification = Some(receipt_verification);
    }
    report.artifact_metadata = Some(metadata);
    Ok(())
}

pub(super) fn check(
    run: &Run,
    revision: &str,
    jobs: &[Job],
    report: &mut Coverage,
    archive_directory: Option<&Path>,
    fetch: impl FnMut(&str) -> Result<Value>,
) -> Result<()> {
    check_with(
        run,
        revision,
        jobs,
        report,
        expected(run, revision),
        archive_directory,
        fetch,
        super::receipts::verify_foundation_archives,
    )
}

pub(super) fn check_prism(
    run: &Run,
    revision: &str,
    pin: Option<&PrismRuntimePin>,
    jobs: &[Job],
    report: &mut Coverage,
    archive_directory: Option<&Path>,
    fetch: impl FnMut(&str) -> Result<Value>,
) -> Result<()> {
    let version = pin.map(|item| item.version.as_str());
    check_with(
        run,
        revision,
        jobs,
        report,
        expected_prism(run, revision, version),
        archive_directory,
        fetch,
        |directory, run, revision, archive_verification| {
            super::receipts::verify_prism_archives(
                directory,
                run,
                revision,
                pin,
                archive_verification,
            )
        },
    )
}

#[cfg(test)]
mod tests {
    use super::super::{
        Scope, inventory, reconcile,
        tests::{REVISION, job, workflow},
    };
    use super::*;
    use crate::impact::workspace::ScratchDir;
    use serde_json::json;

    fn uploads(push: bool) -> Vec<Value> {
        let mut names = vec![
            format!("bonsai-ci-linux-arm64-{REVISION}"),
            format!("bonsai-tools-windows-arm64-{REVISION}"),
            format!("gguf-integration-{REVISION}"),
        ];
        names.extend(
            [
                "broker-checks-core-broker-13",
                "broker-checks-ui-broker-13",
                "broker-checks-ui-broker-13-build",
                "broker-checks-maintenance-maintenance-13",
                "broker-checks-tools-tools-package-13-build",
                "broker-checks-tools-checked-tools-13",
                "broker-checks-asr-speech-13",
                "broker-checks-tts-speech-tts-13",
            ]
            .map(String::from),
        );
        if push {
            names.extend(
                [
                    "broker-checks-asr-speech-13-build",
                    "release-build-core",
                    "release-build-ui",
                    "release-build-maintenance",
                    "release-build-tts",
                    "release-build-asr",
                ]
                .map(String::from),
            );
        }
        names
            .into_iter()
            .enumerate()
            .map(|(index, name)| {
                json!({
                    "name":name,"id":index+1,"expired":false,"size_in_bytes":32,
                    "created_at":"2026-12-11T23:59:49Z","digest":format!("sha256:{index:064x}"),
                    "workflow_run":{"id":13,"head_sha":REVISION,"head_branch":"main"}
                })
            })
            .collect()
    }

    fn review(push: bool, artifacts: &[Value]) -> Result<Coverage> {
        review_with_archives(push, artifacts, None)
    }

    fn review_with_archives(
        push: bool,
        artifacts: &[Value],
        directory: Option<&Path>,
    ) -> Result<Coverage> {
        let scope = Scope::Foundation;
        let mut run = workflow(scope);
        if push {
            run["event"] = json!("push");
        }
        let run = serde_json::from_value(run).map_err(|e| e.to_string())?;
        let jobs = inventory(scope, push)
            .into_iter()
            .enumerate()
            .map(|(i, (name, steps))| {
                let mut record = job(i + 1, &name, steps);
                record["started_at"] = json!("2026-12-11T23:59:00Z");
                record["completed_at"] = json!("2026-12-12T00:00:00Z");
                serde_json::from_value(record).map_err(|e| e.to_string())
            })
            .collect::<Result<Vec<Job>>>()?;
        let mut coverage = reconcile(scope, push, &jobs);
        check(&run, REVISION, &jobs, &mut coverage, directory, |route| {
            assert_eq!(route, "actions/runs/13/artifacts?per_page=100&page=1");
            Ok(json!({"total_count":artifacts.len(),"artifacts":artifacts}))
        })?;
        Ok(coverage)
    }

    #[test]
    fn archives_require_bytes_for_each_unambiguous_artifact_id() -> Result<()> {
        let staging = ScratchDir::new("Bonsai-ReadinessArchives")?;
        let mut items = uploads(false);
        for (index, upload) in items.iter_mut().enumerate() {
            let artifact_id = index + 1;
            let bytes = format!("archive payload {artifact_id}");
            let digest = bonsai_native_hash::hash_bytes(bytes.as_bytes())
                .map_err(|error| error.to_string())?;
            upload["digest"] = json!(format!("sha256:{}", const_hex::encode(digest)));
            upload["size_in_bytes"] = json!(bytes.len());
            fs::write(staging.join(format!("{artifact_id}.zip")), bytes)
                .map_err(|error| error.to_string())?;
        }
        let review = |items: &[Value]| -> Result<ArchiveVerification> {
            review_with_archives(false, items, Some(staging.path()))?
                .artifact_metadata
                .and_then(|metadata| metadata.archive_verification)
                .ok_or_else(|| "Missing archive verification report.".into())
        };
        let report = review(&items)?;
        assert!(report.complete);
        assert_eq!(report.verified.len(), items.len());

        let mut stale = items.clone();
        stale[0]["workflow_run"]["run_attempt"] = json!(1);
        let report = review(&stale)?;
        assert!(!report.complete);
        assert_eq!(report.verified.len(), items.len() - 1);

        fs::write(staging.join("2.zip"), "archive payload 1").map_err(|error| error.to_string())?;
        fs::write(staging.join("3.zip"), b"short").map_err(|error| error.to_string())?;
        fs::remove_file(staging.join("4.zip")).map_err(|error| error.to_string())?;
        fs::create_dir(staging.join("4.zip")).map_err(|error| error.to_string())?;
        fs::remove_file(staging.join("5.zip")).map_err(|error| error.to_string())?;
        let report = review(&items)?;
        assert!(!report.complete);
        assert_eq!(report.verified.len(), items.len() - 4);
        assert_eq!(report.failures.len(), 3);
        assert_eq!(report.missing.values().copied().collect::<Vec<_>>(), [5]);
        assert!(!review_with_archives(false, &items, Some(staging.path()))?.complete());
        Ok(())
    }

    #[test]
    fn complete_uploads_require_independent_build_and_check_lanes() -> Result<()> {
        for push in [false, true] {
            let all = uploads(push);
            assert!(review(push, &all)?.complete());
            assert!(!review(!push, &all)?.complete());
            for index in 0..all.len() {
                let mut missing = all.clone();
                missing.remove(index);
                let coverage = review(push, &missing)?;
                assert!(!coverage.complete());
                let metadata = coverage.artifact_metadata.ok_or("Missing upload report.")?;
                assert_eq!(metadata.missing.len(), 1);
                assert_eq!(all[index]["name"], metadata.missing[0]);
            }
        }
        Ok(())
    }

    #[test]
    fn expired_duplicate_and_other_attempt_uploads_are_never_credited() -> Result<()> {
        for (key, value) in [
            ("expired", json!(true)),
            ("size_in_bytes", json!(0)),
            ("digest", json!(null)),
            ("digest", json!("sha256:123")),
            ("created_at", json!("2026-12-11T23:58:59Z")),
            ("created_at", json!("2026-12-12T00:00:01Z")),
            ("workflow_run", json!(null)),
            (
                "workflow_run",
                json!({"id":14,"head_branch":"main","head_sha":REVISION}),
            ),
            (
                "workflow_run",
                json!({"id":13,"head_branch":"main","head_sha":REVISION,"run_attempt":1}),
            ),
            (
                "workflow_run",
                json!({"id":13,"head_branch":"main","head_sha":"f".repeat(40)}),
            ),
        ] {
            let mut items = uploads(false);
            items[1][key] = value;
            assert!(!review(false, &items)?.complete(), "{key}");
        }
        let mut items = uploads(false);
        items.push(items[1].clone());
        assert!(review(false, &items).is_err());
        items.last_mut().ok_or("Missing duplicate upload.")?["id"] = json!(120);
        let coverage = review(false, &items)?;
        assert!(!coverage.complete());
        let metadata = coverage.artifact_metadata.ok_or("Missing upload report.")?;
        assert_eq!(metadata.matched.len(), items.len() - 2);
        assert!(
            !metadata
                .matched
                .contains_key(&format!("bonsai-tools-windows-arm64-{REVISION}"))
        );
        Ok(())
    }

    fn prism_zip(entries: &[(&str, &[u8])]) -> Result<Vec<u8>> {
        use std::io::{Cursor, Write as _};
        use zip::{CompressionMethod, ZipWriter, write::SimpleFileOptions};

        let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
        let options = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
        for (name, bytes) in entries {
            writer
                .start_file(*name, options)
                .map_err(|error| error.to_string())?;
            writer.write_all(bytes).map_err(|error| error.to_string())?;
        }
        Ok(writer
            .finish()
            .map_err(|error| error.to_string())?
            .into_inner())
    }

    fn sha256_hex(bytes: &[u8]) -> Result<String> {
        let digest = bonsai_native_hash::hash_bytes(bytes).map_err(|error| error.to_string())?;
        Ok(const_hex::encode(digest))
    }

    #[test]
    fn prism_archives_require_bytes_digests_and_commit_bindings() -> Result<()> {
        let staging = ScratchDir::new("Bonsai-PrismArchives")?;
        let scope = Scope::Prism;
        let run: Run = serde_json::from_value(workflow(scope)).map_err(|e| e.to_string())?;
        let jobs = inventory(scope, false)
            .into_iter()
            .enumerate()
            .map(|(i, (name, steps))| {
                let mut record = job(i + 1, &name, steps);
                record["started_at"] = json!("2026-12-11T23:59:00Z");
                record["completed_at"] = json!("2026-12-12T00:00:00Z");
                serde_json::from_value(record).map_err(|e| e.to_string())
            })
            .collect::<Result<Vec<Job>>>()?;

        let version = "0.1.59";
        let arm64_inner = b"arm64-bundle-zip-bytes".to_vec();
        let arm64_inner_sha = sha256_hex(&arm64_inner)?;
        let arm64_inner_len = u64::try_from(arm64_inner.len()).map_err(|e| e.to_string())?;
        let x64_inner = b"x64-bundle-zip-bytes".to_vec();
        let x64_inner_sha = sha256_hex(&x64_inner)?;
        let x64_inner_len = u64::try_from(x64_inner.len()).map_err(|e| e.to_string())?;
        let crate_bytes = b"crate-tarball-bytes".to_vec();
        let crate_sha = sha256_hex(&crate_bytes)?;
        let crate_len = u64::try_from(crate_bytes.len()).map_err(|e| e.to_string())?;

        let pin = PrismRuntimePin {
            version: version.into(),
            commit: REVISION.into(),
            asset: super::super::PrismAssetPin {
                filename: format!("prism-inference-{version}-aarch64-pc-windows-msvc.zip"),
                bytes: arm64_inner_len,
                sha256: arm64_inner_sha.clone(),
            },
            files: vec![super::super::PrismBundleFile {
                name: "prism-inference.exe".into(),
                bytes: 512,
                sha256: "a".repeat(64),
            }],
        };

        let expected_names = expected_prism(&run, REVISION, Some(version));
        assert_eq!(expected_names.len(), 24);
        let mut uploads = Vec::new();
        for (index, name) in expected_names.keys().enumerate() {
            let artifact_id = index + 1;
            let zip_bytes = if name.starts_with("prism-inference-") {
                let target = if name.ends_with("aarch64-pc-windows-msvc") {
                    "aarch64-pc-windows-msvc"
                } else {
                    "x86_64-pc-windows-msvc"
                };
                let (inner_bytes, inner_len, inner_sha) = if target == "aarch64-pc-windows-msvc" {
                    (&arm64_inner, arm64_inner_len, &arm64_inner_sha)
                } else {
                    (&x64_inner, x64_inner_len, &x64_inner_sha)
                };
                let receipt = serde_json::to_vec(&json!({
                    "SchemaVersion": 1,
                    "Repository": "https://github.com/symbiogenesis/prism-inference",
                    "SourceRevision": REVISION,
                    "Version": version,
                    "Target": target,
                    "Toolchain": format!("nightly-2026-11-09-{target}"),
                    "Files": [{"Name": "prism-inference.exe", "Bytes": 512, "Sha256": "a".repeat(64)}],
                    "Archive": {"Name": format!("{name}.zip"), "Bytes": inner_len, "Sha256": inner_sha},
                    "RunId": "13",
                    "RunAttempt": "2"
                }))
                .map_err(|e| e.to_string())?;
                prism_zip(&[
                    (&format!("{name}.receipt.json"), &receipt),
                    (&format!("{name}.zip"), inner_bytes),
                ])?
            } else if name.starts_with("prism-checks-") {
                let target = if name.contains("aarch64-pc-windows-msvc") {
                    "aarch64-pc-windows-msvc"
                } else {
                    "x86_64-pc-windows-msvc"
                };
                let lane = name
                    .strip_prefix(&format!("prism-checks-{target}-"))
                    .and_then(|s| s.strip_suffix("-13"))
                    .ok_or("Unexpected checks artifact name.")?;
                let cmd_results = serde_json::to_vec(&json!({
                    "schema_version": 1,
                    "commands": [{
                        "label": "Foundation Cargo fetch",
                        "source_revision": REVISION,
                        "run_id": "13",
                        "run_attempt": "2",
                        "target": target,
                        "lane": lane,
                        "toolchain": format!("nightly-2026-11-09-{target}"),
                        "exit_code": 0,
                        "failure": null
                    }]
                }))
                .map_err(|e| e.to_string())?;
                if let Some(shard) = lane.strip_prefix("correctness-") {
                    let shard_idx: u64 = shard.parse().map_err(|_| "bad shard")?;
                    let shard_json = serde_json::to_vec(&json!({
                        "index": shard_idx,
                        "count": 4,
                        "target": target,
                        "commands": [],
                        "coverage": {"shards": []}
                    }))
                    .map_err(|e| e.to_string())?;
                    prism_zip(&[
                        ("command-results.json", &cmd_results),
                        ("correctness-shard.json", &shard_json),
                    ])?
                } else {
                    prism_zip(&[("command-results.json", &cmd_results)])?
                }
            } else if name.starts_with("source-package-") {
                let receipt = serde_json::to_vec(&json!({
                    "schema_version": 1,
                    "source_revision": REVISION,
                    "run_id": "13",
                    "run_attempt": "2",
                    "packages": [{"name": "prism-inference", "version": version, "bytes": crate_len, "sha256": crate_sha}],
                    "consumer_variants": ["scalar", "default", "parallel-rows"],
                    "models_loaded": false
                }))
                .map_err(|e| e.to_string())?;
                let commands = serde_json::to_vec(&json!([{"argv": ["cargo", "package"]}]))
                    .map_err(|e| e.to_string())?;
                prism_zip(&[
                    ("receipt.json", &receipt),
                    ("commands.json", &commands),
                    ("consumer/Cargo.lock", b"# lock\n"),
                    (&format!("prism-inference-{version}.crate"), &crate_bytes),
                ])?
            } else if name.starts_with("prism-mutations-") {
                let receipt = serde_json::to_vec(&json!({
                    "SchemaVersion": 1,
                    "Success": true,
                    "Error": null,
                    "Mutants": [{"Name": "ZeroScale", "Test": "guard_zero_scale_boundary", "Compiled": true, "Killed": true}]
                }))
                .map_err(|e| e.to_string())?;
                prism_zip(&[("mutation-results.json", &receipt)])?
            } else if name.starts_with("prism-runtime-regression-") {
                let receipt = serde_json::to_vec(&json!({
                    "SchemaVersion": 1,
                    "Status": "pass",
                    "ProjectRevision": REVISION,
                    "RunId": "13",
                    "ExpectedIds": ["tests/test-gguf.cpp"],
                    "Cases": [{"Id": "tests/test-gguf.cpp", "Status": "pass"}],
                    "CaseFailures": []
                }))
                .map_err(|e| e.to_string())?;
                prism_zip(&[("regression.json", &receipt)])?
            } else {
                let runtime = serde_json::to_vec(&json!({
                    "SchemaVersion": 1,
                    "Commit": REVISION,
                    "ArchiveSha256": "d".repeat(64),
                    "Files": [{"Name": "llama-server.exe", "Bytes": 128, "Sha256": "e".repeat(64)}]
                }))
                .map_err(|e| e.to_string())?;
                let supervision = serde_json::to_vec(&json!({
                    "Status": "owned-native-codec-complete",
                    "ModelLoaded": false
                }))
                .map_err(|e| e.to_string())?;
                let result = serde_json::to_vec(&json!({
                    "Status": "native-fp32-bit-parity-passed",
                    "ModelLoaded": false,
                    "NativeRuntimeCommit": REVISION
                }))
                .map_err(|e| e.to_string())?;
                prism_zip(&[
                    ("native/runtime-receipt.json", &runtime),
                    ("native/supervision.json", &supervision),
                    ("native/result.json", &result),
                ])?
            };
            let digest = sha256_hex(&zip_bytes)?;
            fs::write(staging.join(format!("{artifact_id}.zip")), &zip_bytes)
                .map_err(|e| e.to_string())?;
            uploads.push(json!({
                "name": name,
                "id": artifact_id,
                "expired": false,
                "size_in_bytes": zip_bytes.len(),
                "created_at": "2026-12-11T23:59:49Z",
                "digest": format!("sha256:{digest}"),
                "workflow_run": {"id": 13, "head_sha": REVISION, "head_branch": "main", "run_attempt": 2}
            }));
        }

        let run_check = |items: &[Value]| -> Result<Coverage> {
            let mut coverage = reconcile(scope, false, &jobs);
            check_prism(
                &run,
                REVISION,
                Some(&pin),
                &jobs,
                &mut coverage,
                Some(staging.path()),
                |route| {
                    assert_eq!(route, "actions/runs/13/artifacts?per_page=100&page=1");
                    Ok(json!({"total_count": items.len(), "artifacts": items}))
                },
            )?;
            Ok(coverage)
        };

        let coverage = run_check(&uploads)?;
        assert!(coverage.complete());
        let metadata = coverage
            .artifact_metadata
            .ok_or("Missing Prism metadata.")?;
        assert!(
            metadata
                .archive_verification
                .as_ref()
                .is_some_and(|v| v.complete && v.verified.len() == 24)
        );
        assert!(
            metadata
                .receipt_verification
                .as_ref()
                .is_some_and(|r| r.complete)
        );

        // Tampered bytes on disk fail byte verification.
        let orig_1 = fs::read(staging.join("1.zip")).map_err(|e| e.to_string())?;
        fs::write(staging.join("1.zip"), b"tampered").map_err(|e| e.to_string())?;
        let tampered = run_check(&uploads)?;
        assert!(!tampered.complete());
        assert_eq!(
            tampered
                .artifact_metadata
                .as_ref()
                .and_then(|m| m.archive_verification.as_ref())
                .map(|v| v.failures.len()),
            Some(1)
        );
        fs::write(staging.join("1.zip"), orig_1).map_err(|e| e.to_string())?;

        // Missing archive on disk is recorded as missing.
        fs::remove_file(staging.join("2.zip")).map_err(|e| e.to_string())?;
        let missing_file = run_check(&uploads)?;
        assert!(!missing_file.complete());
        assert_eq!(
            missing_file
                .artifact_metadata
                .as_ref()
                .and_then(|m| m.archive_verification.as_ref())
                .map(|v| v.missing.len()),
            Some(1)
        );

        // Stale run_attempt and duplicate uploads are rejected.
        let mut stale = uploads.clone();
        stale[0]["workflow_run"]["run_attempt"] = json!(1);
        assert!(!run_check(&stale)?.complete());

        let mut dup = uploads.clone();
        let mut extra = dup[0].clone();
        extra["id"] = json!(999);
        dup.push(extra);
        assert!(!run_check(&dup)?.complete());

        let mut omitted = uploads;
        omitted.pop();
        assert!(!run_check(&omitted)?.complete());
        Ok(())
    }
}
