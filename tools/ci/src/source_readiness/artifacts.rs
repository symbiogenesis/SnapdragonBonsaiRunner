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

use super::{Coverage, Job, Result, Run};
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
fn expected(run: &Run, revision: &str) -> BTreeMap<String, &'static str> {
    let mut names = BTreeMap::from([
        (format!("bonsai-ci-linux-arm64-{revision}"), "changes"),
        (
            format!("bonsai-tools-windows-arm64-{revision}"),
            "tools-package",
        ),
        (format!("gguf-integration-{revision}"), "Native integration"),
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
        names.insert(format!("broker-checks-{lane}-{}{suffix}", run.id), job);
    }
    if run.event == "push" {
        for (lane, job) in [
            ("core", "broker / core"),
            ("ui", "broker / ui / build"),
            ("maintenance", "tools-package"),
            ("asr", "speech / asr / Native"),
            ("tts", "speech / tts"),
        ] {
            names.insert(format!("release-build-{lane}"), job);
        }
    }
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

pub(super) fn check(
    run: &Run,
    revision: &str,
    jobs: &[Job],
    report: &mut Coverage,
    archive_directory: Option<&Path>,
    mut fetch: impl FnMut(&str) -> Result<Value>,
) -> Result<()> {
    let uploads = fetch_run_artifacts(run.id, &mut fetch, |upload: &Upload| upload.id)?;
    let mut required = expected(run, revision);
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
        if !report.passed.iter().any(|job| job == producer) {
            metadata
                .failures
                .push(format!("{name} lacks a successful {producer} job."));
            continue;
        }
        match verify(upload, named_job(jobs, producer)?, run, revision) {
            Ok(item) => {
                metadata.matched.insert(name, item);
            }
            Err(reason) => metadata.failures.push(format!("{name}: {reason}")),
        }
    }
    metadata.missing.extend(required.into_keys());
    if let Some(directory) = archive_directory {
        let archive_verification = verify_archives(directory, &metadata);
        let receipt_verification = super::receipts::verify_foundation_archives(
            directory,
            run,
            revision,
            &archive_verification,
        );
        metadata.archive_verification = Some(archive_verification);
        metadata.receipt_verification = Some(receipt_verification);
    }
    report.artifact_metadata = Some(metadata);
    Ok(())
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
}
