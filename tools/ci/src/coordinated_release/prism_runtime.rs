//! Automated Prism Foundation bundle build, lock generation and prerelease publication.

use std::fs::{self, File};
use std::io::{BufReader, Read as _};
use std::path::Path;
use std::thread;

use bonsai_native_hash::Hasher;
use serde_json::Value;

use super::github::{
    self, PRISM_REPOSITORY, RUNTIME_LOCK, VerifiedRuntimePin, Workflow, note, require_release_tag,
    verify_lock_bytes, verify_source_identity,
};
use super::{canonical_path, capture, is_valid_operation_name, read_optional, run, write_state};
use crate::Result;
use crate::impact::workspace::{ScratchDir, is_lower_hex, read_bounded};

const TARGET: &str = "aarch64-pc-windows-msvc";
const RUNTIME_LOCK_STATE: &str = "runtime-lock.json";
const PINS_PATH: &str = "tools/native-reference/pins.json";
const MAX_LOCK_BYTES: u64 = 128 * 1024;
const MAX_PINS_BYTES: u64 = 128 * 1024;
const MAX_ZIP_BYTES: u64 = 1024 * 1024 * 1024;
#[cfg(feature = "github-api")]
const MAX_SOURCE_ARCHIVE_BYTES: u64 = 256 * 1024 * 1024;

pub(super) fn deterministic_operation_id(operation: &str, revision: &str) -> Result<String> {
    if !is_valid_operation_name(operation) || !is_lower_hex(revision, 40) {
        return Err("Foundation bundle operation requires a valid operation name and SHA.".into());
    }
    let prefix = &revision[..8];
    let combined = format!("{prefix}-{operation}");
    Ok(combined.chars().take(48).collect())
}

fn foundation_bundle_workflow<'a>(
    prism_root: &'a Path,
    revision: &'a str,
    operation: &str,
    state: &'a Path,
) -> Result<Workflow<'a>> {
    let operation_id = deterministic_operation_id(operation, revision)?;
    Ok(Workflow {
        root: prism_root,
        revision,
        state,
        repository: PRISM_REPOSITORY,
        file: "foundation-bundle.yml",
        title: format!("Foundation bundle / {operation_id}"),
        record_name: None,
    })
}

#[cfg(feature = "github-api")]
fn is_allowed_archive_redirect(url: &str) -> bool {
    url.starts_with("https://github.com/") || url.starts_with("https://codeload.github.com/")
}

#[cfg(feature = "github-api")]
fn download_source_archive(revision: &str, destination: &Path) -> Result<()> {
    use std::io::Write as _;
    use std::time::Duration;

    let initial_url = format!("https://github.com/{PRISM_REPOSITORY}/archive/{revision}.zip");
    let config = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(120)))
        .https_only(true)
        .max_redirects(0)
        .max_response_header_size(64 * 1024);
    #[cfg(windows)]
    let config = config.tls_config(
        ureq::tls::TlsConfig::builder()
            .provider(ureq::tls::TlsProvider::NativeTls)
            .root_certs(ureq::tls::RootCerts::PlatformVerifier)
            .build(),
    );
    let agent = ureq::Agent::new_with_config(config.build());

    let mut current_url = initial_url;
    let mut response = None;
    for _ in 0..=3 {
        let reply = agent
            .get(&current_url)
            .header("User-Agent", "bonsai-coordinated-release")
            .call()
            .map_err(|error| {
                format!(
                    "Failed to download Prism source archive: {}",
                    super::super::sanitize_github_error(&error)
                )
            })?;
        let status = reply.status().as_u16();
        if matches!(status, 301 | 302 | 303 | 307 | 308) {
            let location = reply
                .headers()
                .get("location")
                .and_then(|value| value.to_str().ok())
                .ok_or("Prism source archive redirect lacked a Location header.")?;
            if !is_allowed_archive_redirect(location) {
                return Err("Prism source archive redirected outside GitHub.".into());
            }
            current_url = location.to_owned();
            continue;
        }
        if status != 200 {
            return Err(format!(
                "Prism source archive download returned HTTP {status}."
            ));
        }
        response = Some(reply);
        break;
    }
    let mut response =
        response.ok_or("Prism source archive exceeded the maximum redirect count.")?;
    let mut reader = response
        .body_mut()
        .as_reader()
        .take(MAX_SOURCE_ARCHIVE_BYTES + 1);
    let mut file = File::create(destination).map_err(|error| error.to_string())?;
    let mut buffer = vec![0_u8; 65_536];
    let mut total = 0_u64;
    loop {
        let read = reader
            .read(&mut buffer)
            .map_err(|error| error.to_string())?;
        if read == 0 {
            break;
        }
        total = total
            .checked_add(u64::try_from(read).map_err(|error| error.to_string())?)
            .ok_or("Prism source archive size overflowed.")?;
        if total > MAX_SOURCE_ARCHIVE_BYTES {
            return Err("Prism source archive exceeded its 256 MiB bound.".into());
        }
        file.write_all(&buffer[..read])
            .map_err(|error| error.to_string())?;
    }
    if total == 0 {
        return Err("Downloaded Prism source archive is empty.".into());
    }
    file.sync_all().map_err(|error| error.to_string())
}

#[cfg(not(feature = "github-api"))]
fn download_source_archive(_revision: &str, _destination: &Path) -> Result<()> {
    Err("Prism source archive download requires the github-api build feature.".into())
}

fn hash_file_bounded(path: &Path, max_bytes: u64) -> Result<(u64, String)> {
    let file = File::open(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let size = file
        .metadata()
        .map_err(|error| format!("{}: {error}", path.display()))?
        .len();
    if size == 0 || size > max_bytes {
        return Err(format!(
            "{}: archive size {size} is outside bounds.",
            path.display()
        ));
    }
    let mut reader = BufReader::new(file);
    let mut hasher = Hasher::new().map_err(|error| error.to_string())?;
    let mut buffer = vec![0_u8; 65_536];
    let mut total = 0_u64;
    loop {
        let read = reader
            .read(&mut buffer)
            .map_err(|error| error.to_string())?;
        if read == 0 {
            break;
        }
        total += u64::try_from(read).map_err(|error| error.to_string())?;
        if total > max_bytes {
            return Err(format!("{}: archive exceeded read bound.", path.display()));
        }
        hasher
            .update(&buffer[..read])
            .map_err(|error| error.to_string())?;
    }
    let digest = hasher.finish().map_err(|error| error.to_string())?;
    Ok((total, hex::encode(digest)))
}

fn verify_file_digest(path: &Path, expected_bytes: u64, expected_sha256: &str) -> Result<()> {
    let (bytes, sha256) = hash_file_bounded(path, MAX_ZIP_BYTES)?;
    if bytes != expected_bytes || sha256 != expected_sha256 {
        return Err(format!(
            "Archive {} differs from its verified receipt (expected {expected_bytes} bytes / {expected_sha256}, got {bytes} bytes / {sha256}).",
            path.display()
        ));
    }
    Ok(())
}

struct InferenceLockScratchPaths {
    source_archive: std::path::PathBuf,
    candidate_output: std::path::PathBuf,
    request_path: std::path::PathBuf,
}

fn inference_lock_scratch_paths(scratch_root: &Path) -> Result<InferenceLockScratchPaths> {
    let scratch_dir = canonical_path(scratch_root.to_path_buf())?;
    Ok(InferenceLockScratchPaths {
        source_archive: scratch_dir.join("source.zip"),
        candidate_output: scratch_dir.join("runtime-lock.json"),
        request_path: scratch_dir.join("request.json"),
    })
}

fn verify_inference_lock_report(stdout: &str) -> Result<()> {
    let report: Value = serde_json::from_str(stdout.trim())
        .map_err(|error| format!("Malformed inference-lock report: {error}"))?;
    if let Some(dir) = report["VerificationDirectory"]
        .as_str()
        .filter(|dir| !dir.is_empty())
    {
        let _ = fs::remove_dir_all(dir);
    }
    if report["Verified"] != true {
        return Err("bonsai-tools inference-lock did not report Verified: true.".into());
    }
    Ok(())
}

fn generate_runtime_lock(
    runner_root: &Path,
    state: &Path,
    receipt_path: &Path,
    archive_path: &Path,
    revision: &str,
    version: &str,
    run_id: u64,
    run_attempt: u64,
) -> Result<VerifiedRuntimePin> {
    let lock_state_path = state.join(RUNTIME_LOCK_STATE);
    if let Some(existing) = read_optional(&lock_state_path)? {
        return verify_lock_bytes(existing.as_bytes(), version, revision);
    }
    let scratch = ScratchDir::new("Bonsai-InferenceLock")?;
    let InferenceLockScratchPaths {
        source_archive,
        candidate_output,
        request_path,
    } = inference_lock_scratch_paths(scratch.path())?;
    note(&format!(
        "Downloading Prism source archive for {revision}..."
    ))?;
    download_source_archive(revision, &source_archive)?;

    let request = serde_json::json!({
        "receiptPath": canonical_path(receipt_path.to_path_buf())?,
        "archivePath": canonical_path(archive_path.to_path_buf())?,
        "sourceArchivePath": source_archive,
        "sourceRevision": revision,
        "version": version,
        "runId": run_id.to_string(),
        "runAttempt": run_attempt,
        "outputPath": candidate_output,
    });
    fs::write(
        &request_path,
        serde_json::to_vec(&request).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;

    let request_str = request_path
        .to_str()
        .ok_or("Inference lock request path must be UTF-8.")?;
    let stdout = capture(
        runner_root,
        "cargo",
        &[
            "run",
            "--quiet",
            "--locked",
            "--package",
            "bonsai-tools",
            "--bin",
            "bonsai-tools",
            "--",
            "inference-lock",
            "--request",
            request_str,
        ],
    )?;
    verify_inference_lock_report(&stdout)?;
    let candidate_bytes = read_bounded(
        &candidate_output,
        MAX_LOCK_BYTES,
        "Candidate Prism runtime lock is oversized.",
    )?;
    let verified = verify_lock_bytes(&candidate_bytes, version, revision)?;
    write_state(&lock_state_path, &candidate_bytes)?;
    Ok(verified)
}

fn find_prism_release(prism_root: &Path, tag: &str) -> Result<Option<Value>> {
    let endpoint = format!("repos/{PRISM_REPOSITORY}/releases?per_page=100");
    let selector = format!(r#".[] | select(.tag_name == "{tag}") | .id"#);
    let output = capture(
        prism_root,
        "gh",
        &[
            "api",
            "--hostname",
            "github.com",
            &endpoint,
            "--paginate",
            "--jq",
            &selector,
        ],
    )?;
    let mut ids = output
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty());
    let Some(id) = ids.next() else {
        return Ok(None);
    };
    let id: u64 = id.parse().map_err(|_| "Invalid Prism release ID.")?;
    if id == 0 || ids.next().is_some() {
        return Err("Invalid or duplicate Prism release ID.".into());
    }
    let release: Value = github::api(prism_root, PRISM_REPOSITORY, &format!("releases/{id}"))?;
    Ok(Some(release))
}

fn ensure_prism_prerelease(
    prism_root: &Path,
    revision: &str,
    version: &str,
    zip_path: &Path,
    receipt_path: &Path,
    pin: &VerifiedRuntimePin,
) -> Result<()> {
    let tag = format!("v{version}");
    require_release_tag(prism_root, PRISM_REPOSITORY, &tag, revision)?;
    let receipt_name = format!("prism-inference-{version}-{TARGET}.receipt.json");
    let (receipt_bytes, receipt_sha256) = hash_file_bounded(receipt_path, MAX_LOCK_BYTES)?;

    if let Some(release) = find_prism_release(prism_root, &tag)? {
        if release["tag_name"] != tag || release["prerelease"] != true {
            return Err(format!(
                "Existing Prism release {tag} has unexpected metadata."
            ));
        }
        let assets = release["assets"]
            .as_array()
            .ok_or("Prism release response is missing assets.")?;
        for (name, local_path, expected_bytes, expected_sha256) in [
            (
                pin.asset_filename.as_str(),
                zip_path,
                pin.asset_bytes,
                pin.asset_sha256.as_str(),
            ),
            (
                receipt_name.as_str(),
                receipt_path,
                receipt_bytes,
                receipt_sha256.as_str(),
            ),
        ] {
            let matching: Vec<_> = assets
                .iter()
                .filter(|asset| asset["name"].as_str() == Some(name))
                .collect();
            if matching.len() > 1 {
                return Err(format!("Duplicate Prism release asset {name}."));
            }
            if let Some(asset) = matching.first() {
                if asset["state"] != "uploaded"
                    || asset["size"].as_u64() != Some(expected_bytes)
                    || asset["digest"].as_str() != Some(&format!("sha256:{expected_sha256}"))
                {
                    return Err(format!(
                        "Existing Prism release asset {name} differs from the verified bundle."
                    ));
                }
            } else {
                let path_str = local_path
                    .to_str()
                    .ok_or("Prism release asset path must be UTF-8.")?;
                run(
                    prism_root,
                    "gh",
                    &[
                        "release",
                        "upload",
                        &tag,
                        path_str,
                        "--repo",
                        PRISM_REPOSITORY,
                    ],
                )?;
            }
        }
        if release["draft"] == true {
            run(
                prism_root,
                "gh",
                &[
                    "release",
                    "edit",
                    &tag,
                    "--repo",
                    PRISM_REPOSITORY,
                    "--draft=false",
                    "--prerelease",
                ],
            )?;
        }
    } else {
        let zip_str = zip_path
            .to_str()
            .ok_or("Prism bundle ZIP path must be UTF-8.")?;
        let receipt_str = receipt_path
            .to_str()
            .ok_or("Prism bundle receipt path must be UTF-8.")?;
        let notes = format!("Prism inference runtime {tag} built from {revision}.");
        run(
            prism_root,
            "gh",
            &[
                "release",
                "create",
                &tag,
                zip_str,
                receipt_str,
                "--repo",
                PRISM_REPOSITORY,
                "--target",
                revision,
                "--title",
                &tag,
                "--notes",
                &notes,
                "--prerelease",
            ],
        )?;
    }

    // Re-download the published bundle .zip from the release and verify its SHA-256 against the receipt.
    let verify_scratch = ScratchDir::new("Bonsai-PrismVerifyZip")?;
    let verify_dir = verify_scratch
        .path()
        .to_str()
        .ok_or("Verification directory must be UTF-8.")?;
    run(
        prism_root,
        "gh",
        &[
            "release",
            "download",
            &tag,
            "--repo",
            PRISM_REPOSITORY,
            "--pattern",
            &pin.asset_filename,
            "--dir",
            verify_dir,
        ],
    )?;
    let downloaded_zip = verify_scratch.path().join(&pin.asset_filename);
    verify_file_digest(&downloaded_zip, pin.asset_bytes, &pin.asset_sha256)?;
    note(&format!(
        "Published and verified Prism runtime {tag} ({} bytes, sha256 {}).",
        pin.asset_bytes, pin.asset_sha256
    ))
}

pub(super) fn publish_and_stage(
    prism_root: &Path,
    runner_root: &Path,
    revision: &str,
    version: &str,
    operation: &str,
    state: &Path,
) -> Result<()> {
    verify_source_identity(revision, version)?;
    let bundle_run = thread::scope(|scope| {
        let crates_handle =
            scope.spawn(|| github::publish_prism(prism_root, revision, version, state));
        let bundle_result = (|| -> Result<super::super::release_prerequisites::Run> {
            let workflow = foundation_bundle_workflow(prism_root, revision, operation, state)?;
            let run = if let Some(run) = workflow.prior_run()? {
                run
            } else {
                let operation_id = deterministic_operation_id(operation, revision)?;
                workflow.require_main()?;
                workflow.dispatch(&[
                    "--raw-field",
                    &format!("inputs[expected_revision]={revision}"),
                    "--raw-field",
                    &format!("inputs[operation_id]={operation_id}"),
                ])?
            };
            workflow.wait(run)
        })();
        crates_handle
            .join()
            .map_err(|_| "Prism crate publication thread failed unexpectedly.")??;
        bundle_result
    })?;

    let artifact_name = format!("prism-inference-{version}-{TARGET}");
    let download_scratch = ScratchDir::new("Bonsai-PrismArtifact")?;
    let download_dir = download_scratch
        .path()
        .to_str()
        .ok_or("Artifact download directory must be UTF-8.")?;
    run(
        prism_root,
        "gh",
        &[
            "run",
            "download",
            &bundle_run.id.to_string(),
            "--repo",
            PRISM_REPOSITORY,
            "--name",
            &artifact_name,
            "--dir",
            download_dir,
        ],
    )?;
    let zip_path = download_scratch.path().join(format!("{artifact_name}.zip"));
    let receipt_path = download_scratch
        .path()
        .join(format!("{artifact_name}.receipt.json"));
    if !zip_path.is_file() || !receipt_path.is_file() {
        return Err(format!(
            "Foundation bundle artifact {artifact_name} is missing its .zip or .receipt.json."
        ));
    }

    let pin = generate_runtime_lock(
        runner_root,
        state,
        &receipt_path,
        &zip_path,
        revision,
        version,
        bundle_run.id,
        bundle_run.run_attempt,
    )?;
    ensure_prism_prerelease(
        prism_root,
        revision,
        version,
        &zip_path,
        &receipt_path,
        &pin,
    )
}

pub(super) fn verify_staged_runtime_lock(
    state: &Path,
    expected_version: &str,
    expected_commit: &str,
) -> Result<VerifiedRuntimePin> {
    let lock_bytes = read_bounded(
        &state.join(RUNTIME_LOCK_STATE),
        MAX_LOCK_BYTES,
        "Staged Prism runtime lock is missing or oversized.",
    )?;
    verify_lock_bytes(&lock_bytes, expected_version, expected_commit)
}

fn update_pins_text(original: &str, pin: &VerifiedRuntimePin) -> Result<String> {
    let mut document: Value =
        serde_json::from_str(original).map_err(|error| format!("{PINS_PATH}: {error}"))?;
    let object = document
        .as_object_mut()
        .ok_or_else(|| format!("{PINS_PATH} must be a JSON object."))?;
    if object.get("schemaVersion").and_then(Value::as_u64) != Some(1) {
        return Err(format!("{PINS_PATH} must have schemaVersion 1."));
    }
    object.insert(
        "rustSource".into(),
        serde_json::json!({
            "commit": pin.source_commit,
            "url": pin.source_url,
            "bytes": pin.source_bytes,
            "sha256": pin.source_sha256,
        }),
    );
    let mut formatted =
        serde_json::to_string_pretty(&document).map_err(|error| error.to_string())?;
    if original.ends_with('\n') {
        formatted.push('\n');
    }
    if original.contains("\r\n") {
        formatted = formatted.replace('\n', "\r\n");
    }
    Ok(formatted)
}

pub(super) fn apply_runner_updates(
    runner_worktree: &Path,
    prism_state: &Path,
    expected_version: &str,
    expected_commit: &str,
) -> Result<Vec<String>> {
    let lock_bytes = read_bounded(
        &prism_state.join(RUNTIME_LOCK_STATE),
        MAX_LOCK_BYTES,
        "Staged Prism runtime lock is missing or oversized.",
    )?;
    let pin = verify_lock_bytes(&lock_bytes, expected_version, expected_commit)?;

    let lock_dest = runner_worktree.join(RUNTIME_LOCK);
    let mut lock_text =
        String::from_utf8(lock_bytes).map_err(|error| format!("{RUNTIME_LOCK}: {error}"))?;
    if let Ok(existing_lock) = fs::read_to_string(&lock_dest) {
        if existing_lock.ends_with('\n') && !lock_text.ends_with('\n') {
            lock_text.push('\n');
        }
        if existing_lock.contains("\r\n") && !lock_text.contains("\r\n") {
            lock_text = lock_text.replace('\n', "\r\n");
        }
    }
    fs::write(&lock_dest, lock_text.as_bytes()).map_err(|error| error.to_string())?;

    let pins_dest = runner_worktree.join(PINS_PATH);
    let pins_bytes = read_bounded(
        &pins_dest,
        MAX_PINS_BYTES,
        "Native reference pins oversized.",
    )?;
    let pins_original =
        String::from_utf8(pins_bytes).map_err(|error| format!("{PINS_PATH}: {error}"))?;
    let pins_updated = update_pins_text(&pins_original, &pin)?;
    fs::write(&pins_dest, pins_updated.as_bytes()).map_err(|error| error.to_string())?;

    Ok(vec![RUNTIME_LOCK.to_owned(), PINS_PATH.to_owned()])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_operation_id_matches_foundation_bundle_constraints() -> Result<()> {
        let rev = "1a294b88969dc120e4a5402588a4319140e12198";
        let id = deterministic_operation_id("release-2026-12", rev)?;
        assert_eq!(id, "1a294b88-release-2026-12");
        assert!(id.len() <= 48);
        assert!(
            id.chars()
                .next()
                .is_some_and(|ch| ch.is_ascii_alphanumeric())
        );

        let long_op = "a".repeat(48);
        let truncated = deterministic_operation_id(&long_op, rev)?;
        assert_eq!(truncated.len(), 48);
        assert!(truncated.starts_with("1a294b88-"));
        assert!(deterministic_operation_id("bad op", rev).is_err());
        assert!(deterministic_operation_id("ok", "short").is_err());
        Ok(())
    }

    #[test]
    fn update_pins_text_updates_only_rust_source_and_preserves_crlf() -> Result<()> {
        let original = concat!(
            "{\r\n",
            "  \"schemaVersion\": 1,\r\n",
            "  \"nativeSource\": {\r\n",
            "    \"commit\": \"73bfe6cc485554822f80c473a3c0c4f25e80f41b\"\r\n",
            "  },\r\n",
            "  \"rustSource\": {\r\n",
            "    \"commit\": \"0000000000000000000000000000000000000000\",\r\n",
            "    \"url\": \"https://example.invalid/old.zip\",\r\n",
            "    \"bytes\": 1,\r\n",
            "    \"sha256\": \"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"\r\n",
            "  }\r\n",
            "}\r\n",
        );
        let pin = VerifiedRuntimePin {
            asset_filename: "prism-inference-0.1.50-aarch64-pc-windows-msvc.zip".into(),
            asset_bytes: 1234,
            asset_sha256: "b".repeat(64),
            source_commit: "c".repeat(40),
            source_url: format!(
                "https://github.com/symbiogenesis/prism-inference/archive/{}.zip",
                "c".repeat(40)
            ),
            source_bytes: 5678,
            source_sha256: "d".repeat(64),
        };
        let updated = update_pins_text(original, &pin)?;
        assert!(updated.ends_with("\r\n"));
        let parsed: Value = serde_json::from_str(&updated).map_err(|error| error.to_string())?;
        assert_eq!(
            parsed["nativeSource"]["commit"],
            "73bfe6cc485554822f80c473a3c0c4f25e80f41b"
        );
        assert_eq!(parsed["rustSource"]["commit"], pin.source_commit);
        assert_eq!(parsed["rustSource"]["url"], pin.source_url);
        assert_eq!(parsed["rustSource"]["bytes"], 5678);
        assert_eq!(parsed["rustSource"]["sha256"], pin.source_sha256);
        Ok(())
    }

    #[test]
    fn verify_file_digest_accepts_exact_bytes_and_rejects_tamper() -> Result<()> {
        let scratch = ScratchDir::new("Bonsai-PrismDigestTest")?;
        let file = scratch.path().join("bundle.zip");
        let payload = b"synthetic prism bundle zip payload";
        fs::write(&file, payload).map_err(|error| error.to_string())?;
        let (bytes, sha256) = hash_file_bounded(&file, MAX_ZIP_BYTES)?;
        verify_file_digest(&file, bytes, &sha256)?;
        assert!(verify_file_digest(&file, bytes + 1, &sha256).is_err());
        assert!(verify_file_digest(&file, bytes, &"0".repeat(64)).is_err());
        Ok(())
    }

    #[cfg(feature = "github-api")]
    #[test]
    fn archive_redirect_allows_only_github_and_codeload_https() {
        assert!(is_allowed_archive_redirect(
            "https://codeload.github.com/symbiogenesis/prism-inference/zip/abc"
        ));
        assert!(is_allowed_archive_redirect(
            "https://github.com/symbiogenesis/prism-inference/archive/abc.zip"
        ));
        assert!(!is_allowed_archive_redirect(
            "http://codeload.github.com/symbiogenesis/prism-inference/zip/abc"
        ));
        assert!(!is_allowed_archive_redirect(
            "https://evil.example/archive.zip"
        ));
    }

    #[test]
    fn apply_runner_updates_writes_lock_and_pins_into_worktree() -> Result<()> {
        let scratch = ScratchDir::new("Bonsai-ApplyRuntimeUpdates")?;
        let worktree = scratch.path().join("worktree");
        let state = scratch.path().join("state");
        fs::create_dir_all(worktree.join("config")).map_err(|e| e.to_string())?;
        fs::create_dir_all(worktree.join("tools/native-reference")).map_err(|e| e.to_string())?;
        fs::create_dir_all(&state).map_err(|e| e.to_string())?;

        let commit = "1a294b88969dc120e4a5402588a4319140e12198";
        let version = "0.1.50";
        let filename = format!("prism-inference-{version}-{TARGET}.zip");
        let candidate = serde_json::json!({
            "schemaVersion": 1,
            "package": "prism-inference",
            "version": version,
            "repository": "https://github.com/symbiogenesis/prism-inference",
            "commit": commit,
            "target": TARGET,
            "release": format!("v{version}"),
            "asset": {
                "filename": filename,
                "url": format!("https://github.com/symbiogenesis/prism-inference/releases/download/v{version}/{filename}"),
                "bytes": 4096,
                "sha256": "b".repeat(64),
            },
            "files": [{"name": "prism-inference.exe", "bytes": 2048, "sha256": "c".repeat(64)}],
            "Source": {
                "Repository": "https://github.com/symbiogenesis/prism-inference",
                "Commit": commit,
                "Url": format!("https://github.com/symbiogenesis/prism-inference/archive/{commit}.zip"),
                "Bytes": 8192,
                "Sha256": "d".repeat(64),
            }
        });
        fs::write(
            state.join(RUNTIME_LOCK_STATE),
            serde_json::to_vec_pretty(&candidate).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        fs::write(worktree.join(RUNTIME_LOCK), "{}\n").map_err(|e| e.to_string())?;
        fs::write(
            worktree.join(PINS_PATH),
            "{\n  \"schemaVersion\": 1,\n  \"nativeSource\": {},\n  \"rustSource\": {}\n}\n",
        )
        .map_err(|e| e.to_string())?;

        let updated = apply_runner_updates(&worktree, &state, version, commit)?;
        assert_eq!(updated, vec![RUNTIME_LOCK.to_owned(), PINS_PATH.to_owned()]);
        let lock_text =
            fs::read_to_string(worktree.join(RUNTIME_LOCK)).map_err(|e| e.to_string())?;
        assert!(lock_text.ends_with('\n'));
        let verified = verify_lock_bytes(lock_text.as_bytes(), version, commit)?;
        assert_eq!(verified.source_bytes, 8192);
        let pins: Value = serde_json::from_str(
            &fs::read_to_string(worktree.join(PINS_PATH)).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        assert_eq!(pins["rustSource"]["commit"], commit);
        assert_eq!(pins["rustSource"]["bytes"], 8192);
        Ok(())
    }

    #[test]
    fn inference_lock_scratch_paths_handles_non_existent_leaf_files() -> Result<()> {
        let scratch = ScratchDir::new("Bonsai-InferenceLockPaths")?;
        let paths = inference_lock_scratch_paths(scratch.path())?;
        assert!(!paths.source_archive.exists());
        assert!(!paths.candidate_output.exists());
        assert!(!paths.request_path.exists());
        assert_eq!(
            paths.source_archive.file_name().and_then(|n| n.to_str()),
            Some("source.zip")
        );
        assert_eq!(
            paths.candidate_output.file_name().and_then(|n| n.to_str()),
            Some("runtime-lock.json")
        );
        assert_eq!(
            paths.request_path.file_name().and_then(|n| n.to_str()),
            Some("request.json")
        );
        Ok(())
    }

    #[test]
    fn verify_inference_lock_report_rejects_malformed_and_cleans_unverified_dir() -> Result<()> {
        assert!(verify_inference_lock_report("not-json").is_err());
        assert!(verify_inference_lock_report("").is_err());

        let scratch = ScratchDir::new("Bonsai-VerifyReportCleanup")?;
        let unverified_dir = scratch.path().join("verify-unverified");
        fs::create_dir_all(&unverified_dir).map_err(|e| e.to_string())?;
        let unverified_payload = serde_json::json!({
            "Verified": false,
            "VerificationDirectory": unverified_dir.to_string_lossy(),
        })
        .to_string();
        assert!(verify_inference_lock_report(&unverified_payload).is_err());
        assert!(!unverified_dir.exists());

        let verified_dir = scratch.path().join("verify-ok");
        fs::create_dir_all(&verified_dir).map_err(|e| e.to_string())?;
        let verified_payload = serde_json::json!({
            "Verified": true,
            "VerificationDirectory": verified_dir.to_string_lossy(),
        })
        .to_string();
        verify_inference_lock_report(&verified_payload)?;
        assert!(!verified_dir.exists());
        Ok(())
    }
}
