//! Verification of the independently published Prism runtime and retained receipt.

use std::path::Path;

use bonsai_native_hash::hash_bytes;
use serde::Deserialize;
use serde_json::Value;

use super::{
    PRISM_REPOSITORY, api, capture, is_lower_hex, require_release_tag, verify_source_identity,
};
use crate::Result;
use crate::impact::workspace::read_bounded;

const REPOSITORY: &str = "https://github.com/symbiogenesis/prism-inference";
const TARGET: &str = "aarch64-pc-windows-msvc";
pub(in super::super) const LOCK: &str = "config/prism-inference.lock.json";
const MAX_METADATA: u64 = 128 * 1024;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct RuntimePin {
    schema_version: u32,
    package: String,
    version: String,
    repository: String,
    commit: String,
    target: String,
    release: String,
    asset: LockedAsset,
    files: Vec<FileIdentity>,
    #[serde(rename = "Source")]
    source: SourceArchive,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LockedAsset {
    filename: String,
    url: String,
    bytes: u64,
    sha256: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase", deny_unknown_fields)]
struct SourceArchive {
    repository: String,
    commit: String,
    url: String,
    bytes: u64,
    sha256: String,
}

#[derive(Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct FileIdentity {
    #[serde(alias = "Name")]
    name: String,
    #[serde(alias = "Bytes")]
    bytes: u64,
    #[serde(alias = "Sha256")]
    sha256: String,
}

impl RuntimePin {
    fn decode(bytes: &[u8]) -> Result<Self> {
        let document: Value =
            serde_json::from_slice(bytes).map_err(|error| format!("{LOCK}: {error}"))?;
        if !document["asset"].is_object()
            || !document["Source"].is_object()
            || document["files"]
                .as_array()
                .is_none_or(|files| files.iter().any(|file| !file.is_object()))
        {
            return Err(format!(
                "{LOCK}: malformed Prism runtime lock identity objects."
            ));
        }
        let pin: Self =
            serde_json::from_slice(bytes).map_err(|error| format!("{LOCK}: {error}"))?;
        verify_source_identity(&pin.commit, &pin.version)?;
        if pin.schema_version != 1
            || pin.package != "prism-inference"
            || pin.repository != REPOSITORY
            || pin.source.repository != REPOSITORY
            || pin.commit.bytes().all(|byte| byte == b'0')
            || pin.source.commit != pin.commit
            || pin.target != TARGET
            || pin.release != format!("v{}", pin.version)
            || pin.asset.filename != format!("prism-inference-{}-{TARGET}.zip", pin.version)
            || pin.asset.url != pin.download_url(&pin.asset.filename)
            || pin.asset.bytes == 0
            || pin.asset.bytes > 1024 * 1024 * 1024
            || !is_lower_hex(&pin.asset.sha256, 64)
            || pin.source.url != format!("{REPOSITORY}/archive/{}.zip", pin.commit)
            || pin.source.bytes == 0
            || pin.source.bytes > 256 * 1024 * 1024
            || !is_lower_hex(&pin.source.sha256, 64)
        {
            return Err(format!(
                "{LOCK}: inconsistent Prism runtime and source identities."
            ));
        }
        Ok(pin)
    }

    fn download_url(&self, filename: &str) -> String {
        format!("{REPOSITORY}/releases/download/{}/{filename}", self.release)
    }
}

pub(in super::super) struct VerifiedRuntimePin {
    pub(in super::super) version: String,
    pub(in super::super) asset_bytes: u64,
    pub(in super::super) asset_sha256: String,
    pub(in super::super) source_commit: String,
    pub(in super::super) source_url: String,
    pub(in super::super) source_bytes: u64,
    pub(in super::super) source_sha256: String,
}

pub(in super::super) fn verify_lock_bytes(
    bytes: &[u8],
    expected_version: &str,
    expected_commit: &str,
) -> Result<VerifiedRuntimePin> {
    checked_pin(bytes, expected_version, expected_commit).map(verified_pin)
}

fn checked_pin(bytes: &[u8], expected_version: &str, expected_commit: &str) -> Result<RuntimePin> {
    let pin = RuntimePin::decode(bytes)?;
    if pin.version != expected_version || pin.commit != expected_commit {
        return Err(format!(
            "{LOCK}: expected Prism runtime v{expected_version} at {expected_commit}, found v{} at {}.",
            pin.version, pin.commit
        ));
    }
    Ok(pin)
}

// Bind both the saved lock and its ZIP to the same release before Runner
// preparation. The committed pin and independent receipt are checked again
// before push.
pub(in super::super) fn verify_published_lock(
    release: &Value,
    bytes: &[u8],
    version: &str,
    revision: &str,
) -> Result<VerifiedRuntimePin> {
    let pin = checked_pin(bytes, version, revision)?;
    let release = PublishedRelease::deserialize(release)
        .map_err(|error| format!("Prism release metadata: {error}"))?;
    let filename = format!("prism-inference-{version}-{TARGET}.lock.json");
    let lock = release.verify_bundle(&pin, &filename)?;
    let digest = hash_bytes(bytes).map_err(|error| error.to_string())?;
    if u64::try_from(bytes.len()).ok() != Some(lock.size)
        || lock.digest != format!("sha256:{}", const_hex::encode(digest))
    {
        return Err("Prism runtime lock differs from the published GitHub asset.".into());
    }
    Ok(verified_pin(pin))
}

fn verified_pin(pin: RuntimePin) -> VerifiedRuntimePin {
    VerifiedRuntimePin {
        version: pin.version,
        asset_bytes: pin.asset.bytes,
        asset_sha256: pin.asset.sha256,
        source_commit: pin.source.commit,
        source_url: pin.source.url,
        source_bytes: pin.source.bytes,
        source_sha256: pin.source.sha256,
    }
}

pub(in super::super) fn local_runtime_pin(root: &Path) -> Result<VerifiedRuntimePin> {
    let bytes = read_bounded(
        &root.join(LOCK),
        MAX_METADATA,
        "Prism runtime lock is oversized.",
    )?;
    RuntimePin::decode(&bytes).map(verified_pin)
}

pub(in crate::command) fn committed_prism_revision(root: &Path, revision: &str) -> Result<String> {
    Ok(committed_pin(root, revision)?.commit)
}

fn committed_pin(root: &Path, revision: &str) -> Result<RuntimePin> {
    if !is_lower_hex(revision, 40) {
        return Err("Prism runtime verification requires a full Runner source SHA.".into());
    }
    let object = format!("{revision}:{LOCK}");
    let git = |arg| {
        capture(
            root,
            "git",
            &["--no-replace-objects", "cat-file", arg, &object],
        )
    };
    let size: u64 = git("-s")?
        .trim()
        .parse()
        .map_err(|_| "Invalid committed Prism runtime lock size.")?;
    if size == 0 || size > MAX_METADATA {
        return Err("Committed Prism runtime lock is empty or oversized.".into());
    }
    RuntimePin::decode(git("blob")?.as_bytes())
}

#[derive(Deserialize)]
struct PublishedRelease {
    tag_name: String,
    html_url: String,
    draft: bool,
    published_at: Option<String>,
    assets: Vec<PublishedAsset>,
}

#[derive(Deserialize)]
struct PublishedAsset {
    id: u64,
    name: String,
    state: String,
    size: u64,
    digest: String,
    browser_download_url: String,
}

impl PublishedRelease {
    fn asset(&self, pin: &RuntimePin, filename: &str) -> Result<&PublishedAsset> {
        let mut matching = self.assets.iter().filter(|asset| asset.name == filename);
        let asset = matching
            .next()
            .ok_or_else(|| format!("Published Prism runtime is missing {filename}."))?;
        if matching.next().is_some()
            || asset.id == 0
            || asset.state != "uploaded"
            || asset.size == 0
            || !asset
                .digest
                .strip_prefix("sha256:")
                .is_some_and(|digest| is_lower_hex(digest, 64))
            || asset.browser_download_url != pin.download_url(filename)
        {
            return Err(format!(
                "Invalid or duplicate Prism release asset {filename}."
            ));
        }
        Ok(asset)
    }

    fn verify_bundle(&self, pin: &RuntimePin, metadata_name: &str) -> Result<&PublishedAsset> {
        if self.draft
            || self.published_at.as_deref().is_none_or(str::is_empty)
            || self.tag_name != pin.release
            || self.html_url != format!("{REPOSITORY}/releases/tag/{}", pin.release)
        {
            return Err(
                "GitHub did not return the published Prism runtime for the reviewed tag.".into(),
            );
        }
        let bundle = self.asset(pin, &pin.asset.filename)?;
        if bundle.size != pin.asset.bytes || bundle.digest != format!("sha256:{}", pin.asset.sha256)
        {
            return Err("Published Prism runtime bundle differs from its reviewed lock.".into());
        }
        let metadata = self.asset(pin, metadata_name)?;
        if metadata.id == bundle.id || metadata.size > MAX_METADATA {
            return Err("Published Prism metadata has an invalid identity or size.".into());
        }
        Ok(metadata)
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct BundleReceipt {
    schema_version: u32,
    repository: String,
    source_revision: String,
    version: String,
    target: String,
    run_id: Value,
    run_attempt: Value,
    files: Vec<FileIdentity>,
    archive: FileIdentity,
}

fn positive_number(value: &Value) -> bool {
    value
        .as_u64()
        .or_else(|| {
            value
                .as_str()
                .filter(|text| {
                    !text.starts_with('0') && text.bytes().all(|byte| byte.is_ascii_digit())
                })
                .and_then(|text| text.parse().ok())
        })
        .is_some_and(|number| number > 0)
}

fn verify_receipt(pin: &RuntimePin, published: &PublishedAsset, bytes: &[u8]) -> Result<()> {
    let digest = hash_bytes(bytes).map_err(|error| error.to_string())?;
    if u64::try_from(bytes.len()).ok() != Some(published.size)
        || format!("sha256:{}", const_hex::encode(digest)) != published.digest
    {
        return Err("Downloaded Prism runtime receipt differs from its GitHub asset.".into());
    }
    let document: Value =
        serde_json::from_slice(bytes).map_err(|error| format!("Prism runtime receipt: {error}"))?;
    if !document["Archive"].is_object()
        || document["Files"]
            .as_array()
            .is_none_or(|files| files.iter().any(|file| !file.is_object()))
    {
        return Err("Malformed Prism runtime receipt identity objects.".into());
    }
    let receipt: BundleReceipt =
        serde_json::from_slice(bytes).map_err(|error| format!("Prism runtime receipt: {error}"))?;
    if receipt.schema_version != 1
        || receipt.repository != REPOSITORY
        || receipt.source_revision != pin.commit
        || receipt.version != pin.version
        || receipt.target != TARGET
        || receipt.archive.name != pin.asset.filename
        || receipt.archive.bytes != pin.asset.bytes
        || receipt.archive.sha256 != pin.asset.sha256
        || receipt.files != pin.files
        || !positive_number(&receipt.run_id)
        || !positive_number(&receipt.run_attempt)
    {
        return Err(
            "Published Prism runtime receipt differs from the reviewed source or bundle.".into(),
        );
    }
    Ok(())
}

pub(in super::super) fn verify_prism_runtime(
    prism_root: &Path,
    runner_root: &Path,
    runner_revision: &str,
    version: &str,
    prism_revision: &str,
) -> Result<()> {
    verify_source_identity(prism_revision, version)?;
    let pin = committed_pin(runner_root, runner_revision)?;
    if pin.version != version || pin.commit != prism_revision {
        return Err(format!(
            "Runner source {runner_revision} must pin the verified Prism runtime v{version} at {prism_revision}."
        ));
    }
    require_release_tag(prism_root, PRISM_REPOSITORY, &pin.release, prism_revision)?;
    let release: PublishedRelease = api(
        prism_root,
        PRISM_REPOSITORY,
        &format!("releases/tags/{}", pin.release),
    )?;
    let receipt_name = format!("prism-inference-{version}-{TARGET}.receipt.json");
    let published_receipt = release.verify_bundle(&pin, &receipt_name)?;
    let receipt = super::read_github(
        prism_root,
        &[
            "release",
            "download",
            &pin.release,
            "--repo",
            PRISM_REPOSITORY,
            "--pattern",
            &receipt_name,
            "--output",
            "-",
        ],
    )?;
    verify_receipt(&pin, published_receipt, receipt.as_bytes())
}

#[cfg(test)]
mod tests {
    use std::fs;

    use serde_json::json;

    use super::*;
    use crate::impact::workspace::ScratchDir;

    fn runtime_lock_fixture() -> Value {
        let version = "0.1.58";
        let release = format!("v{version}");
        let commit = "a".repeat(40);
        let filename = format!("prism-inference-{version}-{TARGET}.zip");
        json!({
            "schemaVersion": 1,
            "package": "prism-inference",
            "version": version,
            "repository": REPOSITORY,
            "commit": commit,
            "target": TARGET,
            "release": release,
            "asset": {
                "filename": filename,
                "url": format!("{REPOSITORY}/releases/download/{release}/{filename}"),
                "bytes": 1024,
                "sha256": "b".repeat(64),
            },
            "files": [{"name": "prism-inference.exe", "bytes": 512, "sha256": "c".repeat(64)}],
            "Source": {
                "Repository": REPOSITORY,
                "Commit": commit,
                "Url": format!("{REPOSITORY}/archive/{commit}.zip"),
                "Bytes": 2048,
                "Sha256": "d".repeat(64),
            },
        })
    }

    #[test]
    fn runtime_lock_is_read_from_the_reviewed_commit() -> Result<()> {
        let scratch = ScratchDir::new("BonsaiRuntimeRelease")?;
        let root = scratch.path();
        let git = |args: &[&str]| capture(root, "git", args);
        git(&["init"])?;
        fs::create_dir(root.join("config")).map_err(|error| error.to_string())?;
        let mut lock = runtime_lock_fixture();
        fs::write(
            root.join(LOCK),
            serde_json::to_vec(&lock).map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        let revision = local_runtime_pin(root)?.source_commit;
        git(&["add", "--", LOCK])?;
        git(&[
            "-c",
            "user.name=Release Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "--no-gpg-sign",
            "-m",
            "Fixture",
        ])?;
        let head = git(&["rev-parse", "HEAD"])?;
        let pin = committed_pin(root, head.trim())?;
        lock["Source"]["Commit"] = json!("f".repeat(40));
        fs::write(
            root.join(LOCK),
            serde_json::to_vec(&lock).map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        assert!(local_runtime_pin(root).is_err());
        assert_eq!(committed_pin(root, head.trim())?.commit, revision);
        let offline = crate::command::run(&[
            "source-readiness".into(),
            "--root".into(),
            root.as_os_str().into(),
            "--revision".into(),
            head.trim().into(),
        ])?;
        let report: Value = serde_json::from_str(&offline).map_err(|e| e.to_string())?;
        assert_eq!(report["workflows"][2]["revision"], revision);
        assert_eq!(report["workflows"][2]["status"], "pending");
        assert_eq!(
            report["missingInputs"],
            json!(["--source-checks", "--foundation", "--prism-foundation"])
        );
        let error = verify_prism_runtime(root, root, head.trim(), &pin.version, &"e".repeat(40))
            .err()
            .ok_or("A runtime lock for another source was accepted.")?;
        assert!(error.contains("must pin the verified Prism runtime"));
        Ok(())
    }

    #[test]
    fn published_runtime_requires_its_matching_bundle_and_receipt() -> Result<()> {
        let lock = runtime_lock_fixture();
        let pin =
            RuntimePin::decode(&serde_json::to_vec(&lock).map_err(|error| error.to_string())?)?;
        let receipt_name = format!("prism-inference-{}-{TARGET}.receipt.json", pin.version);
        let mut receipt = json!({
            "SchemaVersion": 1,
            "Repository": REPOSITORY,
            "SourceRevision": pin.commit,
            "Version": pin.version,
            "Target": TARGET,
            "Files": lock["files"],
            "Archive": { "Name": pin.asset.filename, "Bytes": pin.asset.bytes, "Sha256": pin.asset.sha256 },
            "RunId": "123",
            "RunAttempt": 2,
        });
        let bytes = serde_json::to_vec(&receipt).map_err(|error| error.to_string())?;
        let digest = hash_bytes(&bytes).map_err(|error| error.to_string())?;
        let response = json!({
            "tag_name": pin.release,
            "html_url": format!("{REPOSITORY}/releases/tag/{}", pin.release),
            "draft": false,
            "published_at": "2026-11-30T00:00:00Z",
            "assets": [
                { "id": 1, "name": pin.asset.filename, "state": "uploaded", "size": pin.asset.bytes,
                  "digest": format!("sha256:{}", pin.asset.sha256), "browser_download_url": pin.asset.url },
                { "id": 2, "name": receipt_name, "state": "uploaded", "size": bytes.len(),
                  "digest": format!("sha256:{}", const_hex::encode(digest)), "browser_download_url": pin.download_url(&receipt_name) },
            ]
        });
        let mut with_lock = response.clone();
        let lock_name = format!("prism-inference-{}-{TARGET}.lock.json", pin.version);
        let lock_bytes = lock.to_string();
        let lock_digest = hash_bytes(lock_bytes.as_bytes()).map_err(|error| error.to_string())?;
        let lock_asset = json!({
            "id":3, "name":lock_name, "state":"uploaded", "size":lock_bytes.len(),
            "digest":format!("sha256:{}", const_hex::encode(lock_digest)),
            "browser_download_url":pin.download_url(&lock_name)
        });
        let verify = |catalog: &Value, bytes: &str| {
            verify_published_lock(catalog, bytes.as_bytes(), &pin.version, &pin.commit)
        };
        assert!(verify(&with_lock, &lock_bytes).is_err());
        with_lock["assets"]
            .as_array_mut()
            .ok_or("Expected assets.")?
            .push(lock_asset.clone());
        verify(&with_lock, &lock_bytes)?;
        let altered = lock_bytes.replace(&"d".repeat(64), &"e".repeat(64));
        assert!(verify(&with_lock, &altered).is_err());
        with_lock["assets"]
            .as_array_mut()
            .ok_or("Expected assets.")?
            .push(lock_asset);
        assert!(verify(&with_lock, &lock_bytes).is_err());
        let mut release: PublishedRelease =
            serde_json::from_value(response).map_err(|error| error.to_string())?;
        verify_receipt(&pin, release.verify_bundle(&pin, &receipt_name)?, &bytes)?;
        release.draft = true;
        assert!(release.verify_bundle(&pin, &receipt_name).is_err());
        release.draft = false;
        release.assets[0].size += 1;
        assert!(release.verify_bundle(&pin, &receipt_name).is_err());
        release.assets[0].size -= 1;
        receipt["SourceRevision"] = json!("f".repeat(40));
        let other = serde_json::to_vec(&receipt).map_err(|error| error.to_string())?;
        let digest = hash_bytes(&other).map_err(|error| error.to_string())?;
        release.assets[1].digest = format!("sha256:{}", const_hex::encode(digest));
        assert!(verify_receipt(&pin, release.verify_bundle(&pin, &receipt_name)?, &other).is_err());
        release.assets.pop();
        assert!(release.verify_bundle(&pin, &receipt_name).is_err());
        Ok(())
    }
}
