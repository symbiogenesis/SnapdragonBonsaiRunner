//! Release identity, local checkout, and remote tag validation.

use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::json;

use crate::Result;

use super::coordinated_release::manifests::{validate_runner_version, version_numbers};

const USAGE: &str = "Usage: bonsai-ci release-validate --root PATH [--tag TAG] [--expected-revision SHA] [--repository OWNER/REPO] [--check-remote]";
const MAX_CARGO_TOML_BYTES: u64 = 4 * 1024 * 1024;
#[cfg(feature = "github-api")]
const MAX_RELEASE_PAGES: usize = 50;

#[derive(Debug, PartialEq, Eq)]
pub(super) struct ReleaseIdentity {
    pub(super) version: String,
    pub(super) tag: String,
}

pub(super) fn resolve_release_identity(manifest_text: &str, tag: &str) -> Result<ReleaseIdentity> {
    let parsed: toml::Value = toml::from_str(manifest_text)
        .map_err(|error| format!("Invalid Cargo.toml manifest: {error}"))?;
    let version = parsed
        .get("workspace")
        .and_then(|workspace| workspace.get("package"))
        .and_then(|package| package.get("version"))
        .and_then(toml::Value::as_str)
        .ok_or("Cargo.toml must declare one workspace.package.version.")?;
    if version_numbers(version).is_err() {
        return Err(format!(
            "Workspace version '{version}' must use canonical MAJOR.MINOR.PATCH."
        ));
    }
    validate_runner_version(version)?;

    let expected = format!("v{version}");
    let normalized = if tag.is_empty() {
        expected.clone()
    } else if version_numbers(tag).is_ok() {
        format!("v{tag}")
    } else if let Some(rest) = tag.strip_prefix('v')
        && version_numbers(rest).is_ok()
    {
        tag.to_owned()
    } else {
        return Err("Release tag must use vMAJOR.MINOR.PATCH without a prerelease suffix.".into());
    };
    if normalized != expected {
        return Err(format!(
            "Release tag '{normalized}' does not match workspace version '{version}'; expected '{expected}'. Omit the tag to use the workspace version, or update the workspace version first."
        ));
    }
    Ok(ReleaseIdentity {
        version: version.to_owned(),
        tag: normalized,
    })
}

fn is_valid_repository(repository: &str) -> bool {
    let Some((owner, name)) = repository.split_once('/') else {
        return false;
    };
    let valid_part = |part: &str| {
        !part.is_empty()
            && part != "."
            && part != ".."
            && part
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
    };
    !name.contains('/') && valid_part(owner) && valid_part(name)
}

fn git_output(root: &Path, arguments: &[&str]) -> Result<String> {
    let output = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(arguments)
        .output()
        .map_err(|error| format!("Failed to invoke git: {error}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "git {} failed ({}): {}",
            arguments.join(" "),
            output.status,
            stderr.trim()
        ));
    }
    String::from_utf8(output.stdout)
        .map(|text| text.trim().to_owned())
        .map_err(|error| format!("Git output is not valid UTF-8: {error}"))
}

#[cfg(feature = "github-api")]
fn ensure_remote_tag_absent(repository: &str, tag: &str) -> Result<()> {
    let token = std::env::var("GITHUB_TOKEN")
        .or_else(|_| std::env::var("GH_TOKEN"))
        .ok()
        .filter(|value| !value.trim().is_empty())
        .ok_or("GITHUB_TOKEN or GH_TOKEN is required for --check-remote.")?;
    let agent = super::github_agent();
    for page in 1..=MAX_RELEASE_PAGES {
        let url =
            format!("https://api.github.com/repos/{repository}/releases?per_page=100&page={page}");
        let value = super::github_get_json(
            &agent,
            &url,
            &token,
            "bonsai-release-validate",
            "GitHub releases API unavailable.",
            "GitHub releases response unavailable.",
            "Malformed GitHub releases response.",
        )?;
        let releases = value
            .as_array()
            .ok_or("GitHub releases response must be a JSON array.")?;
        if releases
            .iter()
            .any(|release| release["tag_name"].as_str() == Some(tag))
        {
            return Err("A draft or published release already exists for this tag.".into());
        }
        if releases.len() < 100 {
            return Ok(());
        }
    }
    Err("GitHub releases catalog pagination exceeded bound.".into())
}

#[cfg(not(feature = "github-api"))]
fn ensure_remote_tag_absent(_repository: &str, _tag: &str) -> Result<()> {
    Err("Remote release verification requires github-api support.".into())
}

/// Run the offline release checks against a materialized source tree, even if
/// the outgoing diff did not select workflow validation for an ordinary push.
pub(super) fn verify_release_source(root: &Path, tag: &str) -> Result<()> {
    local_release_identity(root, tag)?;
    super::workflow_contracts::verify_foundation_handoff(root, false)?;
    super::workflow_contracts::verify_source_checks_workflow(root)
}

fn local_release_identity(root: &Path, tag: &str) -> Result<ReleaseIdentity> {
    let manifest_bytes = crate::impact::workspace::read_bounded(
        &root.join("Cargo.toml"),
        MAX_CARGO_TOML_BYTES,
        "Cargo.toml exceeds byte bound.",
    )?;
    let manifest_text = String::from_utf8(manifest_bytes)
        .map_err(|error| format!("Cargo.toml is not valid UTF-8: {error}"))?;
    let identity = resolve_release_identity(&manifest_text, tag)?;
    let readme_meta = fs::symlink_metadata(root.join("README.md"))
        .map_err(|_| "Reviewed README must be committed before dispatch.".to_owned())?;
    if readme_meta.file_type().is_symlink() || !readme_meta.is_file() {
        return Err("Reviewed README must be committed before dispatch.".into());
    }
    Ok(identity)
}

pub(super) fn run(arguments: &[OsString]) -> Result<String> {
    let mut cursor = super::ArgCursor::new(arguments, USAGE);
    cursor.skip_command()?;
    let mut root: Option<PathBuf> = None;
    let mut tag = String::new();
    let mut expected_revision: Option<String> = None;
    let mut repository: Option<String> = None;
    let mut check_remote = false;

    while let Some(flag) = cursor.next_flag()? {
        match flag {
            "--root" => root = Some(cursor.next_path()?),
            "--tag" => tag = cursor.next_str()?.to_owned(),
            "--expected-revision" => expected_revision = Some(cursor.next_str()?.to_owned()),
            "--repository" => repository = Some(cursor.next_str()?.to_owned()),
            "--check-remote" => check_remote = true,
            _ => return Err(USAGE.into()),
        }
    }
    let root = root.ok_or(USAGE)?;
    let identity = local_release_identity(&root, &tag)?;

    if let Some(revision) = expected_revision.filter(|value| !value.is_empty()) {
        if !crate::impact::workspace::is_lower_hex(&revision, 40) {
            return Err("Expected revision must be a 40-character lowercase Git commit ID.".into());
        }
        let head = git_output(&root, &["rev-parse", "HEAD"])?;
        if head != revision {
            return Err("Checkout differs from the dispatched source.".into());
        }
        let listed = git_output(&root, &["tag", "--list", &identity.tag])?;
        if !listed.is_empty() {
            let target = git_output(
                &root,
                &["rev-parse", &format!("{}^{{commit}}", identity.tag)],
            )?;
            if target != revision {
                return Err("Existing release tag points to different source.".into());
            }
        }
    }

    if check_remote {
        let repository = match repository.filter(|value| !value.is_empty()) {
            Some(value) => value,
            None => std::env::var("GITHUB_REPOSITORY")
                .map_err(|_| "GITHUB_REPOSITORY or --repository is required for --check-remote.")?,
        };
        if !is_valid_repository(&repository) {
            return Err("Invalid GitHub repository owner/name.".into());
        }
        ensure_remote_tag_absent(&repository, &identity.tag)?;
    }

    super::append_environment_file("GITHUB_OUTPUT", &format!("tag={}\n", identity.tag))?;
    Ok(json!({
        "version": identity.version,
        "tag": identity.tag,
    })
    .to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    const BASE_MANIFEST: &str = "\
[workspace]
members = []
[workspace.package]
version = \"0.1.0\"
edition = \"2024\"
[package]
version = \"9.9.9\"
";

    #[test]
    fn release_identity_accepts_canonical_manifests_and_tags() -> Result<()> {
        let lf = BASE_MANIFEST;
        let crlf = lf.replace('\n', "\r\n");
        for text in [lf, crlf.as_str()] {
            for tag in ["", "v0.1.0", "0.1.0"] {
                let identity = resolve_release_identity(text, tag)?;
                assert_eq!(identity.version, "0.1.0");
                assert_eq!(identity.tag, "v0.1.0");
            }
        }

        let next = resolve_release_identity(&lf.replace("0.1.0", "0.1.1"), "")?;
        assert_eq!(next.tag, "v0.1.1");

        let requested = resolve_release_identity(&lf.replace("0.1.0", "0.2.0"), "v0.2.0")?;
        assert_eq!(requested.version, "0.2.0");
        assert_eq!(requested.tag, "v0.2.0");

        let bare = resolve_release_identity(&lf.replace("0.1.0", "0.2.0"), "0.2.0")?;
        assert_eq!(bare.tag, "v0.2.0");

        let maximum = resolve_release_identity(&lf.replace("0.1.0", "255.255.65535"), "")?;
        assert_eq!(maximum.tag, "v255.255.65535");
        Ok(())
    }

    #[test]
    fn release_identity_rejects_mismatched_malformed_and_out_of_bounds_versions() {
        let mismatch = resolve_release_identity(BASE_MANIFEST, "v0.2.0")
            .err()
            .unwrap_or_default();
        assert!(
            mismatch.contains("'v0.2.0'")
                && mismatch.contains("'0.1.0'")
                && mismatch.contains("'v0.1.0'")
        );

        for (manifest, tag) in [
            (BASE_MANIFEST.to_owned(), "V0.1.0"),
            (BASE_MANIFEST.to_owned(), "v0.1.0-rc.1"),
            (BASE_MANIFEST.to_owned(), "v0.1.0 "),
            (BASE_MANIFEST.replace("[workspace.package]", "[other]"), ""),
            (
                BASE_MANIFEST.replace(
                    "version = \"0.1.0\"",
                    "version = \"0.1.0\"\nversion = \"0.1.0\"",
                ),
                "",
            ),
            (BASE_MANIFEST.replace("0.1.0", "0.01.0"), ""),
            (BASE_MANIFEST.replace("0.1.0", "256.0.0"), ""),
            (BASE_MANIFEST.replace("0.1.0", "1.256.0"), ""),
            (BASE_MANIFEST.replace("0.1.0", "1.0.65536"), ""),
        ] {
            assert!(
                resolve_release_identity(&manifest, tag).is_err(),
                "expected rejection for tag='{tag}' manifest={manifest}"
            );
        }
    }

    #[test]
    fn release_source_requires_the_reserved_tag_readme_and_workflow_handoff() -> Result<()> {
        let root = crate::command::test_workspace_root();
        let identity = local_release_identity(&root, "")?;
        verify_release_source(&root, &identity.tag)?;
        let scratch = crate::impact::workspace::ScratchDir::new("Bonsai-ReleaseSource")?;
        let source = scratch.path();
        fs::write(source.join("Cargo.toml"), BASE_MANIFEST).map_err(|error| error.to_string())?;
        for (tag, reason) in [("v0.2.0", "does not match"), ("v0.1.0", "README")] {
            let error = verify_release_source(source, tag).err().unwrap_or_default();
            assert!(error.contains(reason), "{error}");
        }
        fs::write(source.join("README.md"), "readme\n").map_err(|error| error.to_string())?;
        let error = verify_release_source(source, "v0.1.0")
            .err()
            .unwrap_or_default();
        assert!(error.contains("foundation.yml"), "{error}");
        Ok(())
    }

    #[test]
    fn release_validate_checks_repository_name_and_local_checkout() -> Result<()> {
        assert!(is_valid_repository("symbiogenesis/SnapdragonBonsaiRunner"));
        assert!(!is_valid_repository("symbiogenesis"));
        assert!(!is_valid_repository("symbiogenesis/a/b"));
        assert!(!is_valid_repository("../repo"));
        assert!(!is_valid_repository("owner/repo?q=1"));

        let scratch =
            std::env::temp_dir().join(format!("bonsai-release-validate-{}", std::process::id()));
        let _ = fs::remove_dir_all(&scratch);
        fs::create_dir_all(&scratch).map_err(|error| error.to_string())?;
        fs::write(scratch.join("Cargo.toml"), BASE_MANIFEST).map_err(|error| error.to_string())?;
        fs::write(scratch.join("README.md"), "readme\n").map_err(|error| error.to_string())?;
        let result = run(&[
            "release-validate".into(),
            "--root".into(),
            scratch.as_os_str().into(),
            "--tag".into(),
            "0.1.0".into(),
        ])?;
        let parsed: Value = serde_json::from_str(&result).map_err(|error| error.to_string())?;
        assert_eq!(parsed["version"], "0.1.0");
        assert_eq!(parsed["tag"], "v0.1.0");
        let _ = fs::remove_dir_all(&scratch);
        Ok(())
    }
}
