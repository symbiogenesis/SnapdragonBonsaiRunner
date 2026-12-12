//! Check the release's Runner source and refresh its staged Cargo identities.

use std::{path::Path, process::Command};

use bonsai_native_hash::hash_bytes;

use super::super::native_boundary;
use crate::Result;
use crate::impact::workspace::ScratchDir;

pub(super) fn verify_inventory(
    root: &Path,
    commit: &str,
    operation: &str,
    check_release: bool,
) -> Result<()> {
    let verify = || {
        let scratch = ScratchDir::new("Bonsai-ReleaseBoundary")?;
        let index = scratch.path().join("index");
        let source = scratch.path().join("source");
        let git = |args: &[&str]| {
            let output = Command::new("git")
                .current_dir(root)
                .env("GIT_INDEX_FILE", &index)
                .args(args)
                .output()
                .map_err(|error| error.to_string())?;
            if !output.status.success() {
                return Err(format!(
                    "git {} failed ({}): {}",
                    args.join(" "),
                    output.status,
                    String::from_utf8_lossy(&output.stderr).trim()
                ));
            }
            Ok(())
        };
        git(&["read-tree", commit])?;
        // Match the push guard's checkout bytes without using the live tree or index.
        git(&[
            &format!("--attr-source={commit}"),
            "checkout-index",
            &format!("--prefix={}/", source.display()),
            "--all",
            "--ignore-skip-worktree-bits",
        ])?;
        native_boundary::verify_in_tree(&source).map_err(|error| {
            format!(
                "Native boundary check failed: {error}\n\
                 Review tools/ci/native-boundary.runner.json against Runner main and commit the correction."
            )
        })?;
        if check_release {
            // Reuse this checkout before any Prism publication. The prepared
            // Runner tag is checked separately on the reserved outgoing tip.
            super::super::release_validate::verify_release_source(&source, "")?;
        }
        Ok::<_, String>(())
    };
    verify().map_err(|error| {
        format!(
            "Runner source {commit} failed preflight for operation {operation}: {error}\n\
             Preview a new operation, or use -RefreshRunnerSource on this operation if Prism publication has already started."
        )
    })
}

pub(super) fn update_inventory(root: &Path, parent: &str, paths: &[String]) -> Result<String> {
    native_boundary::refresh_runner_cargo_edges(root, parent, paths, |path| {
        // The push guard hashes a git checkout-index snapshot. Read the staged
        // object through the same checkout filters, including line endings.
        let output = Command::new("git")
            .current_dir(root)
            .args(["cat-file", "--filters", &format!(":{path}")])
            .output()
            .map_err(|error| format!("Could not read staged {path}: {error}"))?;
        if !output.status.success() {
            return Err(format!(
                "Could not read staged {path} ({}): {}",
                output.status,
                String::from_utf8_lossy(&output.stderr).trim_end()
            ));
        }
        let bytes = u64::try_from(output.stdout.len()).map_err(|error| error.to_string())?;
        let digest = hash_bytes(&output.stdout).map_err(|error| error.to_string())?;
        Ok((bytes, const_hex::encode(digest)))
    })
    .map(str::to_owned)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::fs;

    #[test]
    fn preflight_checks_committed_filtered_edges_before_release()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let repo = ScratchDir::new("Bonsai-ReleaseBoundaryTest")?;
        let root = repo.path();
        let git = |args: &[&str]| super::super::git(root, args);
        let commit = || -> Result<String> {
            git(&["add", "--all"])?;
            git(&[
                "-c",
                "user.name=Release boundary test",
                "-c",
                "user.email=release@example.invalid",
                "commit",
                "--no-gpg-sign",
                "-m",
                "Release boundary input",
            ])?;
            git(&["rev-parse", "HEAD"])
        };
        git(&["init"])?;
        let expected = b"reviewed build edge\r\n";
        let hash = hash_bytes(expected).map_err(|error| error.to_string())?;
        let exclusions = [".git", ".worktrees", "target", "third_party"]
            .map(|path| json!({"path": path, "reason": "outside owned source"}));
        let manifest = json!({
            "schemaVersion": 1,
            "kind": "checked-in-native-retirement-boundary",
            "repository": "runner",
            "sourceRevision": "a".repeat(40),
            "exclusions": exclusions,
            "families": [{
                "id": "build",
                "obligations": ["Preserve the reviewed build edge."],
                "retirementQualified": false,
            }],
            "files": [],
            "edges": [{
                "path": "workflow.yml",
                "bytes": expected.len(),
                "sha256": const_hex::encode(hash),
                "family": "build",
            }]
        });
        fs::create_dir_all(root.join("tools/ci"))?;
        fs::write(
            root.join("tools/ci/native-boundary.runner.json"),
            serde_json::to_vec(&manifest)?,
        )?;
        fs::write(root.join(".gitattributes"), b"workflow.yml text eol=crlf\n")?;
        fs::write(
            root.join("Cargo.toml"),
            "[workspace.package]\nversion = \"0.3.0\"\n",
        )?;
        let workflow = root.join("workflow.yml");
        fs::write(&workflow, expected)?;
        let reviewed = commit()?;
        fs::write(&workflow, b"unreviewed build edge\r\n")?;
        let stale = commit()?;
        verify_inventory(root, &reviewed, "test-release", false)?;
        fs::write(root.join("README.md"), "Uncommitted release preparation")?;
        let error = verify_inventory(root, &reviewed, "test-release", true)
            .err()
            .ok_or("Missing committed Runner release inputs passed preflight.")?;
        assert!(
            error.contains("test-release") && error.contains("README"),
            "{error}"
        );
        fs::write(workflow, expected)?;
        let error = verify_inventory(root, &stale, "test-release", true)
            .err()
            .ok_or("The stale committed edge passed using working-tree bytes.")?;
        assert!(error.contains("Native boundary identity changed: workflow.yml"));
        assert!(error.contains("test-release"));
        Ok(())
    }
}
