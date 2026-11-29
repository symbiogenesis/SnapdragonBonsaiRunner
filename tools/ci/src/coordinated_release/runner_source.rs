//! Refresh staged Cargo identities consumed by Runner's immutable push check.

use std::{path::Path, process::Command};

use bonsai_native_hash::hash_bytes;

use crate::Result;

pub(super) fn update_inventory(root: &Path, parent: &str, paths: &[String]) -> Result<String> {
    super::super::native_boundary::refresh_runner_cargo_edges(root, parent, paths, |path| {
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
        Ok((bytes, hex::encode(digest)))
    })
    .map(str::to_owned)
}
