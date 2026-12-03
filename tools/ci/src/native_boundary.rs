//! Immutable file-level native retirement scope; no source or compiler executes.

use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

use bonsai_native_hash::hash_bytes;
use serde::{Deserialize, Serialize};

use super::native_source_inventory::{
    digest, lower_hex, plain_ancestors, read_bounded, validate_plain_metadata,
};
use crate::Result;
use crate::impact::workspace::validate_repo_relative_path as ordinary_path;

const USAGE: &str =
    "Usage: bonsai-ci native-boundary-verify --root PATH --manifest PATH --expected-sha256 SHA256";
const REFRESH_USAGE: &str =
    "Usage: bonsai-ci native-boundary-refresh [--root PATH] [--revision SHA] [--check]";
pub(super) const RUNNER_MANIFEST: &str = "tools/ci/native-boundary.runner.json";
const MAX_DOCUMENT: u64 = 2 * 1024 * 1024;
const MAX_FILE: u64 = 32 * 1024 * 1024;
const MAX_TOTAL: u64 = 128 * 1024 * 1024;
const MAX_ENTRIES: usize = 100_000;

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Family {
    id: String,
    obligations: Vec<String>,
    retirement_qualified: bool,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Entry {
    path: String,
    bytes: u64,
    sha256: String,
    family: String,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Exclusion {
    path: String,
    reason: String,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Manifest {
    schema_version: u32,
    kind: String,
    repository: String,
    source_revision: String,
    exclusions: Vec<Exclusion>,
    families: Vec<Family>,
    files: Vec<Entry>,
    edges: Vec<Entry>,
}

fn native_path(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            ["c", "cc", "cpp", "cxx", "h", "hh", "hpp", "hxx", "m", "mm"]
                .iter()
                .any(|candidate| extension.eq_ignore_ascii_case(candidate))
        })
}

fn excluded(path: &str, exclusions: &[Exclusion]) -> bool {
    exclusions.iter().any(|entry| {
        path == entry.path
            || path
                .strip_prefix(&entry.path)
                .is_some_and(|suffix| suffix.starts_with('/'))
    })
}

fn discover(root: &Path, exclusions: &[Exclusion]) -> Result<BTreeSet<String>> {
    let mut pending = vec![root.to_path_buf()];
    let mut paths = BTreeSet::new();
    let mut visited = 0_usize;
    while let Some(directory) = pending.pop() {
        for item in fs::read_dir(directory).map_err(|error| error.to_string())? {
            let item = item.map_err(|error| error.to_string())?;
            visited = visited
                .checked_add(1)
                .filter(|count| *count <= MAX_ENTRIES)
                .ok_or("Native boundary scan exceeded its entry bound.")?;
            let path = item.path();
            let relative = path
                .strip_prefix(root)
                .map_err(|error| error.to_string())?
                .to_str()
                .ok_or("Native boundary path is not UTF-8.")?
                .replace('\\', "/");
            if excluded(&relative, exclusions) {
                continue;
            }
            if !ordinary_path(&relative) {
                return Err("Native boundary scan found a nonportable path.".into());
            }
            // Windows supplies no-follow metadata with the directory entry.
            let metadata = validate_plain_metadata(item.metadata())?;
            if metadata.is_dir() {
                if relative.split('/').count() > 64 {
                    return Err("Native boundary scan exceeded its depth bound.".into());
                }
                pending.push(path);
            } else if !metadata.is_file() {
                return Err("Native boundary scan requires ordinary files and directories.".into());
            } else if native_path(&path) && !paths.insert(relative) {
                return Err("Native boundary scan found a duplicate path.".into());
            }
        }
    }
    Ok(paths)
}

fn validate_manifest(manifest: &Manifest) -> Result<BTreeSet<&str>> {
    if manifest.schema_version != 1
        || manifest.kind != "checked-in-native-retirement-boundary"
        || !matches!(manifest.repository.as_str(), "runner" | "prism")
        || !lower_hex(&manifest.source_revision, 40)
        || manifest.files.len() > 4096
        || manifest.edges.is_empty()
        || manifest.edges.len() > 4096
        || manifest.families.is_empty()
        || manifest.families.len() > 64
    {
        return Err("Invalid native retirement boundary manifest.".into());
    }
    let expected_exclusions: &[&str] = if manifest.repository == "runner" {
        &[".git", ".worktrees", "target", "third_party"]
    } else {
        &[".git", ".worktrees", "target"]
    };
    if manifest
        .exclusions
        .iter()
        .map(|entry| entry.path.as_str())
        .collect::<Vec<_>>()
        != expected_exclusions
        || manifest
            .exclusions
            .iter()
            .any(|entry| entry.reason.trim().is_empty())
    {
        return Err("Native boundary exclusions must explicitly retain the reviewed data/vendor/build boundary.".into());
    }
    let mut families = BTreeSet::new();
    for family in &manifest.families {
        if !ordinary_path(&family.id)
            || !families.insert(family.id.as_str())
            || family.retirement_qualified
            || family.obligations.is_empty()
            || family.obligations.len() > 64
            || family
                .obligations
                .iter()
                .any(|value| value.trim().is_empty() || value.len() > 2048)
        {
            return Err(
                "Native inventory cannot grant retirement or omit replacement obligations.".into(),
            );
        }
    }
    Ok(families)
}

fn inspect(
    root: &Path,
    manifest: &Manifest,
    mut on_change: impl FnMut(&Entry, u64, String) -> Result<()>,
) -> Result<u64> {
    if !root.is_absolute() || !root.is_dir() {
        return Err("Native boundary requires an absolute repository directory.".into());
    }
    plain_ancestors(root)?;
    let families = validate_manifest(manifest)?;
    let mut all_paths = BTreeSet::new();
    let mut native_paths = BTreeSet::new();
    let mut represented = BTreeSet::new();
    let mut declared_total = 0_u64;
    let mut observed_total = 0_u64;
    for (entries, source) in [(&manifest.files, true), (&manifest.edges, false)] {
        let mut previous = "";
        for entry in entries {
            if !ordinary_path(&entry.path)
                || entry.path.as_str() <= previous
                || !all_paths.insert(entry.path.to_ascii_lowercase())
                || excluded(&entry.path, &manifest.exclusions)
                || !families.contains(entry.family.as_str())
                || !lower_hex(&entry.sha256, 64)
                || entry.bytes > MAX_FILE
                || (source != native_path(Path::new(&entry.path)))
            {
                return Err("Native boundary entries must be sorted, unique, bounded and assigned to a reviewed family.".into());
            }
            previous = &entry.path;
            let path = root.join(&entry.path);
            plain_ancestors(&path)?;
            declared_total = declared_total
                .checked_add(entry.bytes)
                .filter(|bytes| *bytes <= MAX_TOTAL)
                .ok_or("Native boundary exceeded its aggregate byte bound.")?;
            let (bytes, sha256) = digest(&path, MAX_FILE.min(MAX_TOTAL - observed_total))?;
            observed_total += bytes;
            if bytes != entry.bytes || sha256 != entry.sha256 {
                on_change(entry, bytes, sha256)?;
            }
            represented.insert(entry.family.as_str());
            if source {
                native_paths.insert(entry.path.clone());
            }
        }
    }
    if families != represented {
        return Err("Native boundary family has no retained source or operative edge.".into());
    }
    if native_paths != discover(root, &manifest.exclusions)? {
        return Err("Native boundary source set changed: added, omitted or deleted native files require reviewed inventory changes; deletion does not establish retirement.".into());
    }
    Ok(observed_total)
}

fn verify(root: &Path, manifest: &Manifest) -> Result<serde_json::Value> {
    let total = inspect(root, manifest, |entry, _, _| {
        Err(format!("Native boundary identity changed: {}", entry.path))
    })?;
    Ok(serde_json::json!({
        "schemaVersion":1, "kind":"checked-in-native-retirement-boundary-verification",
        "repository":manifest.repository, "sourceRevision":manifest.source_revision,
        "nativeFiles":manifest.files.len(), "operativeAndContractEdges":manifest.edges.len(),
        "families":manifest.families.len(), "verifiedBytes":total,
        "sourceExecuted":false, "gitRevisionVerified":false,
        "externalSourceClosureQualified":false, "compiledClosureQualified":false,
        "independentParityQualified":false, "nativeRetirementQualified":false
    }))
}

pub(super) fn run(arguments: &[OsString]) -> Result<String> {
    let mut cursor = super::ArgCursor::new(arguments, USAGE);
    cursor.skip_command()?;
    let root = cursor.expect_path("--root")?;
    let path = cursor.expect_path("--manifest")?;
    let expected = cursor.expect_hex("--expected-sha256", 64)?;
    cursor.finish()?;
    if !path.is_absolute() {
        return Err("Native boundary requires an absolute manifest path.".into());
    }
    plain_ancestors(path)?;
    let bytes = read_bounded(path, MAX_DOCUMENT)?;
    let manifest_digest = hash_bytes(&bytes).map_err(|error| error.to_string())?;
    if super::native_source_inventory::hex(&manifest_digest) != expected {
        return Err(
            "Native boundary manifest differs from its independently reviewed digest.".into(),
        );
    }
    let manifest = serde_json::from_slice(&bytes).map_err(|error| error.to_string())?;
    serde_json::to_string_pretty(&verify(root, &manifest)?).map_err(|error| error.to_string())
}

fn is_release_edge_path(path: &str) -> bool {
    matches!(
        path,
        "Cargo.lock" | "tools/native-reference/pins.json" | "config/prism-inference.lock.json"
    ) || path.rsplit('/').next() == Some("Cargo.toml")
}

pub(super) fn refresh_runner_cargo_edges(
    root: &Path,
    source_revision: &str,
    paths: &[String],
    staged_digest: impl Fn(&str) -> Result<(u64, String)>,
) -> Result<&'static str> {
    const CARGO_EDGES: [&str; 2] = ["Cargo.lock", "Cargo.toml"];

    let (bytes, mut manifest) = read_runner_manifest(root)?;
    validate_manifest(&manifest)?;
    if manifest.repository != "runner" || !lower_hex(source_revision, 40) {
        return Err("Release inventory refresh requires Runner and a full source revision.".into());
    }
    manifest.source_revision = source_revision.to_owned();
    let updated: BTreeSet<_> = paths.iter().map(String::as_str).collect();
    if updated.len() != paths.len()
        || !updated
            .iter()
            .all(|path| ordinary_path(path) && is_release_edge_path(path))
        || !CARGO_EDGES.into_iter().all(|path| {
            updated.contains(path) && manifest.edges.iter().any(|edge| edge.path == path)
        })
    {
        return Err(
            "Runner inventory refresh requires the root Cargo edges and staged release paths."
                .into(),
        );
    }
    for edge in &mut manifest.edges {
        if updated.contains(edge.path.as_str()) {
            (edge.bytes, edge.sha256) = staged_digest(&edge.path)?;
        }
    }

    fs::write(
        root.join(RUNNER_MANIFEST),
        format_manifest(&bytes, &manifest)?,
    )
    .map_err(|error| error.to_string())?;
    Ok(RUNNER_MANIFEST)
}

fn format_manifest(bytes: &[u8], manifest: &Manifest) -> Result<String> {
    let mut update = serde_json::to_string_pretty(manifest).map_err(|error| error.to_string())?;
    update.push('\n');
    if bytes.ends_with(b"\r\n") {
        update = update.replace('\n', "\r\n");
    }
    if u64::try_from(update.len()).map_err(|error| error.to_string())? > MAX_DOCUMENT {
        return Err("Updated native boundary manifest exceeded its document bound.".into());
    }
    Ok(update)
}

fn read_runner_manifest(root: &Path) -> Result<(Vec<u8>, Manifest)> {
    let path = root.join(RUNNER_MANIFEST);
    plain_ancestors(&path)?;
    let bytes = read_bounded(&path, MAX_DOCUMENT)?;
    let manifest = serde_json::from_slice(&bytes).map_err(|error| error.to_string())?;
    Ok((bytes, manifest))
}

#[cfg(windows)]
pub(super) fn inspect_push_tip(root: &Path, commit: &str) -> Result<Option<String>> {
    let (original, mut manifest) = read_runner_manifest(root)?;
    let mut changes = BTreeMap::new();
    inspect(root, &manifest, |entry, bytes, sha256| {
        changes.insert(entry.path.clone(), (bytes, sha256));
        Ok(())
    })?;
    if changes.is_empty() {
        return Ok(None);
    }
    if manifest.repository != "runner" || !lower_hex(commit, 40) {
        return Err("A native boundary refresh requires Runner and a full source revision.".into());
    }
    manifest.source_revision = commit.to_owned();
    for entry in manifest.files.iter_mut().chain(&mut manifest.edges) {
        if let Some(identity) = changes.remove(&entry.path) {
            (entry.bytes, entry.sha256) = identity;
        }
    }
    let update = format_manifest(&original, &manifest)?;
    let original = std::str::from_utf8(&original).map_err(|error| error.to_string())?;
    Ok(Some(manifest_patch(original, &update)))
}

#[cfg(windows)]
fn manifest_patch(original: &str, update: &str) -> String {
    // Require every original line as a preimage when Git applies the patch.
    let mut patch = format!(
        "--- a/{RUNNER_MANIFEST}\n+++ b/{RUNNER_MANIFEST}\n@@ -1,{} +1,{} @@\n",
        original.lines().count(),
        update.lines().count(),
    );
    for (prefix, text) in [('-', original), ('+', update)] {
        for line in text.split_inclusive('\n') {
            patch.push(prefix);
            patch.push_str(line);
        }
        if !text.ends_with('\n') {
            patch.push_str("\n\\ No newline at end of file\n");
        }
    }
    patch
}

fn git_head_revision(root: &Path) -> Option<String> {
    let output = Command::new("git")
        .current_dir(root)
        .args(["rev-parse", "--verify", "HEAD"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let commit = String::from_utf8(output.stdout).ok()?.trim().to_owned();
    lower_hex(&commit, 40).then_some(commit)
}

pub(super) fn refresh_in_tree(root: &Path, revision: Option<&str>, check: bool) -> Result<String> {
    if let Some(rev) = revision
        && !lower_hex(rev, 40)
    {
        return Err("A native boundary refresh requires a full lowercase source revision.".into());
    }
    let (original, mut manifest) = read_runner_manifest(root)?;
    if manifest.repository != "runner" {
        return Err("A native boundary refresh requires the Runner manifest.".into());
    }
    let mut changes = BTreeMap::new();
    inspect(root, &manifest, |entry, bytes, sha256| {
        changes.insert(entry.path.clone(), (bytes, sha256));
        Ok(())
    })?;
    let revision_changed = revision.is_some_and(|rev| rev != manifest.source_revision);
    if changes.is_empty() && !revision_changed {
        return Ok(format!(
            "Native boundary manifest {RUNNER_MANIFEST} is already up to date."
        ));
    }
    if check {
        if !changes.is_empty() {
            let stale: Vec<_> = changes.keys().map(String::as_str).collect();
            return Err(format!(
                "Native boundary manifest {RUNNER_MANIFEST} is stale for: {}",
                stale.join(", ")
            ));
        }
        if let Some(expected) = revision {
            return Err(format!(
                "Native boundary manifest {RUNNER_MANIFEST} sourceRevision {} differs from {expected}.",
                manifest.source_revision
            ));
        }
        return Err(format!(
            "Native boundary manifest {RUNNER_MANIFEST} sourceRevision {} is stale.",
            manifest.source_revision
        ));
    }
    let next_revision = match revision {
        Some(rev) => rev.to_owned(),
        None => git_head_revision(root).unwrap_or_else(|| manifest.source_revision.clone()),
    };
    if !lower_hex(&next_revision, 40) {
        return Err("A native boundary refresh requires a full lowercase source revision.".into());
    }
    manifest.source_revision = next_revision;
    let updated_paths: Vec<_> = changes.keys().cloned().collect();
    for entry in manifest.files.iter_mut().chain(&mut manifest.edges) {
        if let Some(identity) = changes.remove(&entry.path) {
            (entry.bytes, entry.sha256) = identity;
        }
    }
    let formatted = format_manifest(&original, &manifest)?;
    fs::write(root.join(RUNNER_MANIFEST), formatted).map_err(|error| error.to_string())?;
    if updated_paths.is_empty() {
        Ok(format!(
            "Updated {RUNNER_MANIFEST} sourceRevision to {}.",
            manifest.source_revision
        ))
    } else {
        Ok(format!(
            "Refreshed {} entry/entries in {RUNNER_MANIFEST} at {}: {}.",
            updated_paths.len(),
            manifest.source_revision,
            updated_paths.join(", ")
        ))
    }
}

pub(super) fn refresh(arguments: &[OsString]) -> Result<String> {
    let mut cursor = super::ArgCursor::new(arguments, REFRESH_USAGE);
    cursor.skip_command()?;
    let mut root: Option<PathBuf> = None;
    let mut revision: Option<String> = None;
    let mut check = false;
    while let Some(flag) = cursor.next_flag()? {
        match flag {
            "--root" => {
                if root.is_some() {
                    return Err(REFRESH_USAGE.into());
                }
                root = Some(cursor.next_path()?);
            }
            "--revision" => {
                if revision.is_some() {
                    return Err(REFRESH_USAGE.into());
                }
                let value = cursor.next_str()?;
                if !lower_hex(value, 40) {
                    return Err(REFRESH_USAGE.into());
                }
                revision = Some(value.to_owned());
            }
            "--check" => {
                if check {
                    return Err(REFRESH_USAGE.into());
                }
                check = true;
            }
            _ => return Err(REFRESH_USAGE.into()),
        }
    }
    cursor.finish()?;
    let root = super::resolve_root(root)?;
    refresh_in_tree(&root, revision.as_deref(), check)
}

pub(crate) fn verify_in_tree(root: &Path) -> Result<()> {
    let (_, manifest) = read_runner_manifest(root)?;
    let _ = verify(root, &manifest)?;
    Ok(())
}

#[cfg(test)]
#[path = "native_boundary_tests.rs"]
mod tests;
