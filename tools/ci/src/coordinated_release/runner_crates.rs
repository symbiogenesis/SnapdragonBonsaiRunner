//! Detect, bump, publish and verify publishable Runner workspace crates.

use std::path::Path;
use std::thread;
use std::time::{Duration, Instant};

use toml::de::DeTable;

use super::github::{Workflow, note};
use super::manifests::version_numbers;
use super::promotion;
use super::registry_audit;
use super::runner_source;
use super::{
    RunnerCrateChange, common_dir, git, is_ancestor, read_input, require_clean_checkout, revision,
    run,
};
use crate::Result;
use crate::impact::workspace::is_lower_hex;

const RUNNER_CRATES: [(&str, &str); 2] = [
    ("bonsai-windows-credentials", "src/windows-credentials"),
    ("bonsai-windows-process", "src/windows-process"),
];
const INDEX_REQUEST_TIMEOUT: Duration = Duration::from_secs(12);
const INDEX_POLL_BUDGET: Duration = Duration::from_secs(120);
const INDEX_POLL_INTERVAL: Duration = Duration::from_secs(5);

fn package_version_from_toml(source: &str, label: &str) -> Result<String> {
    let document = DeTable::parse(source).map_err(|error| format!("{label}: {error}"))?;
    document
        .get_ref()
        .get("package")
        .and_then(|item| item.get_ref().as_table())
        .and_then(|pkg| pkg.get("version"))
        .and_then(|item| item.get_ref().as_str())
        .map(str::to_owned)
        .ok_or_else(|| format!("{label}: missing [package].version string."))
}

fn prism_pinned_version(prism_cargo_toml: &str, crate_name: &str) -> Result<Option<[u64; 3]>> {
    let document =
        DeTable::parse(prism_cargo_toml).map_err(|error| format!("Prism Cargo.toml: {error}"))?;
    let root = document.get_ref();
    let workspace_deps = root
        .get("workspace")
        .and_then(|item| item.get_ref().as_table())
        .and_then(|ws| ws.get("dependencies"))
        .and_then(|item| item.get_ref().as_table());
    let item = workspace_deps
        .and_then(|deps| deps.get(crate_name))
        .or_else(|| {
            root.get("dependencies")
                .and_then(|item| item.get_ref().as_table())
                .and_then(|deps| deps.get(crate_name))
        });
    let Some(item) = item else {
        return Ok(None);
    };
    let req = if let Some(table) = item.get_ref().as_table() {
        table.get("version").and_then(|v| v.get_ref().as_str())
    } else {
        item.get_ref().as_str()
    };
    let Some(req) = req else {
        return Ok(None);
    };
    let trimmed = req.trim().trim_start_matches(['=', '^', '~']).trim();
    version_numbers(trimmed).map(Some)
}

fn next_patch(version: &str) -> Result<String> {
    let [major, minor, patch] = version_numbers(version)?;
    let next = patch
        .checked_add(1)
        .ok_or_else(|| format!("Patch version overflow for {version}."))?;
    Ok(format!("{major}.{minor}.{next}"))
}

fn find_publish_commit(
    runner_root: &Path,
    manifest_path: &str,
    published_version: &str,
) -> Result<Option<String>> {
    let log_output = git(
        runner_root,
        &["log", "-n", "100", "--format=%H", "--", manifest_path],
    )?;
    let mut earliest_matching = None;
    for sha in log_output
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
    {
        let Ok(content) = git(runner_root, &["show", &format!("{sha}:{manifest_path}")]) else {
            break;
        };
        let Ok(version) = package_version_from_toml(&content, manifest_path) else {
            break;
        };
        if version == published_version {
            earliest_matching = Some(sha.to_owned());
        } else {
            break;
        }
    }
    Ok(earliest_matching)
}

fn crate_changed_since_commit(
    runner_root: &Path,
    crate_dir: &str,
    manifest_path: &str,
    publish_commit: &str,
) -> Result<bool> {
    let diff = git(
        runner_root,
        &[
            "diff",
            "--name-only",
            &format!("{publish_commit}..HEAD"),
            "--",
            crate_dir,
        ],
    )?;
    let changed_files: Vec<&str> = diff
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    if changed_files.is_empty() {
        return Ok(false);
    }
    if changed_files.iter().any(|path| *path != manifest_path) {
        return Ok(true);
    }
    let subjects = git(
        runner_root,
        &[
            "log",
            "--format=%s",
            &format!("{publish_commit}..HEAD"),
            "--",
            manifest_path,
        ],
    )?;
    Ok(subjects
        .lines()
        .map(str::trim)
        .filter(|subject| !subject.is_empty())
        .any(|subject| !subject.starts_with("Prepare runner ")))
}

fn evaluate_crate(
    runner_root: &Path,
    prism_cargo_toml: &str,
    name: &str,
    crate_dir: &str,
    fetch_index: &impl Fn(&str) -> Result<String>,
) -> Result<Option<RunnerCrateChange>> {
    let manifest_path = format!("{crate_dir}/Cargo.toml");
    let manifest_source = read_input(runner_root, &manifest_path)?;
    let manifest_version = package_version_from_toml(&manifest_source, &manifest_path)?;
    let manifest_nums = version_numbers(&manifest_version)?;

    let index_text = fetch_index(name)?;
    let records = registry_audit::sparse_index_versions(name, &index_text)?;
    let mut published = false;
    let mut yanked = false;
    for (vers, is_yanked) in &records {
        if let Ok(nums) = version_numbers(vers)
            && nums == manifest_nums
        {
            if *is_yanked {
                yanked = true;
            } else {
                published = true;
            }
        }
    }
    if yanked && !published {
        return Err(format!(
            "{name} {manifest_version} is yanked on crates.io; bump it before publishing."
        ));
    }

    let (current_version, next_version, needs_publish) = if !published {
        (manifest_version.clone(), manifest_version, true)
    } else {
        let changed = match find_publish_commit(runner_root, &manifest_path, &manifest_version)? {
            Some(commit) => {
                crate_changed_since_commit(runner_root, crate_dir, &manifest_path, &commit)?
            }
            None => true,
        };
        if changed {
            let next = next_patch(&manifest_version)?;
            (manifest_version, next, true)
        } else {
            (manifest_version.clone(), manifest_version, false)
        }
    };

    let target_nums = version_numbers(&next_version)?;
    let prism_needs_update =
        prism_pinned_version(prism_cargo_toml, name)?.is_some_and(|pinned| pinned < target_nums);
    if needs_publish || prism_needs_update {
        Ok(Some(RunnerCrateChange {
            name: name.to_owned(),
            manifest_path,
            current_version,
            next_version,
            publish: needs_publish,
        }))
    } else {
        Ok(None)
    }
}

pub(super) fn plan(runner_root: &Path, prism_root: &Path) -> Result<Vec<RunnerCrateChange>> {
    let prism_cargo = read_input(prism_root, "Cargo.toml")?;
    let mut planned = Vec::new();
    for (name, dir) in RUNNER_CRATES {
        if let Some(change) = evaluate_crate(runner_root, &prism_cargo, name, dir, &|pkg| {
            registry_audit::fetch_sparse_index(pkg, INDEX_REQUEST_TIMEOUT)
        })? {
            planned.push(change);
        }
    }
    Ok(planned)
}

fn recorded_ref(operation: &str) -> String {
    format!("refs/coordinated-releases/{operation}/runner-crates")
}

pub(super) fn recorded_commit(
    runner_root: &Path,
    operation: &str,
    base_commit: &str,
) -> Result<Option<String>> {
    let reference = recorded_ref(operation);
    let line = git(
        runner_root,
        &[
            "for-each-ref",
            "--format=%(refname) %(objectname)",
            &reference,
        ],
    )?;
    let Some(commit) = line.strip_prefix(&format!("{reference} ")) else {
        if !line.is_empty() {
            return Err(format!("Invalid recorded Runner crates ref {reference}."));
        }
        return Ok(None);
    };
    if !is_lower_hex(commit, 40)
        || git(runner_root, &["log", "-1", "--format=%P", commit])? != base_commit
    {
        return Err(format!(
            "Invalid recorded Runner crates commit {reference}."
        ));
    }
    Ok(Some(commit.to_owned()))
}

fn prepare_bump_commit(
    runner_root: &Path,
    base_commit: &str,
    operation: &str,
    state_dir: &Path,
    to_bump: &[&RunnerCrateChange],
) -> Result<String> {
    if let Some(existing) = recorded_commit(runner_root, operation, base_commit)? {
        return Ok(existing);
    }
    let scratch = state_dir.join("runner-crates-worktree");
    let scratch_path = scratch
        .to_str()
        .ok_or("Runner crates worktree path must be UTF-8.")?;
    if scratch.exists() {
        let scratch_common = common_dir(&scratch)?;
        if scratch_common != common_dir(runner_root)? {
            return Err(format!(
                "Unexpected Runner crates worktree at {scratch_path}."
            ));
        }
        run(
            runner_root,
            "git",
            &["worktree", "remove", "--force", scratch_path],
        )?;
    }
    run(
        runner_root,
        "git",
        &["worktree", "add", "--detach", scratch_path, base_commit],
    )?;
    let prepared = (|| {
        let mut files = super::manifests::edit_runner_crates(&scratch, to_bump)?;
        run(&scratch, "cargo", &["update", "--workspace"])?;
        files.push("Cargo.lock".into());
        let mut stage = vec!["add", "--"];
        stage.extend(files.iter().map(String::as_str));
        run(&scratch, "git", &stage)?;
        let inventory = runner_source::update_inventory(&scratch, base_commit, &files)?;
        run(&scratch, "git", &["add", "--", &inventory])?;
        run(&scratch, "git", &["diff", "--cached", "--check"])?;
        let summary: Vec<_> = to_bump
            .iter()
            .map(|change| format!("{} {}", change.name, change.next_version))
            .collect();
        let message = format!("Bump {} for {operation}", summary.join(" and "));
        run(&scratch, "git", &["commit", "-m", &message])?;
        require_clean_checkout(&scratch)?;
        let commit = revision(&scratch, "HEAD")?;
        run(
            runner_root,
            "git",
            &["update-ref", &recorded_ref(operation), &commit, ""],
        )?;
        Ok(commit)
    })();
    let cleanup = run(
        runner_root,
        "git",
        &["worktree", "remove", "--force", scratch_path],
    );
    match (prepared, cleanup) {
        (Ok(commit), Ok(())) => Ok(commit),
        (Err(error), Ok(())) | (Ok(_), Err(error)) => Err(error),
        (Err(error), Err(cleanup)) => Err(format!("{error}\nWorktree cleanup: {cleanup}")),
    }
}

fn remote_main_commit(runner_root: &Path) -> Result<String> {
    let output = git(
        runner_root,
        &["ls-remote", "--refs", "origin", "refs/heads/main"],
    )?;
    let (sha, name) = output
        .trim()
        .split_once('\t')
        .ok_or("Malformed Git remote main ref.")?;
    if name != "refs/heads/main" || !is_lower_hex(sha, 40) {
        return Err("Unverifiable remote Runner main ref.".into());
    }
    Ok(sha.to_owned())
}

fn push_bump_commit(
    runner_root: &Path,
    base_commit: &str,
    remote_base: &str,
    commit: &str,
) -> Result<()> {
    let remote_main = remote_main_commit(runner_root)?;
    if remote_main != commit && revision(runner_root, &format!("{remote_main}^{{commit}}")).is_err()
    {
        run(
            runner_root,
            "git",
            &["fetch", "--no-tags", "origin", "main"],
        )?;
    }
    if remote_main == commit || is_ancestor(runner_root, commit, &remote_main)? {
        let head = revision(runner_root, "HEAD")?;
        if head == base_commit {
            run(runner_root, "git", &["merge", "--ff-only", commit])?;
        }
        return Ok(());
    }
    if remote_main != remote_base {
        return Err("Runner remote main diverged before pushing Runner crate bumps.".into());
    }
    require_clean_checkout(runner_root)?;
    if git(runner_root, &["symbolic-ref", "HEAD"])? != "refs/heads/main" {
        return Err("Runner checkout moved off main during Runner crate preparation.".into());
    }
    let head = revision(runner_root, "HEAD")?;
    if head != base_commit && head != commit {
        return Err("Runner main moved during Runner crate preparation.".into());
    }
    if head != commit {
        run(runner_root, "git", &["merge", "--ff-only", commit])?;
    }
    run(
        runner_root,
        "cargo",
        &["fetch", "--locked", "--target", "aarch64-pc-windows-msvc"],
    )?;
    let mut audit = None;
    if let Some(app) = promotion::configured_app(runner_root)? {
        let staging = promotion::stage_release_candidate(runner_root, commit)?;
        let observed = promotion::require_attestation(runner_root, remote_base, commit, app)
            .map_err(|error| {
                format!(
                    "{error}\nRunner crate bump candidate {commit} is staged on {staging}. Obtain its owner-operated candidate verdict, then resume the same operation."
                )
            })?;
        audit = Some(observed);
    }
    let refspec = format!("{commit}:refs/heads/main");
    promotion::push_main(
        runner_root,
        remote_base,
        audit.as_deref(),
        &["push", "origin", &refspec],
    )?;
    let updated_remote = remote_main_commit(runner_root)?;
    if updated_remote != commit {
        return Err("Runner crate bump commit could not be verified on remote main.".into());
    }
    Ok(())
}

fn index_has_un_yanked_version(name: &str, version: &str, index: &str) -> Result<bool> {
    let records = registry_audit::sparse_index_versions(name, index)?;
    for (vers, yanked) in records {
        if vers == version {
            if yanked {
                return Err(format!("{name} {version} is yanked on crates.io."));
            }
            return Ok(true);
        }
    }
    Ok(false)
}

fn poll_crates_io_visible(name: &str, version: &str) -> Result<()> {
    let deadline = Instant::now() + INDEX_POLL_BUDGET;
    loop {
        if let Ok(index) = registry_audit::fetch_sparse_index(name, INDEX_REQUEST_TIMEOUT)
            && index_has_un_yanked_version(name, version, &index)?
        {
            return note(&format!(
                "Verified {name} {version} is visible and un-yanked on crates.io."
            ));
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "Timed out waiting for {name} {version} to appear in the crates.io sparse index. Resume with the same operation name once indexed."
            ));
        }
        thread::sleep(INDEX_POLL_INTERVAL);
    }
}

pub(super) fn run_stage(
    runner_root: &Path,
    base_commit: &str,
    remote_base: &str,
    operation: &str,
    state_dir: &Path,
    changes: &[RunnerCrateChange],
) -> Result<Option<String>> {
    let to_publish: Vec<&RunnerCrateChange> = changes.iter().filter(|c| c.publish).collect();
    if to_publish.is_empty() {
        return Ok(None);
    }
    let to_bump: Vec<&RunnerCrateChange> = to_publish
        .iter()
        .copied()
        .filter(|c| c.current_version != c.next_version)
        .collect();

    let target_commit = if to_bump.is_empty() {
        base_commit.to_owned()
    } else {
        let commit = prepare_bump_commit(runner_root, base_commit, operation, state_dir, &to_bump)?;
        push_bump_commit(runner_root, base_commit, remote_base, &commit)?;
        commit
    };

    thread::scope(|scope| -> Result<()> {
        let handles: Vec<_> = to_publish
            .iter()
            .map(|change| {
                let target_commit = target_commit.as_str();
                scope.spawn(move || -> Result<()> {
                    let workflow = Workflow {
                        root: runner_root,
                        revision: target_commit,
                        state: state_dir,
                        repository: super::RUNNER,
                        file: "publish-crates.yml",
                        title: format!("Publish {} {}", change.name, change.next_version),
                        record_name: Some(format!("publish-crates-{}", change.name)),
                    };
                    let run = if let Some(run) = workflow.prior_run()? {
                        run
                    } else {
                        workflow.require_main()?;
                        workflow.dispatch(&[
                            "--raw-field",
                            &format!("inputs[package]={}", change.name),
                            "--raw-field",
                            &format!("inputs[expected_revision]={target_commit}"),
                            "--raw-field",
                            &format!("inputs[version]={}", change.next_version),
                        ])?
                    };
                    let _ = workflow.wait(run)?;
                    Ok(())
                })
            })
            .collect();
        let mut outcome = Ok(());
        for handle in handles {
            let result = handle.join().unwrap_or_else(|_| {
                Err("Runner crate publish workflow thread failed unexpectedly.".into())
            });
            if outcome.is_ok() {
                outcome = result;
            }
        }
        outcome
    })?;

    for change in &to_publish {
        poll_crates_io_visible(&change.name, &change.next_version)?;
    }

    Ok((target_commit != base_commit).then_some(target_commit))
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use crate::impact::workspace::ScratchDir;

    fn git_commit(root: &Path, message: &str) -> Result<String> {
        run(root, "git", &["add", "--all"])?;
        run(
            root,
            "git",
            &[
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.invalid",
                "commit",
                "--no-gpg-sign",
                "-m",
                message,
            ],
        )?;
        revision(root, "HEAD")
    }

    #[test]
    fn evaluate_crate_detects_source_edits_prepare_runner_noops_and_old_prism_pins() -> Result<()> {
        let scratch = ScratchDir::new("Bonsai-RunnerCratesTest")?;
        let root = scratch.path();
        run(root, "git", &["init"])?;
        let crate_dir = "src/windows-credentials";
        let manifest_path = "src/windows-credentials/Cargo.toml";
        fs::create_dir_all(root.join(crate_dir).join("src")).map_err(|e| e.to_string())?;
        fs::write(
            root.join(manifest_path),
            "[package]\nname = \"bonsai-windows-credentials\"\nversion = \"0.1.13\"\n[dependencies]\nbonsai-native-hash = \"0.1.17\"\n",
        )
        .map_err(|e| e.to_string())?;
        fs::write(root.join(crate_dir).join("src/lib.rs"), b"pub fn ok() {}")
            .map_err(|e| e.to_string())?;
        let _bump = git_commit(root, "Bump bonsai-windows-credentials to 0.1.13")?;

        // Prepare runner touching only Cargo.toml does NOT count as crate change.
        fs::write(
            root.join(manifest_path),
            "[package]\nname = \"bonsai-windows-credentials\"\nversion = \"0.1.13\"\n[dependencies]\nbonsai-native-hash = \"0.1.18\"\n",
        )
        .map_err(|e| e.to_string())?;
        let _prep = git_commit(root, "Prepare runner v0.3.29")?;

        let index_with_0113 = r#"{"name":"bonsai-windows-credentials","vers":"0.1.13","cksum":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","yanked":false}"#;
        let prism_current = "[workspace.dependencies]\nbonsai-windows-credentials = \"=0.1.13\"\n";
        let unchanged = evaluate_crate(
            root,
            prism_current,
            "bonsai-windows-credentials",
            crate_dir,
            &|_| Ok(index_with_0113.to_owned()),
        )?;
        assert!(unchanged.is_none());

        // Older pin in Prism triggers Prism-only update without publishing Runner crate.
        let prism_older = "[workspace.dependencies]\nbonsai-windows-credentials = \"=0.1.12\"\n";
        let prism_update_only = evaluate_crate(
            root,
            prism_older,
            "bonsai-windows-credentials",
            crate_dir,
            &|_| Ok(index_with_0113.to_owned()),
        )?
        .ok_or("Expected Prism pin update when Prism pins older version")?;
        assert!(!prism_update_only.publish);
        assert_eq!(prism_update_only.current_version, "0.1.13");
        assert_eq!(prism_update_only.next_version, "0.1.13");

        // Actual source edit triggers bump & publish.
        fs::write(
            root.join(crate_dir).join("src/lib.rs"),
            b"pub fn updated() {}",
        )
        .map_err(|e| e.to_string())?;
        let _edit = git_commit(root, "Update credentials logic")?;
        let needs_bump = evaluate_crate(
            root,
            prism_current,
            "bonsai-windows-credentials",
            crate_dir,
            &|_| Ok(index_with_0113.to_owned()),
        )?
        .ok_or("Expected Runner crate bump after source edit")?;
        assert!(needs_bump.publish);
        assert_eq!(needs_bump.current_version, "0.1.13");
        assert_eq!(needs_bump.next_version, "0.1.14");

        // Pre-bumped unpublished version in Cargo.toml requires publish without bump.
        fs::write(
            root.join(manifest_path),
            "[package]\nname = \"bonsai-windows-credentials\"\nversion = \"0.1.14\"\n",
        )
        .map_err(|e| e.to_string())?;
        let _manual_bump = git_commit(root, "Bump credentials to 0.1.14")?;
        let pre_bumped = evaluate_crate(
            root,
            prism_current,
            "bonsai-windows-credentials",
            crate_dir,
            &|_| Ok(index_with_0113.to_owned()),
        )?
        .ok_or("Expected unpublished manifest version to schedule publish")?;
        assert!(pre_bumped.publish);
        assert_eq!(pre_bumped.current_version, "0.1.14");
        assert_eq!(pre_bumped.next_version, "0.1.14");
        Ok(())
    }

    #[test]
    fn sparse_index_visibility_check_handles_present_absent_and_yanked() -> Result<()> {
        let index = concat!(
            r#"{"name":"bonsai-windows-process","vers":"0.1.10","cksum":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","yanked":false}"#,
            "\n",
            r#"{"name":"bonsai-windows-process","vers":"0.1.11","cksum":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","yanked":true}"#,
        );
        assert!(index_has_un_yanked_version(
            "bonsai-windows-process",
            "0.1.10",
            index
        )?);
        assert!(!index_has_un_yanked_version(
            "bonsai-windows-process",
            "0.1.12",
            index
        )?);
        assert!(index_has_un_yanked_version("bonsai-windows-process", "0.1.11", index).is_err());
        Ok(())
    }
}
