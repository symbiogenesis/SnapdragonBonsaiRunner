//! Owner-operated publication of Prism crates followed by the Windows Runner release.

mod github;
mod manifests;
mod runner_source;

use std::ffi::OsString;
use std::fs::{self, OpenOptions};
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::{Deserialize, Serialize};

use crate::Result;
use crate::impact::workspace::is_lower_hex;

use super::ArgCursor;
use super::push_sanity::canonical_path;

const PRISM: &str = "symbiogenesis/prism-inference";
const RUNNER: &str = "symbiogenesis/SnapdragonBonsaiRunner";
const USAGE: &str =
    "Usage: bonsai-ci coordinated-release --runner PATH --prism PATH --operation NAME [--publish]";

#[derive(Deserialize, Serialize)]
struct ReleasePlan {
    prism_base: String,
    runner_base: String,
    prism_version: String,
    runner_version: String,
    crates: Vec<CrateRelease>,
}

#[derive(Deserialize, Serialize)]
struct CrateRelease {
    name: String,
    manifest: String,
    old: String,
    new: String,
    dependencies: Vec<String>,
}

fn capture(root: &Path, program: &str, args: &[&str]) -> Result<String> {
    let output = Command::new(program)
        .current_dir(root)
        .args(args)
        .output()
        .map_err(|error| format!("Could not start {program}: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "{program} {} failed ({}): {}",
            args.first().copied().unwrap_or_default(),
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    String::from_utf8(output.stdout).map_err(|error| format!("{program} output: {error}"))
}

fn run(root: &Path, program: &str, args: &[&str]) -> Result<()> {
    let status = Command::new(program)
        .current_dir(root)
        .args(args)
        .status()
        .map_err(|error| format!("Could not start {program}: {error}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("{program} {} failed ({status}).", args.join(" ")))
    }
}

fn log(message: &str) -> Result<()> {
    writeln!(io::stderr().lock(), "{message}").map_err(|error| error.to_string())
}

fn git(root: &Path, args: &[&str]) -> Result<String> {
    capture(root, "git", args).map(|output| output.trim_end().to_owned())
}

fn revision(root: &Path, reference: &str) -> Result<String> {
    let commit = git(root, &["rev-parse", "--verify", reference])?;
    if !is_lower_hex(&commit, 40) {
        return Err(format!("Expected an exact commit for {reference}."));
    }
    Ok(commit)
}

fn clean(root: &Path) -> Result<()> {
    if !git(root, &["status", "--porcelain", "--untracked-files=all"])?.is_empty() {
        return Err(format!("Checkout is dirty: {}", root.display()));
    }
    Ok(())
}

fn validate_checkout(root: &Path, repository: &str) -> Result<String> {
    let top = git(root, &["rev-parse", "--show-toplevel"])?;
    if canonical_path(PathBuf::from(top))? != root
        || git(root, &["symbolic-ref", "HEAD"])? != "refs/heads/main"
    {
        return Err(format!("Use the primary main checkout for {repository}."));
    }
    for args in [
        &["remote", "get-url", "--all", "origin"][..],
        &["remote", "get-url", "--push", "--all", "origin"][..],
    ] {
        let url = git(root, args)?;
        let url = url.strip_suffix(".git").unwrap_or(&url);
        if ![
            format!("https://github.com/{repository}"),
            format!("git@github.com:{repository}"),
            format!("ssh://git@github.com/{repository}"),
        ]
        .iter()
        .any(|expected| expected.eq_ignore_ascii_case(url))
        {
            return Err(format!(
                "Origin must point exclusively to github.com/{repository}."
            ));
        }
    }
    if git(root, &["config", "--get", "core.hooksPath"])? != ".githooks" {
        return Err(format!("Enable the tracked .githooks in {repository}."));
    }
    clean(root)?;
    revision(root, "HEAD")
}

struct ReleaseSource<'a> {
    root: &'a Path,
    state: &'a Path,
    base: &'a str,
    tag: String,
    kind: &'a str,
}

impl ReleaseSource<'_> {
    fn recorded_commit(&self) -> Result<Option<String>> {
        let path = self.state.join(self.kind);
        let Some(commit) = read_optional(&path)? else {
            return Ok(None);
        };
        if !is_lower_hex(&commit, 40)
            || git(self.root, &["log", "-1", "--format=%P", &commit])? != self.base
        {
            return Err(format!(
                "Invalid recorded release commit: {}",
                path.display()
            ));
        }
        Ok(Some(commit))
    }

    fn check_main(&self, head: &str) -> Result<()> {
        if head != self.base && self.recorded_commit()?.as_deref() != Some(head) {
            return Err(format!(
                "{} main changed since this operation was recorded.",
                self.kind
            ));
        }
        Ok(())
    }

    fn remote(&self, reference: &str) -> Result<Option<String>> {
        let output = git(self.root, &["ls-remote", "origin", reference])?;
        if output.is_empty() {
            return Ok(None);
        }
        let (sha, name) = output.split_once('\t').ok_or("Malformed Git remote ref.")?;
        if name != reference || !is_lower_hex(sha, 40) {
            return Err(format!("Unverifiable remote ref {reference}."));
        }
        Ok(Some(sha.into()))
    }

    fn check_remote(&self, head: &str) -> Result<()> {
        let main = self
            .remote("refs/heads/main")?
            .ok_or("Remote main is missing.")?;
        run(
            self.root,
            "git",
            &["merge-base", "--is-ancestor", &main, head],
        )
        .map_err(|error| {
            format!(
                "{} remote main has advanced or is unavailable locally. {error}",
                self.kind
            )
        })?;
        let tag_ref = format!("refs/tags/{}", self.tag);
        let local = git(self.root, &["tag", "--list", &self.tag])?;
        let remote = self.remote(&tag_ref)?;
        let commit = self.recorded_commit()?;
        if !local.is_empty()
            && Some(revision(self.root, &format!("{tag_ref}^{{commit}}"))?.as_str())
                != commit.as_deref()
        {
            return Err(format!(
                "Local tag {} points at different source.",
                self.tag
            ));
        }
        if let Some(sha) = remote {
            let peeled = self.remote(&format!("{tag_ref}^{{}}"))?.unwrap_or(sha);
            if Some(peeled.as_str()) != commit.as_deref() {
                return Err(format!(
                    "Remote tag {} points at different source.",
                    self.tag
                ));
            }
        }
        Ok(())
    }

    fn prepare(&self, edit: impl FnOnce(&Path) -> Result<Vec<String>>) -> Result<String> {
        let scratch = self.state.join(format!("{}-worktree", self.kind));
        let scratch_path = scratch
            .to_str()
            .ok_or("Release worktree path must be UTF-8.")?;
        let existing = self.recorded_commit()?;
        if scratch.exists() {
            let scratch_common = common_dir(&scratch)?;
            if scratch_common != common_dir(self.root)? {
                return Err(format!("Unexpected release worktree at {scratch_path}."));
            }
            run(
                self.root,
                "git",
                &["worktree", "remove", "--force", scratch_path],
            )?;
        }
        if let Some(commit) = existing {
            return Ok(commit);
        }
        run(
            self.root,
            "git",
            &["worktree", "add", "--detach", scratch_path, self.base],
        )?;
        let prepared = (|| {
            let mut files = edit(&scratch)?;
            run(&scratch, "cargo", &["update", "--workspace"])?;
            files.push("Cargo.lock".into());
            let mut stage = vec!["add", "--"];
            stage.extend(files.iter().map(String::as_str));
            run(&scratch, "git", &stage)?;
            if self.kind == "runner" {
                let inventory = runner_source::update_inventory(&scratch, self.base)?;
                run(&scratch, "git", &["add", "--", &inventory])?;
            }
            run(&scratch, "git", &["diff", "--cached", "--check"])?;
            let message = format!("Prepare {} {}", self.kind, self.tag);
            run(&scratch, "git", &["commit", "-m", &message])?;
            clean(&scratch)?;
            let commit = revision(&scratch, "HEAD")?;
            write_state(&self.state.join(self.kind), commit.as_bytes())?;
            Ok(commit)
        })();
        let cleanup = run(
            self.root,
            "git",
            &["worktree", "remove", "--force", scratch_path],
        );
        match (prepared, cleanup) {
            (Ok(commit), Ok(())) => Ok(commit),
            (Err(error), Ok(())) | (Ok(_), Err(error)) => Err(error),
            (Err(error), Err(cleanup)) => Err(format!("{error}\nWorktree cleanup: {cleanup}")),
        }
    }

    fn push(&self, commit: &str) -> Result<()> {
        clean(self.root)?;
        let head = revision(self.root, "HEAD")?;
        self.check_main(&head)?;
        self.check_remote(commit)?;
        if head != commit {
            run(self.root, "git", &["merge", "--ff-only", commit])?;
        }
        let tag_ref = format!("refs/tags/{}", self.tag);
        if git(self.root, &["tag", "--list", &self.tag])?.is_empty() {
            run(self.root, "git", &["tag", "--no-sign", &self.tag, commit])?;
        }
        let remote_main = self.remote("refs/heads/main")?;
        if remote_main.as_deref() != Some(commit) || self.remote(&tag_ref)?.is_none() {
            let main = format!("{commit}:refs/heads/main");
            let tag = format!("{tag_ref}:{tag_ref}");
            run(
                self.root,
                "git",
                &["push", "--atomic", "origin", &main, &tag],
            )?;
        }
        if self.remote("refs/heads/main")?.as_deref() != Some(commit)
            || self.remote(&tag_ref)?.is_none()
        {
            return Err(format!(
                "{} main and tag could not be verified after push.",
                self.kind
            ));
        }
        self.check_remote(commit)
    }
}

fn common_dir(root: &Path) -> Result<PathBuf> {
    let common = git(
        root,
        &["rev-parse", "--path-format=absolute", "--git-common-dir"],
    )?;
    canonical_path(PathBuf::from(common))
}

fn read_optional(path: &Path) -> Result<Option<String>> {
    match fs::read_to_string(path) {
        Ok(value) => Ok(Some(value)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(format!("{}: {error}", path.display())),
    }
}

fn write_state(path: &Path, bytes: &[u8]) -> Result<()> {
    let pending = path.with_extension("pending");
    fs::File::create(&pending)
        .and_then(|mut file| {
            file.write_all(bytes)?;
            file.sync_all()
        })
        .and_then(|()| fs::rename(&pending, path))
        .map_err(|error| format!("Could not record {}: {error}", path.display()))
}

fn operation_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 48
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
}

fn deploy(prism: &ReleaseSource<'_>, runner: &ReleaseSource<'_>, plan: &ReleasePlan) -> Result<()> {
    prism.check_remote(&revision(prism.root, "HEAD")?)?;
    runner.check_remote(&revision(runner.root, "HEAD")?)?;
    run(
        runner.root,
        "gh",
        &["auth", "status", "--hostname", "github.com"],
    )?;
    let commit = prism.prepare(|root| manifests::edit_prism(root, plan))?;
    prism.push(&commit)?;
    github::publish_prism(prism.root, &commit, &plan.prism_version)?;
    let commit = runner.prepare(|root| manifests::edit_runner(root, plan))?;
    runner.push(&commit)?;
    github::release_runner(runner.root, &commit, &plan.runner_version)
}

pub(super) fn execute(arguments: &[OsString]) -> Result<String> {
    let mut cursor = ArgCursor::new(arguments, USAGE);
    cursor.skip_command()?;
    let runner = canonical_path(cursor.expect_path("--runner")?.to_path_buf())?;
    let prism = canonical_path(cursor.expect_path("--prism")?.to_path_buf())?;
    let name = cursor.expect_value("--operation")?;
    let publish = match cursor.next_flag()? {
        None => false,
        Some("--publish") => true,
        Some(_) => return Err(USAGE.into()),
    };
    cursor.finish()?;
    if !operation_name(name) || runner == prism {
        return Err(USAGE.into());
    }
    if [
        "GIT_DIR",
        "GIT_COMMON_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
    ]
    .into_iter()
    .any(|key| std::env::var_os(key).is_some())
    {
        return Err("Run from a normal shell with no Git repository or index override.".into());
    }
    let state_root = common_dir(&runner)?.join("coordinated-releases");
    let state = state_root.join(format!("operation-{name}"));
    let _lock = if publish {
        fs::create_dir_all(&state).map_err(|error| error.to_string())?;
        let lock = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(state_root.join("publish.lock"))
            .map_err(|error| error.to_string())?;
        lock.try_lock()
            .map_err(|error| format!("Could not lock coordinated publication: {error}"))?;
        Some(lock)
    } else {
        None
    };
    let prism_head = validate_checkout(&prism, PRISM)?;
    let runner_head = validate_checkout(&runner, RUNNER)?;
    let plan_file = state.join("plan.json");
    let stored = read_optional(&plan_file)?;
    let plan: ReleasePlan = match &stored {
        Some(content) => serde_json::from_str(content).map_err(|error| error.to_string())?,
        None => manifests::plan(&prism, &runner, prism_head.clone(), runner_head.clone())?,
    };
    let summary = serde_json::to_string_pretty(&plan).map_err(|error| error.to_string())?;
    if !publish {
        return Ok(summary);
    }
    let prism = ReleaseSource {
        root: &prism,
        state: &state,
        base: &plan.prism_base,
        tag: format!("v{}", plan.prism_version),
        kind: "prism",
    };
    let runner = ReleaseSource {
        root: &runner,
        state: &state,
        base: &plan.runner_base,
        tag: format!("v{}", plan.runner_version),
        kind: "runner",
    };
    prism.check_main(&prism_head)?;
    runner.check_main(&runner_head)?;
    if stored.is_none() {
        write_state(&plan_file, summary.as_bytes())?;
    }
    log(&summary)?;
    deploy(&prism, &runner, &plan).map_err(|error| {
        format!(
            "{error}\nResume with the same operation name ({name}) after resolving the failure."
        )
    })?;
    Ok(format!(
        "Published Prism crates {} and Runner {}.",
        plan.prism_version, plan.runner_version
    ))
}
