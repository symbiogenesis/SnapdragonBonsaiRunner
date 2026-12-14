//! Owner-operated publication of Prism crates followed by the Windows Runner release.

mod github;
pub(super) use github::{api as github_read, committed_prism_revision};
pub(in crate::command) mod manifests;
mod preflight;
mod prism_runtime;
pub(super) mod promotion;
mod registry_audit;
mod runner_crates;
mod runner_source;

use std::ffi::OsString;
use std::fs;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;

use serde::{Deserialize, Serialize};

use self::registry_audit::GitPins;

use crate::Result;
use crate::impact::workspace::{is_lower_hex, read_bounded};

use super::ArgCursor;
use super::push_sanity::canonical_path;

pub(super) const PRISM: &str = "symbiogenesis/prism-inference";
const RUNNER: &str = "symbiogenesis/SnapdragonBonsaiRunner";
const USAGE: &str = "Usage: bonsai-ci coordinated-release --runner PATH --prism PATH \
                    [--operation NAME] [--publish | --publish-prism-only | --refresh-runner-source | \
                    --reuse-prism-from OLD_OPERATION | --abandon-reservation] [--preflight] \
                    [--include-prism-runtime] [--publish-runner-crates] [--skip-prism-crates] [--no-wait]";

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
enum PrismStageMode {
    AlreadyPinned,
    ReusePublishedRelease,
    BuildAndPublish,
}

#[derive(Deserialize, Serialize)]
struct ReleasePlan {
    #[serde(rename = "prism_base")]
    prism_base_commit: String,
    #[serde(rename = "runner_base")]
    runner_base_commit: String,
    // Older plans required the two bases to be identical.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    runner_remote_base: Option<String>,
    prism_version: String,
    runner_version: String,
    crates: Vec<CrateVersionChange>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    runner_crates: Vec<RunnerCrateChange>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    runner_sha2: Option<RunnerSha2Change>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    requires_prism_runtime: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    include_prism_runtime: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reuse_prism_from: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prism_mode: Option<PrismStageMode>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    skip_prism_crates: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    no_wait: bool,
}

impl ReleasePlan {
    // Prism builds before Runner publishes its local commits. Its Git dependencies
    // must use the reviewed public base, including any completed helper push.
    fn published_runner_base<'a>(&'a self, helper_commit: Option<&'a str>) -> &'a str {
        helper_commit
            .or(self.runner_remote_base.as_deref())
            .unwrap_or(&self.runner_base_commit)
    }
}

#[derive(Deserialize, Eq, PartialEq, Serialize)]
pub(super) struct RunnerCrateChange {
    pub(super) name: String,
    #[serde(rename = "manifest")]
    pub(super) manifest_path: String,
    #[serde(rename = "old")]
    pub(super) current_version: String,
    #[serde(rename = "new")]
    pub(super) next_version: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(super) publish: bool,
}

#[derive(Deserialize, Eq, PartialEq, Serialize)]
struct RunnerSha2Change {
    old: String,
    new: String,
}

#[derive(Deserialize, Eq, PartialEq, Serialize)]
struct CrateVersionChange {
    name: String,
    #[serde(rename = "manifest")]
    manifest_path: String,
    #[serde(rename = "old")]
    current_version: String,
    #[serde(rename = "new")]
    next_version: String,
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

fn require_clean_checkout(root: &Path) -> Result<()> {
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
    require_clean_checkout(root)?;
    revision(root, "HEAD")
}

struct ReleaseSource<'a> {
    root: &'a Path,
    state_dir: &'a Path,
    base_commit: &'a str,
    operation: &'a str,
    tag: String,
    kind: &'a str,
}

struct RemoteRefs {
    main_commit: String,
    tag_commit: Option<String>,
}

impl RemoteRefs {
    fn read(root: &Path, tag: &str) -> Result<Self> {
        let tag_ref = format!("refs/tags/{tag}");
        let peeled_ref = format!("{tag_ref}^{{}}");
        let output = git(
            root,
            &[
                "ls-remote",
                "origin",
                "refs/heads/main",
                &tag_ref,
                &peeled_ref,
            ],
        )?;
        Self::parse(&output, &tag_ref, &peeled_ref)
    }

    fn parse(output: &str, tag_ref: &str, peeled_ref: &str) -> Result<Self> {
        let (mut main, mut tag, mut peeled) = (None, None, None);
        for line in output.lines() {
            let (sha, name) = line.split_once('\t').ok_or("Malformed Git remote ref.")?;
            let entry = match name {
                "refs/heads/main" => &mut main,
                name if name == tag_ref => &mut tag,
                name if name == peeled_ref => &mut peeled,
                _ => return Err(format!("Unexpected Git remote ref {name}.")),
            };
            if !is_lower_hex(sha, 40) || entry.replace(sha.to_owned()).is_some() {
                return Err(format!("Unverifiable remote ref {name}."));
            }
        }
        if tag.is_none() && peeled.is_some() {
            return Err(format!("Remote returned a peeled tag without {tag_ref}."));
        }
        Ok(Self {
            main_commit: main.ok_or("Remote main is missing.")?,
            tag_commit: peeled.or(tag),
        })
    }
}

fn is_ancestor(root: &Path, ancestor: &str, head: &str) -> Result<bool> {
    if ancestor == head {
        return Ok(true);
    }
    let output = Command::new("git")
        .current_dir(root)
        .args(["merge-base", "--is-ancestor", ancestor, head])
        .output()
        .map_err(|error| error.to_string())?;
    match output.status.code() {
        Some(0) => Ok(true),
        Some(1) => Ok(false),
        _ => Err(format!(
            "Could not compare {ancestor} and {head}: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )),
    }
}

impl ReleaseSource<'_> {
    fn recorded_ref(&self) -> String {
        format!("refs/coordinated-releases/{}/{}", self.operation, self.kind)
    }

    fn recorded_commit(&self) -> Result<Option<String>> {
        let reference = self.recorded_ref();
        let line = git(
            self.root,
            &[
                "for-each-ref",
                "--format=%(refname) %(objectname)",
                &reference,
            ],
        )?;
        let durable = line.strip_prefix(&format!("{reference} "));
        let legacy = read_optional(&self.state_dir.join(self.kind))?;
        if !line.is_empty() && durable.is_none()
            || durable
                .zip(legacy.as_deref())
                .is_some_and(|(left, right)| left != right)
        {
            return Err(format!("Invalid recorded release source {reference}."));
        }
        let Some(commit) = durable.or(legacy.as_deref()) else {
            return Ok(None);
        };
        if !is_lower_hex(commit, 40)
            || git(self.root, &["log", "-1", "--format=%P", commit])? != self.base_commit
        {
            return Err(format!("Invalid recorded release commit {reference}."));
        }
        Ok(Some(commit.to_owned()))
    }

    fn check_main(&self, head: &str) -> Result<()> {
        if head == self.base_commit {
            return Ok(());
        }
        let Some(commit) = self.recorded_commit()? else {
            return Err(format!(
                "{} main changed since this operation was planned. Use a new operation name.",
                self.kind
            ));
        };
        if !is_ancestor(self.root, &commit, head)? {
            return Err(format!(
                "{} main has diverged from the recorded release commit.",
                self.kind
            ));
        }
        Ok(())
    }

    fn remote_refs(&self) -> Result<RemoteRefs> {
        RemoteRefs::read(self.root, &self.tag)
    }

    fn check_remote(&self, remote: &RemoteRefs, commit: Option<&str>) -> Result<()> {
        // Only fetch when a remote update hasn't been observed in this clone yet.
        if remote.main_commit != self.base_commit
            && Some(remote.main_commit.as_str()) != commit
            && revision(self.root, &format!("{}^{{commit}}", remote.main_commit)).is_err()
        {
            run(self.root, "git", &["fetch", "--no-tags", "origin", "main"])?;
        }
        if let Some(tag) = remote.tag_commit.as_deref() {
            if Some(tag) != commit || !is_ancestor(self.root, tag, &remote.main_commit)? {
                return Err(format!(
                    "Remote {} tag {} does not bind the recorded release on main.",
                    self.kind, self.tag
                ));
            }
        } else if !is_ancestor(
            self.root,
            &remote.main_commit,
            commit.unwrap_or(self.base_commit),
        )? {
            return Err(format!(
                "{} remote main has advanced since this release was planned.",
                self.kind
            ));
        }
        Ok(())
    }

    fn check_local_tag(&self, commit: Option<&str>) -> Result<()> {
        let tag_ref = format!("refs/tags/{}", self.tag);
        let local = git(self.root, &["tag", "--list", &self.tag])?;
        if !local.is_empty()
            && Some(revision(self.root, &format!("{tag_ref}^{{commit}}"))?.as_str()) != commit
        {
            return Err(format!(
                "Local tag {} points at different source.",
                self.tag
            ));
        }
        Ok(())
    }

    fn preflight(&self, expected_bases: &[&str]) -> Result<()> {
        if self.kind == "runner" {
            let state = common_dir(self.root)?.join("coordinated-releases");
            promotion::require_owner(&state, Some(self.operation))?;
        }
        let commit = self.recorded_commit()?;
        self.check_local_tag(commit.as_deref())?;
        let remote = self.remote_refs()?;
        self.check_remote(&remote, commit.as_deref())?;
        if !expected_bases.is_empty()
            && remote.tag_commit.is_none()
            && Some(remote.main_commit.as_str()) != commit.as_deref()
            && !expected_bases.contains(&remote.main_commit.as_str())
        {
            return Err(format!(
                "Runner main changed to {}. Review the new base with -RefreshRunnerSource before preparing a release.",
                remote.main_commit
            ));
        }
        Ok(())
    }

    fn prepare(
        &self,
        edit: impl FnOnce(&Path) -> Result<Vec<String>>,
        audit: impl FnOnce(&Path) -> Result<()>,
    ) -> Result<String> {
        let scratch = self.state_dir.join(format!("{}-worktree", self.kind));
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
            &[
                "worktree",
                "add",
                "--detach",
                scratch_path,
                self.base_commit,
            ],
        )?;
        let prepared = (|| {
            let mut files = edit(&scratch)?;
            run(&scratch, "cargo", &["update", "--workspace"])?;
            audit(&scratch)?;
            files.push("Cargo.lock".into());
            files.sort();
            files.dedup();
            let mut stage = vec!["add", "--"];
            stage.extend(files.iter().map(String::as_str));
            run(&scratch, "git", &stage)?;
            if self.kind == "runner" {
                let inventory =
                    runner_source::update_inventory(&scratch, self.base_commit, &files)?;
                run(&scratch, "git", &["add", "--", &inventory])?;
            }
            run(&scratch, "git", &["diff", "--cached", "--check"])?;
            self.check_main(&revision(self.root, "HEAD")?)?;
            let message = format!("Prepare {} {}", self.kind, self.tag);
            run(&scratch, "git", &["commit", "-m", &message])?;
            require_clean_checkout(&scratch)?;
            let commit = revision(&scratch, "HEAD")?;
            run(
                self.root,
                "git",
                &["update-ref", &self.recorded_ref(), &commit, ""],
            )?;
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

    fn push(
        &self,
        commit: &str,
        expected_base: &str,
        audit: Option<&str>,
        refetch: bool,
    ) -> Result<()> {
        let remote = self.remote_refs()?;
        self.check_remote(&remote, Some(commit))?;
        self.check_local_tag(Some(commit))?;
        if remote.tag_commit.is_some()
            || remote.main_commit == commit
            || is_ancestor(self.root, commit, &remote.main_commit)?
        {
            return Ok(());
        }
        if self.kind == "runner" && remote.main_commit != expected_base {
            return Err("Remote main differs from the reviewed release base.".into());
        }
        require_clean_checkout(self.root)?;
        if git(self.root, &["symbolic-ref", "HEAD"])? != "refs/heads/main" {
            return Err(format!(
                "{} checkout moved off main during release preparation.",
                self.kind
            ));
        }
        let head = revision(self.root, "HEAD")?;
        if head != self.base_commit && head != commit {
            return Err(format!(
                "{} main moved during release preparation.",
                self.kind
            ));
        }
        if head != commit {
            run(self.root, "git", &["merge", "--ff-only", commit])?;
        }
        if refetch {
            fetch_locked(self.root)?;
        }
        #[cfg(windows)]
        if self.kind == "prism" {
            log(
                "Preparing the exact committed Prism push checker offline within three minutes, including native teardown.",
            )?;
            let output = super::push_sanity::prepare_prism(self.root, commit)?;
            log(output.trim_end())?;
        }
        if revision(self.root, "HEAD")? != commit {
            return Err(format!("{} main moved during push preparation.", self.kind));
        }
        let main = format!("{commit}:refs/heads/main");
        let arguments = ["push", "origin", &main];
        if self.kind == "runner" {
            promotion::push_main(self.root, expected_base, audit, &arguments)?;
        } else {
            run(self.root, "git", &arguments)?;
        }
        let remote = self.remote_refs()?;
        if remote.main_commit != commit && !is_ancestor(self.root, commit, &remote.main_commit)? {
            return Err(format!(
                "{} main push could not be verified after push.",
                self.kind
            ));
        }
        self.check_remote(&remote, Some(commit))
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

fn is_valid_operation_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 48
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
}

fn read_plan(path: &Path) -> Result<Option<ReleasePlan>> {
    read_optional(path)?
        .map(|content| serde_json::from_str(&content).map_err(|error| error.to_string()))
        .transpose()
}

fn operation_state_dir(root: &Path, name: &str) -> PathBuf {
    root.join(format!("operation-{name}"))
}

fn inherit_prism_plan(
    state_root: &Path,
    old: &str,
    runner: &Path,
    runner_base_commit: String,
) -> Result<ReleasePlan> {
    let mut plan = read_plan(&operation_state_dir(state_root, old).join("plan.json"))?
        .ok_or_else(|| format!("Prism source operation {old} has no saved release plan."))?;
    plan.reuse_prism_from = Some(plan.reuse_prism_from.unwrap_or_else(|| old.to_owned()));
    plan.runner_base_commit = runner_base_commit;
    plan.runner_version = manifests::next_runner_version(runner)?;
    manifests::verify_runner_source(runner, &plan)?;
    Ok(plan)
}

fn verify_original_prism_plan(state: &Path, plan: &ReleasePlan) -> Result<()> {
    let original = read_plan(&state.join("plan.json"))?
        .ok_or("The original Prism operation has no saved release plan.")?;
    if original.reuse_prism_from.is_some()
        || original.prism_base_commit != plan.prism_base_commit
        || original.prism_version != plan.prism_version
        || original.crates != plan.crates
        || original.runner_crates != plan.runner_crates
        || original.runner_sha2 != plan.runner_sha2
        || original.requires_prism_runtime != plan.requires_prism_runtime
        || original.include_prism_runtime != plan.include_prism_runtime
        || effective_prism_mode(&original) != effective_prism_mode(plan)
        || original.skip_prism_crates != plan.skip_prism_crates
    {
        return Err("Inherited Prism identities differ from the original release plan.".into());
    }
    Ok(())
}

fn published_prism_commit(prism: &ReleaseSource<'_>, plan: &ReleasePlan) -> Result<String> {
    if effective_prism_mode(plan) == PrismStageMode::BuildAndPublish {
        prism
            .recorded_commit()?
            .ok_or_else(|| "The original Prism operation has no recorded commit.".into())
    } else {
        Ok(prism.base_commit.into())
    }
}

fn verify_reused_prism(prism: &ReleaseSource<'_>, plan: &ReleasePlan) -> Result<()> {
    let commit = published_prism_commit(prism, plan)?;
    let remote = prism.remote_refs()?;
    if remote.tag_commit.as_deref() != Some(&commit) {
        return Err("The original Prism release tag does not bind the recorded commit.".into());
    }
    prism.check_local_tag(Some(&commit))?;
    prism.check_remote(&remote, Some(&commit))?;
    if effective_prism_mode(plan) == PrismStageMode::BuildAndPublish && !plan.skip_prism_crates {
        github::verify_published_prism(prism.root, &commit, &plan.prism_version, prism.state_dir)?;
    }
    Ok(())
}

fn read_input(root: &Path, name: &str) -> Result<String> {
    let path = root.join(name);
    read_bounded(&path, 2 * 1024 * 1024, "Release lockfile exceeds 2 MiB.")
        .and_then(|bytes| String::from_utf8(bytes).map_err(|error| error.to_string()))
        .map_err(|error| format!("{}: {error}", path.display()))
}

fn audit_runner_locks(root: &Path, prism: &Path) -> Result<()> {
    let runner_lock = read_input(root, "Cargo.lock")?;
    let sdk_lock = read_input(root, "tools/hexagon/sdk-reader/Cargo.lock")?;
    let revision = github::local_runtime_pin(root)?.source_commit;
    let prism_lock = git(prism, &["show", &format!("{revision}:Cargo.lock")]).or_else(|_| {
        capture(
            prism,
            "gh",
            &[
                "api",
                "--header",
                "Accept: application/vnd.github.raw+json",
                &format!("repos/{PRISM}/contents/Cargo.lock?ref={revision}"),
            ],
        )
    })?;
    registry_audit::verify(&[
        ("Runner Cargo.lock", &runner_lock, GitPins::Prism(&revision)),
        ("Hexagon SDK reader Cargo.lock", &sdk_lock, GitPins::None),
        (
            "Pinned Prism runtime Cargo.lock",
            &prism_lock,
            GitPins::Runner(None),
        ),
    ])
}

fn should_run_runner_crates_stage(plan: &ReleasePlan) -> bool {
    plan.reuse_prism_from.is_none()
        && effective_prism_mode(plan) == PrismStageMode::BuildAndPublish
        && !plan.runner_crates.is_empty()
}

fn effective_prism_mode(plan: &ReleasePlan) -> PrismStageMode {
    if let Some(mode) = plan.prism_mode {
        return mode;
    }
    if plan.requires_prism_runtime || plan.include_prism_runtime {
        PrismStageMode::BuildAndPublish
    } else {
        PrismStageMode::AlreadyPinned
    }
}

fn default_operation_name(runner: &Path) -> Result<String> {
    let version = manifests::next_runner_version(runner)?;
    Ok(format!("release-v{}", version.replace('.', "-")))
}

fn select_operation(
    runner: &Path,
    explicit: Option<&str>,
    reserved: Option<&promotion::Reservation>,
) -> Result<String> {
    // Preparing Runner advances its workspace version. Deriving the name again
    // would start the next patch instead of following the original dispatch.
    match (explicit, reserved) {
        (Some(name), _) => Ok(name.into()),
        (None, Some(reservation)) => Ok(reservation.operation.clone()),
        (None, None) => default_operation_name(runner),
    }
}

fn has_preparation(runner: &Path, prism: &Path, state: &Path, name: &str) -> Result<bool> {
    let prefix = format!("refs/coordinated-releases/{name}/");
    for root in [runner, prism] {
        if !git(
            root,
            &["for-each-ref", "--count=1", "--format=%(refname)", &prefix],
        )?
        .is_empty()
        {
            return Ok(true);
        }
    }
    for kind in ["runner", "prism"] {
        let path = state.join(kind);
        if path
            .try_exists()
            .map_err(|error| format!("{}: {error}", path.display()))?
        {
            return Ok(true);
        }
    }
    Ok(false)
}

fn read_operation_plan(
    runner: &Path,
    prism: &Path,
    state: &Path,
    name: &str,
    required: bool,
) -> Result<Option<ReleasePlan>> {
    let stored = read_plan(&state.join("plan.json"))?;
    // Prism and helper commits can outlive a lost plan before Runner reserves main.
    if stored.is_none() && (required || has_preparation(runner, prism, state, name)?) {
        return Err(format!(
            "Cannot recover operation {name} without its original release plan."
        ));
    }
    Ok(stored)
}

pub(in crate::command) fn verify_runner_pins(root: &Path) -> Result<()> {
    let pin = github::local_runtime_pin(root)?;
    prism_runtime::verify_reference_pin(root, &pin)?;
    manifests::verify_prism_git_pins(root, &pin.source_commit)
}

fn prism_is_already_pinned(prism_head: &str, version: &str, runner: &Path) -> Result<bool> {
    let pin = github::local_runtime_pin(runner)?;
    Ok(pin.source_commit == prism_head
        && pin.version == version
        && prism_runtime::verify_reference_pin(runner, &pin).is_ok()
        && manifests::verify_prism_git_pins(runner, prism_head).is_ok())
}

fn detect_prism_plan(
    prism: &Path,
    runner: &Path,
    prism_head: String,
    runner_head: String,
    prism_state: &Path,
    publish_runner_crates: bool,
    skip_prism_crates: bool,
    no_wait: bool,
) -> Result<ReleasePlan> {
    let current_version = manifests::current_prism_version(prism)?;
    if prism_is_already_pinned(&prism_head, &current_version, runner)? {
        let runner_version = manifests::next_runner_version(runner)?;
        return Ok(ReleasePlan {
            prism_base_commit: prism_head,
            runner_base_commit: runner_head,
            runner_remote_base: None,
            prism_version: current_version,
            runner_version,
            crates: Vec::new(),
            runner_crates: Vec::new(),
            runner_sha2: None,
            requires_prism_runtime: false,
            include_prism_runtime: false,
            reuse_prism_from: None,
            prism_mode: Some(PrismStageMode::AlreadyPinned),
            skip_prism_crates,
            no_wait,
        });
    }
    if prism_runtime::try_reuse_published_lock(prism, &prism_head, &current_version, prism_state)? {
        let runner_version = manifests::next_runner_version(runner)?;
        return Ok(ReleasePlan {
            prism_base_commit: prism_head,
            runner_base_commit: runner_head,
            runner_remote_base: None,
            prism_version: current_version,
            runner_version,
            crates: Vec::new(),
            runner_crates: Vec::new(),
            runner_sha2: None,
            requires_prism_runtime: true,
            include_prism_runtime: true,
            reuse_prism_from: None,
            prism_mode: Some(PrismStageMode::ReusePublishedRelease),
            skip_prism_crates,
            no_wait,
        });
    }
    let mut plan = manifests::plan(
        prism,
        runner,
        prism_head,
        runner_head,
        publish_runner_crates,
    )?;
    plan.requires_prism_runtime = true;
    plan.include_prism_runtime = true;
    plan.prism_mode = Some(PrismStageMode::BuildAndPublish);
    plan.skip_prism_crates = skip_prism_crates;
    plan.no_wait = no_wait;
    Ok(plan)
}

fn reviewed_runner_base(root: &Path, local: &str, remote: &str) -> Result<String> {
    if !is_lower_hex(remote, 40) || !is_ancestor(root, remote, local)? {
        return Err(format!(
            "Runner GitHub main {remote} is not an ancestor of reviewed local main {local}. Integrate remote changes before preview."
        ));
    }
    Ok(remote.to_owned())
}

// A push guard can reject a preparation after the local fast-forward. Keep
// that commit reachable in main's history and only supersede its private
// preparation ref after checking the original remote base and release state.
fn check_reverted_preparation(
    root: &Path,
    prepared: &str,
    head: &str,
    reviewed_remote: &str,
    remote: &RemoteRefs,
) -> Result<()> {
    if remote.main_commit != reviewed_remote
        || remote.tag_commit.is_some()
        || prepared == head
        || !is_ancestor(root, prepared, head)?
        || is_ancestor(root, prepared, reviewed_remote)?
    {
        return Err("Refresh requires a reverted local preparation, the original GitHub main and no release tag.".into());
    }
    Ok(())
}

fn deploy(
    prism: &ReleaseSource<'_>,
    runner: &ReleaseSource<'_>,
    plan: &ReleasePlan,
    prism_only: bool,
    run_preflight: bool,
) -> Result<String> {
    let mode = effective_prism_mode(plan);
    let remote_base = plan.published_runner_base(None);
    thread::scope(|scope| {
        let prism_preflight = scope.spawn(|| {
            if plan.reuse_prism_from.is_some() || mode == PrismStageMode::ReusePublishedRelease {
                verify_reused_prism(prism, plan)
            } else {
                if mode == PrismStageMode::BuildAndPublish {
                    prism.preflight(&[])?;
                }
                Ok(())
            }
        });
        let runner_preflight = scope.spawn(|| {
            reviewed_runner_base(runner.root, &plan.runner_base_commit, remote_base)?;
            if runner.base_commit == plan.runner_base_commit {
                runner.preflight(&[remote_base])
            } else {
                // A recorded helper-crates bump may itself be awaiting push.
                runner.preflight(&[remote_base, runner.base_commit])
            }
        });
        let auth = run(
            runner.root,
            "gh",
            &["auth", "status", "--hostname", "github.com"],
        );
        prism_preflight
            .join()
            .map_err(|_| "Prism release preflight failed unexpectedly.")??;
        runner_preflight
            .join()
            .map_err(|_| "Runner release preflight failed unexpectedly.")??;
        auth
    })?;
    if run_preflight {
        preflight::run(
            prism.root,
            runner.root,
            plan.reuse_prism_from.is_none() && mode == PrismStageMode::BuildAndPublish,
        )?;
    }
    let post_crates_base = if should_run_runner_crates_stage(plan) {
        runner_crates::run_stage(
            runner.root,
            &plan.runner_base_commit,
            remote_base,
            runner.operation,
            runner.state_dir,
            &plan.runner_crates,
        )?
    } else {
        None
    };
    let effective_runner_base = post_crates_base.as_deref().unwrap_or(runner.base_commit);
    let push_base = plan.published_runner_base(post_crates_base.as_deref());
    let runner_release_source = ReleaseSource {
        root: runner.root,
        state_dir: runner.state_dir,
        base_commit: effective_runner_base,
        operation: runner.operation,
        tag: runner.tag.clone(),
        kind: runner.kind,
    };
    let runner = &runner_release_source;
    let prepare = || {
        (!prism_only)
            .then(|| prepare_runner(prism, runner, plan))
            .transpose()
    };
    let prepared = if plan.reuse_prism_from.is_none() && mode == PrismStageMode::BuildAndPublish {
        let commit = prism.prepare(
            |root| manifests::edit_prism(root, plan, push_base),
            |root| {
                let lock = read_input(root, "Cargo.lock")?;
                registry_audit::verify(&[("Prism Cargo.lock", &lock, GitPins::Runner(Some(push_base)))])?;
                #[cfg(windows)]
                {
                    log("Checking the staged Prism runtime's exact native Release analyzer selection before pushing.")?;
                    log(&super::push_sanity::check_prism_release(
                        root,
                        &prism.root.join("target"),
                    )?)?;
                }
                Ok(())
            },
        )?;
        prism.push(&commit, prism.base_commit, None, false)?;
        prism_runtime::publish_and_stage(
            prism.root,
            &commit,
            &plan.prism_version,
            prism.operation,
            prism.state_dir,
            plan.skip_prism_crates,
            prepare,
        )?
    } else {
        if mode == PrismStageMode::ReusePublishedRelease {
            prism_runtime::fetch_and_verify_published_lock(
                prism.root,
                prism.base_commit,
                &plan.prism_version,
                prism.state_dir,
                true,
            )?;
        }
        prepare()?
    };
    let Some(prepared) = prepared else {
        return Ok(format!(
            "Published and verified Prism {}. The Runner stage requires the matching published Prism runtime.",
            plan.prism_version
        ));
    };
    publish_runner(runner, plan, prepared, push_base)
}

struct PreparedRunner {
    commit: String,
    candidate_app: Option<u64>,
    resuming: bool,
}

fn fetch_locked(root: &Path) -> Result<()> {
    run(
        root,
        "cargo",
        &["fetch", "--locked", "--target", "aarch64-pc-windows-msvc"],
    )
}

fn prepare_runner(
    prism: &ReleaseSource<'_>,
    runner: &ReleaseSource<'_>,
    plan: &ReleasePlan,
) -> Result<PreparedRunner> {
    let prism_revision = match effective_prism_mode(plan) {
        PrismStageMode::AlreadyPinned => None,
        PrismStageMode::ReusePublishedRelease => Some(prism.base_commit.to_owned()),
        PrismStageMode::BuildAndPublish => Some(
            prism
                .recorded_commit()?
                .ok_or("Missing prepared Prism source.")?,
        ),
    };
    let resuming = runner.recorded_commit()?.is_some();
    if !resuming {
        let current = validate_checkout(runner.root, RUNNER)?;
        if current != runner.base_commit {
            return Err("Runner main advanced while publishing Prism. Review the new source with -RefreshRunnerSource before preparing Runner.".into());
        }
        if let Some(revision) = prism_revision.as_deref() {
            prism_runtime::verify_staged_runtime_lock(
                prism.state_dir,
                &plan.prism_version,
                revision,
            )?;
        }
    }
    let candidate_app = promotion::configured_app(runner.root)?;
    // The immutable push hook rebuilds its checker offline. Warm Cargo once
    // per preparation, including a resumed push after local cache eviction.
    let commit = runner.prepare(
        |root| {
            let mut files = manifests::edit_runner(root, plan)?;
            if let Some(revision) = prism_revision.as_deref() {
                files.extend(manifests::edit_runner_prism_pins(root, revision)?);
                files.extend(prism_runtime::apply_runner_updates(
                    root,
                    prism.state_dir,
                    &plan.prism_version,
                    revision,
                )?);
            }
            Ok(files)
        },
        |root| {
            verify_runner_pins(root)?;
            github::parallel(
                || audit_runner_locks(root, prism.root),
                || fetch_locked(root),
            )?;
            if prism_revision.is_some() {
                preflight::run_broker_capability_tests(root, Some(&runner.root.join("target")))?;
            }
            Ok(())
        },
    )?;
    if let Some(revision) = prism_revision.as_deref() {
        github::verify_prism_runtime(
            prism.root,
            runner.root,
            &commit,
            &plan.prism_version,
            revision,
        )?;
    }
    Ok(PreparedRunner {
        commit,
        candidate_app,
        resuming,
    })
}

fn publish_runner(
    runner: &ReleaseSource<'_>,
    plan: &ReleasePlan,
    prepared: PreparedRunner,
    push_base: &str,
) -> Result<String> {
    let PreparedRunner {
        commit,
        candidate_app,
        resuming,
    } = prepared;
    let promotion_state = common_dir(runner.root)?.join("coordinated-releases");
    let reservation = promotion::Reservation {
        operation: runner.operation.into(),
        commit: commit.clone(),
        tag: runner.tag.clone(),
    };
    let remote = runner.remote_refs()?;
    runner.check_remote(&remote, Some(&commit))?;
    let mut audit = None;
    if remote.tag_commit.is_none() {
        if remote.main_commit == push_base {
            promotion::reserve(&promotion_state, &reservation)?;
            if let Some(app) = candidate_app {
                let staging = promotion::stage_release_candidate(runner.root, &commit)?;
                let observed = promotion::require_attestation(runner.root, push_base, &commit, app)
                    .map_err(|error| {
                        format!(
                            "{error}\nRunner release candidate {commit} is staged on {staging}. Obtain its owner-operated candidate verdict, then resume the same operation."
                        )
                    })?;
                audit = Some(observed);
            }
        } else if remote.main_commit == commit {
            promotion::reserve(&promotion_state, &reservation)?;
        } else {
            return Err("Runner remote main changed during release preparation.".into());
        }
    } else if remote.main_commit == commit {
        promotion::reserve(&promotion_state, &reservation)?;
    }
    runner.push(&commit, push_base, audit.as_deref(), resuming)?;
    let handoff = github::release_runner(
        runner.root,
        &commit,
        &plan.runner_version,
        runner.state_dir,
        !plan.no_wait,
    )?;
    if handoff == github::RunnerHandoff::ConfirmedDispatch {
        return Ok(format!(
            "Pushed Runner {} ({commit}) and confirmed the exact Windows Release dispatch for {}. Main remains reserved for {}; resume with -Publish to verify publication.",
            plan.runner_version, runner.tag, runner.operation
        ));
    }
    promotion::clear_for_verified_release(&promotion_state, &reservation)?;
    Ok(format!(
        "Completed operation {} with Prism {} and Runner {}.",
        runner.operation, plan.prism_version, plan.runner_version
    ))
}

fn update_no_wait(stored: &mut bool, action: Option<&str>, no_wait: bool) -> bool {
    // NoWait controls this publication invocation, not future resumptions.
    // Preserve an existing preview otherwise, but plain Publish must wait.
    if *stored != no_wait && (no_wait || action == Some("--publish")) {
        *stored = no_wait;
        true
    } else {
        false
    }
}

fn conflict_message(first: &str, second: &str) -> String {
    match (first, second) {
        ("--abandon-reservation", _) | (_, "--abandon-reservation") => {
            "Use -AbandonReservation separately after reviewing the interrupted operation.".into()
        }
        ("--publish-prism-only", _) | (_, "--publish-prism-only") => {
            "Use -PublishPrismOnly separately from -Publish, -RefreshRunnerSource, and -ReusePrismFrom."
                .into()
        }
        ("--publish", "--refresh-runner-source") | ("--refresh-runner-source", "--publish") => {
            "Preview the refreshed Runner source before publishing.".into()
        }
        ("--reuse-prism-from", _) | (_, "--reuse-prism-from") => {
            "ReusePrismFrom is for a new operation preview.".into()
        }
        _ => USAGE.into(),
    }
}

pub(super) fn execute(arguments: &[OsString]) -> Result<String> {
    let mut cursor = ArgCursor::new(arguments, USAGE);
    cursor.skip_command()?;
    let runner = canonical_path(cursor.expect_path("--runner")?.to_path_buf())?;
    let prism = canonical_path(cursor.expect_path("--prism")?.to_path_buf())?;
    let mut explicit_operation: Option<String> = None;
    let mut action: Option<&str> = None;
    let mut reuse: Option<String> = None;
    let mut run_preflight = false;
    let mut include_prism_runtime = false;
    let mut publish_runner_crates = false;
    let mut skip_prism_crates = false;
    let mut no_wait = false;
    while let Some(flag) = cursor.next_flag()? {
        match flag {
            "--operation" => {
                if explicit_operation.is_some() {
                    return Err(USAGE.into());
                }
                explicit_operation = Some(cursor.next_str()?.to_ascii_lowercase());
            }
            "--publish"
            | "--publish-prism-only"
            | "--refresh-runner-source"
            | "--abandon-reservation" => {
                if let Some(previous) = action {
                    return Err(conflict_message(previous, flag));
                }
                if reuse.is_some() {
                    return Err(conflict_message("--reuse-prism-from", flag));
                }
                action = Some(flag);
            }
            "--reuse-prism-from" => {
                if let Some(previous) = action {
                    return Err(conflict_message(previous, flag));
                }
                if reuse.is_some() {
                    return Err(USAGE.into());
                }
                reuse = Some(cursor.next_str()?.to_ascii_lowercase());
            }
            "--preflight" => {
                if run_preflight {
                    return Err(USAGE.into());
                }
                run_preflight = true;
            }
            "--include-prism-runtime" => {
                if include_prism_runtime {
                    return Err(USAGE.into());
                }
                include_prism_runtime = true;
            }
            "--publish-runner-crates" => {
                if publish_runner_crates {
                    return Err(USAGE.into());
                }
                publish_runner_crates = true;
            }
            "--skip-prism-crates" => {
                if skip_prism_crates {
                    return Err(USAGE.into());
                }
                skip_prism_crates = true;
            }
            "--no-wait" => {
                if no_wait {
                    return Err(USAGE.into());
                }
                no_wait = true;
            }
            _ => return Err(USAGE.into()),
        }
    }
    cursor.finish()?;
    if run_preflight
        && matches!(
            action,
            Some("--abandon-reservation" | "--refresh-runner-source")
        )
    {
        return Err("Use -Preflight only on preview, -Publish, or -PublishPrismOnly.".into());
    }
    if include_prism_runtime
        && matches!(
            action,
            Some("--abandon-reservation" | "--refresh-runner-source")
        )
    {
        return Err(
            "Use -IncludePrismRuntime only on preview, -Publish, or -PublishPrismOnly.".into(),
        );
    }
    if publish_runner_crates
        && (reuse.is_some()
            || matches!(
                action,
                Some("--abandon-reservation" | "--refresh-runner-source")
            ))
    {
        return Err(
            "Use -PublishRunnerCrates only on preview, -Publish, or -PublishPrismOnly.".into(),
        );
    }
    if (skip_prism_crates || no_wait)
        && matches!(
            action,
            Some("--abandon-reservation" | "--refresh-runner-source")
        )
    {
        return Err(
            "Use -SkipPrismCrates and -NoWait only on preview, -Publish, or -PublishPrismOnly."
                .into(),
        );
    }
    if runner == prism {
        return Err(USAGE.into());
    }
    let prism_only = action == Some("--publish-prism-only");
    if (prism_only || action == Some("--publish")) && !cfg!(all(windows, target_arch = "aarch64")) {
        return Err("Coordinated publication requires native Windows ARM64.".into());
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
    let _lock = promotion::lock(&state_root)?;
    let reservation = promotion::read_reservation(&state_root)?;
    let name = select_operation(&runner, explicit_operation.as_deref(), reservation.as_ref())?;
    if !is_valid_operation_name(&name)
        || reuse
            .as_ref()
            .is_some_and(|old| !is_valid_operation_name(old) || old == &name)
    {
        return Err(USAGE.into());
    }
    promotion::require_owner(&state_root, Some(&name))?;
    let state = operation_state_dir(&state_root, &name);
    fs::create_dir_all(&state).map_err(|error| error.to_string())?;
    let plan_file = state.join("plan.json");
    let stored = read_operation_plan(
        &runner,
        &prism,
        &state,
        &name,
        reservation.is_some() || action == Some("--abandon-reservation"),
    )?;
    log(&format!("Coordinated release operation {name}"))?;
    let (prism_head, runner_head) = thread::scope(|scope| {
        let prism_head = scope.spawn(|| validate_checkout(&prism, PRISM));
        let runner_head = validate_checkout(&runner, RUNNER);
        Ok::<_, String>((
            prism_head
                .join()
                .map_err(|_| "Prism checkout validation failed unexpectedly.")??,
            runner_head?,
        ))
    })?;
    let runner_remote = if action == Some("--abandon-reservation") {
        None
    } else {
        let (_, remote) = github::parallel(
            || github::show_existing_main_runs(&prism, PRISM, &prism_head),
            || github::show_existing_main_runs(&runner, RUNNER, &runner_head),
        )?;
        Some(remote)
    };
    let stale_auto_preview = explicit_operation.is_none()
        && action.is_none()
        && reservation.is_none()
        && stored.as_ref().is_some_and(|plan| {
            plan.reuse_prism_from.is_none()
                && (plan.prism_base_commit != prism_head || plan.runner_base_commit != runner_head)
        })
        && !has_preparation(&runner, &prism, &state, &name)?;
    let existing = stored.is_some() && !stale_auto_preview;
    let mut plan = match (stored, reuse.as_deref(), stale_auto_preview) {
        (Some(_), Some(_), _) => return Err("ReusePrismFrom requires a new operation name.".into()),
        (Some(plan), None, false) => plan,
        (None, Some(old), _) => inherit_prism_plan(&state_root, old, &runner, runner_head.clone())?,
        (_, None, _) => detect_prism_plan(
            &prism,
            &runner,
            prism_head.clone(),
            runner_head.clone(),
            &state,
            publish_runner_crates,
            skip_prism_crates,
            no_wait,
        )?,
    };
    let original_runner_remote = plan.published_runner_base(None).to_owned();
    if !existing || action == Some("--refresh-runner-source") {
        plan.runner_remote_base = Some(reviewed_runner_base(
            &runner,
            &runner_head,
            runner_remote
                .as_deref()
                .ok_or("Missing Runner remote base.")?,
        )?);
    }
    if prism_only
        && (plan.reuse_prism_from.is_some()
            || effective_prism_mode(&plan) != PrismStageMode::BuildAndPublish)
    {
        return Err("PublishPrismOnly requires unreleased changes in Prism.".into());
    }
    let prism_operation = plan.reuse_prism_from.as_deref().unwrap_or(&name);
    if plan.reuse_prism_from.is_some()
        && (!is_valid_operation_name(prism_operation)
            || prism_operation != prism_operation.to_ascii_lowercase()
            || prism_operation == name)
    {
        return Err("Invalid original Prism operation name in release plan.".into());
    }
    let prism_state = operation_state_dir(&state_root, prism_operation);
    let prism = ReleaseSource {
        root: &prism,
        state_dir: &prism_state,
        base_commit: &plan.prism_base_commit,
        operation: prism_operation,
        tag: format!("v{}", plan.prism_version),
        kind: "prism",
    };
    let runner_crates_commit =
        runner_crates::recorded_commit(&runner, &name, &plan.runner_base_commit)?;
    let effective_runner_base = runner_crates_commit
        .clone()
        .unwrap_or_else(|| plan.runner_base_commit.clone());
    let runner = ReleaseSource {
        root: &runner,
        state_dir: &state,
        base_commit: &effective_runner_base,
        operation: &name,
        tag: format!("v{}", plan.runner_version),
        kind: "runner",
    };
    if action == Some("--abandon-reservation") {
        let commit = runner
            .recorded_commit()?
            .ok_or("No prepared Runner release commit.")?;
        let reservation = promotion::Reservation {
            operation: name.clone(),
            commit,
            tag: runner.tag.clone(),
        };
        promotion::require_reserved(&state_root, &reservation)?;
        github::require_idle_runner(
            runner.root,
            &reservation.commit,
            &plan.runner_version,
            runner.state_dir,
        )?;
        promotion::clear(&state_root, &reservation)?;
        return Ok(format!(
            "Cleared the reservation for {} at {}.",
            reservation.operation, reservation.commit
        ));
    }
    prism.check_main(&prism_head)?;
    if plan.reuse_prism_from.is_some() {
        verify_original_prism_plan(&prism_state, &plan)?;
        let recorded = published_prism_commit(&prism, &plan)?;
        prism.check_local_tag(Some(&recorded))?;
    }
    if reuse.is_some() {
        runner.check_local_tag(None)?;
    }
    if action == Some("--refresh-runner-source") {
        if !existing
            || reservation.is_some()
            || runner_crates_commit.is_some()
            || !is_ancestor(runner.root, runner.base_commit, &runner_head)?
        {
            return Err(
                "Refreshing Runner requires an existing operation, a fast-forwarded main, no helper bump and no active reservation."
                    .into(),
            );
        }
        runner.check_local_tag(None)?;
        manifests::verify_runner_source(runner.root, &plan)?;
        runner_source::verify_inventory(runner.root, &runner_head, &name, true)?;
        if let Some(prepared) = runner.recorded_commit()? {
            if read_optional(&state.join("runner"))?.is_some() {
                return Err("Cannot supersede a legacy Runner preparation receipt.".into());
            }
            check_reverted_preparation(
                runner.root,
                &prepared,
                &runner_head,
                &original_runner_remote,
                &runner.remote_refs()?,
            )?;
            github::require_unpublished_runner(
                runner.root,
                &prepared,
                &plan.runner_version,
                &state,
            )?;
            if validate_checkout(runner.root, RUNNER)? != runner_head {
                return Err("Runner main moved during release refresh.".into());
            }
            // Compare-and-delete under the operation lock. If writing the plan
            // is interrupted, the ordinary pre-preparation refresh can resume.
            git(
                runner.root,
                &["update-ref", "-d", &runner.recorded_ref(), &prepared],
            )?;
        }
        plan.runner_base_commit = runner_head;
        let summary = serde_json::to_string_pretty(&plan).map_err(|error| error.to_string())?;
        write_state(&plan_file, summary.as_bytes())?;
        return Ok(summary);
    }
    if runner_crates_commit.is_none() || runner_head != plan.runner_base_commit {
        runner.check_main(&runner_head)?;
    }
    // A prepared operation has the verified bundle. Crate publication may
    // still need to be resumed and verified before the Runner push.
    let runner_prepared = runner.recorded_commit()?;
    if let Some(reservation) = reservation
        && (runner_prepared.as_ref() != Some(&reservation.commit) || reservation.tag != runner.tag)
    {
        return Err(format!(
            "Operation {name} differs from its reserved Runner source or tag."
        ));
    }
    if prism_only && runner_prepared.is_some() {
        return Err("PublishPrismOnly requires an operation before Runner preparation.".into());
    }
    if runner_prepared.is_none() {
        let inventory_commit = if runner_head == effective_runner_base {
            &effective_runner_base
        } else {
            &plan.runner_base_commit
        };
        runner_source::verify_inventory(runner.root, inventory_commit, &name, !prism_only)?;
        if effective_prism_mode(&plan) == PrismStageMode::AlreadyPinned
            && !prism_is_already_pinned(prism.base_commit, &plan.prism_version, runner.root)?
        {
            return Err("The reviewed Runner source no longer pins the planned Prism runtime. Preview a new operation.".into());
        }
    }
    if include_prism_runtime && plan.reuse_prism_from.is_some() && !plan.include_prism_runtime {
        return Err("Use -IncludePrismRuntime when planning the original Prism operation.".into());
    }
    let mut plan_updated = false;
    if existing && skip_prism_crates && !plan.skip_prism_crates {
        if plan.reuse_prism_from.is_some() || prism.recorded_commit()?.is_some() {
            return Err(
                "Cannot remove Prism crate publication from a prepared or inherited operation."
                    .into(),
            );
        }
        plan.skip_prism_crates = true;
        plan_updated = true;
    }
    plan_updated |= update_no_wait(&mut plan.no_wait, action, no_wait);
    if existing
        && publish_runner_crates
        && plan.runner_crates.is_empty()
        && runner_crates_commit.is_none()
        && prism.recorded_commit()?.is_none()
    {
        plan.runner_crates = runner_crates::plan(runner.root, prism.root)?;
        plan_updated |= !plan.runner_crates.is_empty();
    }
    let summary = serde_json::to_string_pretty(&plan).map_err(|error| error.to_string())?;
    if !existing || plan_updated {
        write_state(&plan_file, summary.as_bytes())?;
    }
    if action.is_none() {
        if run_preflight {
            preflight::run(
                prism.root,
                runner.root,
                plan.reuse_prism_from.is_none()
                    && effective_prism_mode(&plan) == PrismStageMode::BuildAndPublish,
            )?;
        }
        return Ok(summary);
    }
    log(&summary)?;
    if let Some(commit) = runner_prepared.as_deref()
        && runner_head != runner.base_commit
        && runner_head != commit
    {
        runner.check_local_tag(Some(commit))?;
        if github::verify_published_runner(
            runner.root,
            commit,
            &plan.runner_version,
            runner.state_dir,
        )? {
            promotion::clear_for_verified_release(
                &state_root,
                &promotion::Reservation {
                    operation: name.clone(),
                    commit: commit.into(),
                    tag: runner.tag.clone(),
                },
            )?;
            return Ok(format!(
                "Verified published Runner {}.",
                plan.runner_version
            ));
        }
        return Err(format!(
            "Runner main advanced beyond prepared {} before publication. Keep the prepared tag and any workflow run. Preview a new Runner release with -ReusePrismFrom {prism_operation}.",
            runner.tag
        ));
    }
    deploy(&prism, &runner, &plan, prism_only, run_preflight).map_err(|error| {
        let action = if prism_only { "-PublishPrismOnly" } else { "-Publish" };
        format!(
            "{error}\nResume with {action} and the same operation name ({name}) after resolving the failure."
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prism_uses_published_runner_source_when_local_main_is_ahead() -> Result<()> {
        let mut plan: ReleasePlan = serde_json::from_value(serde_json::json!({
            "prism_base": "a".repeat(40), "runner_base": "b".repeat(40),
            "prism_version": "0.1.55", "runner_version": "0.3.43", "crates": [],
        }))
        .map_err(|error| error.to_string())?;
        assert_eq!(plan.published_runner_base(None), plan.runner_base_commit);
        let remote = "c".repeat(40);
        plan.runner_remote_base = Some(remote.clone());
        assert_eq!(plan.published_runner_base(None), remote);
        let pushed = "d".repeat(40);
        assert_eq!(plan.published_runner_base(Some(&pushed)), pushed);
        Ok(())
    }

    #[test]
    fn release_plan_retains_legacy_shape_and_records_prism_reuse() -> Result<()> {
        let original = serde_json::json!({
            "prism_base": "a".repeat(40), "runner_base": "b".repeat(40),
            "prism_version": "0.1.42", "runner_version": "0.3.14",
            "crates": [{
                "name": "prism-inference", "manifest": "Cargo.toml",
                "old": "0.1.41", "new": "0.1.42", "dependencies": [],
            }],
        });
        let mut plan: ReleasePlan =
            serde_json::from_value(original.clone()).map_err(|error| error.to_string())?;
        assert!(plan.reuse_prism_from.is_none());
        assert_eq!(
            serde_json::to_value(&plan).map_err(|error| error.to_string())?,
            original
        );
        plan.reuse_prism_from = Some("original".into());
        plan.requires_prism_runtime = true;
        plan.include_prism_runtime = true;
        plan.runner_crates = vec![RunnerCrateChange {
            name: "bonsai-windows-credentials".into(),
            manifest_path: "src/windows-credentials/Cargo.toml".into(),
            current_version: "0.1.13".into(),
            next_version: "0.1.14".into(),
            publish: true,
        }];
        plan.runner_version = "0.3.15".into();
        let renewed = serde_json::to_value(&plan).map_err(|error| error.to_string())?;
        assert_eq!(renewed["prism_version"], original["prism_version"]);
        assert_eq!(renewed["prism_base"], original["prism_base"]);
        assert_eq!(renewed["reuse_prism_from"], "original");
        assert_eq!(renewed["requires_prism_runtime"], true);
        assert_eq!(renewed["include_prism_runtime"], true);
        assert_eq!(
            renewed["runner_crates"][0]["name"],
            "bonsai-windows-credentials"
        );
        assert_eq!(renewed["runner_crates"][0]["new"], "0.1.14");
        assert_eq!(renewed["runner_crates"][0]["publish"], true);
        assert_eq!(renewed["runner_version"], "0.3.15");
        Ok(())
    }

    #[test]
    fn resume_prefers_the_reserved_operation_even_after_a_version_bump() -> Result<()> {
        let root = canonical_path(crate::command::test_workspace_root())?;
        let reservation = promotion::Reservation {
            operation: "release-prior-patch".into(),
            tag: "v0.3.14".into(),
            commit: "a".repeat(40),
        };
        assert_eq!(
            select_operation(&root, None, Some(&reservation))?,
            reservation.operation
        );
        assert_eq!(
            select_operation(&root, Some("explicit"), Some(&reservation))?,
            "explicit"
        );
        assert_eq!(
            select_operation(&root, None, None)?,
            default_operation_name(&root)?
        );
        Ok(())
    }

    #[test]
    fn a_prepared_prism_ref_protects_the_plan_before_runner_reservation() -> Result<()> {
        let scratch = crate::impact::workspace::ScratchDir::new("BonsaiResume")?;
        let root = scratch.path();
        git(root, &["init"])?;
        git(
            root,
            &[
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.invalid",
                "commit",
                "--allow-empty",
                "--no-gpg-sign",
                "-m",
                "Prism",
            ],
        )?;
        git(
            root,
            &[
                "update-ref",
                "refs/coordinated-releases/test-one/prism",
                "HEAD",
            ],
        )?;
        assert!(has_preparation(root, root, root, "test-one")?);
        assert!(!has_preparation(root, root, root, "test")?);
        let load = |name: &str, required| {
            read_operation_plan(root, root, &operation_state_dir(root, name), name, required)
        };
        assert!(load("test-one", false).is_err());
        assert!(load("test", false)?.is_none());
        assert!(load("test", true).is_err());

        let state = operation_state_dir(root, "test-one");
        fs::create_dir(&state).map_err(|error| error.to_string())?;
        let plan = serde_json::json!({
            "prism_base": "a".repeat(40), "runner_base": "b".repeat(40),
            "prism_version": "0.1.42", "runner_version": "0.3.14", "crates": [],
        });
        write_state(&state.join("plan.json"), plan.to_string().as_bytes())?;
        assert!(load("test-one", true)?.is_some());

        for kind in ["runner", "prism"] {
            let state = operation_state_dir(root, kind);
            fs::create_dir(&state).map_err(|error| error.to_string())?;
            write_state(&state.join(kind), revision(root, "HEAD")?.as_bytes())?;
            assert!(load(kind, false).is_err());
        }
        fs::create_dir_all(operation_state_dir(root, "test").join("plan.json"))
            .map_err(|error| error.to_string())?;
        assert!(load("test", false).is_err());
        Ok(())
    }

    #[test]
    fn refresh_only_supersedes_an_unpublished_ancestor_on_the_reviewed_remote() -> Result<()> {
        let scratch = crate::impact::workspace::ScratchDir::new("BonsaiRefresh")?;
        let root = scratch.path();
        git(root, &["init"])?;
        let commit = |message: &str| {
            git(
                root,
                &[
                    "-c",
                    "user.name=Test",
                    "-c",
                    "user.email=test@example.invalid",
                    "commit",
                    "--allow-empty",
                    "--no-gpg-sign",
                    "-m",
                    message,
                ],
            )?;
            revision(root, "HEAD")
        };
        let base = commit("Reviewed remote")?;
        let prepared = commit("Local preparation")?;
        let head = commit("Review reverted preparation")?;
        let mut remote = RemoteRefs {
            main_commit: base.clone(),
            tag_commit: None,
        };
        check_reverted_preparation(root, &prepared, &head, &base, &remote)?;
        assert!(check_reverted_preparation(root, &prepared, &prepared, &base, &remote).is_err());
        assert!(check_reverted_preparation(root, &prepared, &base, &base, &remote).is_err());
        remote.tag_commit = Some(prepared.clone());
        assert!(check_reverted_preparation(root, &prepared, &head, &base, &remote).is_err());
        remote.tag_commit = None;
        remote.main_commit.clone_from(&prepared);
        assert!(check_reverted_preparation(root, &prepared, &head, &base, &remote).is_err());
        assert!(check_reverted_preparation(root, &prepared, &head, &prepared, &remote).is_err());
        Ok(())
    }

    #[test]
    fn release_no_wait_is_not_sticky_on_plain_publish_resume() -> Result<()> {
        let mut plan: ReleasePlan = serde_json::from_value(serde_json::json!({
            "prism_base": "a".repeat(40), "runner_base": "b".repeat(40),
            "prism_version": "0.1.42", "runner_version": "0.3.14",
            "crates": [], "no_wait": true,
        }))
        .map_err(|error| error.to_string())?;
        assert!(!update_no_wait(&mut plan.no_wait, None, false));
        assert!(plan.no_wait);
        assert!(update_no_wait(&mut plan.no_wait, Some("--publish"), false));
        assert!(!plan.no_wait);
        assert!(update_no_wait(&mut plan.no_wait, Some("--publish"), true));
        assert!(plan.no_wait);
        let saved = serde_json::to_value(&plan).map_err(|error| error.to_string())?;
        let mut resumed: ReleasePlan =
            serde_json::from_value(saved).map_err(|error| error.to_string())?;
        assert!(update_no_wait(
            &mut resumed.no_wait,
            Some("--publish"),
            false
        ));
        assert!(!resumed.no_wait);
        assert!(!update_no_wait(
            &mut resumed.no_wait,
            Some("--publish"),
            false
        ));
        Ok(())
    }

    #[test]
    fn reviewed_runner_base_allows_local_commits_but_rejects_remote_advances() -> Result<()> {
        let scratch = crate::impact::workspace::ScratchDir::new("BonsaiReleaseBase")?;
        let root = scratch.path();
        git(root, &["init"])?;
        let commit = |message: &str| {
            git(
                root,
                &[
                    "-c",
                    "user.name=Test",
                    "-c",
                    "user.email=test@example.invalid",
                    "commit",
                    "--allow-empty",
                    "--no-gpg-sign",
                    "-m",
                    message,
                ],
            )?;
            revision(root, "HEAD")
        };
        let base = commit("Remote")?;
        let local = commit("Reviewed")?;
        assert_eq!(reviewed_runner_base(root, &local, &base)?, base);
        assert_eq!(reviewed_runner_base(root, &local, &local)?, local);
        assert!(reviewed_runner_base(root, &base, &local).is_err());
        assert!(reviewed_runner_base(root, &local, "HEAD").is_err());
        Ok(())
    }

    #[test]
    fn remote_snapshot_requires_exact_refs_and_peels_annotated_tags() -> Result<()> {
        let tag = "refs/tags/v1.2.3";
        let peeled = "refs/tags/v1.2.3^{}";
        let main = "a".repeat(40);
        let tag_object = "b".repeat(40);
        let commit = "c".repeat(40);
        let main_line = format!("{main}\trefs/heads/main");
        let tag_line = format!("{tag_object}\t{tag}");
        let peeled_line = format!("{commit}\t{peeled}");
        let snapshot = RemoteRefs::parse(
            &format!("{main_line}\n{tag_line}\n{peeled_line}"),
            tag,
            peeled,
        )?;
        assert_eq!(snapshot.main_commit, main);
        assert_eq!(snapshot.tag_commit.as_deref(), Some(commit.as_str()));
        assert!(RemoteRefs::parse(&format!("{main_line}\n{peeled_line}"), tag, peeled).is_err());
        assert!(RemoteRefs::parse(&format!("{main_line}\n{main_line}"), tag, peeled).is_err());
        assert!(RemoteRefs::parse(&tag_line, tag, peeled).is_err());
        Ok(())
    }

    #[test]
    fn coordinated_release_rejects_conflicting_option_combinations() {
        for flag in [
            "--preflight",
            "--include-prism-runtime",
            "--publish-runner-crates",
        ] {
            let err = execute(&[
                "coordinated-release".into(),
                "--runner".into(),
                ".".into(),
                "--prism".into(),
                ".".into(),
                "--operation".into(),
                "test-op".into(),
                "--abandon-reservation".into(),
                flag.into(),
            ])
            .err();
            assert!(err.is_some(), "expected conflict for {flag}");
        }
        let reuse_crates = execute(&[
            "coordinated-release".into(),
            "--runner".into(),
            ".".into(),
            "--prism".into(),
            ".".into(),
            "--operation".into(),
            "test-op".into(),
            "--reuse-prism-from".into(),
            "prior-op".into(),
            "--publish-runner-crates".into(),
        ])
        .err();
        assert!(reuse_crates.is_some());
    }

    #[test]
    fn reuse_prism_from_skips_runner_crates_stage_and_preserves_original_plan_check() -> Result<()>
    {
        let scratch = crate::impact::workspace::ScratchDir::new("Bonsai-ReuseRunnerCrates")?;
        let original = ReleasePlan {
            prism_base_commit: "a".repeat(40),
            runner_base_commit: "b".repeat(40),
            runner_remote_base: None,
            prism_version: "0.1.50".into(),
            runner_version: "0.3.20".into(),
            crates: vec![],
            runner_crates: vec![RunnerCrateChange {
                name: "bonsai-windows-credentials".into(),
                manifest_path: "src/windows-credentials/Cargo.toml".into(),
                current_version: "0.1.13".into(),
                next_version: "0.1.14".into(),
                publish: true,
            }],
            runner_sha2: None,
            requires_prism_runtime: true,
            include_prism_runtime: true,
            reuse_prism_from: None,
            prism_mode: None,
            skip_prism_crates: false,
            no_wait: false,
        };
        assert!(should_run_runner_crates_stage(&original));
        write_state(
            &scratch.path().join("plan.json"),
            serde_json::to_string_pretty(&original)
                .map_err(|error| error.to_string())?
                .as_bytes(),
        )?;

        let mut reused = serde_json::from_str::<ReleasePlan>(
            &serde_json::to_string(&original).map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        reused.reuse_prism_from = Some("original".into());
        reused.runner_base_commit = "c".repeat(40);
        reused.runner_version = "0.3.21".into();
        verify_original_prism_plan(scratch.path(), &reused)?;
        assert!(!should_run_runner_crates_stage(&reused));
        reused.skip_prism_crates = true;
        assert!(verify_original_prism_plan(scratch.path(), &reused).is_err());
        reused.skip_prism_crates = false;
        reused.prism_mode = Some(PrismStageMode::ReusePublishedRelease);
        assert!(verify_original_prism_plan(scratch.path(), &reused).is_err());
        let prism = ReleaseSource {
            root: scratch.path(),
            state_dir: scratch.path(),
            base_commit: &original.prism_base_commit,
            kind: "prism",
            tag: "v0.1.50".into(),
            operation: "original",
        };
        assert_eq!(
            published_prism_commit(&prism, &reused)?,
            original.prism_base_commit
        );
        Ok(())
    }

    #[test]
    fn default_operation_name_and_prism_stage_mode_backward_compat() -> Result<()> {
        let root = canonical_path(crate::command::test_workspace_root())?;
        let generated = default_operation_name(&root)?;
        assert!(generated.starts_with("release-v"));
        assert!(is_valid_operation_name(&generated));
        let legacy: ReleasePlan = serde_json::from_value(serde_json::json!({
            "prism_base": "a".repeat(40),
            "runner_base": "b".repeat(40),
            "prism_version": "0.1.50",
            "runner_version": "0.3.34",
            "crates": [],
            "requires_prism_runtime": true,
            "include_prism_runtime": true,
        }))
        .map_err(|e| e.to_string())?;
        assert_eq!(
            effective_prism_mode(&legacy),
            PrismStageMode::BuildAndPublish
        );
        Ok(())
    }
}
