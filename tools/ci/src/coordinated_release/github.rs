//! Dispatch and verify the source-bound Prism and Runner release workflows.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Duration;

use bonsai_native_hash::hash_bytes;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value;

use super::super::release_prerequisites::{
    REPOSITORY, Run, Runs, WORKFLOWS, check_workflow, latest_main_push, main_push_route,
};
use super::{capture, read_optional, write_state};
use crate::Result;

#[path = "runtime_pin.rs"]
mod runtime_pin;
pub(in crate::command) use runtime_pin::committed_prism_revision;
pub(super) use runtime_pin::{
    LOCK as RUNTIME_LOCK, VerifiedRuntimePin, local_runtime_pin, verify_lock_bytes,
    verify_prism_runtime, verify_published_lock,
};

pub(super) const PRISM_REPOSITORY: &str = "symbiogenesis/prism-inference";
const EVENT: &str = "workflow_dispatch";
const READBACK_ATTEMPTS: usize = 12;
const VISIBILITY_INTERVAL: Duration = Duration::from_secs(5);
const RUN_INTERVAL: Duration = Duration::from_secs(10);
const MANIFEST: &str = "release-manifest.json";
const CHECKSUMS: &str = "SHA256SUMS.txt";
const EXECUTABLE_SMOKE: &str = "passed-inspect-extract-verify-without-model";

pub(super) fn show_existing_main_runs(root: &Path, repository: &str, head: &str) -> Result<String> {
    let remote = read_github(
        root,
        &[
            "api",
            &format!("repos/{repository}/git/ref/heads/main"),
            "--jq",
            ".object.sha",
        ],
    )?;
    let remote = remote.trim();
    if !crate::impact::workspace::is_lower_hex(remote, 40) {
        return Err(format!(
            "GitHub returned an invalid main revision for {repository}."
        ));
    }
    if remote != head {
        super::log(&format!(
            "{repository}: local HEAD {head} differs from GitHub main {remote}. Skipping the existing CI lookup for local HEAD."
        ))?;
        return Ok(remote.to_owned());
    }
    let route = format!("repos/{repository}/actions/runs?branch=main&head_sha={head}&per_page=100");
    let runs = read_github(
        root,
        &[
            "api",
            "--paginate",
            &route,
            "--jq",
            ".workflow_runs[] | [.created_at, .name, (.conclusion // .status), .html_url] | @tsv",
        ],
    )?;
    if runs.trim().is_empty() {
        super::log(&format!(
            "{repository}: GitHub returned no CI runs for main at {head}."
        ))
    } else {
        super::log(&format!(
            "Existing CI for {repository} main at {head} (latest first):\n{}",
            runs.trim_end()
        ))
    }?;
    Ok(remote.to_owned())
}

pub(super) struct Workflow<'a> {
    pub(super) root: &'a Path,
    pub(super) revision: &'a str,
    pub(super) state: &'a Path,
    pub(super) repository: &'static str,
    pub(super) file: &'static str,
    pub(super) title: String,
    pub(super) record_name: Option<String>,
}

#[derive(Deserialize, Serialize)]
struct DispatchRecord {
    revision: String,
    run_id: Option<u64>,
}

#[derive(Deserialize)]
struct DispatchResponse {
    workflow_run_id: u64,
    run_url: String,
    html_url: String,
}

impl DispatchResponse {
    fn run_id(&self, repository: &str) -> Result<u64> {
        let id = self.workflow_run_id;
        if id == 0
            || self.run_url
                != format!("https://api.github.com/repos/{repository}/actions/runs/{id}")
            || self.html_url != format!("https://github.com/{repository}/actions/runs/{id}")
        {
            return Err("GitHub returned an inconsistent dispatch identity.".into());
        }
        Ok(id)
    }
}

impl Workflow<'_> {
    fn api<T: DeserializeOwned>(&self, route: &str) -> Result<T> {
        api(self.root, self.repository, route)
    }

    pub(super) fn require_main(&self) -> Result<()> {
        let main: Value = self.api("git/ref/heads/main")?;
        if main["ref"] != "refs/heads/main"
            || main["object"]["type"] != "commit"
            || main["object"]["sha"] != self.revision
        {
            return Err(format!(
                "{} remote main has moved from {}.",
                self.repository, self.revision
            ));
        }
        Ok(())
    }

    fn existing_run(&self) -> Result<Option<Run>> {
        let route = format!(
            "actions/workflows/{}/runs?branch=main&event={EVENT}&head_sha={}&per_page=100",
            self.file, self.revision
        );
        self.admit_run_inventory(self.api(&route)?)
    }

    fn admit_run_inventory(&self, runs: Runs) -> Result<Option<Run>> {
        let Runs {
            total_count,
            workflow_runs,
        } = runs;
        if total_count != workflow_runs.len() {
            return Err(format!(
                "{} workflow run inventory is incomplete.",
                self.file
            ));
        }
        let mut matching = None;
        for run in workflow_runs {
            run.verify_identity(self.repository, self.file, self.revision, EVENT)?;
            let title = run
                .display_title
                .as_deref()
                .ok_or("Dispatched workflow run has no title.")?;
            if title == self.title && matching.replace(run).is_some() {
                return Err(format!(
                    "Multiple {} runs match {} at {}.",
                    self.file, self.title, self.revision
                ));
            }
        }
        Ok(matching)
    }

    fn record_path(&self) -> PathBuf {
        let name = self.record_name.as_deref().unwrap_or(self.file);
        self.state.join(format!("{name}.dispatch.json"))
    }

    fn record_dispatch(&self, run_id: Option<u64>) -> Result<()> {
        let bytes = serde_json::to_vec(&DispatchRecord {
            revision: self.revision.into(),
            run_id,
        })
        .map_err(|error| error.to_string())?;
        write_state(&self.record_path(), &bytes)
    }

    fn dispatch_record(&self) -> Result<Option<DispatchRecord>> {
        let Some(raw) = read_optional(&self.record_path())? else {
            return Ok(None);
        };
        let record: DispatchRecord =
            serde_json::from_str(&raw).map_err(|error| error.to_string())?;
        if record.revision != self.revision || record.run_id == Some(0) {
            return Err("Recorded workflow dispatch differs from the reviewed source.".into());
        }
        Ok(Some(record))
    }

    pub(super) fn prior_run(&self) -> Result<Option<Run>> {
        if let Some(record) = self.dispatch_record()? {
            self.resolve_pending_dispatch(record.run_id).map(Some)
        } else {
            // A workflow newly added to main can take a moment to register.
            retry_read(false, || self.existing_run())
        }
    }

    fn run_by_id(&self, id: u64) -> Result<Option<Run>> {
        let run: Run = self.api(&format!("actions/runs/{id}"))?;
        self.admit_run_by_id(id, run)
    }

    fn admit_run_by_id(&self, id: u64, run: Run) -> Result<Option<Run>> {
        run.verify_identity(self.repository, self.file, self.revision, EVENT)?;
        if run.id != id {
            return Err("GitHub returned a different dispatch run identity.".into());
        }
        // GitHub may expose run details before its evaluated run-name becomes visible.
        Ok((run.display_title.as_deref() == Some(&self.title)).then_some(run))
    }

    fn find_dispatched_run(&self, run_id: Option<u64>) -> Result<Option<Run>> {
        retry_read(true, || {
            if let Some(id) = run_id {
                self.run_by_id(id)
            } else {
                self.existing_run()
            }
        })
    }

    fn resolve_pending_dispatch(&self, run_id: Option<u64>) -> Result<Run> {
        let run = self.find_dispatched_run(run_id)?.ok_or_else(|| format!(
            "GitHub has not made the pending {} dispatch visible. Check Actions and resume with the same operation name. The dispatch record prevents a duplicate submission.",
            self.file
        ))?;
        if run_id.is_none() {
            self.record_dispatch(Some(run.id))?;
        }
        Ok(run)
    }

    pub(super) fn dispatch(&self, inputs: &[&str]) -> Result<Run> {
        let route = format!(
            "repos/{}/actions/workflows/{}/dispatches",
            self.repository, self.file
        );
        let mut args = vec![
            "api",
            "--hostname",
            "github.com",
            "--method",
            "POST",
            "--header",
            "X-GitHub-Api-Version: 2026-03-10",
            &route,
            "--raw-field",
            "ref=main",
        ];
        args.extend_from_slice(inputs);
        self.record_dispatch(None)?;
        match capture(self.root, "gh", &args) {
            Ok(raw) if raw.trim().is_empty() => self.resolve_pending_dispatch(None),
            Ok(raw) => {
                let result: DispatchResponse = serde_json::from_str(&raw).map_err(|error| {
                    format!("Could not decode GitHub dispatch response: {error}")
                })?;
                let id = result.run_id(self.repository)?;
                self.record_dispatch(Some(id))?;
                self.resolve_pending_dispatch(Some(id))
            }
            Err(error)
                if matches!(http_status(&error), Some(400 | 401 | 403 | 404 | 422 | 429)) =>
            {
                // A rejected request never created a run. Preserve the intent on
                // transport/5xx errors because GitHub may already have accepted it.
                fs::remove_file(self.record_path()).map_err(|cleanup| {
                    format!("{error}\nCould not clear rejected dispatch: {cleanup}")
                })?;
                Err(error)
            }
            Err(error) => self
                .resolve_pending_dispatch(None)
                .map_err(|readback| format!("{error}\n{readback}")),
        }
    }

    pub(super) fn wait(&self, run: Run) -> Result<Run> {
        self.wait_while(run, || true)
    }

    pub(super) fn wait_while(&self, mut run: Run, active: impl Fn() -> bool) -> Result<Run> {
        let id = run.id;
        let repo = self.repository;
        note(&format!(
            "{} run https://github.com/{repo}/actions/runs/{id}",
            self.title
        ))?;
        loop {
            match run.succeeded() {
                Ok(true) => return Ok(run),
                Ok(false) => {
                    if !active() {
                        return Err(format!(
                            "Stopped watching {repo} run {id} after its companion failed. Resume the same operation to recheck it."
                        ));
                    }
                    thread::sleep(RUN_INTERVAL);
                }
                Err(error) => {
                    return Err(format!(
                        "{error} Inspect with gh run view {id} --repo {repo} --log-failed. Recover the same run with gh run rerun {id} --failed --repo {repo}."
                    ));
                }
            }
            run = retry_read(true, || self.run_by_id(id))?
                .ok_or("GitHub workflow run could not be verified while waiting.")?;
        }
    }
}

pub(in crate::command) fn api<T: DeserializeOwned>(
    root: &Path,
    repository: &str,
    route: &str,
) -> Result<T> {
    let endpoint = format!("repos/{repository}/{route}");
    let output = read_github(root, &["api", "--hostname", "github.com", &endpoint])?;
    serde_json::from_str(&output).map_err(|error| format!("GitHub {route}: {error}"))
}

fn http_status(error: &str) -> Option<u16> {
    let (_, status) = error
        .lines()
        .next()?
        .strip_suffix(')')?
        .rsplit_once("(HTTP ")?;
    (status.len() == 3).then_some(status)?.parse().ok()
}

// Retry only idempotent reads. Dispatch writes have their own durable intent
// and must use readback, even when the POST fails with a transport error.
pub(super) fn read_github(root: &Path, args: &[&str]) -> Result<String> {
    retry_transient(|| capture(root, "gh", args), thread::sleep)
}

fn retry_transient<T>(
    mut read: impl FnMut() -> Result<T>,
    mut delay: impl FnMut(Duration),
) -> Result<T> {
    for seconds in [1, 2, 4] {
        let error = match read() {
            Ok(value) => return Ok(value),
            Err(error) => error,
        };
        let transient = match http_status(&error) {
            Some(status) => matches!(status, 408 | 500 | 502 | 503 | 504),
            None => [
                "connection reset",
                "unexpected EOF",
                "TLS handshake timeout",
                "i/o timeout",
                "temporarily unavailable",
                "forcibly closed by the remote host",
            ]
            .iter()
            .any(|cause| error.contains(cause)),
        };
        if !transient {
            return Err(error);
        }
        delay(Duration::from_secs(seconds));
    }
    read()
}

fn retry_read<T>(
    retry_missing: bool,
    mut read: impl FnMut() -> Result<Option<T>>,
) -> Result<Option<T>> {
    for _ in 1..READBACK_ATTEMPTS {
        match read() {
            Ok(None) if retry_missing => (),
            Err(error) if http_status(&error) == Some(404) => (),
            result => return result,
        }
        thread::sleep(VISIBILITY_INTERVAL);
    }
    read()
}

pub(super) fn parallel<T: Send, U: Send>(
    left: impl FnOnce() -> Result<T> + Send,
    right: impl FnOnce() -> Result<U>,
) -> Result<(T, U)> {
    thread::scope(|scope| {
        let left = scope.spawn(left);
        let right = right();
        Ok((
            left.join()
                .map_err(|_| "GitHub read failed unexpectedly.")??,
            right?,
        ))
    })
}

struct Release<'a> {
    workflow: Workflow<'a>,
    version: &'a str,
    tag: String,
}

struct Asset<'a> {
    bytes: u64,
    sha256: &'a str,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RunnerManifest {
    schema_version: u32,
    distribution: String,
    version: String,
    tag: String,
    source_revision: String,
    target: String,
    run_url: String,
    executable_smoke: String,
    assets: Vec<ManifestAsset>,
}

#[derive(Deserialize)]
struct ManifestAsset {
    name: String,
    bytes: u64,
    sha256: String,
}

impl Release<'_> {
    fn require_tag(&self) -> Result<String> {
        require_release_tag(
            self.workflow.root,
            self.workflow.repository,
            &self.tag,
            self.workflow.revision,
        )
    }

    fn wait_for_prerequisites(&self) -> Result<()> {
        let revision = self.workflow.revision;
        let mut missing = [0; WORKFLOWS.len()];
        let mut last_seen = [None; WORKFLOWS.len()];
        let [foundation, source] = WORKFLOWS;
        let latest = |workflow| {
            let response = self.workflow.api(&main_push_route(workflow, revision))?;
            latest_main_push(response, workflow, revision)
        };
        loop {
            let mut ready = true;
            let (foundation_run, source_run) = parallel(|| latest(foundation), || latest(source))?;
            for (((workflow, run), missing), previous) in WORKFLOWS
                .into_iter()
                .zip([foundation_run, source_run])
                .zip(&mut missing)
                .zip(&mut last_seen)
            {
                if let Some(run) = run {
                    *missing = 0;
                    let success = run.succeeded().map_err(|error| format!(
                        "{workflow}: {error} Inspect with gh run view {} --repo {REPOSITORY} --log-failed. Resolve the failed prerequisite before resuming.",
                        run.id,
                    ))?;
                    let current = (run.id, run.run_attempt, success);
                    if *previous != Some(current) {
                        let status = if success { "passed" } else { "pending" };
                        note(&format!(
                            "{workflow} {status} (attempt {}) https://github.com/{REPOSITORY}/actions/runs/{}",
                            run.run_attempt, run.id
                        ))?;
                        *previous = Some(current);
                    }
                    ready &= success;
                } else {
                    *missing += 1;
                    if *missing == READBACK_ATTEMPTS {
                        return Err(format!(
                            "No {workflow} main-push run for {revision}. Resume after GitHub records it."
                        ));
                    }
                    ready = false;
                }
            }
            if ready {
                let check = |workflow| {
                    check_workflow(workflow, revision, &mut |route| self.workflow.api(route))
                };
                let (foundation_verdict, source_verdict) =
                    parallel(|| check(foundation), || check(source))?;
                note(&foundation_verdict)?;
                note(&source_verdict)?;
                return Ok(());
            }
            let interval = if missing.iter().any(|count| *count > 0) {
                VISIBILITY_INTERVAL
            } else {
                RUN_INTERVAL
            };
            thread::sleep(interval);
        }
    }

    fn release_object(&self) -> Result<Option<Value>> {
        let endpoint = format!("repos/{REPOSITORY}/releases?per_page=100");
        let selector = format!(r#".[] | select(.tag_name == "{}") | .id"#, self.tag);
        let output = read_github(
            self.workflow.root,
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
        let id: u64 = id.parse().map_err(|_| "Invalid Runner release ID.")?;
        if id == 0 || ids.next().is_some() {
            return Err("Invalid or duplicate Runner release ID.".into());
        }
        let release: Value = self.workflow.api(&format!("releases/{id}"))?;
        if release["id"] != id || release["tag_name"] != self.tag || !release["draft"].is_boolean()
        {
            return Err("Runner release catalog and release object disagree.".into());
        }
        Ok(Some(release))
    }

    fn read_metadata(&self, name: &str, asset: &Asset<'_>) -> Result<String> {
        if asset.bytes > 128 * 1024 {
            return Err(format!(
                "Runner release metadata asset {name} is oversized."
            ));
        }
        let output = read_github(
            self.workflow.root,
            &[
                "release",
                "download",
                &self.tag,
                "--repo",
                REPOSITORY,
                "--pattern",
                name,
                "--output",
                "-",
            ],
        )?;
        let bytes = u64::try_from(output.len()).map_err(|error| error.to_string())?;
        let sha256 = hash_bytes(output.as_bytes()).map_err(|error| error.to_string())?;
        if bytes != asset.bytes || const_hex::encode(sha256) != asset.sha256 {
            return Err(format!(
                "Runner release metadata asset {name} differs from its GitHub digest."
            ));
        }
        Ok(output)
    }

    fn verify_published(&self, release: &Value, run_id: Option<u64>) -> Result<()> {
        let revision = self.workflow.revision;
        let tag_object = self.require_tag()?;
        let url = format!("https://github.com/{REPOSITORY}/releases/tag/{}", self.tag);
        let notes = format!(
            "See the [application guide](https://github.com/{REPOSITORY}/blob/{revision}/README.md) for features, setup and qualification status."
        );
        if release["tag_name"] != self.tag
            || release["target_commitish"] != revision
            || release["name"] != format!("Snapdragon Bonsai Runner {}", self.tag)
            || release["html_url"] != url
            || release["body"] != notes
            || release["draft"] != false
            || release["prerelease"] != true
            || release["published_at"].as_str().is_none_or(str::is_empty)
        {
            return Err(
                "Published Runner release differs from its expected tag, source or metadata."
                    .into(),
            );
        }
        let executable = format!("SnapdragonBonsaiRunner-{}-windows-arm64.exe", self.version);
        let expected = [executable.as_str(), CHECKSUMS, MANIFEST];
        let mut contents = BTreeMap::new();
        let mut ids = BTreeSet::new();
        let assets = release["assets"]
            .as_array()
            .ok_or("Missing Runner release assets.")?;
        for asset in assets {
            let name = asset["name"]
                .as_str()
                .ok_or("Missing Runner release asset name.")?;
            let id = asset["id"]
                .as_u64()
                .filter(|id| *id > 0)
                .ok_or("Missing Runner release asset ID.")?;
            let bytes = asset["size"]
                .as_u64()
                .filter(|size| *size > 0)
                .ok_or("Missing Runner release asset size.")?;
            let digest = asset["digest"]
                .as_str()
                .and_then(|digest| digest.strip_prefix("sha256:"))
                .filter(|digest| is_lower_hex(digest, 64))
                .ok_or("Missing Runner release asset digest.")?;
            if !expected.contains(&name)
                || !ids.insert(id)
                || asset["state"] != "uploaded"
                || asset["browser_download_url"]
                    != format!(
                        "https://github.com/{REPOSITORY}/releases/download/{}/{name}",
                        self.tag
                    )
                || contents
                    .insert(
                        name,
                        Asset {
                            bytes,
                            sha256: digest,
                        },
                    )
                    .is_some()
            {
                return Err(format!("Invalid Runner release asset {name}."));
            }
        }
        let executable_asset = contents
            .get(executable.as_str())
            .ok_or("Missing Runner executable asset.")?;
        let manifest_asset = contents
            .get(MANIFEST)
            .ok_or("Missing Runner release manifest asset.")?;
        let checksums_asset = contents
            .get(CHECKSUMS)
            .ok_or("Missing Runner release checksums asset.")?;
        let (manifest, checksums) = parallel(
            || self.read_metadata(MANIFEST, manifest_asset),
            || self.read_metadata(CHECKSUMS, checksums_asset),
        )?;
        let manifest: RunnerManifest = serde_json::from_str(&manifest)
            .map_err(|error| format!("Runner release manifest: {error}"))?;
        let manifest_run = self.verify_manifest(&manifest, &executable, executable_asset)?;
        if checksums
            != format!(
                "{}  {executable}\n{}  {MANIFEST}\n",
                executable_asset.sha256, manifest_asset.sha256
            )
        {
            return Err(
                "Runner release checksums do not match the manifest and executable digests.".into(),
            );
        }
        let dispatch_record = self.workflow.dispatch_record()?;
        let run = self.verify_publication_run(
            self.workflow.api(&format!("actions/runs/{manifest_run}"))?,
            manifest_run,
            run_id,
            dispatch_record.as_ref(),
        )?;
        if self.require_tag()? != tag_object {
            return Err("Runner tag object changed during release readback.".into());
        }
        note(&format!(
            "Published Runner {} at {url}\nVerified source {revision}, tag object {tag_object}, release run {} attempt {}.\nManifest SHA-256 {}, executable SHA-256 {}, checksums SHA-256 {}. Manifest executable smoke: {}.",
            self.tag,
            run.id,
            run.run_attempt,
            manifest_asset.sha256,
            executable_asset.sha256,
            checksums_asset.sha256,
            manifest.executable_smoke,
        ))
    }

    fn verify_manifest(
        &self,
        manifest: &RunnerManifest,
        executable: &str,
        asset: &Asset<'_>,
    ) -> Result<u64> {
        let prefix = format!("https://github.com/{REPOSITORY}/actions/runs/");
        let manifest_run = manifest
            .run_url
            .strip_prefix(&prefix)
            .and_then(|raw| {
                raw.parse::<u64>()
                    .ok()
                    .filter(|id| *id > 0 && id.to_string() == raw)
            })
            .ok_or("Runner release manifest has an invalid workflow run URL.")?;
        let [executable_entry] = manifest.assets.as_slice() else {
            return Err("Runner manifest executable inventory is incomplete.".into());
        };
        if manifest.schema_version != 1
            || manifest.distribution != "portable-executable"
            || manifest.version != self.version
            || manifest.tag != self.tag
            || manifest.source_revision != self.workflow.revision
            || manifest.target != "aarch64-pc-windows-msvc"
            || manifest.executable_smoke != EXECUTABLE_SMOKE
            || executable_entry.name != executable
            || executable_entry.bytes != asset.bytes
            || executable_entry.sha256 != asset.sha256
        {
            return Err(
                "Runner release manifest differs from the expected source, executable or smoke verdict.".into(),
            );
        }
        Ok(manifest_run)
    }

    fn verify_publication_run(
        &self,
        run: Run,
        manifest_run: u64,
        watched_run: Option<u64>,
        dispatch_record: Option<&DispatchRecord>,
    ) -> Result<Run> {
        if run.id != manifest_run
            || watched_run.is_some_and(|id| id != manifest_run)
            || dispatch_record
                .and_then(|record| record.run_id)
                .is_some_and(|id| id != manifest_run)
        {
            return Err("Published Runner release run differs from the expected run.".into());
        }
        let workflow = &self.workflow;
        if run
            .verify_identity(REPOSITORY, workflow.file, workflow.revision, EVENT)
            .is_ok()
        {
            if run.display_title.as_deref() != Some(workflow.title.as_str()) {
                return Err(
                    "Published Runner release run has an unexpected dispatch title.".into(),
                );
            }
        } else if watched_run.is_none() && dispatch_record.is_none() {
            // Only an already-published historical release may have originated
            // from workflow_run. Never substitute it for a confirmed dispatch.
            run.verify_identity(REPOSITORY, workflow.file, workflow.revision, "workflow_run")?;
        } else {
            return Err(
                "Published Runner release did not originate from its confirmed dispatch.".into(),
            );
        }
        if !run.succeeded()? {
            return Err("Published Runner release run has not completed successfully.".into());
        }
        Ok(run)
    }

    fn watch_release(&self, run: Run) -> Result<()> {
        let id = run.id;
        self.workflow.wait(run)?;
        self.workflow.require_main()?;
        let release = retry_read(true, || {
            self.release_object()
                .map(|release| release.filter(|object| object["draft"] == false))
        })?
        .ok_or("Successful Runner run has no visible release.")?;
        self.verify_published(&release, Some(id))?;
        self.workflow.require_main()
    }

    fn existing_handoff(&self) -> Result<Option<RunnerHandoffTarget>> {
        let existing = self.release_object()?;
        if let Some(existing) = &existing
            && existing["draft"] == false
        {
            self.verify_published(existing, None)?;
            return Ok(Some(RunnerHandoffTarget::Published));
        }
        self.workflow.require_main()?;
        if let Some(run) = self.workflow.prior_run()? {
            // An exact run discovered without a local receipt can be resumed,
            // but bind that run durably before reporting a confirmed handoff.
            if self.workflow.dispatch_record()?.is_none() {
                self.workflow.record_dispatch(Some(run.id))?;
            }
            return Ok(Some(RunnerHandoffTarget::Dispatched(Box::new(run))));
        }
        if existing.is_some() {
            return Err("Runner release already has a draft. Recover publication from its original workflow run.".into());
        }
        Ok(None)
    }
}

pub(super) fn require_release_tag(
    root: &Path,
    repository: &str,
    tag: &str,
    revision: &str,
) -> Result<String> {
    let mut reference: Value = api(root, repository, &format!("git/ref/tags/{tag}"))?;
    if reference["ref"] != format!("refs/tags/{tag}") {
        return Err(format!("GitHub returned a different {repository} tag."));
    }
    let mut object = reference["object"].take();
    let tag_object = object["sha"]
        .as_str()
        .filter(|sha| is_lower_hex(sha, 40))
        .ok_or_else(|| format!("GitHub returned an invalid {repository} tag object."))?
        .to_owned();
    for _ in 0..8 {
        match (object["type"].as_str(), object["sha"].as_str()) {
            (Some("commit"), Some(sha)) if sha == revision => return Ok(tag_object),
            (Some("tag"), Some(sha)) if is_lower_hex(sha, 40) => {
                let mut annotated: Value = api(root, repository, &format!("git/tags/{sha}"))?;
                if annotated["sha"] != sha {
                    break;
                }
                object = annotated["object"].take();
            }
            _ => break,
        }
    }
    Err(format!(
        "{repository} tag {tag} does not identify {revision}."
    ))
}

fn is_lower_hex(text: &str, length: usize) -> bool {
    crate::impact::workspace::is_lower_hex(text, length)
}

pub(super) fn note(message: &str) -> Result<()> {
    writeln!(std::io::stdout().lock(), "{message}").map_err(|error| error.to_string())
}

pub(super) fn verify_source_identity(revision: &str, version: &str) -> Result<()> {
    let parts: Vec<_> = version.split('.').collect();
    if !is_lower_hex(revision, 40)
        || parts.len() != 3
        || parts.iter().any(|part| {
            part.parse::<u64>().is_err()
                || (part.len() > 1 && part.starts_with('0'))
                || !part.bytes().all(|byte| byte.is_ascii_digit())
        })
    {
        return Err("Release requires a canonical version and full source SHA.".into());
    }
    Ok(())
}

fn runner_release<'a>(
    root: &'a Path,
    revision: &'a str,
    version: &'a str,
    state: &'a Path,
) -> Result<Release<'a>> {
    verify_source_identity(revision, version)?;
    let tag = format!("v{version}");
    Ok(Release {
        workflow: Workflow {
            root,
            revision,
            state,
            repository: REPOSITORY,
            file: "release.yml",
            title: format!("Windows ARM64 release {tag}"),
            record_name: None,
        },
        version,
        tag,
    })
}

pub(super) fn verify_published_runner(
    root: &Path,
    revision: &str,
    version: &str,
    state: &Path,
) -> Result<bool> {
    let release = runner_release(root, revision, version, state)?;
    let Some(existing) = release
        .release_object()?
        .filter(|object| object["draft"] == false)
    else {
        return Ok(false);
    };
    release.verify_published(&existing, None)?;
    Ok(true)
}

pub(super) fn require_unpublished_runner(
    root: &Path,
    revision: &str,
    version: &str,
    state: &Path,
) -> Result<()> {
    let release = runner_release(root, revision, version, state)?;
    if release.workflow.dispatch_record()?.is_some()
        || release.workflow.prior_run()?.is_some()
        || release.release_object()?.is_some()
    {
        return Err("Cannot replace a dispatched, drafted or published Runner release.".into());
    }
    Ok(())
}

pub(super) fn require_idle_runner(
    root: &Path,
    revision: &str,
    version: &str,
    state: &Path,
) -> Result<()> {
    let release = runner_release(root, revision, version, state)?;
    if let Some(run) = release.workflow.prior_run()?
        && !run.is_completed()
    {
        return Err(format!("Runner release run {} is still active.", run.id));
    }
    Ok(())
}

enum RunnerHandoffTarget {
    Published,
    Dispatched(Box<Run>),
}

#[derive(Debug, Eq, PartialEq)]
pub(super) enum RunnerHandoff {
    Published,
    ConfirmedDispatch,
}

// Probe again after the prerequisites finish. A release or its prior dispatch
// may have become visible while waiting; do not start a replacement.
fn resolve_runner_handoff(
    mut existing: impl FnMut() -> Result<Option<RunnerHandoffTarget>>,
    prerequisites: impl FnOnce() -> Result<()>,
    dispatch: impl FnOnce() -> Result<Run>,
) -> Result<RunnerHandoffTarget> {
    if let Some(target) = existing()? {
        return Ok(target);
    }
    prerequisites()?;
    if let Some(target) = existing()? {
        return Ok(target);
    }
    dispatch()
        .map(Box::new)
        .map(RunnerHandoffTarget::Dispatched)
}

fn finish_runner_handoff(
    target: RunnerHandoffTarget,
    wait: bool,
    watch: impl FnOnce(Run) -> Result<()>,
    confirm: impl FnOnce(u64) -> Result<()>,
) -> Result<RunnerHandoff> {
    let RunnerHandoffTarget::Dispatched(run) = target else {
        return Ok(RunnerHandoff::Published);
    };
    if wait || run.succeeded()? {
        watch(*run)?;
        return Ok(RunnerHandoff::Published);
    }
    confirm(run.id)?;
    Ok(RunnerHandoff::ConfirmedDispatch)
}

pub(super) fn release_runner(
    root: &Path,
    revision: &str,
    version: &str,
    state: &Path,
    wait: bool,
) -> Result<RunnerHandoff> {
    let release = runner_release(root, revision, version, state)?;
    let target = resolve_runner_handoff(
        || release.existing_handoff(),
        || {
            note(&format!(
                "Waiting for Runner main-push release prerequisites at {revision}"
            ))?;
            release.wait_for_prerequisites()
        },
        || {
            release.workflow.require_main()?;
            release.workflow.dispatch(&[
                "--raw-field",
                &format!("inputs[tag]={}", release.tag),
                "--raw-field",
                &format!("inputs[expected_revision]={revision}"),
                "--field",
                "inputs[prerelease]=true",
            ])
        },
    )?;
    finish_runner_handoff(
        target,
        wait,
        |run| release.watch_release(run),
        |id| {
            release.workflow.require_main()?;
            note(&format!(
                "Confirmed Runner release dispatch for {revision} (run https://github.com/{REPOSITORY}/actions/runs/{id})."
            ))
        },
    )
}

fn prism_workflow<'a>(
    root: &'a Path,
    revision: &'a str,
    version: &str,
    state: &'a Path,
) -> Result<Workflow<'a>> {
    verify_source_identity(revision, version)?;
    Ok(Workflow {
        root,
        revision,
        state,
        repository: PRISM_REPOSITORY,
        file: "publish-crates.yml",
        title: format!("Publish Prism crates {version}"),
        record_name: None,
    })
}

pub(super) fn verify_published_prism(
    root: &Path,
    revision: &str,
    version: &str,
    state: &Path,
) -> Result<()> {
    let workflow = prism_workflow(root, revision, version, state)?;
    let id = workflow.dispatch_record()?.and_then(|record| record.run_id);
    let run = workflow
        .find_dispatched_run(id)?
        .ok_or("The original Prism operation has no exact-source publish run.")?;
    if !run.succeeded()? {
        return Err(format!(
            "The original Prism publish run {} is still pending.",
            run.id
        ));
    }
    note(&format!(
        "Reusing published Prism {version} crates from {revision} (run {}, attempt {}).",
        run.id, run.run_attempt
    ))
}

pub(super) fn publish_prism(
    root: &Path,
    revision: &str,
    version: &str,
    state: &Path,
    active: impl Fn() -> bool,
) -> Result<()> {
    let workflow = prism_workflow(root, revision, version, state)?;
    let run = if let Some(run) = workflow.prior_run()? {
        run
    } else {
        workflow.require_main()?;
        workflow.dispatch(&[
            "--raw-field",
            &format!("inputs[expected_revision]={revision}"),
            "--raw-field",
            &format!("inputs[version]={version}"),
        ])?
    };
    let run = workflow.wait_while(run, active)?;
    note(&format!(
        "Published Prism {version} crates from {revision} (run {}, attempt {}).",
        run.id, run.run_attempt
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn exact_run_id_waits_for_the_workflow_title_but_rejects_wrong_source() -> Result<()> {
        let revision = "a".repeat(40);
        let workflow = Workflow {
            root: Path::new("."),
            revision: &revision,
            state: Path::new("."),
            repository: PRISM_REPOSITORY,
            file: "publish-crates.yml",
            title: "Publish Prism crates 0.1.42".into(),
            record_name: None,
        };
        let mut response = json!({
            "id": 504, "run_attempt": 1, "head_sha": revision, "head_branch": "main",
            "path": ".github/workflows/publish-crates.yml", "event": EVENT, "status": "queued",
            "display_title": "prepare version release",
            "repository": {"full_name": PRISM_REPOSITORY}, "head_repository": {"full_name": PRISM_REPOSITORY},
        });
        let admit = |id, response| {
            workflow.admit_run_by_id(
                id,
                serde_json::from_value(response).map_err(|error| error.to_string())?,
            )
        };
        assert!(admit(504, response.clone())?.is_none());
        assert!(admit(505, response.clone()).is_err());
        response["display_title"] = json!(workflow.title);
        assert!(admit(504, response.clone())?.is_some());
        response["head_sha"] = json!("b".repeat(40));
        assert!(admit(504, response).is_err());
        Ok(())
    }

    #[test]
    fn dispatch_receipt_requires_matching_api_and_browser_run_ids() -> Result<()> {
        let mut response: DispatchResponse = serde_json::from_value(json!({
            "workflow_run_id": 504,
            "run_url": format!("https://api.github.com/repos/{REPOSITORY}/actions/runs/504"),
            "html_url": format!("https://github.com/{REPOSITORY}/actions/runs/504"),
        }))
        .map_err(|error| error.to_string())?;
        assert_eq!(response.run_id(REPOSITORY)?, 504);
        assert!(response.run_id(PRISM_REPOSITORY).is_err());
        response.workflow_run_id = 505;
        assert!(response.run_id(REPOSITORY).is_err());
        assert_eq!(
            http_status("gh api failed: gh: Bad Gateway (HTTP 502)"),
            Some(502)
        );
        assert_eq!(
            http_status("gh api failed: dial tcp: connection reset"),
            None
        );
        Ok(())
    }

    #[test]
    fn read_backoff_is_bounded_and_does_not_retry_auth_or_identity_errors() -> Result<()> {
        let mut delays = Vec::new();
        let mut results = [
            Err("gh: Bad Gateway (HTTP 502)".to_owned()),
            Err("gh: TLS handshake timeout".to_owned()),
            Ok(42),
        ]
        .into_iter();
        let value = retry_transient(
            || results.next().ok_or("extra request")?,
            |delay| delays.push(delay),
        )?;
        assert_eq!(value, 42);
        assert_eq!(delays, [1, 2].map(Duration::from_secs));
        for (message, attempts) in [
            ("gh: Service Unavailable (HTTP 503)", 4),
            ("gh: Forbidden (HTTP 403)", 1),
            ("gh: Too Many Requests (HTTP 429)", 1),
            ("GitHub returned a different dispatch run identity.", 1),
        ] {
            let mut calls = 0;
            let result = retry_transient(
                || {
                    calls += 1;
                    Err::<(), _>(message.to_owned())
                },
                |_| {},
            );
            assert_eq!(result, Err(message.to_owned()));
            assert_eq!(calls, attempts);
        }
        Ok(())
    }

    #[test]
    fn readonly_retry_accepts_absence_before_any_dispatch() -> Result<()> {
        let mut reads = 0;
        let found: Option<Run> = retry_read(false, || {
            reads += 1;
            Ok(None)
        })?;
        assert!(found.is_none());
        assert_eq!(reads, 1);
        Ok(())
    }

    fn dispatch_run_json(revision: &str, id: u64) -> Value {
        json!({
            "id": id, "run_attempt": 1, "head_sha": revision, "head_branch": "main",
            "path": ".github/workflows/release.yml", "event": EVENT, "status": "queued",
            "conclusion": null, "display_title": "Windows ARM64 release v0.3.14",
            "repository": {"full_name": REPOSITORY}, "head_repository": {"full_name": REPOSITORY},
        })
    }

    #[test]
    fn runner_dispatch_inventory_requires_unique_exact_version_run() -> Result<()> {
        let revision = "a".repeat(40);
        let release = runner_release(Path::new("."), &revision, "0.3.14", Path::new("."))?;
        let dispatch = dispatch_run_json(&revision, 89);
        let admit = |count, runs| {
            let inventory = serde_json::from_value(json!({
                "total_count": count, "workflow_runs": runs,
            }))
            .map_err(|error| error.to_string())?;
            release.workflow.admit_run_inventory(inventory)
        };
        assert!(admit(0, Vec::<Value>::new())?.is_none());
        assert_eq!(
            admit(1, vec![dispatch.clone()])?.map(|run| run.id),
            Some(89)
        );
        assert!(admit(2, vec![dispatch.clone()]).is_err());
        assert!(admit(2, vec![dispatch.clone(), dispatch_run_json(&revision, 90)]).is_err());
        let mut wrong_source = dispatch.clone();
        wrong_source["head_sha"] = json!("b".repeat(40));
        assert!(admit(1, vec![wrong_source]).is_err());
        let mut auto = dispatch.clone();
        auto["event"] = json!("workflow_run");
        assert!(admit(1, vec![auto]).is_err());
        let mut wrong_title = dispatch;
        wrong_title["display_title"] = json!("Windows ARM64 release v0.3.15");
        assert!(admit(1, vec![wrong_title])?.is_none());
        Ok(())
    }

    #[derive(Default)]
    struct UnexpectedCallbacks(std::cell::Cell<Option<&'static str>>);

    impl UnexpectedCallbacks {
        fn reject<T>(&self, callback: &'static str) -> Result<T> {
            self.0.set(Some(callback));
            Err(format!("unexpected callback: {callback}"))
        }

        fn assert_unused(&self) {
            assert_eq!(self.0.get(), None);
        }
    }

    #[test]
    fn runner_no_wait_requires_prerequisites_and_confirmed_dispatch() -> Result<()> {
        use std::cell::RefCell;

        let events = RefCell::new(Vec::new());
        let unexpected = UnexpectedCallbacks::default();
        let target = resolve_runner_handoff(
            || {
                events.borrow_mut().push("probe");
                Ok(None)
            },
            || {
                events.borrow_mut().push("prerequisites");
                Ok(())
            },
            || {
                events.borrow_mut().push("dispatch");
                serde_json::from_value(dispatch_run_json(&"a".repeat(40), 89))
                    .map_err(|error| error.to_string())
            },
        )?;
        assert_eq!(
            finish_runner_handoff(
                target,
                false,
                |_| unexpected.reject("watch active run"),
                |id| {
                    assert_eq!(id, 89);
                    events.borrow_mut().push("confirm");
                    Ok(())
                },
            )?,
            RunnerHandoff::ConfirmedDispatch
        );
        assert_eq!(
            events.into_inner(),
            ["probe", "prerequisites", "probe", "dispatch", "confirm"]
        );
        assert_eq!(
            resolve_runner_handoff(
                || Ok(None),
                || Err("Failed exact-source prerequisite".into()),
                || unexpected.reject("dispatch after failed prerequisites"),
            )
            .err()
            .as_deref(),
            Some("Failed exact-source prerequisite")
        );
        assert_eq!(
            resolve_runner_handoff(
                || Err("Ambiguous pending dispatch".into()),
                || unexpected.reject("check prerequisites for ambiguous dispatch"),
                || unexpected.reject("repeat ambiguous dispatch"),
            )
            .err()
            .as_deref(),
            Some("Ambiguous pending dispatch")
        );
        unexpected.assert_unused();
        Ok(())
    }

    #[test]
    fn runner_resume_reuses_prior_dispatch_and_verifies_publication() -> Result<()> {
        let unexpected = UnexpectedCallbacks::default();
        let raw = dispatch_run_json(&"a".repeat(40), 89);
        let prior_run = || -> Result<Run> {
            serde_json::from_value(raw.clone()).map_err(|error| error.to_string())
        };
        let target = resolve_runner_handoff(
            || {
                Ok(Some(RunnerHandoffTarget::Dispatched(
                    Box::new(prior_run()?),
                )))
            },
            || unexpected.reject("repeat prerequisites on resume"),
            || unexpected.reject("dispatch again on resume"),
        )?;
        assert_eq!(
            finish_runner_handoff(
                target,
                true,
                |run| {
                    assert_eq!(run.id, 89);
                    Ok(())
                },
                |_| unexpected.reject("confirm instead of verifying publication"),
            )?,
            RunnerHandoff::Published
        );

        let mut probes = 0;
        let target =
            resolve_runner_handoff(
                || {
                    probes += 1;
                    Ok((probes == 2)
                        .then_some(RunnerHandoffTarget::Dispatched(Box::new(prior_run()?))))
                },
                || Ok(()),
                || unexpected.reject("replace run that appeared while waiting"),
            )?;
        assert!(matches!(target, RunnerHandoffTarget::Dispatched(run) if run.id == 89));

        let target = resolve_runner_handoff(
            || Ok(Some(RunnerHandoffTarget::Published)),
            || unexpected.reject("repeat prerequisites for published release"),
            || unexpected.reject("dispatch for published release"),
        )?;
        assert_eq!(
            finish_runner_handoff(
                target,
                false,
                |_| unexpected.reject("watch published release"),
                |_| unexpected.reject("confirm published release"),
            )?,
            RunnerHandoff::Published
        );
        unexpected.assert_unused();
        Ok(())
    }

    #[test]
    fn runner_no_wait_never_reports_failed_or_unverified_finished_dispatch() -> Result<()> {
        let unexpected = UnexpectedCallbacks::default();
        let mut raw = dispatch_run_json(&"a".repeat(40), 89);
        raw["status"] = json!("completed");
        raw["conclusion"] = json!("failure");
        let parse = |raw| -> Result<RunnerHandoffTarget> {
            serde_json::from_value(raw)
                .map(Box::new)
                .map(RunnerHandoffTarget::Dispatched)
                .map_err(|error| error.to_string())
        };
        assert!(
            finish_runner_handoff(
                parse(raw.clone())?,
                false,
                |_| unexpected.reject("watch failed dispatch"),
                |_| unexpected.reject("confirm failed dispatch"),
            )
            .is_err()
        );
        raw["conclusion"] = json!("success");
        assert_eq!(
            finish_runner_handoff(
                parse(raw.clone())?,
                false,
                |_| Err("Publication verification failed".into()),
                |_| unexpected.reject("confirm completed dispatch"),
            ),
            Err("Publication verification failed".into())
        );
        assert_eq!(
            finish_runner_handoff(
                parse(raw)?,
                false,
                |_| Ok(()),
                |_| unexpected.reject("confirm completed dispatch"),
            )?,
            RunnerHandoff::Published
        );
        unexpected.assert_unused();
        Ok(())
    }

    #[test]
    fn release_manifest_binds_source_run_executable_and_smoke() -> Result<()> {
        let revision = "a".repeat(40);
        let version = "0.3.14";
        let release = Release {
            workflow: Workflow {
                root: Path::new("."),
                revision: &revision,
                state: Path::new("."),
                repository: REPOSITORY,
                file: "release.yml",
                title: "Windows ARM64 release v0.3.14".into(),
                record_name: None,
            },
            version,
            tag: "v0.3.14".into(),
        };
        let executable = "SnapdragonBonsaiRunner-0.3.14-windows-arm64.exe";
        let digest = "b".repeat(64);
        let asset = Asset {
            bytes: 100,
            sha256: &digest,
        };
        let manifest = json!({
            "schemaVersion": 1, "distribution": "portable-executable", "version": version,
            "tag": "v0.3.14", "sourceRevision": revision, "target": "aarch64-pc-windows-msvc",
            "runUrl": format!("https://github.com/{REPOSITORY}/actions/runs/89"),
            "executableSmoke": EXECUTABLE_SMOKE,
            "assets": [{"name": executable, "bytes": 100, "sha256": digest}]
        });
        let verify = |value| {
            let parsed = serde_json::from_value(value).map_err(|error| error.to_string())?;
            release.verify_manifest(&parsed, executable, &asset)
        };
        assert_eq!(verify(manifest.clone())?, 89);
        for (field, replacement) in [
            ("sourceRevision", json!("c".repeat(40))),
            (
                "runUrl",
                json!(format!("https://github.com/{REPOSITORY}/actions/runs/089")),
            ),
            ("executableSmoke", json!("skipped")),
            (
                "assets",
                json!([{"name": executable, "bytes": 100, "sha256": "c".repeat(64)}]),
            ),
        ] {
            let mut invalid = manifest.clone();
            invalid[field] = replacement;
            assert!(verify(invalid).is_err(), "{field}");
        }
        let duplicate = format!(
            r#"{{"runUrl":"",{}"#,
            manifest.to_string().trim_start_matches('{')
        );
        assert!(serde_json::from_str::<RunnerManifest>(&duplicate).is_err());
        Ok(())
    }

    #[test]
    fn completed_release_requires_authenticated_successful_original_run() -> Result<()> {
        let revision = "a".repeat(40);
        let release = runner_release(Path::new("."), &revision, "0.3.14", Path::new("."))?;
        let mut response = json!({
            "id": 89, "run_attempt": 2, "head_sha": revision, "head_branch": "main",
            "path": ".github/workflows/release.yml", "event": EVENT, "status": "completed",
            "conclusion": "success", "display_title": release.workflow.title,
            "repository": {"full_name": REPOSITORY}, "head_repository": {"full_name": REPOSITORY},
        });
        let verify = |raw, watched, recorded: Option<u64>| {
            let run = serde_json::from_value(raw).map_err(|error| error.to_string())?;
            let record = recorded.map(|id| DispatchRecord {
                revision: revision.clone(),
                run_id: Some(id),
            });
            release.verify_publication_run(run, 89, watched, record.as_ref())
        };
        assert_eq!(verify(response.clone(), Some(89), Some(89))?.run_attempt, 2);
        assert!(verify(response.clone(), None, Some(90)).is_err());
        assert!(verify(response.clone(), Some(90), None).is_err());
        for (field, replacement) in [
            ("head_sha", json!("b".repeat(40))),
            ("id", json!(90)),
            ("event", json!("push")),
            ("display_title", json!("Other release")),
            ("conclusion", json!("failure")),
        ] {
            let mut invalid = response.clone();
            invalid[field] = replacement;
            assert!(verify(invalid, None, None).is_err(), "{field}");
        }
        response["event"] = json!("workflow_run");
        response["display_title"] = json!(format!("Windows ARM64 release {revision}"));
        assert_eq!(verify(response.clone(), None, None)?.run_attempt, 2);
        assert!(verify(response.clone(), Some(89), None).is_err());
        assert!(verify(response.clone(), None, Some(89)).is_err());
        assert!(
            release
                .verify_publication_run(
                    serde_json::from_value(response).map_err(|error| error.to_string())?,
                    89,
                    None,
                    Some(&DispatchRecord {
                        revision: revision.clone(),
                        run_id: None
                    }),
                )
                .is_err()
        );
        Ok(())
    }
}
