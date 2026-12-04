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
pub(super) use runtime_pin::{
    LOCK as RUNTIME_LOCK, VerifiedRuntimePin, runtime_source_revision, verify_lock_bytes,
    verify_prism_runtime,
};

pub(super) const PRISM_REPOSITORY: &str = "symbiogenesis/prism-inference";
const EVENT: &str = "workflow_dispatch";
const READBACK_ATTEMPTS: usize = 12;
const VISIBILITY_INTERVAL: Duration = Duration::from_secs(5);
const RUN_INTERVAL: Duration = Duration::from_secs(20);
const MANIFEST: &str = "release-manifest.json";
const CHECKSUMS: &str = "SHA256SUMS.txt";
const EXECUTABLE_SMOKE: &str = "passed-inspect-extract-verify-without-model";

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
        let Runs {
            total_count,
            workflow_runs,
        } = self.api(&route)?;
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

    fn run_by_id_for_event(
        &self,
        id: u64,
        event: &str,
        expected_title: Option<&str>,
    ) -> Result<Option<Run>> {
        let run: Run = self.api(&format!("actions/runs/{id}"))?;
        run.verify_identity(self.repository, self.file, self.revision, event)?;
        if run.id != id {
            return Err("GitHub returned a different dispatch run identity.".into());
        }
        if let Some(title) = expected_title
            && run.display_title.as_deref() != Some(title)
        {
            return Ok(None);
        }
        Ok(Some(run))
    }

    fn run_by_id(&self, id: u64) -> Result<Option<Run>> {
        self.run_by_id_for_event(id, EVENT, Some(&self.title))
    }

    #[cfg(test)]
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

    pub(super) fn wait_for_run(
        &self,
        mut run: Run,
        event: &str,
        expected_title: Option<&str>,
    ) -> Result<Run> {
        let id = run.id;
        let repo = self.repository;
        note(&format!(
            "{} run https://github.com/{repo}/actions/runs/{id}",
            self.title
        ))?;
        loop {
            match run.succeeded() {
                Ok(true) => return Ok(run),
                Ok(false) => thread::sleep(RUN_INTERVAL),
                Err(error) => {
                    return Err(format!(
                        "{error} Inspect and recover that run with gh run rerun {id} --failed --repo {repo}."
                    ));
                }
            }
            run = retry_read(true, || self.run_by_id_for_event(id, event, expected_title))?
                .ok_or("GitHub workflow run could not be verified while waiting.")?;
        }
    }

    pub(super) fn wait(&self, run: Run) -> Result<Run> {
        self.wait_for_run(run, EVENT, Some(&self.title))
    }
}

pub(super) fn api<T: DeserializeOwned>(root: &Path, repository: &str, route: &str) -> Result<T> {
    let endpoint = format!("repos/{repository}/{route}");
    let output = capture(root, "gh", &["api", "--hostname", "github.com", &endpoint])?;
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

fn retry_read<T>(
    retry_missing: bool,
    mut read: impl FnMut() -> Result<Option<T>>,
) -> Result<Option<T>> {
    for _ in 1..READBACK_ATTEMPTS {
        match read() {
            Ok(None) if retry_missing => (),
            Err(error) if matches!(http_status(&error), Some(404 | 500 | 502 | 503 | 504)) => (),
            result => return result,
        }
        thread::sleep(VISIBILITY_INTERVAL);
    }
    read()
}

fn parallel<T: Send, U: Send>(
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
        let [foundation, source] = WORKFLOWS;
        let latest = |workflow| {
            let response = self.workflow.api(&main_push_route(workflow, revision))?;
            latest_main_push(response, workflow, revision)
        };
        loop {
            let mut ready = true;
            let (foundation_run, source_run) = parallel(|| latest(foundation), || latest(source))?;
            for ((workflow, run), missing) in WORKFLOWS
                .into_iter()
                .zip([foundation_run, source_run])
                .zip(&mut missing)
            {
                if let Some(run) = run {
                    *missing = 0;
                    ready &= run.succeeded()?;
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
        let output = capture(
            self.workflow.root,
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
        let output = capture(
            self.workflow.root,
            "gh",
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
        let recorded_run = self
            .workflow
            .dispatch_record()?
            .and_then(|record| record.run_id);
        let run = self.verify_publication_run(
            self.workflow.api(&format!("actions/runs/{manifest_run}"))?,
            manifest_run,
            run_id,
            recorded_run,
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
        recorded_run: Option<u64>,
    ) -> Result<Run> {
        if run.id != manifest_run
            || watched_run.is_some_and(|id| id != manifest_run)
            || recorded_run.is_some_and(|id| id != manifest_run)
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
        } else {
            run.verify_identity(REPOSITORY, workflow.file, workflow.revision, "workflow_run")?;
        }
        if !run.succeeded()? {
            return Err("Published Runner release run has not completed successfully.".into());
        }
        Ok(run)
    }

    fn find_auto_release_run(&self) -> Result<Option<Run>> {
        let route = format!(
            "actions/workflows/{}/runs?branch=main&event=workflow_run&per_page=20",
            self.workflow.file
        );
        let Runs { workflow_runs, .. } = self.workflow.api(&route)?;
        for run in workflow_runs {
            if run
                .verify_identity(
                    self.workflow.repository,
                    self.workflow.file,
                    self.workflow.revision,
                    "workflow_run",
                )
                .is_err()
            {
                continue;
            }
            let jobs_route = format!(
                "actions/runs/{}/attempts/{}/jobs?per_page=100",
                run.id, run.run_attempt
            );
            if let Ok(jobs_doc) = self.workflow.api::<Value>(&jobs_route)
                && let Some(jobs) = jobs_doc["jobs"].as_array()
                && jobs.iter().any(|job| {
                    job["name"].as_str() == Some("publish")
                        && job["conclusion"].as_str() == Some("skipped")
                })
            {
                continue;
            }
            return Ok(Some(run));
        }
        Ok(None)
    }

    fn watch_release_for(&self, run: Run, event: &str, expected_title: Option<&str>) -> Result<()> {
        let id = run.id;
        self.workflow.wait_for_run(run, event, expected_title)?;
        let release = retry_read(true, || {
            self.release_object()
                .map(|release| release.filter(|object| object["draft"] == false))
        })?
        .ok_or("Successful Runner run has no visible release.")?;
        self.verify_published(&release, Some(id))
    }

    fn watch_release(&self, run: Run) -> Result<()> {
        self.watch_release_for(run, EVENT, Some(&self.workflow.title))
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

pub(super) fn release_runner(
    root: &Path,
    revision: &str,
    version: &str,
    state: &Path,
    wait: bool,
) -> Result<()> {
    let release = runner_release(root, revision, version, state)?;
    let existing = release.release_object()?;
    if let Some(existing) = &existing
        && existing["draft"] == false
    {
        return release.verify_published(existing, None);
    }
    if let Some(run) = release.workflow.prior_run()? {
        if !wait {
            note(&format!(
                "Runner release workflow queued/running for {revision} (run https://github.com/{REPOSITORY}/actions/runs/{}).",
                run.id
            ))?;
            return Ok(());
        }
        return release.watch_release(run);
    }
    if let Some(auto_run) = release.find_auto_release_run()? {
        if !wait {
            note(&format!(
                "Runner auto-release workflow running for {revision} (run https://github.com/{REPOSITORY}/actions/runs/{}).",
                auto_run.id
            ))?;
            return Ok(());
        }
        return release.watch_release_for(auto_run, "workflow_run", None);
    }
    if existing.is_some() {
        return Err("Runner release already has a draft. Recover publication from its original workflow run.".into());
    }
    if !wait {
        note(&format!(
            "Runner main pushed at {revision}; release.yml auto-triggers once Foundation and Source checks complete."
        ))?;
        return Ok(());
    }
    release.workflow.require_main()?;
    note(&format!(
        "Waiting for Runner main-push release prerequisites at {revision}"
    ))?;
    release.wait_for_prerequisites()?;
    release.workflow.require_main()?;
    if let Some(published) = release.release_object()?
        && published["draft"] == false
    {
        return release.verify_published(&published, None);
    }
    if let Some(run) = release.workflow.prior_run()? {
        return release.watch_release(run);
    }
    for attempt in 0..9 {
        if let Some(auto_run) = release.find_auto_release_run()? {
            return release.watch_release_for(auto_run, "workflow_run", None);
        }
        if let Some(published) = release.release_object()?
            && published["draft"] == false
        {
            return release.verify_published(&published, None);
        }
        if attempt < 8 {
            thread::sleep(VISIBILITY_INTERVAL);
        }
    }
    if let Some(existing) = release.release_object()? {
        if existing["draft"] == false {
            return release.verify_published(&existing, None);
        }
        return Err(
            "A Runner release draft appeared while waiting for prerequisites. Recover it from its original run."
                .into(),
        );
    }
    let run = release.workflow.dispatch(&[
        "--raw-field",
        &format!("inputs[tag]={}", release.tag),
        "--raw-field",
        &format!("inputs[expected_revision]={revision}"),
        "--field",
        "inputs[prerelease]=true",
    ])?;
    release.watch_release(run)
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
    let run = workflow.wait(run)?;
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
        let verify = |raw, watched, recorded| {
            let run = serde_json::from_value(raw).map_err(|error| error.to_string())?;
            release.verify_publication_run(run, 89, watched, recorded)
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
        assert_eq!(verify(response, Some(89), None)?.run_attempt, 2);
        Ok(())
    }
}
