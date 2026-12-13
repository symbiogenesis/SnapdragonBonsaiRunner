//! Exact-source prerequisites for production-only release builds.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeSet;
use std::ffi::OsString;

use crate::Result;

pub(super) const REPOSITORY: &str = "symbiogenesis/SnapdragonBonsaiRunner";
pub(super) const WORKFLOWS: [&str; 2] = ["foundation.yml", "source-checks.yml"];
const USAGE: &str =
    "Usage: bonsai-ci release-prerequisites --revision SHA [--json | --expected-json REPORT]";

#[derive(Clone, Copy, Serialize)]
struct Build {
    lane: &'static str,
    check_lane: &'static str,
    executable: &'static str,
}

// Only reviewed constants may reach the build matrix and download paths.
const BUILDS: [Build; 5] = [
    Build {
        lane: "maintenance",
        check_lane: "tools",
        executable: "bonsai-tools.exe",
    },
    Build {
        lane: "core",
        check_lane: "core",
        executable: "bonsai-broker.exe",
    },
    Build {
        lane: "ui",
        check_lane: "ui",
        executable: "bonsai-chat.exe",
    },
    Build {
        lane: "asr",
        check_lane: "asr",
        executable: "bonsai-speech-asr.exe",
    },
    Build {
        lane: "tts",
        check_lane: "tts",
        executable: "bonsai-speech-tts.exe",
    },
];

#[derive(Deserialize)]
struct Repository {
    full_name: String,
}

#[derive(Deserialize)]
pub(super) struct Run {
    pub(super) id: u64,
    pub(super) run_attempt: u64,
    path: String,
    head_sha: String,
    head_branch: String,
    pub(super) event: String,
    status: String,
    conclusion: Option<String>,
    pub(super) display_title: Option<String>,
    repository: Repository,
    head_repository: Repository,
}

#[derive(Deserialize)]
pub(super) struct Runs {
    pub(super) total_count: usize,
    pub(super) workflow_runs: Vec<Run>,
}

impl Run {
    pub(super) fn is_completed(&self) -> bool {
        self.status == "completed" && self.conclusion.is_some()
    }

    fn summary(&self, workflow: &str) -> String {
        format!(
            "{workflow}: successful exact-source run {}, attempt {}",
            self.id, self.run_attempt
        )
    }

    pub(super) fn verify_identity(
        &self,
        repository: &str,
        workflow: &str,
        revision: &str,
        event: &str,
    ) -> Result<()> {
        let path = format!(".github/workflows/{workflow}");
        let matches_main_path = self.path == path
            || matches!(
                self.path.strip_prefix(&path),
                Some("@main" | "@refs/heads/main")
            );
        if self.id == 0
            || self.run_attempt == 0
            || !matches_main_path
            || self.head_sha != revision
            || self.head_branch != "main"
            || self.event != event
            || self.repository.full_name != repository
            || self.head_repository.full_name != repository
        {
            return Err(format!(
                "{workflow}: workflow run identity differs from the release source."
            ));
        }
        Ok(())
    }

    pub(super) fn succeeded(&self) -> Result<bool> {
        match (self.status.as_str(), self.conclusion.as_deref()) {
            ("completed", Some("success")) => Ok(true),
            ("queued" | "in_progress" | "requested" | "waiting" | "pending", None) => Ok(false),
            (status, conclusion) => Err(format!(
                "GitHub run {} attempt {} ended or needs attention ({status}, {}).",
                self.id,
                self.run_attempt,
                conclusion.unwrap_or("unknown conclusion")
            )),
        }
    }
}

#[derive(Deserialize)]
struct Step {
    name: String,
    status: String,
    conclusion: Option<String>,
}

#[derive(Deserialize)]
pub(super) struct Job {
    pub(super) id: u64,
    run_id: u64,
    run_attempt: u64,
    head_sha: String,
    pub(super) name: String,
    status: String,
    pub(super) conclusion: Option<String>,
    pub(super) started_at: Option<String>,
    pub(super) completed_at: Option<String>,
    steps: Vec<Step>,
}

#[derive(Deserialize)]
pub(super) struct Jobs {
    total_count: usize,
    jobs: Vec<Job>,
}

#[cfg(feature = "github-api")]
fn fetch(agent: &ureq::Agent, token: &str, route: &str) -> Result<Value> {
    super::github_get_json(
        agent,
        &format!("https://api.github.com/repos/{REPOSITORY}/{route}"),
        token,
        "bonsai-release-prerequisites",
        "Release prerequisite API unavailable; no release builds started.",
        "Release prerequisite response unavailable.",
        "Malformed release prerequisite response.",
    )
}

pub(super) fn latest_main_push(
    value: Value,
    workflow: &str,
    revision: &str,
) -> Result<Option<Run>> {
    let response: Runs = serde_json::from_value(value).map_err(|error| error.to_string())?;
    // The API filters exact head_sha/main/push and orders newest first. Inspect
    // the latest attempt rather than searching backwards for any older success.
    if response.workflow_runs.len() > 1 {
        return Err(format!(
            "{workflow}: ambiguous latest main-push run inventory."
        ));
    }
    let run = response.workflow_runs.into_iter().next();
    if run.is_some() != (response.total_count > 0) {
        return Err(format!("{workflow}: inconsistent main-push run inventory."));
    }
    if let Some(run) = &run {
        run.verify_identity(REPOSITORY, workflow, revision, "push")?;
    }
    Ok(run)
}

fn latest_run(value: Value, workflow: &str, revision: &str) -> Result<Run> {
    let run = latest_main_push(value, workflow, revision)?
        .ok_or_else(|| format!("{workflow}: no main-push run for exact source {revision}."))?;
    if run.status != "completed" || run.conclusion.as_deref() != Some("success") {
        return Err(format!(
            "{workflow}: the latest exact-source main-push attempt must complete successfully before Release; failed, pending, cancelled and missing checks never qualify."
        ));
    }
    Ok(run)
}

pub(super) fn named_job<'a>(jobs: &'a [Job], name: &str) -> Result<&'a Job> {
    let mut matches = jobs.iter().filter(|job| job.name == name);
    match (matches.next(), matches.next()) {
        (Some(job), None) => Ok(job),
        _ => Err(format!(
            "Missing or duplicate required prerequisite job: {name}."
        )),
    }
}

fn require_job_step(job: &Job, required_step: &str) -> Result<()> {
    let steps: Vec<_> = job
        .steps
        .iter()
        .filter(|step| step.name == required_step)
        .collect();
    if job.status != "completed"
        || job.conclusion.as_deref() != Some("success")
        || steps.len() != 1
        || steps[0].status != "completed"
        || steps[0].conclusion.as_deref() != Some("success")
    {
        return Err(format!(
            "Required prerequisite job {} and its {required_step} step must succeed; skipped or bundle-only work cannot qualify.",
            job.name
        ));
    }
    Ok(())
}

pub(super) fn require_job(jobs: &[Job], name: &str, required_step: &str) -> Result<()> {
    require_job_step(named_job(jobs, name)?, required_step)
}

pub(super) fn main_push_route(workflow: &str, revision: &str) -> String {
    format!(
        "actions/workflows/{workflow}/runs?branch=main&event=push&head_sha={revision}&per_page=1"
    )
}

pub(super) fn read_attempt_jobs(
    run: &Run,
    revision: &str,
    fetch: &mut (impl FnMut(&str) -> Result<Value> + ?Sized),
) -> Result<Vec<Job>> {
    read_job_pages(run, revision, |route| {
        serde_json::from_value(fetch(route)?).map_err(|error| error.to_string())
    })
}

pub(super) fn read_job_pages(
    run: &Run,
    revision: &str,
    mut fetch: impl FnMut(&str) -> Result<Jobs>,
) -> Result<Vec<Job>> {
    let mut jobs = Vec::new();
    let mut identities = BTreeSet::new();
    let mut total = None;
    for page in 1..=10 {
        let route = format!(
            "actions/runs/{}/attempts/{}/jobs?per_page=100&page={page}",
            run.id, run.run_attempt
        );
        let response = fetch(&route)?;
        if response.jobs.is_empty() || response.jobs.len() > 100 || response.total_count > 1000 {
            return Err("Incomplete or oversized prerequisite job inventory.".into());
        }
        if *total.get_or_insert(response.total_count) != response.total_count {
            return Err("Prerequisite job inventory changed during pagination.".into());
        }
        for job in response.jobs {
            if job.id == 0
                || !identities.insert(job.id)
                || job.run_id != run.id
                || job.run_attempt != run.run_attempt
                || job.head_sha != revision
                || job.status != "completed"
                || !matches!(job.conclusion.as_deref(), Some("success" | "skipped"))
            {
                return Err(
                    "Prerequisite job identity or conclusion differs from the successful attempt."
                        .into(),
                );
            }
            jobs.push(job);
        }
        if jobs.len() == response.total_count {
            return Ok(jobs);
        }
        if jobs.len() > response.total_count {
            return Err("Inconsistent prerequisite job pagination.".into());
        }
    }
    Err("Prerequisite job inventory exceeds supported pagination.".into())
}

pub(super) fn check_workflow(
    workflow: &str,
    revision: &str,
    fetch: &mut (impl FnMut(&str) -> Result<Value> + ?Sized),
) -> Result<String> {
    Ok(check_workflow_run(workflow, revision, fetch)?.1)
}

pub(super) fn check_workflow_run(
    workflow: &str,
    revision: &str,
    fetch: &mut (impl FnMut(&str) -> Result<Value> + ?Sized),
) -> Result<(Run, String)> {
    let runs_route = main_push_route(workflow, revision);
    let run = latest_run(fetch(&runs_route)?, workflow, revision)?;
    let jobs = read_attempt_jobs(&run, revision, fetch)?;
    match workflow {
        "foundation.yml" => {
            require_job(&jobs, "changes", "Select affected crates and app groups")?;
            require_job(
                &jobs,
                "foundation",
                "Require every selected Foundation test group",
            )?;
        }
        "source-checks.yml" => require_job(
            &jobs,
            "actions-lock",
            "Verify every workflow lock and upstream repository identity",
        )?,
        _ => return Err("Unknown release prerequisite workflow.".into()),
    }
    require_current_run(workflow, revision, &run, fetch)?;
    let summary = run.summary(workflow);
    Ok((run, summary))
}

fn require_current_run(
    workflow: &str,
    revision: &str,
    run: &Run,
    fetch: &mut (impl FnMut(&str) -> Result<Value> + ?Sized),
) -> Result<()> {
    let current = latest_run(
        fetch(&main_push_route(workflow, revision))?,
        workflow,
        revision,
    )?;
    if current.id != run.id || current.run_attempt != run.run_attempt {
        return Err(format!(
            "{workflow}: prerequisite attempt changed during validation; Release must be started after checks settle."
        ));
    }
    Ok(())
}

#[derive(Deserialize)]
struct Artifact {
    id: u64,
    name: String,
    expired: bool,
}

#[derive(Deserialize)]
struct Artifacts<T> {
    total_count: usize,
    artifacts: Vec<T>,
}

pub(super) fn fetch_run_artifacts<T: serde::de::DeserializeOwned>(
    run_id: u64,
    fetch: &mut (impl FnMut(&str) -> Result<Value> + ?Sized),
    identity: impl Fn(&T) -> u64,
) -> Result<Vec<T>> {
    let mut artifacts = Vec::new();
    let mut identities = BTreeSet::new();
    let mut expected_count = None;
    for page in 1..=10 {
        let route = format!("actions/runs/{run_id}/artifacts?per_page=100&page={page}");
        let response: Artifacts<T> =
            serde_json::from_value(fetch(&route)?).map_err(|error| error.to_string())?;
        if page == 1 && response.total_count == 0 && response.artifacts.is_empty() {
            return Ok(artifacts);
        }
        if response.artifacts.is_empty()
            || response.artifacts.len() > 100
            || response.total_count > 1000
            || *expected_count.get_or_insert(response.total_count) != response.total_count
        {
            return Err("Incomplete or oversized prerequisite artifact inventory.".into());
        }
        for artifact in response.artifacts {
            let id = identity(&artifact);
            if id == 0 || !identities.insert(id) {
                return Err("Missing or duplicate prerequisite artifact identity.".into());
            }
            artifacts.push(artifact);
        }
        if artifacts.len() == response.total_count {
            return Ok(artifacts);
        }
        if artifacts.len() > response.total_count {
            return Err("Inconsistent prerequisite artifact pagination.".into());
        }
    }
    Err("Prerequisite artifact inventory exceeds supported pagination.".into())
}

fn available_id(artifacts: &[Artifact], name: &str) -> Result<Option<u64>> {
    let mut available = artifacts
        .iter()
        .filter(|item| item.name == name && !item.expired);
    let id = available.next().map(|item| item.id);
    if available.next().is_some() {
        return Err(format!(
            "Duplicate available prerequisite artifact: {name}."
        ));
    }
    Ok(id)
}

// download-artifact v8 extracts a singleton directly into the supplied path.
// Multi-artifact downloads create a separate subdirectory for each name.
fn input_directory(lanes: &[&str]) -> String {
    match lanes {
        [lane] => format!("release-inputs/release-build-{lane}"),
        _ => "release-inputs".into(),
    }
}

#[derive(Serialize)]
struct BuildPlan {
    artifacts: Vec<String>,
    foundation_build_ids: String,
    foundation_tools_id: String,
    foundation_directory: String,
    fallback_builds: Vec<Build>,
    fallback_directory: String,
    fallback_pattern: String,
    reuse_foundation_builds: bool,
}

fn build_plan(artifacts: &[Artifact], revision: &str) -> Result<BuildPlan> {
    let tools_name = format!("bonsai-tools-windows-arm64-{revision}");
    let tools_id = available_id(artifacts, &tools_name)?;
    let mut matched = Vec::new();
    let mut reused = Vec::new();
    let mut ids = Vec::new();
    let mut fallback = Vec::new();
    let mut fallback_builds = Vec::new();
    let mut foundation_tools_id = String::new();
    for build in BUILDS {
        let name = format!("release-build-{}", build.lane);
        let id = available_id(artifacts, &name)?;
        // Keep the launcher, notices and the CLI that produced them together.
        if let Some(id) = id.filter(|_| build.lane != "maintenance" || tools_id.is_some()) {
            reused.push(build.lane);
            ids.push(id.to_string());
            matched.push(name);
            if build.lane == "maintenance" {
                foundation_tools_id = tools_id
                    .ok_or("Missing checked maintenance CLI.")?
                    .to_string();
            }
        } else {
            fallback.push(build.lane);
            fallback_builds.push(build);
        }
    }
    if !foundation_tools_id.is_empty() {
        matched.push(tools_name);
    }
    // A rerun can leave other lane names in the same workflow's inventory.
    let fallback_pattern = match fallback.as_slice() {
        [] => String::new(),
        [lane] => format!("release-build-{lane}"),
        _ => format!("release-build-{{{}}}", fallback.join(",")),
    };
    Ok(BuildPlan {
        artifacts: matched,
        foundation_build_ids: ids.join(","),
        foundation_tools_id,
        foundation_directory: input_directory(&reused),
        fallback_builds,
        fallback_directory: input_directory(&fallback),
        fallback_pattern,
        reuse_foundation_builds: fallback.is_empty(),
    })
}

fn require_same_report(current: &str, expected: &str) -> Result<()> {
    if current != expected {
        return Err("Release prerequisite attempts or selected artifacts changed after validation. Revalidate the same release before publishing.".into());
    }
    Ok(())
}

pub(super) fn run(arguments: &[OsString]) -> Result<String> {
    let mut cursor = super::ArgCursor::new(arguments, USAGE);
    cursor.skip_command()?;
    let mut revision: Option<&str> = None;
    let mut json_output = false;
    let mut expected = None;
    while let Some(flag) = cursor.next_flag()? {
        match flag {
            "--revision" => {
                if revision.is_some() {
                    return Err(USAGE.into());
                }
                revision = Some(cursor.next_str()?);
            }
            "--json" if expected.is_none() && !json_output => json_output = true,
            "--expected-json" if expected.is_none() && !json_output => {
                expected = Some(cursor.next_str()?)
            }
            _ => return Err(USAGE.into()),
        }
    }
    let revision = revision.ok_or(USAGE)?;
    if !crate::impact::workspace::is_lower_hex(revision, 40)
        || std::env::var("GITHUB_REPOSITORY").as_deref() != Ok(REPOSITORY)
    {
        return Err(
            "Release prerequisites require this repository and an exact lowercase source SHA."
                .into(),
        );
    }
    let token = std::env::var("GITHUB_TOKEN")
        .ok()
        .filter(|token| !token.is_empty())
        .ok_or("Release prerequisite lookup requires an Actions read token.")?;
    let report = check_workflows_with_api(revision, &token, json_output || expected.is_some())?;
    if let Some(expected) = expected {
        require_same_report(&report, expected)?;
    }
    Ok(report)
}

#[cfg(feature = "github-api")]
fn check_workflows_with_api(revision: &str, token: &str, json_output: bool) -> Result<String> {
    let agent = super::github_agent();
    if json_output {
        check_workflows_json(revision, &mut |route| fetch(&agent, token, route))
    } else {
        check_workflows(revision, &mut |route| fetch(&agent, token, route))
    }
}

#[cfg(not(feature = "github-api"))]
fn check_workflows_with_api(revision: &str, token: &str, json_output: bool) -> Result<String> {
    let _ = (token, json_output);
    check_workflows(revision, &mut |_| {
        Err("GitHub API support is disabled in this check-only configuration.".into())
    })
}

fn check_workflows(
    revision: &str,
    fetch: &mut (impl FnMut(&str) -> Result<Value> + ?Sized),
) -> Result<String> {
    let [foundation, source] = WORKFLOWS;
    let foundation = check_workflow(foundation, revision, fetch)?;
    let source = check_workflow(source, revision, fetch)?;
    Ok(format!("{foundation}\n{source}"))
}

fn check_workflows_json(
    revision: &str,
    fetch: &mut (impl FnMut(&str) -> Result<Value> + ?Sized),
) -> Result<String> {
    let [foundation, source] = WORKFLOWS;
    let (foundation_run, _) = check_workflow_run(foundation, revision, fetch)?;
    let (source_run, _) = check_workflow_run(source, revision, fetch)?;
    let artifacts = fetch_run_artifacts(foundation_run.id, fetch, |item: &Artifact| item.id)?;
    let plan = build_plan(&artifacts, revision)?;
    // The latest attempt can change while the other workflow and artifacts are read.
    require_current_run(foundation, revision, &foundation_run, fetch)?;
    require_current_run(source, revision, &source_run, fetch)?;
    let mut report = serde_json::to_value(plan).map_err(|error| error.to_string())?;
    report["revision"] = revision.into();
    report["foundation_run_id"] = foundation_run.id.into();
    report["foundation_run_attempt"] = foundation_run.run_attempt.into();
    report["source_checks_run_id"] = source_run.id.into();
    report["source_checks_run_attempt"] = source_run.run_attempt.into();
    serde_json::to_string(&report).map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn runs(workflow: &str) -> Value {
        json!({"total_count":1,"workflow_runs":[{"id":1,"run_attempt":2,
            "path":format!(".github/workflows/{workflow}"),"head_sha":"a".repeat(40),
            "head_branch":"main","event":"push","status":"completed","conclusion":"success",
            "repository":{"full_name":REPOSITORY},"head_repository":{"full_name":REPOSITORY}}]})
    }

    fn job(id: u64, name: &str, step: &str) -> Value {
        json!({"id":id,"run_id":1,"run_attempt":2,"head_sha":"a".repeat(40),
            "name":name,"status":"completed","conclusion":"success",
            "steps":[{"name":step,"status":"completed","conclusion":"success"}]})
    }

    fn jobs() -> Value {
        json!({"total_count":2,"jobs":[
            job(1,"changes","Select affected crates and app groups"),
            job(2,"foundation","Require every selected Foundation test group")]})
    }

    #[test]
    fn release_prerequisites_require_both_workflows_before_building() -> Result<()> {
        let revision = "a".repeat(40);
        let mut requests = Vec::new();
        let output = check_workflows(&revision, &mut |route| {
            requests.push(route.to_owned());
            if route == main_push_route("foundation.yml", &revision) {
                return Ok(runs("foundation.yml"));
            }
            if route == main_push_route("source-checks.yml", &revision) {
                let mut response = runs("source-checks.yml");
                response["workflow_runs"][0]["id"] = json!(7);
                return Ok(response);
            }
            match route {
                "actions/runs/1/attempts/2/jobs?per_page=100&page=1" => Ok(jobs()),
                "actions/runs/7/attempts/2/jobs?per_page=100&page=1" => {
                    let mut gate = job(
                        4,
                        "actions-lock",
                        "Verify every workflow lock and upstream repository identity",
                    );
                    gate["run_id"] = json!(7);
                    Ok(json!({"total_count": 1, "jobs": [gate]}))
                }
                _ => Err(format!("Unexpected prerequisite route: {route}")),
            }
        })?;
        assert_eq!(
            output,
            "foundation.yml: successful exact-source run 1, attempt 2\n\
             source-checks.yml: successful exact-source run 7, attempt 2"
        );
        assert_eq!(requests.len(), 6);
        assert_eq!(requests[0], requests[2]);
        assert_eq!(requests[3], requests[5]);
        Ok(())
    }

    #[test]
    fn release_prerequisites_reject_stale_wrong_and_unsuccessful_runs() {
        for (key, value) in [
            ("head_sha", json!("b".repeat(40))),
            ("head_branch", json!("feature")),
            ("event", json!("workflow_dispatch")),
            ("status", json!("in_progress")),
            ("conclusion", json!("failure")),
            ("conclusion", json!("cancelled")),
            ("conclusion", json!(null)),
            ("path", json!(".github/workflows/other.yml")),
            ("run_attempt", json!(0)),
            ("id", json!(0)),
            ("head_repository", json!({"full_name":"other/repository"})),
        ] {
            let mut response = runs("foundation.yml");
            response["workflow_runs"][0][key] = value;
            assert!(latest_run(response, "foundation.yml", &"a".repeat(40)).is_err());
        }
        let mut response = runs("foundation.yml");
        response["total_count"] = json!(2);
        response["workflow_runs"][0]["conclusion"] = json!("failure");
        assert!(latest_run(response, "foundation.yml", &"a".repeat(40)).is_err());
        let mut response = runs("foundation.yml");
        response["total_count"] = json!(2);
        let success = response["workflow_runs"][0].clone();
        response["workflow_runs"] = json!([success, success]);
        assert!(latest_run(response, "foundation.yml", &"a".repeat(40)).is_err());
        assert!(
            latest_run(
                json!({"total_count":0,"workflow_runs":[]}),
                "foundation.yml",
                &"a".repeat(40)
            )
            .is_err()
        );
    }

    #[test]
    fn release_prerequisites_require_complete_gate_and_attempt_bound_jobs() -> Result<()> {
        let revision = "a".repeat(40);
        let check = |response: Value| {
            check_workflow("foundation.yml", &revision, &mut |route| {
                Ok(if route.contains("/workflows/") {
                    runs("foundation.yml")
                } else {
                    response.clone()
                })
            })
        };
        check(jobs())?;
        for (key, value) in [
            ("run_attempt", json!(1)),
            ("run_id", json!(2)),
            ("head_sha", json!("b".repeat(40))),
            ("conclusion", json!("failure")),
            ("conclusion", json!("skipped")),
            ("name", json!("bundle-only")),
            ("steps", json!([])),
        ] {
            let mut response = jobs();
            response["jobs"][1][key] = value;
            assert!(check(response).is_err());
        }
        let mut response = jobs();
        response["jobs"][1]["steps"][0]["conclusion"] = json!("skipped");
        assert!(check(response).is_err());
        assert!(check(json!({"total_count":0,"jobs":[]})).is_err());
        Ok(())
    }

    #[test]
    fn release_prerequisites_accept_documented_main_qualified_paths() -> Result<()> {
        let revision = "a".repeat(40);
        for suffix in ["@main", "@refs/heads/main"] {
            let mut response = runs("foundation.yml");
            response["workflow_runs"][0]["path"] =
                json!(format!(".github/workflows/foundation.yml{suffix}"));
            latest_run(response, "foundation.yml", &revision)?;
        }
        let mut response = runs("foundation.yml");
        response["workflow_runs"][0]["path"] = json!(".github/workflows/foundation.yml@unreviewed");
        assert!(latest_run(response, "foundation.yml", &revision).is_err());
        Ok(())
    }

    #[test]
    fn release_prerequisites_paginate_jobs_and_allow_deliberately_unselected_source_checks()
    -> Result<()> {
        let mut routes = Vec::new();
        check_workflow("foundation.yml", &"a".repeat(40), &mut |route| {
            routes.push(route.to_owned());
            Ok(if route.contains("/workflows/") {
                runs("foundation.yml")
            } else if route.ends_with("page=1") {
                json!({"total_count":2,"jobs":[job(1,"changes","Select affected crates and app groups")]})
            } else {
                json!({"total_count":2,"jobs":[job(2,"foundation","Require every selected Foundation test group")]})
            })
        })?;
        assert_eq!(routes.len(), 4);
        assert!(routes[0].contains("head_sha="));
        assert!(routes[1].contains("/attempts/2/"));
        let mut skipped = job(4, "audit", "Audit locked packages");
        skipped["conclusion"] = json!("skipped");
        check_workflow("source-checks.yml", &"a".repeat(40), &mut |route| {
            Ok(if route.contains("/workflows/") {
                runs("source-checks.yml")
            } else {
                json!({"total_count":2,"jobs":[job(3,"actions-lock","Verify every workflow lock and upstream repository identity"),skipped.clone()]})
            })
        })?;
        Ok(())
    }

    #[test]
    fn release_prerequisites_reject_shrinking_job_inventory() {
        let mut page = 0;
        let result = check_workflow("foundation.yml", &"a".repeat(40), &mut |route| {
            if route.contains("/workflows/") {
                return Ok(runs("foundation.yml"));
            }
            page += 1;
            Ok(if page == 1 {
                json!({"total_count":3,"jobs":[job(1,"changes","Select affected crates and app groups")]})
            } else {
                json!({"total_count":2,"jobs":[job(2,"foundation","Require every selected Foundation test group")]})
            })
        });
        assert!(result.is_err_and(|error| error.contains("changed during pagination")));
    }

    #[test]
    fn release_prerequisites_reject_an_attempt_started_during_job_intake() {
        let mut requests = 0;
        let result = check_workflow("foundation.yml", &"a".repeat(40), &mut |route| {
            Ok(if route.contains("/workflows/") {
                requests += 1;
                let mut response = runs("foundation.yml");
                if requests > 1 {
                    response["workflow_runs"][0]["run_attempt"] = json!(3);
                    response["workflow_runs"][0]["status"] = json!("in_progress");
                    response["workflow_runs"][0]["conclusion"] = json!(null);
                }
                response
            } else {
                jobs()
            })
        });
        assert!(result.is_err());
        assert_eq!(requests, 2);
    }

    #[test]
    fn release_prerequisites_partition_every_artifact_subset_and_pair_maintenance() -> Result<()> {
        let revision = "a".repeat(40);
        let lanes = ["maintenance", "core", "ui", "asr", "tts"];
        let mut names: Vec<_> = lanes
            .iter()
            .map(|lane| format!("release-build-{lane}"))
            .collect();
        names.push(format!("bonsai-tools-windows-arm64-{revision}"));
        let inventory = names
            .into_iter()
            .zip(1_u64..)
            .map(|(name, id)| Artifact {
                id,
                name,
                expired: false,
            })
            .collect::<Vec<_>>();
        for mask in 0_u32..64 {
            let available = inventory
                .iter()
                .rev()
                .filter(|item| (mask & (1 << (item.id - 1))) != 0)
                .map(|item| Artifact {
                    id: item.id,
                    name: item.name.clone(),
                    expired: false,
                })
                .collect::<Vec<_>>();
            let plan = build_plan(&available, &revision)?;
            let maintenance = mask & 33 == 33;
            let mut reused = Vec::new();
            let mut missing = Vec::new();
            let mut ids = Vec::new();
            for (index, &lane) in lanes.iter().enumerate() {
                if mask & (1 << index) != 0 && (index != 0 || maintenance) {
                    reused.push(lane);
                    ids.push((index + 1).to_string());
                } else {
                    missing.push(lane);
                }
            }
            assert_eq!(plan.reuse_foundation_builds, mask == 63);
            assert_eq!(plan.foundation_build_ids, ids.join(","));
            assert_eq!(plan.foundation_tools_id, if maintenance { "6" } else { "" });
            assert_eq!(
                plan.fallback_builds
                    .iter()
                    .map(|row| row.lane)
                    .collect::<Vec<_>>(),
                missing
            );
            for (subset, path) in [
                (&reused, &plan.foundation_directory),
                (&missing, &plan.fallback_directory),
            ] {
                let expected = if subset.len() == 1 {
                    format!("release-inputs/release-build-{}", subset[0])
                } else {
                    "release-inputs".into()
                };
                assert_eq!(path, &expected);
            }
        }
        let none = build_plan(&[], &revision)?;
        assert_eq!(
            none.fallback_pattern,
            "release-build-{maintenance,core,ui,asr,tts}"
        );
        assert_eq!(
            serde_json::to_value(none.fallback_builds).map_err(|error| error.to_string())?,
            json!([
                {"lane":"maintenance","check_lane":"tools","executable":"bonsai-tools.exe"},
                {"lane":"core","check_lane":"core","executable":"bonsai-broker.exe"},
                {"lane":"ui","check_lane":"ui","executable":"bonsai-chat.exe"},
                {"lane":"asr","check_lane":"asr","executable":"bonsai-speech-asr.exe"},
                {"lane":"tts","check_lane":"tts","executable":"bonsai-speech-tts.exe"}
            ])
        );
        Ok(())
    }

    #[test]
    fn release_prerequisites_json_admits_only_unambiguous_current_foundation_artifacts()
    -> Result<()> {
        let revision = "a".repeat(40);
        let tools_name = format!("bonsai-tools-windows-arm64-{revision}");
        let mut all_artifacts = vec![
            json!({"id":1,"name":"release-build-maintenance","expired":false}),
            json!({"id":2,"name":"release-build-core","expired":false}),
            json!({"id":3,"name":"release-build-ui","expired":false}),
            json!({"id":4,"name":"release-build-asr","expired":false}),
            json!({"id":5,"name":"release-build-tts","expired":false}),
            json!({"id":6,"name":tools_name,"expired":false}),
        ];
        let run_json = |artifact_payload: Value, rerun: Option<&str>| -> Result<Value> {
            let mut read_artifacts = false;
            let raw = check_workflows_json(&revision, &mut |route| {
                if route == main_push_route("foundation.yml", &revision) {
                    let mut response = runs("foundation.yml");
                    if read_artifacts && rerun == Some("foundation.yml") {
                        response["workflow_runs"][0]["run_attempt"] = json!(3);
                    }
                    return Ok(response);
                }
                if route == main_push_route("source-checks.yml", &revision) {
                    let mut response = runs("source-checks.yml");
                    response["workflow_runs"][0]["id"] = json!(7);
                    if read_artifacts && rerun == Some("source-checks.yml") {
                        response["workflow_runs"][0]["run_attempt"] = json!(3);
                    }
                    return Ok(response);
                }
                if route == "actions/runs/1/attempts/2/jobs?per_page=100&page=1" {
                    return Ok(jobs());
                }
                if route == "actions/runs/7/attempts/2/jobs?per_page=100&page=1" {
                    let mut gate = job(
                        4,
                        "actions-lock",
                        "Verify every workflow lock and upstream repository identity",
                    );
                    gate["run_id"] = json!(7);
                    return Ok(json!({"total_count": 1, "jobs": [gate]}));
                }
                if route == "actions/runs/1/artifacts?per_page=100&page=1" {
                    read_artifacts = true;
                    return Ok(artifact_payload.clone());
                }
                Err(format!("Unexpected route: {route}"))
            })?;
            serde_json::from_str(&raw).map_err(|error| error.to_string())
        };

        let full_inventory = json!({"total_count":6,"artifacts":all_artifacts});
        let full = run_json(full_inventory.clone(), None)?;
        assert_eq!(full["reuse_foundation_builds"], true);
        assert_eq!(full["foundation_run_id"], 1);
        assert_eq!(full["foundation_run_attempt"], 2);
        assert_eq!(full["source_checks_run_id"], 7);
        assert_eq!(full["source_checks_run_attempt"], 2);
        assert_eq!(full["artifacts"].as_array().map(Vec::len), Some(6));
        assert_eq!(full["foundation_build_ids"], "1,2,3,4,5");
        assert_eq!(full["foundation_tools_id"], "6");
        assert_eq!(full["fallback_builds"], json!([]));
        let original = full.to_string();
        require_same_report(&original, &original)?;
        for (field, value) in [
            ("source_checks_run_attempt", json!(3)),
            ("foundation_run_attempt", json!(3)),
            ("foundation_build_ids", json!("1,2,3,9,5")),
            ("foundation_tools_id", json!("7")),
        ] {
            let mut changed = full.clone();
            changed[field] = value;
            assert!(require_same_report(&changed.to_string(), &original).is_err());
        }

        for workflow in WORKFLOWS {
            let result = run_json(full_inventory.clone(), Some(workflow));
            assert!(matches!(result, Err(error) if error.contains(workflow)));
        }

        let mut duplicate_name = all_artifacts.clone();
        duplicate_name.push(json!({"id":7,"name":"release-build-maintenance","expired":false}));
        let result = run_json(json!({"total_count":7,"artifacts":duplicate_name}), None);
        assert!(matches!(result, Err(error) if error.contains("Duplicate available")));

        let mut duplicate_id = all_artifacts.clone();
        duplicate_id[1]["id"] = json!(1);
        let result = run_json(json!({"total_count":6,"artifacts":duplicate_id}), None);
        assert!(
            matches!(result, Err(error) if error.contains("duplicate prerequisite artifact identity"))
        );

        all_artifacts[4]["expired"] = json!(true);
        let expired = run_json(json!({"total_count":6,"artifacts":all_artifacts}), None)?;
        assert_eq!(expired["reuse_foundation_builds"], false);
        assert_eq!(expired["foundation_build_ids"], "1,2,3,4");
        assert_eq!(expired["fallback_pattern"], "release-build-tts");
        assert_eq!(
            expired["fallback_directory"],
            "release-inputs/release-build-tts"
        );

        all_artifacts.pop();
        let missing = run_json(json!({"total_count":5,"artifacts":all_artifacts}), None)?;
        assert_eq!(missing["reuse_foundation_builds"], false);
        assert_eq!(missing["foundation_build_ids"], "2,3,4");
        assert_eq!(missing["foundation_tools_id"], "");
        assert_eq!(
            missing["fallback_pattern"],
            "release-build-{maintenance,tts}"
        );
        Ok(())
    }
}
