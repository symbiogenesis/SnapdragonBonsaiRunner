//! Exact-source prerequisites for production-only release builds.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::ffi::OsString;

use crate::Result;

pub(super) const REPOSITORY: &str = "symbiogenesis/SnapdragonBonsaiRunner";
pub(super) const WORKFLOWS: [&str; 2] = ["foundation.yml", "source-checks.yml"];
const USAGE: &str = "Usage: bonsai-ci release-prerequisites --revision SHA [--foundation-tools]";
const TOOLS_UPLOAD_STEP: &str = "Share the source-bound native Windows ARM64 maintenance CLI";

#[derive(Deserialize)]
struct Repository {
    full_name: String,
}

#[derive(Deserialize)]
pub(super) struct Run {
    pub(super) id: u64,
    run_attempt: u64,
    path: String,
    head_sha: String,
    head_branch: String,
    event: String,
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
struct Job {
    id: u64,
    run_id: u64,
    run_attempt: u64,
    head_sha: String,
    name: String,
    status: String,
    conclusion: Option<String>,
    steps: Vec<Step>,
}

#[derive(Deserialize)]
struct Jobs {
    total_count: usize,
    jobs: Vec<Job>,
}

#[derive(Deserialize)]
struct ArtifactRun {
    id: u64,
    head_sha: String,
    head_branch: String,
}

#[derive(Deserialize)]
struct Artifact {
    id: u64,
    name: String,
    size_in_bytes: u64,
    expired: bool,
    digest: Option<String>,
    workflow_run: Option<ArtifactRun>,
}

#[derive(Deserialize)]
struct Artifacts {
    total_count: usize,
    artifacts: Vec<Artifact>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct FoundationTools {
    run_id: u64,
    artifact_id: u64,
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

fn named_job<'a>(jobs: &'a [Job], name: &str) -> Result<&'a Job> {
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

fn require_job(jobs: &[Job], name: &str, required_step: &str) -> Result<()> {
    require_job_step(named_job(jobs, name)?, required_step)
}

fn foundation_tools(
    run: &Run,
    jobs: &[Job],
    fetch: &mut impl FnMut(&str) -> Result<Value>,
) -> Result<Option<FoundationTools>> {
    let producer = named_job(jobs, "tools-package")?;
    if producer.conclusion.as_deref() == Some("skipped") {
        return Ok(None);
    }
    require_job_step(producer, TOOLS_UPLOAD_STEP)?;
    let name = format!("bonsai-tools-windows-arm64-{}", run.head_sha);
    let route = format!("actions/runs/{}/artifacts?name={name}&per_page=2", run.id);
    let response: Artifacts =
        serde_json::from_value(fetch(&route)?).map_err(|error| error.to_string())?;
    let artifact = match (response.total_count, response.artifacts.as_slice()) {
        (0, []) => return Ok(None),
        (1, [artifact]) => artifact,
        _ => return Err("Incomplete or duplicate Foundation tools artifact inventory.".into()),
    };
    if artifact.id == 0
        || artifact.name != name
        || artifact.workflow_run.as_ref().is_some_and(|identity| {
            identity.id != run.id
                || identity.head_sha != run.head_sha
                || identity.head_branch != "main"
        })
    {
        return Err("Foundation tools artifact identity differs from the verified run.".into());
    }
    if artifact.expired {
        return Ok(None);
    }
    if artifact.size_in_bytes == 0
        || !artifact
            .digest
            .as_deref()
            .and_then(|digest| digest.strip_prefix("sha256:"))
            .is_some_and(|digest| crate::impact::workspace::is_lower_hex(digest, 64))
    {
        return Err("Foundation tools artifact size or digest is invalid.".into());
    }
    Ok(Some(FoundationTools {
        run_id: run.id,
        artifact_id: artifact.id,
    }))
}

pub(super) fn main_push_route(workflow: &str, revision: &str) -> String {
    format!(
        "actions/workflows/{workflow}/runs?branch=main&event=push&head_sha={revision}&per_page=1"
    )
}

pub(super) fn check_workflow(
    workflow: &str,
    revision: &str,
    fetch: &mut impl FnMut(&str) -> Result<Value>,
) -> Result<String> {
    check_workflow_with_tools(workflow, revision, false, fetch).map(|(summary, _)| summary)
}

fn check_workflow_with_tools(
    workflow: &str,
    revision: &str,
    select_foundation_tools: bool,
    fetch: &mut impl FnMut(&str) -> Result<Value>,
) -> Result<(String, Option<FoundationTools>)> {
    let runs_route = main_push_route(workflow, revision);
    let run = latest_run(fetch(&runs_route)?, workflow, revision)?;
    let mut jobs = Vec::new();
    let mut identities = BTreeSet::new();
    for page in 1..=10 {
        let route = format!(
            "actions/runs/{}/attempts/{}/jobs?per_page=100&page={page}",
            run.id, run.run_attempt
        );
        let response: Jobs =
            serde_json::from_value(fetch(&route)?).map_err(|error| error.to_string())?;
        if response.jobs.is_empty() || response.total_count > 1000 {
            return Err("Incomplete or oversized prerequisite job inventory.".into());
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
            let tools = if select_foundation_tools {
                foundation_tools(&run, &jobs, fetch)?
            } else {
                None
            };
            // A rerun can start while its previous attempt's jobs or artifacts
            // are read. Recheck the newest attempt before accepting them.
            let current = latest_run(fetch(&runs_route)?, workflow, revision)?;
            if current.id != run.id || current.run_attempt != run.run_attempt {
                return Err("Prerequisite attempt changed during validation; Release must be started after checks settle.".into());
            }
            return Ok((run.summary(workflow), tools));
        }
        if jobs.len() > response.total_count {
            return Err("Inconsistent prerequisite job pagination.".into());
        }
    }
    Err("Prerequisite job inventory exceeds supported pagination.".into())
}

pub(super) fn run(arguments: &[OsString]) -> Result<String> {
    let mut cursor = super::ArgCursor::new(arguments, USAGE);
    cursor.skip_command()?;
    let revision = cursor.expect_value("--revision")?;
    let select_foundation_tools = match cursor.next_flag()? {
        None => false,
        Some("--foundation-tools") => true,
        Some(_) => return Err(USAGE.into()),
    };
    cursor.finish()?;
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
    check_workflows_with_api(revision, &token, select_foundation_tools)
}

#[cfg(feature = "github-api")]
fn check_workflows_with_api(
    revision: &str,
    token: &str,
    select_foundation_tools: bool,
) -> Result<String> {
    let agent = super::github_agent();
    check_workflows(revision, select_foundation_tools, &mut |route| {
        fetch(&agent, token, route)
    })
}

#[cfg(not(feature = "github-api"))]
fn check_workflows_with_api(
    revision: &str,
    token: &str,
    select_foundation_tools: bool,
) -> Result<String> {
    let _ = token;
    check_workflows(revision, select_foundation_tools, &mut |_| {
        Err("GitHub API support is disabled in this check-only configuration.".into())
    })
}

fn check_workflows(
    revision: &str,
    select_foundation_tools: bool,
    fetch: &mut impl FnMut(&str) -> Result<Value>,
) -> Result<String> {
    let [foundation, source] = WORKFLOWS;
    let (foundation, tools) =
        check_workflow_with_tools(foundation, revision, select_foundation_tools, fetch)?;
    let source = check_workflow(source, revision, fetch)?;
    let summary = format!("{foundation}\n{source}");
    Ok(if select_foundation_tools {
        json!({"summary": summary, "foundationTools": tools}).to_string()
    } else {
        summary
    })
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

    fn tools_jobs() -> Value {
        let mut response = jobs();
        if let Some(entries) = response["jobs"].as_array_mut() {
            entries.push(job(3, "tools-package", TOOLS_UPLOAD_STEP));
            response["total_count"] = json!(entries.len());
        }
        response
    }

    fn tools_artifacts() -> Value {
        json!({"total_count": 1, "artifacts": [{
            "id": 42, "name": format!("bonsai-tools-windows-arm64-{}", "a".repeat(40)),
            "size_in_bytes": 32000, "expired": false, "digest": format!("sha256:{}", "b".repeat(64)),
            "workflow_run": {"id": 1, "head_branch": "main", "head_sha": "a".repeat(40)}
        }]})
    }

    #[test]
    fn release_prerequisites_select_only_an_exact_foundation_tools_artifact() -> Result<()> {
        let revision = "a".repeat(40);
        let mut requests = Vec::new();
        let output = check_workflows(&revision, true, &mut |route| {
            requests.push(route.to_owned());
            Ok(if route.contains("/workflows/") {
                if route.contains("foundation.yml") {
                    runs("foundation.yml")
                } else {
                    let mut response = runs("source-checks.yml");
                    response["workflow_runs"][0]["id"] = json!(7);
                    response
                }
            } else if route.contains("/artifacts?") {
                tools_artifacts()
            } else if route.contains("/runs/7/") {
                let mut gate = job(
                    4,
                    "actions-lock",
                    "Verify every workflow lock and upstream repository identity",
                );
                gate["run_id"] = json!(7);
                json!({"total_count": 1, "jobs": [gate]})
            } else {
                tools_jobs()
            })
        })?;
        let result: Value = serde_json::from_str(&output).map_err(|error| error.to_string())?;
        assert_eq!(
            result["foundationTools"],
            json!({"runId": 1, "artifactId": 42})
        );
        assert!(result["summary"].as_str().is_some_and(|summary| {
            summary.contains("foundation.yml") && summary.contains("source-checks.yml")
        }));
        assert_eq!(
            requests[2],
            format!(
                "actions/runs/1/artifacts?name=bonsai-tools-windows-arm64-{revision}&per_page=2"
            )
        );
        assert_eq!(requests[0], requests[3]);
        Ok(())
    }

    #[test]
    fn release_prerequisites_allow_only_trusted_foundation_tools_absence() -> Result<()> {
        let revision = "a".repeat(40);
        let run = latest_run(runs("foundation.yml"), "foundation.yml", &revision)?;
        let parse_jobs =
            |response| serde_json::from_value::<Jobs>(response).map_err(|error| error.to_string());
        let jobs = parse_jobs(tools_jobs())?.jobs;
        let mut expired = tools_artifacts();
        expired["artifacts"][0]["expired"] = json!(true);
        for response in [json!({"total_count": 0, "artifacts": []}), expired] {
            assert!(foundation_tools(&run, &jobs, &mut |_| Ok(response.clone()))?.is_none());
        }
        let mut skipped = tools_jobs();
        skipped["jobs"][2]["conclusion"] = json!("skipped");
        let skipped = parse_jobs(skipped)?.jobs;
        assert!(
            foundation_tools(&run, &skipped, &mut |_| Err("unexpected lookup".into()))?.is_none()
        );
        let mut absent_upload = tools_jobs();
        absent_upload["jobs"][2]["steps"] = json!([]);
        let absent_upload = parse_jobs(absent_upload)?.jobs;
        assert!(foundation_tools(&run, &absent_upload, &mut |_| Ok(tools_artifacts())).is_err());
        assert!(foundation_tools(&run, &jobs, &mut |_| Err("API unavailable".into())).is_err());
        let mut inconsistent = tools_artifacts();
        inconsistent["total_count"] = json!(2);
        assert!(foundation_tools(&run, &jobs, &mut |_| Ok(inconsistent.clone())).is_err());
        for (field, value) in [
            ("name", json!("another-artifact")),
            ("id", json!(0)),
            ("digest", json!(null)),
            ("expired", json!("true")),
            (
                "workflow_run",
                json!({"id": 7, "head_branch": "main", "head_sha": revision}),
            ),
        ] {
            let mut response = tools_artifacts();
            response["artifacts"][0][field] = value;
            assert!(foundation_tools(&run, &jobs, &mut |_| Ok(response.clone())).is_err());
        }
        Ok(())
    }

    #[test]
    fn release_prerequisites_reject_stale_wrong_and_unsuccessful_runs() -> Result<()> {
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
        let older_success = response["workflow_runs"][0].clone();
        response["workflow_runs"][0]["conclusion"] = json!("failure");
        response["workflow_runs"]
            .as_array_mut()
            .ok_or("fixture runs")?
            .push(older_success);
        assert!(latest_run(response, "foundation.yml", &"a".repeat(40)).is_err());
        assert!(
            latest_run(
                json!({"total_count":0,"workflow_runs":[]}),
                "foundation.yml",
                &"a".repeat(40)
            )
            .is_err()
        );
        Ok(())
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
}
