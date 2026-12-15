//! Owner-requested read-only inventory of hosted source checks. Never promotes a gate.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::{Value, json};

use super::candidate_attestation::require_fresh_audit;
use super::coordinated_release::{PRISM, committed_prism_revision, github_read};
use super::release_prerequisites::{Job, Jobs, REPOSITORY, Run, Runs, read_job_pages, require_job};
use crate::Result;

#[path = "source_readiness/artifacts.rs"]
mod artifacts;
#[path = "source_readiness/receipts.rs"]
mod receipts;

pub(super) const USAGE: &str = "bonsai-ci source-readiness --root PATH --revision SHA [--source-checks ID/ATTEMPT] [--foundation ID/ATTEMPT [--foundation-archives DIRECTORY]] [--prism-foundation ID/ATTEMPT [--prism-foundation-archives DIRECTORY]] [--receipt-reviews DIRECTORY]";
const FOUNDATION_ARCHIVES: &str = "--foundation-archives";
const PRISM_FOUNDATION_ARCHIVES: &str = "--prism-foundation-archives";
const RECEIPT_REVIEWS: &str = "--receipt-reviews";

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Scope {
    Source,
    Foundation,
    Prism,
}

impl Scope {
    fn flag(self) -> &'static str {
        match self {
            Self::Source => "--source-checks",
            Self::Foundation => "--foundation",
            Self::Prism => "--prism-foundation",
        }
    }

    fn workflow(self) -> &'static str {
        match self {
            Self::Source => "source-checks.yml",
            Self::Foundation | Self::Prism => "foundation.yml",
        }
    }

    fn repository(self) -> &'static str {
        if self == Self::Prism {
            PRISM
        } else {
            REPOSITORY
        }
    }
}

const SCOPES: [Scope; 3] = [Scope::Source, Scope::Foundation, Scope::Prism];

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "camelCase")]
struct Attempt {
    run_id: u64,
    run_attempt: u64,
}

#[derive(Default)]
struct Selections<'a> {
    attempts: BTreeMap<Scope, Attempt>,
    foundation_archives: Option<&'a Path>,
    prism_foundation_archives: Option<&'a Path>,
    receipt_reviews: Option<&'a Path>,
}

fn selections<'a>(cursor: &mut super::ArgCursor<'a>) -> Result<Selections<'a>> {
    let mut selected = Selections::default();
    while let Some(flag) = cursor.next_flag()? {
        if flag == FOUNDATION_ARCHIVES {
            let directory = Path::new(cursor.next_os()?);
            if directory.as_os_str().is_empty() || selected.foundation_archives.is_some() {
                return Err(USAGE.into());
            }
            selected.foundation_archives = Some(directory);
            continue;
        }
        if flag == PRISM_FOUNDATION_ARCHIVES {
            let directory = Path::new(cursor.next_os()?);
            if directory.as_os_str().is_empty() || selected.prism_foundation_archives.is_some() {
                return Err(USAGE.into());
            }
            selected.prism_foundation_archives = Some(directory);
            continue;
        }
        if flag == RECEIPT_REVIEWS {
            let directory = Path::new(cursor.next_os()?);
            if directory.as_os_str().is_empty() || selected.receipt_reviews.is_some() {
                return Err(USAGE.into());
            }
            selected.receipt_reviews = Some(directory);
            continue;
        }
        let scope = SCOPES.into_iter().find(|s| s.flag() == flag).ok_or(USAGE)?;
        let (id, attempt) = cursor.next_str()?.split_once('/').ok_or(USAGE)?;
        let positive = |s: &str| {
            s.parse::<u64>()
                .ok()
                .filter(|v| *v > 0 && v.to_string() == s)
                .ok_or(USAGE)
        };
        let value = Attempt {
            run_id: positive(id)?,
            run_attempt: positive(attempt)?,
        };
        if selected.attempts.insert(scope, value).is_some() {
            return Err(USAGE.into());
        }
    }
    if selected.foundation_archives.is_some() && !selected.attempts.contains_key(&Scope::Foundation)
    {
        return Err(USAGE.into());
    }
    if selected.prism_foundation_archives.is_some()
        && !selected.attempts.contains_key(&Scope::Prism)
    {
        return Err(USAGE.into());
    }
    Ok(selected)
}

#[derive(Clone, Debug, serde::Deserialize)]
pub(super) struct PrismBundleFile {
    #[serde(alias = "Name")]
    pub(super) name: String,
    #[serde(alias = "Bytes")]
    pub(super) bytes: u64,
    #[serde(alias = "Sha256")]
    pub(super) sha256: String,
}

#[derive(Clone, Debug, serde::Deserialize)]
pub(super) struct PrismAssetPin {
    pub(super) filename: String,
    pub(super) bytes: u64,
    pub(super) sha256: String,
}

#[derive(Clone, Debug, serde::Deserialize)]
pub(super) struct PrismRuntimePin {
    pub(super) version: String,
    pub(super) commit: String,
    pub(super) asset: PrismAssetPin,
    #[serde(default)]
    pub(super) files: Vec<PrismBundleFile>,
}

fn read_committed_blob(root: &Path, revision: &str, path: &str) -> Result<Option<Vec<u8>>> {
    let object = format!("{revision}:{path}");
    let output = std::process::Command::new("git")
        .current_dir(root)
        .args(["--no-replace-objects", "cat-file", "blob", &object])
        .output()
        .map_err(|error| format!("Failed to invoke git for {object}: {error}"))?;
    if output.status.success() {
        return Ok(Some(output.stdout));
    }
    Ok(None)
}

fn committed_prism_pin(
    root: &Path,
    revision: &str,
    expected_commit: &str,
) -> Result<PrismRuntimePin> {
    const MAX_PIN_BYTES: usize = 128 * 1024;
    let bytes = read_committed_blob(root, revision, "config/prism-inference.lock.json")?
        .ok_or("Missing committed config/prism-inference.lock.json.")?;
    if bytes.is_empty() || bytes.len() > MAX_PIN_BYTES {
        return Err("Committed Prism runtime lock is empty or oversized.".into());
    }
    let pin: PrismRuntimePin = serde_json::from_slice(&bytes).map_err(|error| error.to_string())?;
    if pin.commit != expected_commit {
        return Err("Committed Prism runtime lock commit mismatch.".into());
    }
    Ok(pin)
}

// This is the complete-check inventory. A narrower push can be entirely valid
// for publication and still leave gaps here. Never infer selection from success.
type Inventory = BTreeMap<String, &'static [&'static str]>;

fn inventory(scope: Scope, push: bool) -> Inventory {
    let mut expected = Inventory::new();
    let mut add = |name: &str, steps: &'static [&'static str]| {
        expected.insert(name.to_owned(), steps);
    };
    match scope {
        Scope::Source => {
            add(
                "actions-lock",
                &[
                    "Check offline source, language, and workflow guards in parallel",
                    "Verify every workflow lock and upstream repository identity",
                ],
            );
            add(
                "portable",
                &[
                    "Check workspace Rust formatting",
                    "Compile portable Linux and x86_64 Windows cross-check targets",
                    "Run selected model-free routing and policy regressions",
                ],
            );
            add(
                "markdown",
                &["Check Markdown lint and formatting contracts"],
            );
            add(
                "audit",
                &[
                    "Install the verified RustSec ARM64 release",
                    "Check the complete workspace lockfile against fresh advisories",
                    "Check the independent SDK reader lockfile against fresh advisories",
                    "Check the independent ZwZ2 tokenizer lockfile against fresh advisories",
                    "Select the source commit of the distributed Prism bundle",
                    "Check out the exact Prism source lockfile",
                    "Check the distributed Prism lockfile against fresh advisories",
                ],
            );
        }
        Scope::Foundation => {
            add(
                "changes",
                &[
                    "Select affected crates and app groups",
                    "Share this run's source-bound CI gate executable",
                ],
            );
            add(
                "Foundation orchestration regressions",
                &[
                    "Check CI orchestration fixtures",
                    "Check CI selection and gate regressions",
                ],
            );
            // These matrix jobs invoke an unnamed composite action. Its inner
            // case receipts remain a separate requirement on every cache hit.
            for name in [
                "broker / core",
                "broker / ui",
                "broker / ui / build",
                "speech / asr / Foundation",
                "speech / tts",
            ] {
                add(name, &[]);
            }
            if push {
                add(
                    "speech / asr / Native",
                    &[
                        "Stage release ASR executable on main push when affected",
                        "Upload release ASR artifact on main push",
                    ],
                );
            }
            add("maintenance", &["Check the affected maintenance crates"]);
            add(
                "tools-package",
                &[
                    "Build the affected maintenance CLI package",
                    "Stage the source-bound maintenance CLI and revision receipt",
                    "Share the source-bound native Windows ARM64 maintenance CLI",
                ],
            );
            add(
                "checked-tools",
                &["Check the affected maintenance CLI package"],
            );
            add(
                "tools-references",
                &[
                    "Use the current run's source-bound maintenance CLI",
                    "Check independent numerical references and static PE closure without models",
                ],
            );
            add(
                "Native integration",
                &[
                    "Use the source-bound maintenance CLI",
                    "Hexagon packed-layout and bounded inventory controls without devices",
                    "Released GGUF command integration",
                    "Retain independent GGUF fixture evidence",
                    "CPU admission diagnostics without model launch",
                ],
            );
            add(
                "release-integration",
                &[
                    "Use the source-bound maintenance CLI",
                    "Release PowerShell syntax checks",
                    "Verify Qwen reference ARM64 runtime and planned server switches",
                ],
            );
            add(
                "foundation",
                &[
                    "Download the CI executable built by the planner job",
                    "Require every selected Foundation test group",
                ],
            );
        }
        Scope::Prism => {
            add(
                "changes",
                &[
                    "Verify Foundation scheduling and native build contracts",
                    "Select affected crates and validation groups",
                ],
            );
            // Reconcile the published workspace's CI matrix, including its
            // portability jobs. No host here supplies a device verdict.
            for target in ["aarch64-pc-windows-msvc", "x86_64-pc-windows-msvc"] {
                for shard in 0..4 {
                    add(
                        &format!("windows / {target} / correctness-{shard}"),
                        &["Run this shard's complete Cargo correctness targets"],
                    );
                }
                add(
                    &format!("windows / {target} / checks"),
                    &["Check affected Rust formatting, Clippy and documentation"],
                );
                add(
                    &format!("windows / {target} / scalar"),
                    &["Check feature variants and scalar fallback"],
                );
                add(
                    &format!("windows / {target} / parallel-rows"),
                    &["Check the row-parallel feature and native kernels"],
                );
                add(
                    &format!("windows / {target} / build"),
                    &["Build selected default-feature executables"],
                );
            }
            for target in [
                "aarch64-pc-windows-msvc",
                "x86_64-pc-windows-msvc",
                "aarch64-unknown-linux-gnu",
            ] {
                add(
                    &format!("package / {target}"),
                    &["Verify normalized packages and an external library consumer"],
                );
            }
            add(
                "mutations",
                &["Verify immutable reference fixtures and kill the bounded mutation catalog"],
            );
            add(
                "rust-regression",
                &["Require every selected runtime regression"],
            );
            add(
                "codec-native",
                &["Check the probe and consume every preserved synthetic native codec input"],
            );
            add(
                "Native ARM64 cross-target lint / Linux host",
                &["Type-check the native Windows ARM64 boundary without linking or execution"],
            );
            add("foundation", &["Require every selected validation group"]);
        }
    }
    expected
}

fn optional_job(scope: Scope, name: &str) -> bool {
    scope == Scope::Foundation
        && (matches!(
            name,
            "Bonsai 2.5 model acceptance package"
                | "Bonsai 2.5 owner lifecycle"
                | "DaisyRose qualification tools"
                | "Build timings /  / "
        ) || ["asr", "tts", "core", "ui", "tools"]
            .iter()
            .any(|lane| name == format!("Build timings / {lane} / off")))
}

#[derive(Default, Serialize)]
#[serde(rename_all = "camelCase")]
struct Coverage {
    passed: Vec<String>,
    allowed_skips: Vec<String>,
    missing_jobs: Vec<String>,
    failures: Vec<String>,
    audit_completed_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    artifact_metadata: Option<artifacts::Metadata>,
}

impl Coverage {
    fn complete(&self) -> bool {
        self.failures.is_empty()
            && self.missing_jobs.is_empty()
            && self
                .artifact_metadata
                .as_ref()
                .is_none_or(artifacts::Metadata::complete)
    }
}

fn reconcile(scope: Scope, push: bool, jobs: &[Job]) -> Coverage {
    let mut remaining = inventory(scope, push);
    let mut seen = BTreeSet::new();
    let mut report = Coverage::default();
    for job in jobs {
        let name = &job.name;
        if !seen.insert(name) {
            report.passed.retain(|passed| passed != name);
            report.allowed_skips.retain(|skipped| skipped != name);
            report.failures.push(format!("Duplicate job {name}."));
        } else if let Some(steps) = remaining.remove(name) {
            if job.conclusion.as_deref() != Some("success") {
                report
                    .failures
                    .push(format!("Required job {name} was skipped."));
                continue;
            }
            let before = report.failures.len();
            for step in steps {
                if let Err(error) = require_job(jobs, name, step) {
                    report.failures.push(error);
                }
            }
            if name == "audit" {
                report.audit_completed_at.clone_from(&job.completed_at);
                if job
                    .completed_at
                    .as_deref()
                    .and_then(super::candidate_attestation::audit_time_seconds)
                    .is_none()
                {
                    report
                        .failures
                        .push("Missing or invalid audit completion time.".into());
                }
            }
            if report.failures.len() == before {
                report.passed.push(name.clone());
            }
        } else if optional_job(scope, name) && job.conclusion.as_deref() == Some("skipped") {
            report.allowed_skips.push(name.clone());
        } else {
            report
                .failures
                .push(format!("Unexpected job or mode {name}."));
        }
    }
    report.missing_jobs.extend(remaining.into_keys());
    report
}

struct Inspection {
    event: String,
    jobs: Option<Coverage>,
}

impl Inspection {
    fn write_to(self, entry: &mut Value, checked_at: u64) {
        entry["event"] = json!(self.event);
        let Some(mut report) = self.jobs else {
            return;
        };
        if report.passed.iter().any(|name| name == "audit") {
            let fresh = report
                .audit_completed_at
                .as_deref()
                .ok_or_else(|| "Missing audit completion time.".to_owned())
                .and_then(|time| require_fresh_audit(time, checked_at));
            if let Err(error) = fresh {
                report.passed.retain(|name| name != "audit");
                report.failures.push(error);
            }
        }
        entry["status"] = json!(if report.complete() {
            "covered"
        } else {
            "incomplete"
        });
        entry["jobs"] = json!(report);
    }
}

fn inspect(
    scope: Scope,
    revision: &str,
    attempt: Attempt,
    mut fetch_run: impl FnMut(&str) -> Result<Run>,
    mut fetch_latest: impl FnMut(&str) -> Result<Runs>,
    fetch_page: impl FnMut(&str) -> Result<Jobs>,
    check_artifacts: impl FnOnce(&Run, &[Job], &mut Coverage) -> Result<()>,
) -> Result<Inspection> {
    let route = format!("actions/runs/{}", attempt.run_id);
    let mut read = || -> Result<Run> {
        let run = fetch_run(&route)?;
        if run.id != attempt.run_id
            || run.run_attempt != attempt.run_attempt
            || !matches!(run.event.as_str(), "workflow_dispatch" | "push")
        {
            return Err("Workflow run, attempt or event differs from the selection.".into());
        }
        run.verify_identity(scope.repository(), scope.workflow(), revision, &run.event)?;
        // Push and manual runs have independent coverage contracts. As in
        // release admission, ask for the newest run without filtering by success.
        let latest_route = format!(
            "actions/workflows/{}/runs?branch=main&event={}&head_sha={revision}&per_page=1",
            scope.workflow(),
            run.event
        );
        let runs = fetch_latest(&latest_route)?;
        let [latest] = runs.workflow_runs.as_slice() else {
            return Err("Missing or ambiguous latest workflow run.".into());
        };
        latest.verify_identity(scope.repository(), scope.workflow(), revision, &run.event)?;
        if runs.total_count == 0
            || latest.id != run.id
            || latest.run_attempt != run.run_attempt
            || latest.succeeded()? != run.succeeded()?
        {
            return Err(
                "Selection differs from the latest exact-source run for this event.".into(),
            );
        }
        Ok(run)
    };
    let run = read()?;
    if !run.succeeded()? {
        return Ok(Inspection {
            event: run.event,
            jobs: None,
        });
    }
    let jobs = read_job_pages(&run, revision, fetch_page)?;
    let mut report = reconcile(scope, run.event == "push", &jobs);
    if matches!(scope, Scope::Foundation | Scope::Prism) {
        check_artifacts(&run, &jobs, &mut report)?;
    }
    let after = read()?;
    if after.event != run.event || !after.succeeded()? {
        return Err("Workflow changed during job intake.".into());
    }
    Ok(Inspection {
        jobs: Some(report),
        event: run.event,
    })
}

pub(super) fn run(arguments: &[OsString]) -> Result<String> {
    let mut cursor = super::ArgCursor::new(arguments, USAGE);
    cursor.skip_command()?;
    let root = cursor.expect_path("--root")?;
    let revision = cursor.expect_hex("--revision", 40)?;
    let selected = selections(&mut cursor)?;
    let prism = committed_prism_revision(root, revision)?;
    let prism_pin = committed_prism_pin(root, revision, &prism)?;
    let mut missing_inputs = Vec::new();
    if selected.attempts.contains_key(&Scope::Foundation) && selected.foundation_archives.is_none()
    {
        missing_inputs.push(FOUNDATION_ARCHIVES);
    }
    if selected.attempts.contains_key(&Scope::Prism) && selected.prism_foundation_archives.is_none()
    {
        missing_inputs.push(PRISM_FOUNDATION_ARCHIVES);
    }
    let mut inspections = Vec::new();
    for scope in SCOPES {
        let repo = scope.repository();
        let sha = if scope == Scope::Prism {
            &prism
        } else {
            revision
        };
        let attempt = selected.attempts.get(&scope).copied();
        let entry = json!({
            "repository": repo,
            "workflow": scope.workflow(),
            "revision": sha,
            "selection": attempt,
            "status": "pending"
        });
        let inspection = attempt.map(|attempt| {
            inspect(
                scope,
                sha,
                attempt,
                |route| github_read(root, repo, route),
                |route| github_read(root, repo, route),
                |route| github_read(root, repo, route),
                |run, jobs, report| match scope {
                    Scope::Foundation => artifacts::check(
                        run,
                        sha,
                        jobs,
                        report,
                        selected.foundation_archives,
                        |route| github_read(root, repo, route),
                    ),
                    Scope::Prism => artifacts::check_prism(
                        run,
                        sha,
                        Some(&prism_pin),
                        jobs,
                        report,
                        selected.prism_foundation_archives,
                        |route| github_read(root, repo, route),
                    ),
                    Scope::Source => Ok(()),
                },
            )
        });
        inspections.push((scope, entry, inspection));
    }
    // Charge all selected reads against the same audit freshness window.
    let checked_at = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| error.to_string())?
        .as_secs();
    let mut workflows = Vec::new();
    for (scope, mut entry, inspection) in inspections {
        match inspection {
            Some(Ok(report)) => report.write_to(&mut entry, checked_at),
            Some(Err(error)) => {
                entry["status"] = json!("rejected");
                entry["error"] = json!(error);
            }
            None => missing_inputs.push(scope.flag()),
        }
        workflows.push(entry);
    }
    let receipt_reviews = selected
        .receipt_reviews
        .map(|directory| receipts::ingest_receipt_reviews(directory, revision, &prism));
    let pending_items = [
        "C1 compiler, artifact contents, cache and timing evidence",
        "L1 case and independent reference receipts",
        "R2 package, case and backend receipts",
    ];
    let readiness_summary = receipts::build_readiness_summary(
        &workflows,
        &missing_inputs,
        receipt_reviews.as_ref(),
        &pending_items,
    );
    let mut report = json!({
        "schemaVersion": 1,
        "scope": "hosted-job-coverage",
        "checkedAtUnixSeconds": checked_at,
        "workflows": workflows,
        "missingInputs": missing_inputs,
        "ownerDecisions": readiness_summary.owner_decisions,
        "pending": pending_items,
        "readinessSummary": readiness_summary
    });
    if let Some(reviews) = receipt_reviews {
        report["receiptReviews"] = json!(reviews);
    }
    serde_json::to_string_pretty(&report).map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) const REVISION: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const SELECTION: Attempt = Attempt {
        run_id: 13,
        run_attempt: 2,
    };

    pub(super) fn workflow(scope: Scope) -> Value {
        json!({"id":13, "run_attempt":2, "head_sha":REVISION, "head_branch":"main",
            "path":format!(".github/workflows/{}",scope.workflow()),
            "repository":{"full_name":scope.repository()}, "head_repository":{"full_name":scope.repository()},
            "event":"workflow_dispatch","status":"completed","conclusion":"success"})
    }

    pub(super) fn job(id: usize, name: &str, steps: &[&str]) -> Value {
        let steps: Vec<_> = steps
            .iter()
            .map(|step| json!({"name":step,"status":"completed","conclusion":"success"}))
            .collect();
        json!({"id":id,"run_id":13,"run_attempt":2,"head_sha":REVISION,"status":"completed",
            "conclusion":"success","name":name,"steps":steps,"completed_at":"2026-12-12T00:00:00Z"})
    }

    fn full(scope: Scope) -> Vec<Value> {
        inventory(scope, false)
            .into_iter()
            .enumerate()
            .map(|(i, (name, steps))| job(i + 1, &name, steps))
            .collect()
    }

    #[test]
    fn runner_coverage_matches_the_reviewed_workflow_jobs_and_steps() -> Result<()> {
        // Exercise the real workflow definitions independently of full(), which
        // deliberately constructs synthetic GitHub replies from the inventory.
        #[derive(serde::Deserialize)]
        struct Definition {
            jobs: BTreeMap<String, DefinitionJob>,
        }
        #[derive(serde::Deserialize)]
        struct DefinitionJob {
            name: Option<String>,
            steps: Vec<DefinitionStep>,
        }
        #[derive(serde::Deserialize)]
        struct DefinitionStep {
            name: Option<String>,
            uses: Option<String>,
        }
        for (scope, raw) in [
            (
                Scope::Source,
                include_str!("../../../.github/workflows/source-checks.yml"),
            ),
            (
                Scope::Foundation,
                include_str!("../../../.github/workflows/foundation.yml"),
            ),
        ] {
            let workflow: Definition =
                super::super::workflow_contracts::parse_yaml(raw, scope.workflow())?;
            for push in [false, true] {
                let mut required = inventory(scope, push);
                for (id, job) in &workflow.jobs {
                    let template = job.name.as_deref().unwrap_or(id);
                    let names = match id.as_str() {
                        "broker" => [("core", ""), ("ui", ""), ("ui", " / build")]
                            .map(|(lane, suffix)| {
                                template.replace("${{ matrix.lane }}", lane).replace(
                                    "${{ matrix.mode == 'build' && ' / build' || '' }}",
                                    suffix,
                                )
                            })
                            .to_vec(),
                        "speech" => ["Foundation", "Native"]
                            .into_iter()
                            .take(if push { 2 } else { 1 })
                            .map(|profile| template.replace("${{ matrix.profile }}", profile))
                            .collect(),
                        "build-timings" => vec![
                            template
                                .replace("${{ inputs.timing_lane }}", if push { "" } else { "asr" })
                                .replace(
                                    "${{ inputs.build_timings }}",
                                    if push { "" } else { "off" },
                                ),
                        ],
                        _ => vec![template.to_owned()],
                    };
                    for name in names {
                        if optional_job(scope, &name) {
                            continue;
                        }
                        let steps = required
                            .remove(&name)
                            .ok_or_else(|| format!("Unreviewed job {name}."))?;
                        if steps.is_empty() {
                            assert_eq!(
                                job.steps
                                    .iter()
                                    .filter(|step| step.uses.as_deref()
                                        == Some("$/.github/actions/check-rust"))
                                    .count(),
                                1,
                                "{name}"
                            );
                        }
                        for step in steps {
                            assert_eq!(
                                job.steps
                                    .iter()
                                    .filter(|s| s.name.as_deref() == Some(*step))
                                    .count(),
                                1,
                                "{name} / {step}"
                            );
                        }
                    }
                }
                assert!(required.is_empty(), "{required:?}");
            }
        }
        Ok(())
    }

    fn newest(run: &Value) -> Value {
        json!({"total_count":3,"workflow_runs":[run]})
    }

    fn inspect_with_latest(
        scope: Scope,
        run: &Value,
        jobs: &[Value],
        mut latest: impl FnMut() -> Value,
    ) -> Result<Inspection> {
        inspect(
            scope,
            REVISION,
            SELECTION,
            |route| {
                assert_eq!(route, "actions/runs/13");
                serde_json::from_value(run.clone()).map_err(|error| error.to_string())
            },
            |route| {
                let event = run["event"].as_str().ok_or("Missing event.")?;
                assert_eq!(
                    route,
                    format!(
                        "actions/workflows/{}/runs?branch=main&event={event}&head_sha={REVISION}&per_page=1",
                        scope.workflow()
                    )
                );
                serde_json::from_value(latest()).map_err(|error| error.to_string())
            },
            |route| {
                assert_eq!(route, "actions/runs/13/attempts/2/jobs?per_page=100&page=1");
                serde_json::from_value(json!({"total_count":jobs.len(), "jobs":jobs}))
                    .map_err(|error| error.to_string())
            },
            |run, jobs, report| match scope {
                Scope::Foundation => artifacts::check(run, REVISION, jobs, report, None, |_| {
                    Ok(json!({"total_count":0, "artifacts":[]}))
                }),
                Scope::Prism => {
                    artifacts::check_prism(run, REVISION, None, jobs, report, None, |_| {
                        Ok(json!({"total_count":0, "artifacts":[]}))
                    })
                }
                Scope::Source => Ok(()),
            },
        )
    }

    fn review(scope: Scope, run: &Value, jobs: &[Value]) -> Result<Coverage> {
        inspect_with_latest(scope, run, jobs, || newest(run))?
            .jobs
            .ok_or_else(|| "Unexpected pending run.".into())
    }

    #[test]
    fn complete_manual_jobs_and_separate_push_asr_build() -> Result<()> {
        for (scope, count) in [
            (Scope::Source, 4),
            (Scope::Foundation, 14),
            (Scope::Prism, 25),
        ] {
            let mut jobs = full(scope);
            let mut run = workflow(scope);
            if scope == Scope::Foundation {
                let mut skipped = job(50, "Bonsai 2.5 model acceptance package", &[]);
                skipped["conclusion"] = json!("skipped");
                jobs.push(skipped);
            }
            let report = review(scope, &run, &jobs)?;
            assert_eq!(report.passed.len(), count);
            assert!(report.failures.is_empty() && report.missing_jobs.is_empty());
            if scope == Scope::Foundation {
                assert_eq!(
                    report.allowed_skips,
                    ["Bonsai 2.5 model acceptance package"]
                );
                run["event"] = json!("push");
                assert_eq!(
                    review(scope, &run, &jobs)?.missing_jobs,
                    ["speech / asr / Native"]
                );
                jobs.push(job(
                    51,
                    "speech / asr / Native",
                    &[
                        "Stage release ASR executable on main push when affected",
                        "Upload release ASR artifact on main push",
                    ],
                ));
                let report = review(scope, &run, &jobs)?;
                assert!(report.failures.is_empty() && report.missing_jobs.is_empty());
            }
        }
        Ok(())
    }

    #[test]
    fn skipped_repeated_or_incomplete_evidence_never_covers_a_job() -> Result<()> {
        let scope = Scope::Source;
        let run = workflow(scope);
        for step in [
            "Check the complete workspace lockfile against fresh advisories",
            "Check the independent SDK reader lockfile against fresh advisories",
            "Check the independent ZwZ2 tokenizer lockfile against fresh advisories",
            "Check the distributed Prism lockfile against fresh advisories",
        ] {
            for steps in [vec![], vec![step, step]] {
                let report = review(scope, &run, &[job(1, "audit", &steps)])?;
                assert!(report.failures.iter().any(|failure| failure.contains(step)));
                assert!(report.passed.is_empty());
            }
        }
        let mut jobs = full(scope);
        jobs[0]["conclusion"] = json!("skipped");
        jobs.push(job(99, "portable", &[]));
        jobs.push(job(100, "unchecked", &[]));
        let report = review(scope, &run, &jobs)?;
        assert!(
            report
                .failures
                .iter()
                .any(|error| error.contains("skipped"))
        );
        assert!(
            report
                .failures
                .iter()
                .any(|error| error.contains("Duplicate"))
        );
        assert!(
            report
                .failures
                .iter()
                .any(|error| error.contains("Unexpected"))
        );
        let mut jobs = full(Scope::Prism);
        jobs.retain(|item| item["name"] != "windows / aarch64-pc-windows-msvc / correctness-3");
        assert_eq!(
            review(Scope::Prism, &workflow(Scope::Prism), &jobs)?.missing_jobs,
            ["windows / aarch64-pc-windows-msvc / correctness-3"]
        );
        Ok(())
    }

    #[test]
    fn bind_revision_repository_and_attempt_through_readback() {
        let scope = Scope::Foundation;
        let jobs = full(scope);
        for (field, value) in [
            ("run_attempt", json!(1)),
            ("head_sha", json!("f".repeat(40))),
            ("id", json!(12)),
            ("path", json!(".github/workflows/foundation-bundle.yml")),
            ("event", json!("pull_request")),
            ("conclusion", json!("failure")),
        ] {
            let mut run = workflow(scope);
            run[field] = value;
            assert!(review(scope, &run, &jobs).is_err(), "{field}");
        }
        assert!(review(scope, &workflow(Scope::Prism), &jobs).is_err());
        let mut run = workflow(scope);
        let result = inspect(
            scope,
            REVISION,
            SELECTION,
            |_| {
                let current = run.clone();
                run["run_attempt"] = json!(3);
                serde_json::from_value(current).map_err(|e| e.to_string())
            },
            |_| serde_json::from_value(newest(&workflow(scope))).map_err(|e| e.to_string()),
            |_| {
                serde_json::from_value(json!({"total_count":jobs.len(),"jobs":jobs}))
                    .map_err(|e| e.to_string())
            },
            |run, jobs, report| match scope {
                Scope::Foundation => artifacts::check(run, REVISION, jobs, report, None, |_| {
                    Ok(json!({"total_count":0, "artifacts":[]}))
                }),
                Scope::Prism => {
                    artifacts::check_prism(run, REVISION, None, jobs, report, None, |_| {
                        Ok(json!({"total_count":0, "artifacts":[]}))
                    })
                }
                Scope::Source => Ok(()),
            },
        );
        assert!(result.is_err_and(|e| e.contains("attempt or event")));
    }

    #[test]
    fn latest_exact_source_and_event_must_agree_before_and_after_intake() {
        let scope = Scope::Prism;
        let run = workflow(scope);
        let jobs = full(scope);
        for response in [
            json!({"total_count":0, "workflow_runs":[run]}),
            json!({"total_count":1, "workflow_runs":[]}),
            json!({"total_count":2, "workflow_runs":[run,run]}),
            newest(&workflow(Scope::Foundation)),
        ] {
            assert!(inspect_with_latest(scope, &run, &jobs, || response.clone()).is_err());
        }
        for (field, value) in [
            ("id", json!(14)),
            ("run_attempt", json!(3)),
            ("event", json!("push")),
            ("head_sha", json!("c".repeat(40))),
            ("conclusion", json!("failure")),
        ] {
            let mut latest = run.clone();
            latest[field] = value;
            for replace_at in [1, 2] {
                let mut reads = 0;
                let outcome = inspect_with_latest(scope, &run, &jobs, || {
                    reads += 1;
                    newest(if reads == replace_at { &latest } else { &run })
                });
                assert!(outcome.is_err(), "{field} read {replace_at}");
                assert_eq!(reads, replace_at);
            }
        }
    }

    #[test]
    fn latest_pending_is_never_replaced_by_a_previous_success() -> Result<()> {
        let scope = Scope::Source;
        let run = workflow(scope);
        let mut pending = run.clone();
        pending["status"] = json!("in_progress");
        pending["conclusion"] = Value::Null;
        assert!(inspect_with_latest(scope, &run, &[], || newest(&pending)).is_err());
        let inspection = inspect_with_latest(scope, &pending, &[], || newest(&pending))?;
        assert!(inspection.jobs.is_none());
        Ok(())
    }

    #[test]
    fn audit_age_is_checked_when_reporting_and_stale_success_is_removed() -> Result<()> {
        let scope = Scope::Source;
        let run = workflow(scope);
        let jobs = full(scope);
        let completed =
            super::super::candidate_attestation::audit_time_seconds("2026-12-12T00:00:00Z")
                .ok_or("Invalid fixture time.")?;
        for (checked_at, fresh) in [
            (completed - 1, false),
            (completed, true),
            (completed + 3_600, true),
            (completed + 3_601, false),
        ] {
            let mut entry = json!({});
            inspect_with_latest(scope, &run, &jobs, || newest(&run))?
                .write_to(&mut entry, checked_at);
            assert_eq!(entry["event"], "workflow_dispatch");
            assert_eq!(
                entry["status"],
                if fresh { "covered" } else { "incomplete" }
            );
            let report = &entry["jobs"];
            assert_eq!(report["auditCompletedAt"], "2026-12-12T00:00:00Z");
            let passed = report["passed"].as_array().ok_or("Missing passes.")?;
            assert_eq!(passed.contains(&json!("audit")), fresh);
            assert_eq!(report["failures"] == json!([]), fresh);
        }
        Ok(())
    }

    #[test]
    fn selection_requires_unique_positive_exact_attempts() {
        for invalid in ["1", "0/2", "2/0", "01/1", "2/3/4", "2/+1"] {
            let args = [OsString::from("--foundation"), OsString::from(invalid)];
            assert!(selections(&mut super::super::ArgCursor::new(&args, USAGE)).is_err());
        }
        let args = ["--source-checks", "15/2", "--source-checks", "15/3"].map(OsString::from);
        assert!(selections(&mut super::super::ArgCursor::new(&args, USAGE)).is_err());

        let args = [FOUNDATION_ARCHIVES, "archive staging"].map(OsString::from);
        assert!(selections(&mut super::super::ArgCursor::new(&args, USAGE)).is_err());
        let args = [PRISM_FOUNDATION_ARCHIVES, "prism archive staging"].map(OsString::from);
        assert!(selections(&mut super::super::ArgCursor::new(&args, USAGE)).is_err());
        let args = [
            "--foundation",
            "15/2",
            FOUNDATION_ARCHIVES,
            "archive staging",
            "--prism-foundation",
            "16/1",
            PRISM_FOUNDATION_ARCHIVES,
            "prism archive staging",
            RECEIPT_REVIEWS,
            "review staging",
        ]
        .map(OsString::from);
        let selected = selections(&mut super::super::ArgCursor::new(&args, USAGE)).ok();
        assert_eq!(
            selected
                .as_ref()
                .and_then(|input| input.foundation_archives),
            Some(Path::new("archive staging"))
        );
        assert_eq!(
            selected
                .as_ref()
                .and_then(|input| input.prism_foundation_archives),
            Some(Path::new("prism archive staging"))
        );
        assert_eq!(
            selected.and_then(|input| input.receipt_reviews),
            Some(Path::new("review staging"))
        );
        for invalid_reviews in [
            vec![RECEIPT_REVIEWS, ""],
            vec![RECEIPT_REVIEWS, "a", RECEIPT_REVIEWS, "b"],
            vec![PRISM_FOUNDATION_ARCHIVES, ""],
            vec![
                "--prism-foundation",
                "16/1",
                PRISM_FOUNDATION_ARCHIVES,
                "a",
                PRISM_FOUNDATION_ARCHIVES,
                "b",
            ],
        ] {
            let args: Vec<OsString> = invalid_reviews.into_iter().map(OsString::from).collect();
            assert!(selections(&mut super::super::ArgCursor::new(&args, USAGE)).is_err());
        }
    }
}
