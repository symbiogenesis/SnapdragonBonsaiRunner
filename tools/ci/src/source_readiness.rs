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
#[path = "source_readiness/policy.rs"]
mod policy;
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

fn inventory_with_policy(policy: &policy::ReviewedPolicy, scope: Scope, push: bool) -> Inventory {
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
            return policy.foundation_inventory(push);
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

#[cfg(test)]
fn inventory(scope: Scope, push: bool) -> Inventory {
    inventory_with_policy(&policy::ReviewedPolicy::embedded_default(), scope, push)
}

fn optional_job_with_policy(policy: &policy::ReviewedPolicy, scope: Scope, name: &str) -> bool {
    scope == Scope::Foundation && policy.is_optional_foundation_job(name)
}

#[cfg(test)]
fn optional_job(scope: Scope, name: &str) -> bool {
    optional_job_with_policy(&policy::ReviewedPolicy::embedded_default(), scope, name)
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

fn reconcile_with_policy(
    policy: &policy::ReviewedPolicy,
    scope: Scope,
    push: bool,
    jobs: &[Job],
) -> Coverage {
    let mut remaining = inventory_with_policy(policy, scope, push);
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
        } else if optional_job_with_policy(policy, scope, name)
            && job.conclusion.as_deref() == Some("skipped")
        {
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

#[cfg(test)]
fn reconcile(scope: Scope, push: bool, jobs: &[Job]) -> Coverage {
    reconcile_with_policy(
        &policy::ReviewedPolicy::embedded_default(),
        scope,
        push,
        jobs,
    )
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

fn inspect_with_policy(
    policy: &policy::ReviewedPolicy,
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
    let mut report = reconcile_with_policy(policy, scope, run.event == "push", &jobs);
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

#[cfg(test)]
fn inspect(
    scope: Scope,
    revision: &str,
    attempt: Attempt,
    fetch_run: impl FnMut(&str) -> Result<Run>,
    fetch_latest: impl FnMut(&str) -> Result<Runs>,
    fetch_page: impl FnMut(&str) -> Result<Jobs>,
    check_artifacts: impl FnOnce(&Run, &[Job], &mut Coverage) -> Result<()>,
) -> Result<Inspection> {
    inspect_with_policy(
        &policy::ReviewedPolicy::embedded_default(),
        scope,
        revision,
        attempt,
        fetch_run,
        fetch_latest,
        fetch_page,
        check_artifacts,
    )
}

fn domain_pending_description(domain: &str) -> String {
    match domain {
        "r1" => "R1 release package and smoke receipts".into(),
        "device" => "Device (Snapdragon X1/X2) native acceptance and hardware receipts".into(),
        "desktop" => "Desktop UI and portable setup/update receipts".into(),
        "quality" => "Quality (DaisyRose and speech) receipts".into(),
        other => format!("{other} review receipts"),
    }
}

fn derive_pending_items(
    policy: &policy::ReviewedPolicy,
    workflows: &[Value],
    missing_inputs: &[&str],
    receipt_reviews: Option<&receipts::ReceiptReviewsReport>,
) -> Vec<String> {
    let mut pending = Vec::new();
    let find_workflow = |repository: &str, workflow_name: &str| {
        workflows.iter().find(|entry| {
            entry.get("repository").and_then(Value::as_str) == Some(repository)
                && entry.get("workflow").and_then(Value::as_str) == Some(workflow_name)
        })
    };

    if missing_inputs.contains(&Scope::Source.flag()) {
        let jobs: Vec<String> = inventory_with_policy(policy, Scope::Source, false)
            .into_keys()
            .collect();
        pending.push(format!(
            "C1 source checks ({}) awaiting {}",
            jobs.join(", "),
            Scope::Source.flag()
        ));
    }

    let foundation_entry = find_workflow(REPOSITORY, Scope::Foundation.workflow());
    let foundation_push = foundation_entry
        .and_then(|entry| entry.get("event"))
        .and_then(Value::as_str)
        == Some("push");
    let rust_lanes = policy.foundation_rust_lanes(foundation_push);
    let reference_lanes = policy.foundation_reference_lanes();
    let expects_c1_archives = policy.expects_c1_archives();
    let expects_gguf = policy.expects_gguf_integration();

    if missing_inputs.contains(&Scope::Foundation.flag()) {
        if !rust_lanes.is_empty() {
            pending.push(format!(
                "C1 compiler, archive contents and cache receipts ({}) awaiting {}",
                rust_lanes.join(", "),
                Scope::Foundation.flag()
            ));
        }
        if !reference_lanes.is_empty() || expects_gguf {
            pending.push(format!(
                "L1 case and independent reference receipts ({}) awaiting {}",
                reference_lanes.join(", "),
                Scope::Foundation.flag()
            ));
        }
    } else if let Some(entry) = foundation_entry {
        let status = entry.get("status").and_then(Value::as_str).unwrap_or("");
        if status == "pending" {
            if expects_c1_archives {
                pending.push(format!(
                    "C1 Runner Foundation archive bytes and compiler/cache receipts ({}) awaiting completed {} and {}",
                    rust_lanes.join(", "),
                    Scope::Foundation.flag(),
                    FOUNDATION_ARCHIVES
                ));
            }
            if expects_gguf {
                pending.push(format!(
                    "L1 Runner Foundation GGUF case receipts awaiting completed {} and {}",
                    Scope::Foundation.flag(),
                    FOUNDATION_ARCHIVES
                ));
            }
        } else if status != "rejected" {
            let metadata = entry
                .get("jobs")
                .and_then(|jobs| jobs.get("artifactMetadata"))
                .and_then(Value::as_object);
            let verified_archives_and_receipts = metadata.is_some_and(|meta| {
                meta.get("archiveVerification")
                    .is_some_and(|value| !value.is_null())
                    && meta
                        .get("receiptVerification")
                        .is_some_and(|value| !value.is_null())
            });
            if !verified_archives_and_receipts {
                if expects_c1_archives {
                    pending.push(format!(
                        "C1 Runner Foundation archive bytes and compiler/cache receipts ({}) awaiting {}",
                        rust_lanes.join(", "),
                        FOUNDATION_ARCHIVES
                    ));
                }
                if expects_gguf {
                    pending.push(format!(
                        "L1 Runner Foundation GGUF case receipts (gguf-integration) awaiting {}",
                        FOUNDATION_ARCHIVES
                    ));
                }
            }
        }
    }

    let prism_entry = find_workflow(PRISM, Scope::Prism.workflow());
    if missing_inputs.contains(&Scope::Prism.flag()) {
        pending.push(format!(
            "R2 Prism Foundation package, case, mutation, regression and backend receipts awaiting {}",
            Scope::Prism.flag()
        ));
    } else if let Some(entry) = prism_entry {
        let status = entry.get("status").and_then(Value::as_str).unwrap_or("");
        if status == "pending" {
            pending.push(format!(
                "R2 Prism Foundation archive bytes and package, case, mutation, regression and backend receipts awaiting completed {} and {}",
                Scope::Prism.flag(),
                PRISM_FOUNDATION_ARCHIVES
            ));
        } else if status != "rejected" {
            let metadata = entry
                .get("jobs")
                .and_then(|jobs| jobs.get("artifactMetadata"))
                .and_then(Value::as_object);
            let verified_archives_and_receipts = metadata.is_some_and(|meta| {
                meta.get("archiveVerification")
                    .is_some_and(|value| !value.is_null())
                    && meta
                        .get("receiptVerification")
                        .is_some_and(|value| !value.is_null())
            });
            if !verified_archives_and_receipts {
                pending.push(format!(
                    "R2 Prism Foundation archive bytes and package, case, mutation, regression and backend receipts awaiting {}",
                    PRISM_FOUNDATION_ARCHIVES
                ));
            }
        }
    }

    match receipt_reviews {
        None => {
            for domain in ["r1", "device", "desktop", "quality"] {
                pending.push(format!(
                    "{} awaiting {}",
                    domain_pending_description(domain),
                    RECEIPT_REVIEWS
                ));
            }
        }
        Some(reviews) => {
            for domain in &reviews.missing_domains {
                pending.push(format!(
                    "{} missing from {}",
                    domain_pending_description(domain),
                    RECEIPT_REVIEWS
                ));
            }
        }
    }

    pending
}

pub(super) fn run(arguments: &[OsString]) -> Result<String> {
    let mut cursor = super::ArgCursor::new(arguments, USAGE);
    cursor.skip_command()?;
    let root = cursor.expect_path("--root")?;
    let revision = cursor.expect_hex("--revision", 40)?;
    let selected = selections(&mut cursor)?;
    let prism = committed_prism_revision(root, revision)?;
    let prism_pin = committed_prism_pin(root, revision, &prism)?;
    let policy = policy::ReviewedPolicy::from_committed_or_default(root, revision)?;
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
            inspect_with_policy(
                &policy,
                scope,
                sha,
                attempt,
                |route| github_read(root, repo, route),
                |route| github_read(root, repo, route),
                |route| github_read(root, repo, route),
                |run, jobs, report| match scope {
                    Scope::Foundation => artifacts::check_with_policy(
                        &policy,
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
    let pending_items = derive_pending_items(
        &policy,
        &workflows,
        &missing_inputs,
        receipt_reviews.as_ref(),
    );
    let pending_refs: Vec<&str> = pending_items.iter().map(String::as_str).collect();
    let readiness_summary = receipts::build_readiness_summary(
        &workflows,
        &missing_inputs,
        receipt_reviews.as_ref(),
        &pending_refs,
    );
    let mut report = json!({
        "schemaVersion": 1,
        "scope": "hosted-job-coverage",
        "checkedAtUnixSeconds": checked_at,
        "workflows": workflows,
        "missingInputs": missing_inputs,
        "ownerDecisions": readiness_summary.owner_decisions,
        "pending": readiness_summary.pending_work,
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

    pub(super) fn zip_fixture(entries: &[(&str, &[u8])]) -> Result<Vec<u8>> {
        use std::io::{Cursor, Write as _};
        use zip::{CompressionMethod, ZipWriter, write::SimpleFileOptions};

        let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
        let options = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
        for (name, bytes) in entries {
            if name.ends_with('/') {
                writer
                    .add_directory(*name, options)
                    .map_err(|error| error.to_string())?;
            } else {
                writer
                    .start_file(*name, options)
                    .map_err(|error| error.to_string())?;
                writer.write_all(bytes).map_err(|error| error.to_string())?;
            }
        }
        Ok(writer
            .finish()
            .map_err(|error| error.to_string())?
            .into_inner())
    }

    pub(super) fn sha256_hex(bytes: &[u8]) -> Result<String> {
        let digest = bonsai_native_hash::hash_bytes(bytes).map_err(|error| error.to_string())?;
        Ok(const_hex::encode(digest))
    }

    #[test]
    fn policy_derived_allowed_skips_and_dynamic_pending_reflect_verified_evidence() -> Result<()> {
        let policy = policy::ReviewedPolicy::embedded_default();
        let checked_at =
            super::super::candidate_attestation::audit_time_seconds("2026-12-12T00:00:00Z")
                .ok_or("Invalid fixture time.")?;

        // Stage 1: offline with no selected runs.
        let offline_workflows: Vec<Value> = SCOPES
            .into_iter()
            .map(|scope| {
                json!({
                    "repository": scope.repository(),
                    "workflow": scope.workflow(),
                    "revision": REVISION,
                    "selection": Value::Null,
                    "status": "pending"
                })
            })
            .collect();
        let offline_missing = ["--source-checks", "--foundation", "--prism-foundation"];
        let offline_pending =
            derive_pending_items(&policy, &offline_workflows, &offline_missing, None);
        assert!(
            offline_pending
                .iter()
                .any(|item| item.contains("C1 source checks"))
        );
        assert!(
            offline_pending
                .iter()
                .any(|item| item.contains("C1 compiler") && item.contains("broker / core"))
        );
        assert!(
            offline_pending
                .iter()
                .any(|item| item.contains("L1 case") && item.contains("Native integration"))
        );
        assert!(
            offline_pending
                .iter()
                .any(|item| item.contains("R2 Prism Foundation"))
        );
        assert!(
            offline_pending
                .iter()
                .any(|item| item.contains("R1 release package"))
        );
        assert!(
            offline_pending
                .iter()
                .any(|item| item.contains("Device (Snapdragon X1/X2)"))
        );
        assert!(
            offline_pending
                .iter()
                .any(|item| item.contains("Desktop UI"))
        );
        assert!(
            offline_pending
                .iter()
                .any(|item| item.contains("Quality (DaisyRose"))
        );

        // Helper to build full manual workflow jobs with timestamps for artifact checks.
        let build_jobs = |scope: Scope| -> Result<Vec<Value>> {
            let mut items: Vec<Value> = inventory_with_policy(&policy, scope, false)
                .into_iter()
                .enumerate()
                .map(|(i, (name, steps))| {
                    let mut record = job(i + 1, &name, steps);
                    record["started_at"] = json!("2026-12-11T23:59:00Z");
                    record["completed_at"] = json!("2026-12-12T00:00:00Z");
                    record
                })
                .collect();
            if scope == Scope::Foundation {
                for (id, name) in [
                    (80, "Bonsai 2.5 model acceptance package"),
                    (81, "Build timings / asr / off"),
                ] {
                    let mut skipped = job(id, name, &[]);
                    skipped["conclusion"] = json!("skipped");
                    items.push(skipped);
                }
            }
            Ok(items)
        };

        // Stage 2: hosted jobs covered, archive directories omitted.
        let mut stage2_workflows = Vec::new();
        for scope in SCOPES {
            let run = workflow(scope);
            let jobs = build_jobs(scope)?;
            let inspection = inspect_with_policy(
                &policy,
                scope,
                REVISION,
                SELECTION,
                |_| serde_json::from_value(run.clone()).map_err(|e| e.to_string()),
                |_| serde_json::from_value(newest(&run)).map_err(|e| e.to_string()),
                |_| {
                    serde_json::from_value(json!({"total_count": jobs.len(), "jobs": jobs}))
                        .map_err(|e| e.to_string())
                },
                |run, jobs, report| match scope {
                    Scope::Foundation => artifacts::check_with_policy(
                        &policy,
                        run,
                        REVISION,
                        jobs,
                        report,
                        None,
                        |_| Ok(json!({"total_count": 0, "artifacts": []})),
                    ),
                    Scope::Prism => {
                        artifacts::check_prism(run, REVISION, None, jobs, report, None, |_| {
                            Ok(json!({"total_count": 0, "artifacts": []}))
                        })
                    }
                    Scope::Source => Ok(()),
                },
            )?;
            let mut entry = json!({
                "repository": scope.repository(),
                "workflow": scope.workflow(),
                "revision": REVISION,
                "selection": SELECTION,
                "status": "pending"
            });
            inspection.write_to(&mut entry, checked_at);
            stage2_workflows.push(entry);
        }
        let stage2_pending = derive_pending_items(
            &policy,
            &stage2_workflows,
            &[FOUNDATION_ARCHIVES, PRISM_FOUNDATION_ARCHIVES],
            None,
        );
        assert!(
            !stage2_pending
                .iter()
                .any(|item| item.contains("C1 source checks"))
        );
        assert!(
            stage2_pending
                .iter()
                .any(|item| item.contains(FOUNDATION_ARCHIVES))
        );
        assert!(
            stage2_pending
                .iter()
                .any(|item| item.contains(PRISM_FOUNDATION_ARCHIVES))
        );
        assert!(
            stage2_pending
                .iter()
                .any(|item| item.contains(RECEIPT_REVIEWS))
        );

        // Stage 3: complete verified Runner Foundation & Prism archives + review receipts with no-go & allowed skip.
        let foundation_dir = crate::impact::workspace::ScratchDir::new("Bonsai-Stage3Foundation")?;
        let foundation_run: Run =
            serde_json::from_value(workflow(Scope::Foundation)).map_err(|e| e.to_string())?;
        let foundation_expected =
            policy.foundation_expected_artifacts(foundation_run.id, false, REVISION);
        let mut foundation_uploads = Vec::new();
        for (index, name) in foundation_expected.keys().enumerate() {
            let artifact_id = index + 1;
            let bytes = if name.starts_with("broker-checks-") {
                let receipt = serde_json::to_vec(&json!({
                    "SchemaVersion": 2,
                    "Revision": REVISION,
                    "runId": 13,
                    "runAttempt": 2,
                    "Toolchain": "nightly-2026-12-25-aarch64-pc-windows-msvc",
                    "CompilerIdentity": "rustc-fixed",
                    "WorkspaceSha256": "c".repeat(64),
                    "LockSha256": "d".repeat(64),
                    "RegistrySha256": "e".repeat(64),
                    "Success": true,
                    "SkippedChecks": [],
                    "PlannedCargoInvocations": 1,
                    "Checks": [{"Name": name, "Passed": true, "ExitCode": 0}]
                }))
                .map_err(|e| e.to_string())?;
                zip_fixture(&[("rust-checks.json", &receipt)])?
            } else if name.starts_with("bonsai-tools-windows-arm64-") {
                let receipt = serde_json::to_vec(&json!({
                    "SchemaVersion": 3,
                    "Revision": REVISION,
                    "Sha256": "a".repeat(64),
                    "NumericSha256": "b".repeat(64),
                    "ProbeSha256": "c".repeat(64),
                    "Files": [{"Name": "bonsai-tools.exe", "Bytes": 128, "Sha256": "d".repeat(64)}]
                }))
                .map_err(|e| e.to_string())?;
                zip_fixture(&[("receipt.json", &receipt)])?
            } else if name.starts_with("gguf-integration-") {
                let receipt = serde_json::to_vec(&json!({
                    "kind": "native-gguf-integration",
                    "schemaVersion": 1,
                    "Revision": REVISION,
                    "passed": true,
                    "cases": ["gguf-fixture-1"]
                }))
                .map_err(|e| e.to_string())?;
                zip_fixture(&[("checks.json", &receipt)])?
            } else {
                zip_fixture(&[("bonsai-ci", b"planner-binary")])?
            };
            let digest = sha256_hex(&bytes)?;
            std::fs::write(foundation_dir.join(format!("{artifact_id}.zip")), &bytes)
                .map_err(|e| e.to_string())?;
            foundation_uploads.push(json!({
                "name": name,
                "id": artifact_id,
                "expired": false,
                "size_in_bytes": bytes.len(),
                "created_at": "2026-12-11T23:59:49Z",
                "digest": format!("sha256:{digest}"),
                "workflow_run": {"id": 13, "head_sha": REVISION, "head_branch": "main", "run_attempt": 2}
            }));
        }

        let prism_dir = crate::impact::workspace::ScratchDir::new("Bonsai-Stage3Prism")?;
        let prism_version = "0.1.59";
        let arm64_inner = b"arm64-bundle-zip-bytes".to_vec();
        let arm64_inner_sha = sha256_hex(&arm64_inner)?;
        let arm64_inner_len = u64::try_from(arm64_inner.len()).map_err(|e| e.to_string())?;
        let x64_inner = b"x64-bundle-zip-bytes".to_vec();
        let x64_inner_sha = sha256_hex(&x64_inner)?;
        let x64_inner_len = u64::try_from(x64_inner.len()).map_err(|e| e.to_string())?;
        let crate_bytes = b"crate-tarball-bytes".to_vec();
        let crate_sha = sha256_hex(&crate_bytes)?;
        let crate_len = u64::try_from(crate_bytes.len()).map_err(|e| e.to_string())?;
        let prism_pin = PrismRuntimePin {
            version: prism_version.into(),
            commit: REVISION.into(),
            asset: PrismAssetPin {
                filename: format!("prism-inference-{prism_version}-aarch64-pc-windows-msvc.zip"),
                bytes: arm64_inner_len,
                sha256: arm64_inner_sha.clone(),
            },
            files: vec![PrismBundleFile {
                name: "prism-inference.exe".into(),
                bytes: 512,
                sha256: "a".repeat(64),
            }],
        };

        let mut prism_names = Vec::new();
        for target in ["aarch64-pc-windows-msvc", "x86_64-pc-windows-msvc"] {
            for lane in [
                "correctness-0",
                "correctness-1",
                "correctness-2",
                "correctness-3",
                "checks",
                "scalar",
                "parallel-rows",
                "build",
            ] {
                prism_names.push(format!("prism-checks-{target}-{lane}-13"));
            }
            prism_names.push(format!("prism-inference-{prism_version}-{target}"));
        }
        for target in [
            "aarch64-pc-windows-msvc",
            "x86_64-pc-windows-msvc",
            "aarch64-unknown-linux-gnu",
        ] {
            prism_names.push(format!("source-package-{target}-13-2"));
        }
        prism_names.push("prism-mutations-aarch64-pc-windows-msvc-13".into());
        prism_names.push(format!("prism-runtime-regression-{REVISION}-13"));
        prism_names.push(format!("prism-native-codec-{REVISION}-13"));

        let mut prism_uploads = Vec::new();
        for (index, name) in prism_names.iter().enumerate() {
            let artifact_id = index + 1;
            let bytes = if name.starts_with("prism-inference-") {
                let target = if name.ends_with("aarch64-pc-windows-msvc") {
                    "aarch64-pc-windows-msvc"
                } else {
                    "x86_64-pc-windows-msvc"
                };
                let (inner_bytes, inner_len, inner_sha) = if target == "aarch64-pc-windows-msvc" {
                    (&arm64_inner, arm64_inner_len, &arm64_inner_sha)
                } else {
                    (&x64_inner, x64_inner_len, &x64_inner_sha)
                };
                let receipt = serde_json::to_vec(&json!({
                    "SchemaVersion": 1,
                    "Repository": "https://github.com/symbiogenesis/prism-inference",
                    "SourceRevision": REVISION,
                    "Version": prism_version,
                    "Target": target,
                    "Toolchain": format!("nightly-2026-12-25-{target}"),
                    "Files": [{"Name": "prism-inference.exe", "Bytes": 512, "Sha256": "a".repeat(64)}],
                    "Archive": {"Name": format!("{name}.zip"), "Bytes": inner_len, "Sha256": inner_sha},
                    "RunId": 13,
                    "RunAttempt": 2
                }))
                .map_err(|e| e.to_string())?;
                zip_fixture(&[
                    (&format!("{name}.receipt.json"), &receipt),
                    (&format!("{name}.zip"), inner_bytes),
                ])?
            } else if name.starts_with("prism-checks-") {
                let target = if name.contains("aarch64-pc-windows-msvc") {
                    "aarch64-pc-windows-msvc"
                } else {
                    "x86_64-pc-windows-msvc"
                };
                let lane = name
                    .strip_prefix(&format!("prism-checks-{target}-"))
                    .and_then(|s| s.strip_suffix("-13"))
                    .ok_or("Unexpected checks name.")?;
                let cmds = serde_json::to_vec(&json!({
                    "schema_version": 1,
                    "commands": [{
                        "source_revision": REVISION,
                        "run_id": 13,
                        "run_attempt": 2,
                        "target": target,
                        "lane": lane,
                        "toolchain": format!("nightly-2026-12-25-{target}"),
                        "exit_code": 0,
                        "failure": null
                    }]
                }))
                .map_err(|e| e.to_string())?;
                if let Some(shard) = lane.strip_prefix("correctness-") {
                    let shard_idx: u64 = shard.parse().map_err(|_| "bad shard")?;
                    let shard_json = serde_json::to_vec(&json!({
                        "index": shard_idx,
                        "count": 4,
                        "target": target,
                        "commands": [],
                        "coverage": {}
                    }))
                    .map_err(|e| e.to_string())?;
                    zip_fixture(&[
                        ("command-results.json", &cmds),
                        ("correctness-shard.json", &shard_json),
                    ])?
                } else {
                    zip_fixture(&[("command-results.json", &cmds)])?
                }
            } else if name.starts_with("source-package-") {
                let receipt = serde_json::to_vec(&json!({
                    "schema_version": 1,
                    "source_revision": REVISION,
                    "run_id": 13,
                    "run_attempt": 2,
                    "packages": [{"name": "prism-inference", "version": prism_version, "bytes": crate_len, "sha256": crate_sha}],
                    "models_loaded": false
                }))
                .map_err(|e| e.to_string())?;
                let cmds = serde_json::to_vec(&json!([{"argv": ["cargo", "package"]}]))
                    .map_err(|e| e.to_string())?;
                zip_fixture(&[
                    ("receipt.json", &receipt),
                    ("commands.json", &cmds),
                    ("Cargo.lock", b"# lock\n"),
                    (
                        &format!("prism-inference-{prism_version}.crate"),
                        &crate_bytes,
                    ),
                ])?
            } else if name.starts_with("prism-mutations-") {
                let receipt = serde_json::to_vec(&json!({
                    "SchemaVersion": 1,
                    "Success": true,
                    "Error": null,
                    "Mutants": [{"Name": "ZeroScale", "Test": "guard_zero_scale_boundary", "Compiled": true, "Killed": true}]
                }))
                .map_err(|e| e.to_string())?;
                zip_fixture(&[("mutation-results.json", &receipt)])?
            } else if name.starts_with("prism-runtime-regression-") {
                let receipt = serde_json::to_vec(&json!({
                    "SchemaVersion": 1,
                    "Status": "pass",
                    "ProjectRevision": REVISION,
                    "RunId": 13,
                    "ExpectedIds": ["tests/test-gguf.cpp"],
                    "Cases": [{"Id": "tests/test-gguf.cpp", "Status": "pass"}],
                    "CaseFailures": []
                }))
                .map_err(|e| e.to_string())?;
                zip_fixture(&[("regression.json", &receipt)])?
            } else {
                let rt = serde_json::to_vec(&json!({
                    "SchemaVersion": 1,
                    "Commit": REVISION,
                    "ArchiveSha256": "d".repeat(64),
                    "Files": [{"Name": "llama-server.exe", "Bytes": 128, "Sha256": "e".repeat(64)}]
                }))
                .map_err(|e| e.to_string())?;
                let sup = serde_json::to_vec(&json!({
                    "Status": "owned-native-codec-complete",
                    "ModelLoaded": false
                }))
                .map_err(|e| e.to_string())?;
                let res = serde_json::to_vec(&json!({
                    "Status": "native-fp32-bit-parity-passed",
                    "ModelLoaded": false,
                    "NativeRuntimeCommit": REVISION
                }))
                .map_err(|e| e.to_string())?;
                zip_fixture(&[
                    ("native/runtime-receipt.json", &rt),
                    ("native/supervision.json", &sup),
                    ("native/result.json", &res),
                ])?
            };
            let digest = sha256_hex(&bytes)?;
            std::fs::write(prism_dir.join(format!("{artifact_id}.zip")), &bytes)
                .map_err(|e| e.to_string())?;
            prism_uploads.push(json!({
                "name": name,
                "id": artifact_id,
                "expired": false,
                "size_in_bytes": bytes.len(),
                "created_at": "2026-12-11T23:59:49Z",
                "digest": format!("sha256:{digest}"),
                "workflow_run": {"id": 13, "head_sha": REVISION, "head_branch": "main", "run_attempt": 2}
            }));
        }

        let mut stage3_workflows = Vec::new();
        for scope in SCOPES {
            let run = workflow(scope);
            let jobs = build_jobs(scope)?;
            let inspection = inspect_with_policy(
                &policy,
                scope,
                REVISION,
                SELECTION,
                |_| serde_json::from_value(run.clone()).map_err(|e| e.to_string()),
                |_| serde_json::from_value(newest(&run)).map_err(|e| e.to_string()),
                |_| {
                    serde_json::from_value(json!({"total_count": jobs.len(), "jobs": jobs}))
                        .map_err(|e| e.to_string())
                },
                |run, jobs, report| match scope {
                    Scope::Foundation => artifacts::check_with_policy(
                        &policy,
                        run,
                        REVISION,
                        jobs,
                        report,
                        Some(foundation_dir.path()),
                        |_| {
                            Ok(json!({
                                "total_count": foundation_uploads.len(),
                                "artifacts": foundation_uploads
                            }))
                        },
                    ),
                    Scope::Prism => artifacts::check_prism(
                        run,
                        REVISION,
                        Some(&prism_pin),
                        jobs,
                        report,
                        Some(prism_dir.path()),
                        |_| {
                            Ok(json!({
                                "total_count": prism_uploads.len(),
                                "artifacts": prism_uploads
                            }))
                        },
                    ),
                    Scope::Source => Ok(()),
                },
            )?;
            let mut entry = json!({
                "repository": scope.repository(),
                "workflow": scope.workflow(),
                "revision": REVISION,
                "selection": SELECTION,
                "status": "pending"
            });
            inspection.write_to(&mut entry, checked_at);
            assert_eq!(entry["status"], "covered", "{scope:?}: {entry}");
            stage3_workflows.push(entry);
        }

        let reviews_dir = crate::impact::workspace::ScratchDir::new("Bonsai-Stage3Reviews")?;
        for subdir in ["r1", "device", "desktop", "quality"] {
            std::fs::create_dir(reviews_dir.join(subdir)).map_err(|e| e.to_string())?;
        }
        std::fs::write(
            reviews_dir.join("r1/smoke-receipt.json"),
            serde_json::to_vec(&json!({
                "schemaVersion": 1,
                "sourceRevision": REVISION,
                "prismRevision": REVISION,
                "artifact": "bonsai-portable-arm64.exe",
                "manifestSha256": "c".repeat(64),
                "passed": true
            }))
            .map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        std::fs::write(
            reviews_dir.join("device/kv-promotion.json"),
            serde_json::to_vec(&json!({
                "schemaVersion": 1,
                "revision": REVISION,
                "profile": "bonsai25-pq2-k4v3",
                "device": "Snapdragon X2 Elite Extreme",
                "status": "no-go",
                "passed": false,
                "ownerDecision": "Keep FP16 KV default; K4/V3 remains measured no-go."
            }))
            .map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        std::fs::write(
            reviews_dir.join("desktop/ui-clean-install.json"),
            serde_json::to_vec(&json!({
                "schemaVersion": 1,
                "revision": REVISION,
                "profile": "desktop-clean-machine",
                "status": "skipped",
                "allowedSkip": true
            }))
            .map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        std::fs::write(
            reviews_dir.join("quality/dr-g2-score.json"),
            serde_json::to_vec(&json!({
                "schemaVersion": 1,
                "revision": REVISION,
                "profile": "bonsai25-pq2-daisyrose",
                "passed": true
            }))
            .map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;

        let reviews = receipts::ingest_receipt_reviews(reviews_dir.path(), REVISION, REVISION);
        let stage3_pending = derive_pending_items(&policy, &stage3_workflows, &[], Some(&reviews));
        let stage3_pending_refs: Vec<&str> = stage3_pending.iter().map(String::as_str).collect();
        let stage3_summary = receipts::build_readiness_summary(
            &stage3_workflows,
            &[],
            Some(&reviews),
            &stage3_pending_refs,
        );
        assert!(
            stage3_summary.pending_work.is_empty(),
            "{:?}",
            stage3_summary.pending_work
        );
        assert!(
            stage3_summary.failures.is_empty(),
            "{:?}",
            stage3_summary.failures
        );
        assert!(
            stage3_summary.missing_inputs.is_empty(),
            "{:?}",
            stage3_summary.missing_inputs
        );
        assert_eq!(
            stage3_summary.measured_no_go,
            ["device: device/kv-promotion.json"]
        );
        assert_eq!(
            stage3_summary.owner_decisions,
            ["device: Keep FP16 KV default; K4/V3 remains measured no-go."]
        );
        assert!(
            stage3_summary.allowed_skips.contains(
                &"SnapdragonBonsaiRunner/foundation.yml: Bonsai 2.5 model acceptance package"
                    .to_owned()
            )
        );
        assert!(stage3_summary.allowed_skips.contains(
            &"SnapdragonBonsaiRunner/foundation.yml: Build timings / asr / off".to_owned()
        ));
        assert!(
            stage3_summary
                .allowed_skips
                .contains(&"desktop: desktop/ui-clean-install.json".to_owned())
        );
        assert!(
            stage3_summary
                .passes
                .contains(&"r1: r1/smoke-receipt.json".to_owned())
        );
        assert!(
            stage3_summary
                .passes
                .contains(&"quality: quality/dr-g2-score.json".to_owned())
        );

        // Stage 4: partial reviews (pending desktop receipt + missing quality domain).
        std::fs::remove_file(reviews_dir.join("quality/dr-g2-score.json"))
            .map_err(|e| e.to_string())?;
        std::fs::write(
            reviews_dir.join("desktop/ui-clean-install.json"),
            serde_json::to_vec(&json!({
                "schemaVersion": 1,
                "revision": REVISION,
                "profile": "desktop-clean-machine",
                "status": "pending"
            }))
            .map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        let partial_reviews =
            receipts::ingest_receipt_reviews(reviews_dir.path(), REVISION, REVISION);
        let stage4_pending =
            derive_pending_items(&policy, &stage3_workflows, &[], Some(&partial_reviews));
        let stage4_pending_refs: Vec<&str> = stage4_pending.iter().map(String::as_str).collect();
        let stage4_summary = receipts::build_readiness_summary(
            &stage3_workflows,
            &[],
            Some(&partial_reviews),
            &stage4_pending_refs,
        );
        assert_eq!(stage4_summary.missing_inputs, ["receipt-reviews:quality"]);
        assert!(
            stage4_summary
                .pending_work
                .contains(&"desktop: desktop/ui-clean-install.json".to_owned())
        );
        assert!(
            stage4_summary
                .pending_work
                .iter()
                .any(|item| item.contains("Quality (DaisyRose and speech)"))
        );
        assert!(
            !stage4_summary
                .pending_work
                .iter()
                .any(|item| item.contains("C1 ") || item.contains("L1 ") || item.contains("R2 "))
        );
        Ok(())
    }

    #[test]
    fn run_reads_committed_policy_and_updates_dynamic_pending_offline() -> Result<()> {
        let scratch = crate::impact::workspace::ScratchDir::new("Bonsai-ReadinessPolicyGit")?;
        let root = scratch.path();
        let git = |args: &[&str]| -> Result<String> {
            let output = std::process::Command::new("git")
                .current_dir(root)
                .args(args)
                .output()
                .map_err(|error| error.to_string())?;
            if !output.status.success() {
                return Err(String::from_utf8_lossy(&output.stderr).into_owned());
            }
            Ok(String::from_utf8_lossy(&output.stdout).into_owned())
        };
        git(&["init"])?;
        std::fs::create_dir_all(root.join("config")).map_err(|e| e.to_string())?;
        std::fs::create_dir_all(root.join(".github/ci")).map_err(|e| e.to_string())?;

        let lock = json!({
            "schemaVersion": 1,
            "package": "prism-inference",
            "version": "0.1.59",
            "repository": "https://github.com/symbiogenesis/prism-inference",
            "commit": REVISION,
            "target": "aarch64-pc-windows-msvc",
            "release": "v0.1.59",
            "asset": {
                "filename": "prism-inference-0.1.59-aarch64-pc-windows-msvc.zip",
                "url": "https://github.com/symbiogenesis/prism-inference/releases/download/v0.1.59/prism-inference-0.1.59-aarch64-pc-windows-msvc.zip",
                "bytes": 1024,
                "sha256": "b".repeat(64)
            },
            "files": [{"name": "prism-inference.exe", "bytes": 512, "sha256": "c".repeat(64)}],
            "Source": {
                "Repository": "https://github.com/symbiogenesis/prism-inference",
                "Commit": REVISION,
                "Url": format!("https://github.com/symbiogenesis/prism-inference/archive/{REVISION}.zip"),
                "Bytes": 2048,
                "Sha256": "d".repeat(64)
            }
        });
        std::fs::write(
            root.join("config/prism-inference.lock.json"),
            serde_json::to_vec(&lock).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;

        let mut impact: Value =
            serde_json::from_str(include_str!("../../../.github/ci/impact.json"))
                .map_err(|e| e.to_string())?;
        impact["groups"]["custom"] = json!({"packages": ["bonsai-custom"]});
        impact["matrices"]["broker_lanes"]["custom"] = json!("custom");
        std::fs::write(
            root.join(".github/ci/impact.json"),
            serde_json::to_vec(&impact).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        std::fs::write(
            root.join("config/rust-packages.json"),
            include_bytes!("../../../config/rust-packages.json"),
        )
        .map_err(|e| e.to_string())?;

        git(&[
            "add",
            "--",
            "config/prism-inference.lock.json",
            ".github/ci/impact.json",
            "config/rust-packages.json",
        ])?;
        git(&[
            "-c",
            "user.name=Readiness Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "--no-gpg-sign",
            "-m",
            "Committed policy fixture",
        ])?;
        let head = git(&["rev-parse", "HEAD"])?;
        let head = head.trim();

        // Mutate the working tree to prove run() binds only the committed revision policy.
        impact["groups"]["dirty"] = json!({"packages": ["bonsai-dirty"]});
        impact["matrices"]["broker_lanes"]["dirty"] = json!("dirty");
        if let Some(lanes) = impact["matrices"]["broker_lanes"].as_object_mut() {
            lanes.remove("custom");
        }
        std::fs::write(
            root.join(".github/ci/impact.json"),
            serde_json::to_vec(&impact).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;

        let args = [
            OsString::from("source-readiness"),
            OsString::from("--root"),
            root.as_os_str().to_os_string(),
            OsString::from("--revision"),
            OsString::from(head),
        ];
        let output = run(&args)?;
        let report: Value = serde_json::from_str(&output).map_err(|e| e.to_string())?;
        assert_eq!(
            report["missingInputs"],
            json!(["--source-checks", "--foundation", "--prism-foundation"])
        );
        assert_eq!(report["pending"], report["readinessSummary"]["pendingWork"]);
        let pending = report["pending"]
            .as_array()
            .ok_or("Missing pending array.")?;
        assert!(
            pending.iter().any(|item| {
                item.as_str()
                    .is_some_and(|text| text.contains("broker / custom"))
            }),
            "{pending:?}"
        );
        assert!(
            !pending.iter().any(|item| {
                item.as_str()
                    .is_some_and(|text| text.contains("broker / dirty"))
            }),
            "{pending:?}"
        );
        Ok(())
    }
}
