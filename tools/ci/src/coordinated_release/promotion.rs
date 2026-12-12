//! Serialize ordinary main updates with coordinated release publication.

use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::Result;
use crate::impact::workspace::is_lower_hex;

use super::super::candidate_attestation::require_fresh_audit;
use super::super::release_prerequisites::Run;
use super::{
    ArgCursor, RUNNER, canonical_path, capture, common_dir, git, is_ancestor,
    is_valid_operation_name, read_optional, revision, run, validate_checkout, write_state,
};

const USAGE: &str = "Usage: bonsai-ci promote-main --root PATH --base SHA --candidate SHA";
const CHECK_NAME: &str = "Runner candidate sanity";
const APP_CONFIG: &str = "bonsai.promotionCheckAppId";
const RESERVATION_FILE: &str = "main-reservation.json";
const EXPECTED_BASE_ENV: &str = "BONSAI_EXPECTED_MAIN_BASE";
const AUDIT_TIME_ENV: &str = "BONSAI_EXPECTED_MAIN_AUDIT_TIME";

#[derive(Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Reservation {
    pub(super) operation: String,
    pub(super) commit: String,
    pub(super) tag: String,
}

#[derive(Deserialize)]
struct CheckRuns {
    total_count: usize,
    check_runs: Vec<Check>,
}

#[derive(Deserialize)]
struct Check {
    name: String,
    head_sha: String,
    status: String,
    conclusion: Option<String>,
    external_id: Option<String>,
    app: Option<App>,
    output: CheckOutput,
}

#[derive(Deserialize)]
struct App {
    id: u64,
}

#[derive(Deserialize)]
struct CheckOutput {
    summary: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
struct Attestation {
    schema_version: u32,
    candidate: String,
    base: String,
    run_id: u64,
    run_attempt: u64,
    audit_completed_at: String,
}

pub(super) struct LockGuard(File);

impl Drop for LockGuard {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

pub(super) fn lock(state: &Path) -> Result<LockGuard> {
    fs::create_dir_all(state).map_err(|error| error.to_string())?;
    let lock = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(state.join("publish.lock"))
        .map_err(|error| error.to_string())?;
    lock.try_lock().map_err(|error| {
        format!("Another main promotion or release owns the coordinator: {error}")
    })?;
    Ok(LockGuard(lock))
}

pub(super) fn read_reservation(state: &Path) -> Result<Option<Reservation>> {
    read_optional(&state.join(RESERVATION_FILE))?
        .map(|raw| {
            let reservation: Reservation =
                serde_json::from_str(&raw).map_err(|error| error.to_string())?;
            if !is_valid_operation_name(&reservation.operation)
                || !is_lower_hex(&reservation.commit, 40)
                || !reservation.tag.starts_with('v')
                || !reservation
                    .tag
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || matches!(byte, b'v' | b'.'))
            {
                return Err("Invalid durable main release reservation.".into());
            }
            Ok(reservation)
        })
        .transpose()
}

pub(super) fn require_owner(state: &Path, operation: Option<&str>) -> Result<()> {
    if let Some(existing) = read_reservation(state)?
        && operation != Some(existing.operation.as_str())
    {
        return Err(format!(
            "Runner main is reserved for release operation {} at {}.",
            existing.operation, existing.commit
        ));
    }
    Ok(())
}

pub(super) fn reserve(state: &Path, reservation: &Reservation) -> Result<()> {
    if let Some(existing) = read_reservation(state)? {
        if &existing == reservation {
            return Ok(());
        }
        return Err(format!(
            "Runner main already holds a different reservation for {} at {}.",
            existing.operation, existing.commit
        ));
    }
    let bytes = serde_json::to_vec(reservation).map_err(|error| error.to_string())?;
    write_state(&state.join(RESERVATION_FILE), &bytes)
}

pub(super) fn clear(state: &Path, reservation: &Reservation) -> Result<()> {
    match read_reservation(state)? {
        None => Ok(()),
        Some(existing) if &existing == reservation => {
            fs::remove_file(state.join(RESERVATION_FILE)).map_err(|error| error.to_string())
        }
        Some(_) => Err("Cannot clear a different durable main reservation.".into()),
    }
}

#[cfg(windows)]
pub(in super::super) fn check_outgoing_main<'a>(
    common_dir: &Path,
    advertised_base: &str,
    candidate: &str,
    related_tag_updates: impl Iterator<Item = (&'a str, &'a str)>,
) -> Result<Option<String>> {
    check_advertised_base(
        std::env::var_os(EXPECTED_BASE_ENV).as_deref(),
        advertised_base,
    )?;
    check_reserved_main(common_dir, candidate, related_tag_updates)
}

#[cfg(windows)]
fn check_reserved_main<'a>(
    common_dir: &Path,
    candidate: &str,
    mut related_tag_updates: impl Iterator<Item = (&'a str, &'a str)>,
) -> Result<Option<String>> {
    if let Some(reserved) = read_reservation(&common_dir.join("coordinated-releases"))? {
        let tag_ref = format!("refs/tags/{}", reserved.tag);
        if reserved.commit != candidate
            || related_tag_updates.any(|(target, oid)| target != tag_ref || oid != candidate)
        {
            return Err(format!(
                "Push blocked: Runner main is reserved for coordinated release {} ({}).",
                reserved.operation, reserved.commit
            ));
        }
        return Ok(Some(reserved.tag));
    }
    Ok(None)
}

#[cfg(any(windows, test))]
fn check_advertised_base(expected: Option<&std::ffi::OsStr>, advertised: &str) -> Result<()> {
    if let Some(expected) = expected
        && !expected
            .to_str()
            .is_some_and(|base| is_lower_hex(base, 40) && base == advertised)
    {
        return Err("Push blocked: Git advertised a different main base at push time.".into());
    }
    Ok(())
}

fn now_seconds() -> Result<u64> {
    Ok(SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| error.to_string())?
        .as_secs())
}

#[cfg(windows)]
pub(in super::super) fn check_outgoing_audit() -> Result<()> {
    match std::env::var(AUDIT_TIME_ENV) {
        Ok(audit) => require_fresh_audit(&audit, now_seconds()?),
        Err(std::env::VarError::NotPresent) => Ok(()),
        Err(error) => Err(error.to_string()),
    }
}

pub(super) fn push_main(
    root: &Path,
    base: &str,
    audit: Option<&str>,
    arguments: &[&str],
) -> Result<()> {
    let mut git = Command::new("git");
    git.current_dir(root).env(EXPECTED_BASE_ENV, base);
    if let Some(audit) = audit {
        git.env(AUDIT_TIME_ENV, audit);
    } else {
        git.env_remove(AUDIT_TIME_ENV);
    }
    let status = git
        .args(arguments)
        .status()
        .map_err(|error| format!("Could not start main promotion: {error}"))?;
    if !status.success() {
        return Err(format!("Tracked main push failed ({status})."));
    }
    Ok(())
}

pub(super) fn configured_app(root: &Path) -> Result<Option<u64>> {
    let output = Command::new("git")
        .current_dir(root)
        .args(["config", "--local", "--get-all", APP_CONFIG])
        .output()
        .map_err(|error| error.to_string())?;
    if output.status.code() == Some(1) && output.stdout.is_empty() && output.stderr.is_empty() {
        return Ok(None);
    }
    if !output.status.success() {
        return Err(format!("Could not read local {APP_CONFIG}."));
    }
    let value = std::str::from_utf8(&output.stdout).map_err(|error| error.to_string())?;
    value
        .trim_end()
        .parse::<u64>()
        .ok()
        .filter(|id| *id > 0)
        .map(Some)
        .ok_or_else(|| format!("Expected one numeric GitHub App ID in {APP_CONFIG}."))
}

fn verify_check(
    checks: CheckRuns,
    base: &str,
    candidate: &str,
    app: u64,
    now: u64,
) -> Result<Attestation> {
    if checks.total_count != checks.check_runs.len() {
        return Err("GitHub candidate check inventory is incomplete.".into());
    }
    let mut owned = checks.check_runs.into_iter().filter(|check| {
        check.name == CHECK_NAME && check.app.as_ref().is_some_and(|source| source.id == app)
    });
    let check = owned
        .next()
        .ok_or("Candidate check from the expected App is missing.")?;
    if owned.next().is_some()
        || check.status != "completed"
        || check.conclusion.as_deref() != Some("success")
        || check.head_sha != candidate
    {
        return Err("Expected a unique, successful App check on the exact candidate.".into());
    }
    let raw = check
        .output
        .summary
        .as_deref()
        .ok_or("Missing candidate attestation.")?;
    let attestation: Attestation = serde_json::from_str(raw)
        .map_err(|error| format!("Invalid candidate attestation: {error}"))?;
    let external_id = format!(
        "runner-candidate-v1:{}:{}",
        attestation.run_id, attestation.run_attempt
    );
    if attestation.schema_version != 1
        || attestation.base != base
        || attestation.candidate != candidate
        || attestation.run_id == 0
        || attestation.run_attempt == 0
        || check.external_id.as_deref() != Some(external_id.as_str())
    {
        return Err("Candidate attestation differs from the reviewed promotion identities.".into());
    }
    require_fresh_audit(&attestation.audit_completed_at, now)?;
    Ok(attestation)
}

pub(super) fn require_attestation(
    root: &Path,
    base: &str,
    candidate: &str,
    app: u64,
) -> Result<String> {
    let route = format!(
        "repos/{RUNNER}/commits/{candidate}/check-runs?check_name=Runner%20candidate%20sanity&app_id={app}&filter=latest&per_page=100"
    );
    let raw = capture(root, "gh", &["api", "--hostname", "github.com", &route])?;
    let checks = serde_json::from_str(&raw).map_err(|error| error.to_string())?;
    let attestation = verify_check(checks, base, candidate, app, now_seconds()?)?;
    let route = format!("repos/{RUNNER}/actions/runs/{}", attestation.run_id);
    let raw = capture(root, "gh", &["api", "--hostname", "github.com", &route])?;
    let run: Run = serde_json::from_str(&raw).map_err(|error| error.to_string())?;
    run.verify_identity(RUNNER, "candidate-sanity.yml", base, "workflow_dispatch")?;
    let title = format!("Candidate sanity {candidate} from {base}");
    if run.id != attestation.run_id
        || run.run_attempt != attestation.run_attempt
        || run.display_title.as_deref() != Some(title.as_str())
        || !run.succeeded()?
    {
        return Err("Candidate attempt changed since the App attested it.".into());
    }
    require_fresh_audit(&attestation.audit_completed_at, now_seconds()?)?;
    Ok(attestation.audit_completed_at)
}

fn require_remote_main(root: &Path, expected: &str) -> Result<()> {
    let advertised = git(root, &["ls-remote", "--refs", "origin", "refs/heads/main"])?;
    if advertised != format!("{expected}\trefs/heads/main") {
        return Err("Remote main differs from the approved promotion base.".into());
    }
    Ok(())
}

pub(in super::super) fn promote(arguments: &[OsString]) -> Result<String> {
    let mut cursor = ArgCursor::new(arguments, USAGE);
    cursor.skip_command()?;
    let root = canonical_path(PathBuf::from(cursor.expect_path("--root")?))?;
    let base = cursor.expect_hex("--base", 40)?;
    let candidate = cursor.expect_hex("--candidate", 40)?;
    cursor.finish()?;
    if base == candidate {
        return Err("Candidate must advance the reviewed base.".into());
    }
    let state = common_dir(&root)?.join("coordinated-releases");
    let _lock = lock(&state)?;
    require_owner(&state, None)?;
    let head = validate_checkout(&root, RUNNER)?;
    if head != candidate
        || revision(&root, &format!("{candidate}^{{commit}}"))? != candidate
        || !is_ancestor(&root, base, candidate)?
    {
        return Err("Primary main must be the exact reviewed fast-forward candidate.".into());
    }
    let app = configured_app(&root)?
        .ok_or_else(|| format!("Set local {APP_CONFIG} to the trusted App ID."))?;
    require_remote_main(&root, base)?;
    let audit = require_attestation(&root, base, candidate, app)?;
    require_remote_main(&root, base)?;
    let update = format!("{candidate}:refs/heads/main");
    push_main(&root, base, Some(&audit), &["push", "origin", &update])?;
    if let Err(error) = require_remote_main(&root, candidate) {
        return Err(format!("Could not verify the promoted commit: {error}"));
    }
    Ok(format!(
        "Promoted checked candidate {candidate} from {base}."
    ))
}

pub(super) fn stage_release_candidate(root: &Path, candidate: &str) -> Result<String> {
    let remote_ref = format!("refs/heads/candidates/{candidate}");
    let found = git(root, &["ls-remote", "--refs", "origin", &remote_ref])?;
    if found.is_empty() {
        run(
            root,
            "git",
            &["push", "origin", &format!("{candidate}:{remote_ref}")],
        )?;
    } else if found != format!("{candidate}\t{remote_ref}") {
        return Err("Release candidate ref already points elsewhere.".into());
    }
    Ok(remote_ref)
}

pub(super) fn require_reserved(state: &Path, reservation: &Reservation) -> Result<()> {
    if read_reservation(state)?.as_ref() != Some(reservation) {
        return Err("No matching durable release reservation to recover.".into());
    }
    Ok(())
}

pub(super) fn clear_for_verified_release(state: &Path, reservation: &Reservation) -> Result<()> {
    if let Some(existing) = read_reservation(state)?
        && existing.operation == reservation.operation
    {
        return clear(state, reservation);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::impact::workspace::ScratchDir;
    use serde_json::json;

    const CANDIDATE: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const BASE: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    #[test]
    fn promotion_reservation_survives_lock_reopen_and_requires_exact_recovery() -> Result<()> {
        let scratch = ScratchDir::new("BonsaiPromotionReservation")?;
        let state = &scratch.0.join("coordinated-releases");
        let first = lock(state)?;
        assert!(lock(state).is_err());
        let reservation = Reservation {
            operation: "release-one".into(),
            commit: CANDIDATE.into(),
            tag: "v0.3.16".into(),
        };
        reserve(state, &reservation)?;
        drop(first);
        let _next = lock(state)?;
        assert!(require_owner(state, None).is_err());
        assert!(require_owner(state, Some("release-two")).is_err());
        require_owner(state, Some("release-one"))?;
        reserve(state, &reservation)?;
        require_reserved(state, &reservation)?;
        #[cfg(windows)]
        {
            assert!(check_reserved_main(&scratch.0, BASE, std::iter::empty()).is_err());
            assert_eq!(
                check_reserved_main(&scratch.0, CANDIDATE, std::iter::empty())?,
                Some(reservation.tag.clone())
            );
            assert!(
                check_reserved_main(
                    &scratch.0,
                    CANDIDATE,
                    std::iter::once(("refs/tags/v0.3.16", BASE)),
                )
                .is_err()
            );
            assert_eq!(
                check_reserved_main(
                    &scratch.0,
                    CANDIDATE,
                    std::iter::once(("refs/tags/v0.3.16", CANDIDATE)),
                )?,
                Some(reservation.tag.clone())
            );
        }
        let wrong = Reservation {
            commit: BASE.into(),
            ..reservation
        };
        assert!(clear(state, &wrong).is_err());
        let reservation = Reservation {
            commit: CANDIDATE.into(),
            ..wrong
        };
        clear(state, &reservation)?;
        #[cfg(windows)]
        assert_eq!(
            check_reserved_main(&scratch.0, CANDIDATE, std::iter::empty())?,
            None
        );
        require_owner(state, None)
    }

    #[test]
    fn promotion_requires_the_base_advertised_in_the_actual_push() -> Result<()> {
        let expected = std::ffi::OsStr::new(BASE);
        assert!(check_advertised_base(Some(expected), CANDIDATE).is_err());
        check_advertised_base(Some(expected), BASE)
    }

    #[test]
    fn promotion_requires_the_expected_app_exact_base_and_fresh_audit() -> Result<()> {
        let summary = json!({
            "schemaVersion": 1, "candidate": CANDIDATE, "base": BASE,
            "runId": 17, "runAttempt": 2, "auditCompletedAt": "1970-01-01T00:00:00Z"
        });
        let fixture = json!({
            "total_count": 1,
            "check_runs": [{
                "name": CHECK_NAME, "head_sha": CANDIDATE, "status": "completed",
                "conclusion": "success", "external_id": "runner-candidate-v1:17:2",
                "app": {"id": 3}, "output": {"summary": summary.to_string()}
            }]
        });
        let checks = || serde_json::from_value(fixture.clone()).map_err(|error| error.to_string());
        verify_check(checks()?, BASE, CANDIDATE, 3, 3600)?;
        assert!(verify_check(checks()?, BASE, CANDIDATE, 4, 3600).is_err());
        assert!(verify_check(checks()?, CANDIDATE, CANDIDATE, 3, 3600).is_err());
        assert!(verify_check(checks()?, BASE, CANDIDATE, 3, 3601).is_err());
        Ok(())
    }
}
