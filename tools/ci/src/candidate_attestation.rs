//! Verify a trusted hosted candidate attempt before issuing its App check.

use std::ffi::OsString;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::{Value, json};

use crate::Result;

use super::release_prerequisites::{self, REPOSITORY, Run};

const USAGE: &str =
    "Usage: bonsai-ci candidate-attest --base SHA --candidate SHA --run-id ID --app-id ID";
const WORKFLOW: &str = "candidate-sanity.yml";
const CHECK: &str = "Runner candidate sanity";
const AUDIT: &str = "Candidate dependency audit / audit";
const SOURCE: &str = "Candidate dependency audit / actions-lock";

struct Request<'a> {
    base: &'a str,
    candidate: &'a str,
    run_id: u64,
    app_id: u64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Receipt<'a> {
    schema_version: u8,
    candidate: &'a str,
    base: &'a str,
    run_id: u64,
    run_attempt: u64,
    audit_completed_at: String,
}

fn reviewed_run(value: Value, request: &Request<'_>) -> Result<Run> {
    let run: Run = serde_json::from_value(value).map_err(|error| error.to_string())?;
    run.verify_identity(REPOSITORY, WORKFLOW, request.base, "workflow_dispatch")?;
    let title = format!(
        "Candidate sanity {} from {}",
        request.candidate, request.base
    );
    if run.id != request.run_id
        || run.display_title.as_deref() != Some(title.as_str())
        || !run.succeeded()?
    {
        return Err("The exact candidate workflow run has not passed.".into());
    }
    Ok(run)
}

pub(super) fn audit_time_seconds(value: &str) -> Option<u64> {
    let bytes = value.as_bytes();
    if bytes.len() != 20
        || !bytes.iter().enumerate().all(|(index, byte)| match index {
            4 | 7 => *byte == b'-',
            10 => *byte == b'T',
            13 | 16 => *byte == b':',
            19 => *byte == b'Z',
            _ => byte.is_ascii_digit(),
        })
    {
        return None;
    }
    let [year, month, day, hour, minute, second]: [u64; 6] = [
        value[0..4].parse().ok()?,
        value[5..7].parse().ok()?,
        value[8..10].parse().ok()?,
        value[11..13].parse().ok()?,
        value[14..16].parse().ok()?,
        value[17..19].parse().ok()?,
    ];
    if year < 1970 || !(1..=12).contains(&month) || hour >= 24 || minute >= 60 || second >= 60 {
        return None;
    }
    let leap = year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400));
    let months = [
        31,
        28 + u64::from(leap),
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ];
    let index = usize::try_from(month - 1).ok()?;
    if !(1..=months[index]).contains(&day) {
        return None;
    }
    let leaps_through = |year: u64| year / 4 - year / 100 + year / 400;
    let year_days = (year - 1970) * 365 + leaps_through(year - 1) - leaps_through(1969);
    let days = year_days + months[..index].iter().sum::<u64>() + day - 1;
    Some(days * 86_400 + hour * 3_600 + minute * 60 + second)
}

pub(super) fn require_fresh_audit(value: &str, now_seconds: u64) -> Result<()> {
    let age = audit_time_seconds(value)
        .and_then(|completed| now_seconds.checked_sub(completed))
        .ok_or("Candidate dependency audit timestamp is invalid or in the future.")?;
    if age > 3_600 {
        return Err("Candidate dependency audit exceeds its one-hour freshness allowance.".into());
    }
    Ok(())
}

fn require_main(value: &Value, base: &str) -> Result<()> {
    if value["ref"] != "refs/heads/main"
        || value["object"]["type"] != "commit"
        || value["object"]["sha"] != base
    {
        return Err("Runner main advanced; hold this candidate for new validation.".into());
    }
    Ok(())
}

fn verified_receipt<'a>(
    request: &Request<'a>,
    fetch: &mut (impl FnMut(&str) -> Result<Value> + ?Sized),
) -> Result<Receipt<'a>> {
    require_main(&fetch("git/ref/heads/main")?, request.base)?;
    let route = format!("actions/runs/{}", request.run_id);
    let run = reviewed_run(fetch(&route)?, request)?;
    let jobs = release_prerequisites::read_attempt_jobs(&run, request.base, fetch)?;
    for (job, step) in [
        ("Candidate plan", "Bind and route the exact candidate"),
        (
            "Candidate plan",
            "Check candidate workflow startup and syntax with reviewed policy",
        ),
        (
            "Candidate verdict",
            "Require every selected candidate check",
        ),
        (
            SOURCE,
            "Verify every candidate workflow lock and upstream repository identity",
        ),
        (AUDIT, "Verify the candidate dependency checkout"),
        (
            AUDIT,
            "Check the complete workspace lockfile against fresh advisories",
        ),
        (
            AUDIT,
            "Check the independent SDK reader lockfile against fresh advisories",
        ),
        (
            AUDIT,
            "Check the independent ZwZ2 tokenizer lockfile against fresh advisories",
        ),
        (
            AUDIT,
            "Select the source commit of the distributed Prism bundle",
        ),
        (AUDIT, "Check out the exact Prism source lockfile"),
        (
            AUDIT,
            "Check the distributed Prism lockfile against fresh advisories",
        ),
    ] {
        release_prerequisites::require_job(&jobs, job, step)?;
    }
    let audit_completed_at = release_prerequisites::named_job(&jobs, AUDIT)?
        .completed_at
        .as_deref()
        .ok_or("Candidate dependency audit lacks a completion timestamp.")?;
    Ok(Receipt {
        schema_version: 1,
        candidate: request.candidate,
        base: request.base,
        run_id: request.run_id,
        run_attempt: run.run_attempt,
        audit_completed_at: audit_completed_at.into(),
    })
}

fn admitted_check(check: &Value, payload: &Value, app_id: u64) -> Result<u64> {
    if check["name"] != CHECK
        || check["head_sha"] != payload["head_sha"]
        || check["external_id"] != payload["external_id"]
        || check["output"]["summary"] != payload["output"]["summary"]
        || check["status"] != "completed"
        || check["conclusion"] != "success"
        || check["app"]["id"] != app_id
    {
        return Err(
            "The candidate check disagrees with the verified attempt or issuing App.".into(),
        );
    }
    check["id"]
        .as_u64()
        .filter(|id| *id > 0)
        .ok_or_else(|| "The candidate check lacks a valid ID.".into())
}

fn prior_check(value: Value, payload: &Value, app_id: u64) -> Result<Option<u64>> {
    let list = value["check_runs"]
        .as_array()
        .ok_or("Candidate check inventory is missing.")?;
    if value["total_count"]
        .as_u64()
        .and_then(|count| usize::try_from(count).ok())
        != Some(list.len())
    {
        return Err("Candidate check inventory is incomplete.".into());
    }
    let mut prior = list.iter().filter(|check| {
        check["external_id"] == payload["external_id"] && check["app"]["id"] == app_id
    });
    match (prior.next(), prior.next()) {
        (None, None) => Ok(None),
        (Some(check), None) => admitted_check(check, payload, app_id).map(Some),
        _ => Err("Candidate check was issued more than once for this attempt.".into()),
    }
}

fn attest(
    request: &Request<'_>,
    mut fetch: impl FnMut(&str) -> Result<Value>,
    issue: impl FnOnce(&Value) -> Result<Value>,
    now_seconds: impl FnOnce() -> Result<u64>,
) -> Result<String> {
    let receipt = verified_receipt(request, &mut fetch)?;
    let summary = serde_json::to_string(&receipt).map_err(|error| error.to_string())?;
    let payload = json!({
        "name": CHECK,
        "head_sha": request.candidate,
        "status": "completed",
        "conclusion": "success",
        "details_url": format!("https://github.com/{REPOSITORY}/actions/runs/{}", request.run_id),
        "external_id": format!("runner-candidate-v1:{}:{}", receipt.run_id, receipt.run_attempt),
        "output": {"title": "Required candidate checks passed", "summary": summary}
    });
    let route = format!(
        "commits/{}/check-runs?check_name=Runner%20candidate%20sanity&app_id={}&filter=all&per_page=100",
        request.candidate, request.app_id
    );
    let prior = prior_check(fetch(&route)?, &payload, request.app_id)?;
    let current = reviewed_run(fetch(&format!("actions/runs/{}", request.run_id))?, request)?;
    if current.run_attempt != receipt.run_attempt {
        return Err("Candidate attempt changed while its checks were verified.".into());
    }
    require_main(&fetch("git/ref/heads/main")?, request.base)?;
    require_fresh_audit(&receipt.audit_completed_at, now_seconds()?)?;
    let check_id = if let Some(id) = prior {
        id
    } else {
        match issue(&payload) {
            Ok(check) => admitted_check(&check, &payload, request.app_id)?,
            Err(error) => prior_check(fetch(&route)?, &payload, request.app_id)?.ok_or(error)?,
        }
    };
    Ok(format!(
        "Candidate {} attested by check {check_id}, workflow run {} attempt {}.",
        request.candidate, receipt.run_id, receipt.run_attempt
    ))
}

pub(super) fn run(arguments: &[OsString]) -> Result<String> {
    let mut cursor = super::ArgCursor::new(arguments, USAGE);
    cursor.skip_command()?;
    let base = cursor.expect_hex("--base", 40)?;
    let candidate = cursor.expect_hex("--candidate", 40)?;
    cursor.expect_flag("--run-id")?;
    let run_id = cursor.next_u64()?;
    cursor.expect_flag("--app-id")?;
    let app_id = cursor.next_u64()?;
    cursor.finish()?;
    if base == candidate || run_id == 0 || app_id == 0 {
        return Err(USAGE.into());
    }
    let request = Request {
        base,
        candidate,
        run_id,
        app_id,
    };
    with_api(&request)
}

#[cfg(feature = "github-api")]
fn with_api(request: &Request<'_>) -> Result<String> {
    let token = std::env::var("BONSAI_CANDIDATE_APP_TOKEN")
        .ok()
        .filter(|token| !token.is_empty())
        .ok_or("Set BONSAI_CANDIDATE_APP_TOKEN in the separate issuer environment.")?;
    let agent = super::github_agent();
    let issuer = "bonsai-candidate-issuer";
    let api = format!("https://api.github.com/repos/{REPOSITORY}");
    attest(
        request,
        |route| {
            super::github_get_json(
                &agent,
                &format!("{api}/{route}"),
                &token,
                issuer,
                "Candidate verifier API request failed.",
                "Candidate verifier response unavailable.",
                "Malformed candidate verifier response.",
            )
        },
        |payload| {
            let body = serde_json::to_vec(payload).map_err(|error| error.to_string())?;
            let mut response = agent
                .post(format!("{api}/check-runs"))
                .header("Authorization", &format!("Bearer {token}"))
                .header("User-Agent", issuer)
                .header("Accept", "application/vnd.github+json")
                .header("Content-Type", "application/json")
                .send(body.as_slice())
                .map_err(|error| {
                    format!(
                        "Candidate check issuance failed ({}).",
                        super::sanitize_github_error(&error)
                    )
                })?;
            let bytes = super::read_bounded_github_body(
                response.body_mut().as_reader(),
                super::MAX_GITHUB_RESPONSE_BYTES,
            )
            .map_err(|_| "Candidate check issuance response unavailable.")?;
            serde_json::from_slice(&bytes)
                .map_err(|_| "Malformed candidate check issuance response.".into())
        },
        current_time,
    )
}

#[cfg(not(feature = "github-api"))]
fn with_api(request: &Request<'_>) -> Result<String> {
    attest(
        request,
        |_| Err("GitHub API support is disabled in this check-only configuration.".into()),
        |_| Err("GitHub API support is disabled in this check-only configuration.".into()),
        current_time,
    )
}

fn current_time() -> Result<u64> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: &str = "1111111111111111111111111111111111111111";
    const CANDIDATE: &str = "2222222222222222222222222222222222222222";
    const COMPLETED_AT: &str = "2026-12-01T23:00:00Z";

    fn successful_run() -> Value {
        json!({
            "id": 7, "run_attempt": 1, "head_sha": BASE, "head_branch": "main",
            "path": ".github/workflows/candidate-sanity.yml",
            "event": "workflow_dispatch", "status": "completed", "conclusion": "success",
            "display_title": format!("Candidate sanity {CANDIDATE} from {BASE}"),
            "repository": {"full_name": REPOSITORY},
            "head_repository": {"full_name": REPOSITORY}
        })
    }

    fn job(id: u64, name: &str, steps: &[&str]) -> Value {
        let steps: Vec<_> = steps
            .iter()
            .map(|step| json!({"name": step, "status": "completed", "conclusion": "success"}))
            .collect();
        json!({
            "id": id, "run_id": 7, "run_attempt": 1, "head_sha": BASE, "name": name,
            "status": "completed", "conclusion": "success", "completed_at": COMPLETED_AT,
            "steps": steps
        })
    }

    #[test]
    fn candidate_audit_freshness_accepts_only_valid_nonfuture_hours() -> Result<()> {
        let time = audit_time_seconds(COMPLETED_AT).ok_or("Expected valid date.")?;
        require_fresh_audit(COMPLETED_AT, time)?;
        require_fresh_audit(COMPLETED_AT, time + 3_600)?;
        assert!(require_fresh_audit(COMPLETED_AT, time - 1).is_err());
        assert!(require_fresh_audit(COMPLETED_AT, time + 3_601).is_err());
        assert_eq!(audit_time_seconds("1970-01-01T00:00:00Z"), Some(0));
        assert!(audit_time_seconds("2025-02-29T00:00:00Z").is_none());
        assert!(audit_time_seconds("2024-02-29T00:00:00Z").is_some());
        Ok(())
    }

    #[test]
    fn issues_only_an_exact_fresh_attempt_with_four_independent_audits() -> Result<()> {
        let request = Request {
            base: BASE,
            candidate: CANDIDATE,
            run_id: 7,
            app_id: 13,
        };
        let completed = audit_time_seconds(COMPLETED_AT).ok_or("Expected valid date.")?;
        for (bad_title, skipped_audit, changed_attempt, advanced_main) in [
            (false, None, false, false),
            (true, None, false, false),
            (false, Some(3_usize), false, false),
            (false, Some(6), false, false),
            (false, None, true, false),
            (false, None, false, true),
        ] {
            let should_issue =
                !(bad_title || skipped_audit.is_some() || changed_attempt || advanced_main);
            let mut run_reads = 0;
            let mut main_reads = 0;
            let mut issued = false;
            let result = attest(
                &request,
                |route| {
                    if route == "git/ref/heads/main" {
                        main_reads += 1;
                        let head = if advanced_main && main_reads == 2 {
                            CANDIDATE
                        } else {
                            BASE
                        };
                        return Ok(
                            json!({"ref": "refs/heads/main", "object": {"type": "commit", "sha": head}}),
                        );
                    }
                    if route == "actions/runs/7" {
                        run_reads += 1;
                        let mut run = successful_run();
                        if bad_title {
                            run["display_title"] = json!("A different candidate");
                        }
                        if changed_attempt && run_reads == 2 {
                            run["run_attempt"] = json!(2);
                        }
                        return Ok(run);
                    }
                    if route == "actions/runs/7/attempts/1/jobs?per_page=100&page=1" {
                        let mut audit = job(
                            4,
                            AUDIT,
                            &[
                                "Verify the candidate dependency checkout",
                                "Check the complete workspace lockfile against fresh advisories",
                                "Check the independent SDK reader lockfile against fresh advisories",
                                "Check the independent ZwZ2 tokenizer lockfile against fresh advisories",
                                "Select the source commit of the distributed Prism bundle",
                                "Check out the exact Prism source lockfile",
                                "Check the distributed Prism lockfile against fresh advisories",
                            ],
                        );
                        if let Some(index) = skipped_audit {
                            audit["steps"][index]["conclusion"] = json!("skipped");
                        }
                        return Ok(json!({"total_count": 4, "jobs": [
                            job(1, "Candidate plan", &[
                                "Bind and route the exact candidate",
                                "Check candidate workflow startup and syntax with reviewed policy",
                            ]),
                            job(2, "Candidate verdict", &["Require every selected candidate check"]),
                            job(3, SOURCE, &["Verify every candidate workflow lock and upstream repository identity"]),
                            audit
                        ]}));
                    }
                    assert!(route.starts_with(&format!("commits/{CANDIDATE}/check-runs?")));
                    Ok(json!({"total_count": 0, "check_runs": []}))
                },
                |payload| {
                    issued = true;
                    assert_eq!(payload["head_sha"], CANDIDATE);
                    assert_eq!(payload["external_id"], "runner-candidate-v1:7:1");
                    let summary: Value = serde_json::from_str(
                        payload["output"]["summary"]
                            .as_str()
                            .ok_or("Missing receipt.")?,
                    )
                    .map_err(|error| error.to_string())?;
                    assert_eq!(summary["candidate"], CANDIDATE);
                    assert_eq!(summary["base"], BASE);
                    assert_eq!(summary["auditCompletedAt"], COMPLETED_AT);
                    let mut response = payload.clone();
                    response["id"] = json!(11);
                    response["app"] = json!({"id": 13});
                    Ok(response)
                },
                || Ok(completed),
            );
            assert_eq!(issued, should_issue, "{result:?}");
            assert_eq!(result.is_ok(), should_issue, "{result:?}");
        }
        Ok(())
    }
}
