use super::*;
use bonsai_artifacts::{ArtifactError, VerifiedFile};
use bonsai_cpu_policy::{bonsai25_model_artifact, context::MODEL_CONTEXT_TOKENS};
use std::time::Instant;

const PTQ1: Bonsai25Variant = Bonsai25Variant::Ptq1;
const PQ2: Bonsai25Variant = Bonsai25Variant::Pq2;
const INITIAL: &str = "initial-ptq1";
const FRESH: &str = "fresh-ptq1";
const RECOVERY: &str = "explicit-pq2-recovery";
const CONTEXT_ERROR: &[u8] = br#"{"error":{"code":"context_length_exceeded"}}"#;

fn excess_context_request(context_tokens: usize) -> Value {
    assert!((1..=MODEL_CONTEXT_TOKENS).contains(&context_tokens));
    // Keep the text body below the canonical byte cap. Only the owned
    // runtime's count and the typed rejection establish context overflow.
    let content = " 7".repeat(context_tokens);
    short_request(json!([{"role":"user", "content":content}]), false)
}

fn context_rejection(bytes: &[u8]) -> Value {
    let (head, body) = response(bytes, "HTTP/1.1 413 Content Too Large");
    assert_eq!(body, CONTEXT_ERROR);
    let length = format!("Content-Length: {}", body.len());
    for header in [
        "Content-Type: application/json",
        "Connection: close",
        "Cache-Control: no-store",
        "X-Content-Type-Options: nosniff",
        &length,
    ] {
        assert_eq!(
            head.lines()
                .filter(|line| line.eq_ignore_ascii_case(header))
                .count(),
            1
        );
    }
    json!({"httpStatus":413,"code":"context_length_exceeded","responseBytes":body.len()})
}

async fn replay(port: u16, credential: &str, body: &Value) -> Value {
    stream_observation(
        &streamed_response(&exchange(port, credential, body).await),
        SHORT_COMPLETION_CAP,
    )
}

async fn interrupt(data: &Path, evidence: &Path, report: &mut Value, body: &Value) {
    begin_owner(report, evidence, INITIAL);
    let owner = start(data, evidence, report, PTQ1, None).await;
    let context_tokens = owner.context_tokens();
    let port = owner.port();
    let credential = key(&owner);
    let running = spawn_local(owner.run(pending::<io::Result<()>>()));

    report["phase"] = json!("count-context-rejection");
    save_acceptance_report(evidence, report);
    let excess = excess_context_request(context_tokens);
    report["contextRejection"] = context_rejection(&exchange(port, &credential, &excess).await);
    report["phase"] = json!("initial-ptq1-stream");
    save_acceptance_report(evidence, report);
    report["initialStream"] = replay(port, &credential, body).await;
    report["phase"] = json!("interrupt-ptq1");
    save_acceptance_report(evidence, report);

    let client = connect(port, &credential, &stalled_request()).await;
    let (client, content_bytes) = timeout(WAIT, read_until_content(client)).await.unwrap();
    report["interruptedStream"] = json!({"observedVisiblePrefixBytes":content_bytes});
    save_acceptance_report(evidence, report);
    drop(client);
    let finished = timeout(STOP_WAIT, running).await.unwrap().unwrap().unwrap();
    let probe = TcpStream::connect(("127.0.0.1", port)).await;
    power::finish(&mut report["ownerPower"][INITIAL]);
    save_acceptance_report(evidence, report);
    report["initialCleanup"] = cleanup_observation(&finished, RunExit::AdmissionClosed, probe);
    save_acceptance_report(evidence, report);
}

async fn replay_owner(
    data: &Path,
    evidence: &Path,
    report: &mut Value,
    phase: &str,
    variant: Bonsai25Variant,
    body: &Value,
) {
    begin_owner(report, evidence, phase);
    let owner = start(data, evidence, report, variant, None).await;
    let port = owner.port();
    let credential = key(&owner);
    let (stop, stopped) = oneshot::channel();
    let running = spawn_local(owner.run(async { stopped.await.map_err(io::Error::other) }));
    report["replays"][phase]["stream"] = replay(port, &credential, body).await;
    save_acceptance_report(evidence, report);
    stop.send(()).unwrap();
    let finished = timeout(STOP_WAIT, running).await.unwrap().unwrap().unwrap();
    let probe = TcpStream::connect(("127.0.0.1", port)).await;
    power::finish(&mut report["ownerPower"][phase]);
    save_acceptance_report(evidence, report);
    report["replays"][phase]["cleanup"] = cleanup_observation(&finished, RunExit::Shutdown, probe);
    save_acceptance_report(evidence, report);
}

fn verify_model_files(data: &Path, evidence: &Path, report: &mut Value, deadline: Instant) {
    for variant in [PTQ1, PQ2] {
        let artifact = bonsai25_model_artifact(data, variant).unwrap();
        let guard =
            VerifiedFile::verify_with(&artifact.path, artifact.bytes, &artifact.sha256, || {
                if Instant::now() >= deadline {
                    Err(ArtifactError::Cancelled)
                } else {
                    Ok(())
                }
            })
            .unwrap();
        report["finalModels"][variant.as_str()] =
            json!({"bytes":artifact.bytes,"sha256":artifact.sha256});
        save_acceptance_report(evidence, report);
        drop(guard);
    }
}

pub(super) fn run(data: &Path, evidence: &Path, report: &mut Value, budget: Duration) {
    let deadline = Instant::now() + budget;
    power::begin(report);
    save_acceptance_report(evidence, report);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_timed(deadline.saturating_duration_since(Instant::now()), async {
            let body = short_request(json!([{"role":"user", "content":"Name a flower."}]), true);
            interrupt(data, evidence, report, &body).await;
            replay_owner(data, evidence, report, FRESH, PTQ1, &body).await;
            replay_owner(data, evidence, report, RECOVERY, PQ2, &body).await;
            report["phase"] = json!("verify-final-models");
            save_acceptance_report(evidence, report);
            verify_model_files(data, evidence, report, deadline);
            assert!(Instant::now() < deadline);
        });
    }));
    for observation in report["ownerPower"].as_object_mut().unwrap().values_mut() {
        if observation["powerAfter"].is_null() {
            power::finish(observation);
            observation["powerAfterScope"] = json!("case-return-cleanup-unconfirmed");
        }
    }
    power::finish(report);
    let completed = result.is_ok() && Instant::now() < deadline;
    if completed {
        report["phase"] = json!("completed");
        report["passed"] = json!(true);
        report["allRequestedWorkloadsPassed"] = json!(true);
    }
    save_acceptance_report(evidence, report);
    if let Err(failure) = result {
        std::panic::resume_unwind(failure);
    }
    assert!(completed, "PTQ1 service case exhausted its allowance.");
}

#[test]
fn context_probe_reaches_exact_count_within_canonical_cap() {
    const PORT: u16 = 12345;
    let key = "a".repeat(64);
    let body = serde_json::to_vec(&excess_context_request(MODEL_CONTEXT_TOKENS)).unwrap();
    let policy =
        bonsai_broker::RequestPolicy::with_context_tokens(PORT, &key, MODEL_CONTEXT_TOKENS)
            .unwrap();
    let (head, ()) = http::Request::post("/v1/chat/completions")
        .version(http::Version::HTTP_11)
        .header("host", format!("127.0.0.1:{PORT}"))
        .header("authorization", format!("Bearer {key}"))
        .header("content-type", "application/json")
        .header("content-length", body.len())
        .body(())
        .unwrap()
        .into_parts();
    let pending = policy.check_head(&head).unwrap().prepare(&body).unwrap();
    assert!(matches!(
        pending.admit(|_| Ok(MODEL_CONTEXT_TOKENS)),
        Err(bonsai_broker::Rejection::ContextLimit)
    ));
}
