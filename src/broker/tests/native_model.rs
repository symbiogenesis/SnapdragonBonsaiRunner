//! Opt-in actual-model application acceptance. Ordinary suites never load weights.
#![cfg(windows)]
#![forbid(unsafe_code)]
#![expect(
    clippy::unwrap_used,
    reason = "Acceptance assertions must fail loudly."
)]

use bonsai_broker::{
    launcher::{LaunchConfig, LaunchedService},
    runtime::{BackendResources, RunExit, RunReport},
};
use bonsai_cpu_policy::{
    Bonsai25Variant, DaisyRoseLoraArtifact, DaisyRoseLoraLock, parse_daisyrose_lora_lock,
};
use serde_json::{Value, json};
use std::{
    env, ffi::OsString, fs, future::pending, io, net::TcpListener, path::Path, time::Duration,
};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::TcpStream,
    sync::oneshot,
    task::{LocalSet, spawn_local},
    time::timeout,
};

#[path = "native_model/harness.rs"]
mod harness;
#[path = "native_model/power.rs"]
mod power;
#[path = "native_model/ptq1.rs"]
mod ptq1;
use harness::*;

const BONSAI25_CASE: &str = "pinned_bonsai25_pq2_row4_streams_recovers_and_restarts";
const BONSAI25_PROFILE: &str = "bonsai25-pq2-no-adapter-row4";
const DAISYROSE_CASE: &str = "pinned_bonsai25_pq2_row4_daisyrose_serves_default_and_zero";
const DAISYROSE_PROFILE: &str = "bonsai25-pq2-daisyrose-row4";
const PTQ1_CASE: &str = "pinned_bonsai25_ptq1_row4_restarts_and_recovers_to_pq2";
const PTQ1_PROFILE: &str = "bonsai25-ptq1-no-adapter-row4";
const BONSAI25_ROW_WORKERS: u8 = 4;
const CASE_BUDGET: Duration = Duration::from_mins(4);
const WAIT: Duration = Duration::from_mins(10);
const EXTENDED_COMPLETION_CAP: u32 = 4096;
const SHORT_COMPLETION_CAP: u32 = 4;
const STOP_WAIT: Duration = Duration::from_secs(30);

fn whole_job_budget_setting(setting: Option<&str>) -> Option<Duration> {
    let Some(setting) = setting else {
        return Some(Duration::from_mins(5));
    };
    if setting.is_empty()
        || setting.starts_with('0')
        || !setting.bytes().all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    let seconds = setting.parse::<u64>().ok()?;
    (300..=900)
        .contains(&seconds)
        .then_some(Duration::from_secs(seconds))
}

fn whole_job_budget() -> Duration {
    whole_job_budget_setting(env::var("BONSAI_NATIVE_WHOLE_JOB_SECONDS").ok().as_deref()).unwrap()
}

fn maximum_case_budget() -> Duration {
    whole_job_budget()
        .checked_sub(Duration::from_mins(1))
        .unwrap()
}

fn case_budget_setting(setting: Option<&str>, whole_job: Option<&str>) -> Option<Duration> {
    let maximum = whole_job_budget_setting(whole_job)?.checked_sub(Duration::from_mins(1))?;
    let setting = setting?;
    if setting.is_empty() || !setting.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let seconds = setting.parse::<u64>().ok()?;
    (1..=maximum.as_secs())
        .contains(&seconds)
        .then_some(Duration::from_secs(seconds))
}

fn case_budget() -> Duration {
    // Hosted preparation passes only the allowance left after owner-job setup.
    // Missing/malformed limits must never silently restore a fresh allowance.
    case_budget_setting(
        env::var("BONSAI_NATIVE_CASE_BUDGET_SECONDS")
            .ok()
            .as_deref(),
        env::var("BONSAI_NATIVE_WHOLE_JOB_SECONDS").ok().as_deref(),
    )
    .unwrap()
}

#[derive(Debug, PartialEq, Eq)]
struct StreamSummary {
    finish_reason: String,
    content_bytes: usize,
    completion_tokens: Option<u64>,
}

fn stream_observation(summary: &StreamSummary, cap: u32) -> Value {
    assert!(summary.content_bytes > 0);
    assert!(["length", "stop"].contains(&summary.finish_reason.as_str()));
    assert!(
        summary
            .completion_tokens
            .is_none_or(|count| count <= u64::from(cap))
    );
    json!({"requestedCompletionCap":cap, "finishReason":summary.finish_reason,
        "visibleContentBytes":summary.content_bytes,
        "reportedCompletionTokens":summary.completion_tokens})
}

fn cleanup_observation(
    report: &RunReport,
    expected: RunExit,
    listener_probe: io::Result<TcpStream>,
) -> Value {
    assert_eq!(report.exit, expected);
    assert!(matches!(
        expected,
        RunExit::Shutdown | RunExit::AdmissionClosed
    ));
    let exit = if expected == RunExit::Shutdown {
        "shutdown"
    } else {
        "admission-closed"
    };
    // LaunchedService::run returns success only after confirming the owned Job
    // empty. Only a refused connection verifies release of the frontend listener.
    assert!(
        listener_probe
            .as_ref()
            .is_err_and(|error| error.kind() == io::ErrorKind::ConnectionRefused),
        "Owner listener release requires connection refusal. Observed {listener_probe:?}."
    );
    json!({"exit":exit, "completedOperations":report.completed,
        "failedOperations":report.failed, "peakInFlight":report.peak_in_flight,
        "backendResources":backend_resource_observation(report.backend_resources),
        "ownedJobEmpty":true, "listenerReleased":true})
}

fn backend_resource_observation(resources: Option<BackendResources>) -> Value {
    resources.map_or(Value::Null, |resources| {
        let sampled = resources.sample_count > 0;
        json!({"successfulGuardSamples":resources.sample_count,
            "guardIntervalMilliseconds":250,
            "sampledPeakRootPrivateBytes":sampled.then_some(resources.sampled_peak_root_private_bytes),
            "sampledPeakRootWorkingSetBytes":sampled.then_some(resources.sampled_peak_root_working_set_bytes),
            "sampledMinimumSystemAvailablePhysicalBytes":resources.sampled_min_available_physical_bytes,
            "osLifetimePeakJobCommitBytes":resources.os_peak_job_commit_bytes,
            "osLifetimePeakRootWorkingSetBytes":resources.os_peak_root_working_set_bytes,
            "scope":"Job commitment includes descendants and startup; root working sets include mapped residency and exclude descendants; sampled bounds cover serving guard observations only; residency and commitment are non-additive",
            "fullResourceGateQualified":false, "pagingQualified":false,
            "sustainedComfortQualified":false})
    })
}

#[test]
fn native_owned_resource_receipt_preserves_scopes_and_missing_queries() {
    assert_eq!(backend_resource_observation(None), Value::Null);
    let missing = backend_resource_observation(Some(BackendResources::default()));
    assert_eq!(missing["successfulGuardSamples"], 0);
    for field in [
        "sampledPeakRootPrivateBytes",
        "sampledPeakRootWorkingSetBytes",
        "sampledMinimumSystemAvailablePhysicalBytes",
        "osLifetimePeakJobCommitBytes",
        "osLifetimePeakRootWorkingSetBytes",
    ] {
        assert_eq!(missing[field], Value::Null);
    }
    let resources = BackendResources {
        sample_count: 2,
        sampled_peak_root_private_bytes: 40,
        sampled_peak_root_working_set_bytes: 90,
        sampled_min_available_physical_bytes: Some(1000),
        os_peak_job_commit_bytes: Some(150),
        os_peak_root_working_set_bytes: Some(110),
    };
    let report = RunReport {
        exit: RunExit::Shutdown,
        completed: 3,
        failed: 0,
        peak_in_flight: 1,
        backend_resources: Some(resources),
    };
    let retained = cleanup_observation(
        &report,
        RunExit::Shutdown,
        Err(io::ErrorKind::ConnectionRefused.into()),
    );
    let observed = &retained["backendResources"];
    assert_eq!(observed["successfulGuardSamples"], 2);
    assert_eq!(observed["sampledPeakRootPrivateBytes"], 40);
    assert_eq!(observed["sampledPeakRootWorkingSetBytes"], 90);
    assert_eq!(observed["sampledMinimumSystemAvailablePhysicalBytes"], 1000);
    assert_eq!(observed["osLifetimePeakJobCommitBytes"], 150);
    assert_eq!(observed["osLifetimePeakRootWorkingSetBytes"], 110);
    for field in [
        "fullResourceGateQualified",
        "pagingQualified",
        "sustainedComfortQualified",
    ] {
        assert_eq!(observed[field], false);
    }
    assert_eq!(retained["ownedJobEmpty"], true);
    assert_eq!(retained["listenerReleased"], true);
}

fn ci_only() {
    assert_eq!(env::var("GITHUB_ACTIONS").as_deref(), Ok("true"));
    assert_eq!(env::var("GITHUB_REF").as_deref(), Ok("refs/heads/main"));
    assert_eq!(env::consts::ARCH, "aarch64");
    let revision = env::var("GITHUB_SHA").unwrap();
    assert_eq!(revision.len(), 40);
    assert!(revision.bytes().all(|byte| byte.is_ascii_hexdigit()));
}

fn lifecycle_arguments(
    port: &str,
    variant: Bonsai25Variant,
    adapter_enabled: bool,
) -> Vec<OsString> {
    let workers = BONSAI25_ROW_WORKERS.to_string();
    [
        "--launch-development",
        "--require-native-sandbox",
        "--profile",
        "native-chat",
        "--frontend-port",
        "0",
        "--backend-port",
        port,
        "--native-row-workers",
        &workers,
        "--prefill-row-workers",
        &workers,
        "--bonsai-2-5",
        variant.as_str(),
        "--placement",
        "cpu",
        "--no-residual-direction",
        "--no-mmproj",
    ]
    .into_iter()
    .chain((!adapter_enabled).then_some("--no-daisyrose-lora"))
    .map(OsString::from)
    .collect()
}

fn configuration(
    data: &Path,
    evidence: &Path,
    variant: Bonsai25Variant,
    adapter_enabled: bool,
) -> LaunchConfig {
    // Production PID checks detect any race between releasing this reservation
    // and the child binding it. No existing listener is ever accepted.
    let reservation = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = reservation.local_addr().unwrap().port().to_string();
    drop(reservation);
    let mut args = lifecycle_arguments(&port, variant, adapter_enabled);
    args.extend(["--data-directory".into(), data.as_os_str().to_owned()]);
    args.push("--evidence-parent".into());
    args.push(evidence.as_os_str().to_owned());
    LaunchConfig::parse(args).unwrap()
}

async fn start(
    data: &Path,
    evidence: &Path,
    report: &mut Value,
    variant: Bonsai25Variant,
    expected_adapter: Option<&DaisyRoseLoraLock>,
) -> LaunchedService {
    let owner = timeout(
        WAIT,
        configuration(data, evidence, variant, expected_adapter.is_some())
            .start(pending::<io::Result<()>>()),
    )
    .await
    .unwrap()
    .unwrap();
    // Start returns after private readiness verifies the selected model digest
    // and both requested worker budgets.
    assert_eq!(owner.daisyrose_enabled(), expected_adapter.is_some());
    assert!(!owner.residual_projection_enabled());
    assert!(!owner.vision_enabled());
    let memory = owner.ready_backend_memory();
    let mut observation = json!({
        "phase": report["phase"],
        "verifiedModelSha256": variant.sha256(),
        "verifiedNativeRowWorkers": BONSAI25_ROW_WORKERS,
        "verifiedPrefillRowWorkers": BONSAI25_ROW_WORKERS,
        "contextTokens": owner.context_tokens(),
        "memoryAtReadiness": {
            "jobCommitLimitBytes": memory.job_commit_limit_bytes,
            "rootWorkingSetLimitBytes": memory.root_working_set_limit_bytes,
            "requiredAvailablePhysicalBytes": memory.required_available_physical_bytes,
            "osPeakJobCommitBytesThroughReadiness": memory.peak_job_commit_bytes,
            "rootPrivateBytes": memory.root_memory.map(|sample| sample.private_bytes),
            "rootWorkingSetBytes": memory.root_memory.map(|sample| sample.working_set_bytes),
            "systemAvailablePhysicalBytes": memory.available_physical_bytes,
        },
    });
    if let Some(lock) = expected_adapter {
        assert_eq!(owner.daisyrose_sha256(), Some(lock.sha256.as_str()));
        assert_eq!(owner.daisyrose_max_rank(), Some(lock.max_rank));
        assert_eq!(
            Some(owner.daisyrose_default_scale_tenths()),
            lock.default_scale_tenths
        );
        observation["daisyrose"] = json!({
            "sha256":lock.sha256, "maxRank":lock.max_rank,
            "defaultScaleTenths":lock.default_scale_tenths,
        });
    }
    report["authenticatedReadiness"]
        .as_array_mut()
        .unwrap()
        .push(observation);
    save_acceptance_report(evidence, report);
    owner
}

fn key(owner: &LaunchedService) -> String {
    // Never print credentials, raw HTTP requests, or the protected directory.
    let value = fs::read_to_string(owner.evidence_directory().join("frontend.key")).unwrap();
    value.trim().to_owned()
}

fn request(messages: Value, streaming: bool, limit: u32) -> Value {
    let mut body = json!({"stream": streaming, "max_completion_tokens": limit});
    body["messages"] = messages;
    body
}

fn short_request(messages: Value, streaming: bool) -> Value {
    let mut body = request(messages, streaming, SHORT_COMPLETION_CAP);
    body["enable_thinking"] = json!(false);
    body
}

async fn connect(port: u16, key: &str, body: &Value) -> TcpStream {
    try_connect(port, key, body).await.unwrap()
}

async fn try_connect(port: u16, key: &str, body: &Value) -> io::Result<TcpStream> {
    let bytes = serde_json::to_vec(body).unwrap();
    let mut stream = TcpStream::connect(("127.0.0.1", port)).await?;
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        bytes.len()
    );
    stream.write_all(head.as_bytes()).await?;
    stream.write_all(&bytes).await?;
    Ok(stream)
}

async fn exchange(port: u16, key: &str, body: &Value) -> Vec<u8> {
    timeout(WAIT, async {
        let stream = connect(port, key, body).await;
        let mut bytes = Vec::new();
        stream
            .take(4 * 1024 * 1024 + 1)
            .read_to_end(&mut bytes)
            .await
            .unwrap();
        assert!(bytes.len() <= 4 * 1024 * 1024);
        bytes
    })
    .await
    .unwrap()
}

fn response<'a>(bytes: &'a [u8], status: &str) -> (&'a str, &'a [u8]) {
    let end = bytes
        .array_windows()
        .position(|part| part == b"\r\n\r\n")
        .unwrap();
    let head = std::str::from_utf8(&bytes[..end]).unwrap();
    assert_eq!(head.lines().next(), Some(status));
    (head, &bytes[end + 4..])
}

fn stream_payload(bytes: &[u8]) -> Vec<u8> {
    let (head, mut body) = response(bytes, "HTTP/1.1 200 OK");
    assert!(
        head.lines()
            .any(|line| line.eq_ignore_ascii_case("Transfer-Encoding: chunked"))
    );
    let mut payload = Vec::new();
    loop {
        let end = body
            .array_windows()
            .position(|part| part == b"\r\n")
            .unwrap();
        let length = usize::from_str_radix(std::str::from_utf8(&body[..end]).unwrap(), 16).unwrap();
        body = &body[end + 2..];
        assert!(body.len() >= length + 2);
        payload.extend_from_slice(&body[..length]);
        assert_eq!(&body[length..length + 2], b"\r\n");
        body = &body[length + 2..];
        if length == 0 {
            break;
        }
    }
    assert_eq!(body, b"");
    payload
}

fn streamed_response(bytes: &[u8]) -> StreamSummary {
    let summary = parse_stream_response(bytes);
    assert!(summary.content_bytes > 0);
    summary
}

async fn prefix_line(reader: &mut BufReader<TcpStream>, limit: usize) -> String {
    let mut line = String::new();
    let count = reader
        .take(u64::try_from(limit + 1).unwrap())
        .read_line(&mut line)
        .await
        .unwrap();
    assert!(count > 0 && count <= limit && line.ends_with("\r\n"));
    line
}

async fn read_until_content(client: TcpStream) -> (BufReader<TcpStream>, usize) {
    let mut reader = BufReader::new(client);
    let mut header = String::new();
    loop {
        let line = prefix_line(&mut reader, 16 * 1024 - header.len()).await;
        header.push_str(&line);
        if line == "\r\n" {
            break;
        }
    }
    let (head, _) = response(header.as_bytes(), "HTTP/1.1 200 OK");
    for required in [
        "Content-Type: text/event-stream",
        "Transfer-Encoding: chunked",
    ] {
        assert!(head.lines().any(|line| line.eq_ignore_ascii_case(required)));
    }
    let mut payload = Vec::new();
    loop {
        let line = prefix_line(&mut reader, 32).await;
        let length = usize::from_str_radix(line.trim_end(), 16).unwrap();
        assert!(length > 0 && payload.len() + length <= 64 * 1024);
        let first = payload.len();
        payload.resize(first + length, 0);
        reader.read_exact(&mut payload[first..]).await.unwrap();
        let mut ending = [0; 2];
        reader.read_exact(&mut ending).await.unwrap();
        assert_eq!(&ending, b"\r\n");
        // A chunk may split either UTF-8 or an SSE record. Only parse complete
        // lines; incomplete text is retained until another chunk arrives.
        for bytes in payload.split_inclusive(|byte| *byte == b'\n') {
            if bytes.last() != Some(&b'\n') {
                continue;
            }
            let Ok(line) = std::str::from_utf8(bytes) else {
                continue;
            };
            let Some(data) = line.trim_end().strip_prefix("data: ") else {
                continue;
            };
            if let Ok(event) = serde_json::from_str::<Value>(data)
                && let Some(text) = event["choices"].as_array().and_then(|choices| {
                    choices.iter().find_map(|choice| {
                        choice["delta"]["content"]
                            .as_str()
                            .filter(|text| !text.is_empty())
                    })
                })
            {
                return (reader, text.len());
            }
        }
    }
}

fn stalled_request() -> Value {
    let mut body = request(
        json!([{"role":"user", "content":"Write a long, detailed story about a cedar forest. Develop several scenes, characters and a complete ending."}]),
        true,
        EXTENDED_COMPLETION_CAP,
    );
    // Preserve a large output reservation without spending the laptop budget
    // generating it. Stop follows the first visible prefix and a fixed pause.
    body["enable_thinking"] = json!(false);
    body
}

async fn supplied_history_acceptance(port: u16, credential: &str) -> Value {
    let history = json!([
        {"role":"user", "content":"Remember the word cedar."},
        {"role":"assistant", "content":"I will remember cedar.", "reasoning_content":"The supplied word is cedar."},
        {"role":"user", "content":"Write one sentence about cedar."}
    ]);
    stream_observation(
        &streamed_response(&exchange(port, credential, &short_request(history, true)).await),
        SHORT_COMPLETION_CAP,
    )
}

fn begin_owner(report: &mut Value, evidence: &Path, phase: &str) {
    report["phase"] = json!(phase);
    power::begin(&mut report["ownerPower"][phase]);
    save_acceptance_report(evidence, report);
}

async fn acceptance(data: &Path, evidence: &Path, report: &mut Value) {
    const INITIAL: &str = "initial-owner-startup";
    power::begin(report);
    begin_owner(report, evidence, INITIAL);
    let owner = start(data, evidence, report, Bonsai25Variant::Pq2, None).await;
    let port = owner.port();
    let credential = key(&owner);
    let (stop, stopped) = oneshot::channel();
    let running = spawn_local(owner.run(async { stopped.await.map_err(io::Error::other) }));
    report["phase"] = json!("supplied-history");
    save_acceptance_report(evidence, report);
    report["suppliedHistoryStream"] = supplied_history_acceptance(port, &credential).await;
    save_acceptance_report(evidence, report);

    report["extendedWorkload"] = skipped_workload();
    report["phase"] = json!("initial-owner-stop");
    save_acceptance_report(evidence, report);
    stop.send(()).unwrap();
    let stopped_report = timeout(STOP_WAIT, running).await.unwrap().unwrap().unwrap();
    let listener_probe = TcpStream::connect(("127.0.0.1", port)).await;
    power::finish(&mut report["ownerPower"][INITIAL]);
    save_acceptance_report(evidence, report);
    report["initialCleanup"] =
        cleanup_observation(&stopped_report, RunExit::Shutdown, listener_probe);
    save_acceptance_report(evidence, report);

    report["stalledConsumerWorkload"] = skipped_workload();
    fresh_owner_recovery(data, evidence, report).await;
    report["phase"] = json!("completed");
    report["lifecyclePassed"] = json!(true);
    report["allRequestedWorkloadsPassed"] = json!(true);
    report["passed"] = json!(true);
    power::finish(report);
    save_acceptance_report(evidence, report);
}

async fn fresh_owner_recovery(data: &Path, evidence: &Path, report: &mut Value) {
    const ABANDONED: &str = "fresh-owner-abandonment";
    const FRESH: &str = "fresh-owner-complete-stream-and-cleanup";
    begin_owner(report, evidence, ABANDONED);
    let owner = start(data, evidence, report, Bonsai25Variant::Pq2, None).await;
    let port = owner.port();
    let credential = key(&owner);
    let running = spawn_local(owner.run(pending::<io::Result<()>>()));
    let long = stalled_request();
    let client = connect(port, &credential, &long).await;
    let (client, content_bytes) = timeout(WAIT, read_until_content(client)).await.unwrap();
    report["freshOwnerAbandonmentPrefix"] = json!({"observedVisiblePrefixBytes":content_bytes});
    save_acceptance_report(evidence, report);
    drop(client);
    let abandoned_report = timeout(WAIT, running).await.unwrap().unwrap().unwrap();
    let listener_probe = TcpStream::connect(("127.0.0.1", port)).await;
    power::finish(&mut report["ownerPower"][ABANDONED]);
    save_acceptance_report(evidence, report);
    report["abandonmentCleanup"] =
        cleanup_observation(&abandoned_report, RunExit::AdmissionClosed, listener_probe);
    save_acceptance_report(evidence, report);

    // Fresh ownership after a cancelled generation must work without replay.
    begin_owner(report, evidence, FRESH);
    let owner = start(data, evidence, report, Bonsai25Variant::Pq2, None).await;
    let port = owner.port();
    let credential = key(&owner);
    let (stop, stopped) = oneshot::channel();
    let running = spawn_local(owner.run(async { stopped.await.map_err(io::Error::other) }));
    report["freshOwnerStream"] = stream_observation(
        &streamed_response(
            &exchange(
                port,
                &credential,
                &short_request(json!([{"role":"user", "content":"Name a flower."}]), true),
            )
            .await,
        ),
        SHORT_COMPLETION_CAP,
    );
    save_acceptance_report(evidence, report);
    stop.send(()).unwrap();
    let completed_report = timeout(WAIT, running).await.unwrap().unwrap().unwrap();
    let listener_probe = TcpStream::connect(("127.0.0.1", port)).await;
    power::finish(&mut report["ownerPower"][FRESH]);
    save_acceptance_report(evidence, report);
    report["freshOwnerCleanup"] =
        cleanup_observation(&completed_report, RunExit::Shutdown, listener_probe);
    save_acceptance_report(evidence, report);
}

fn skipped_workload() -> Value {
    json!({"enabled":false, "requested":false, "status":"not-requested",
        "reason":null, "requiredRemainingBudgetSeconds":120})
}

fn save_acceptance_report(evidence: &Path, report: &Value) {
    fs::write(
        evidence.join("acceptance.json"),
        serde_json::to_vec_pretty(report).unwrap(),
    )
    .unwrap();
}

async fn daisyrose_service(
    data: &Path,
    evidence: &Path,
    report: &mut Value,
    lock: &DaisyRoseLoraLock,
) {
    power::begin(report);
    report["phase"] = json!("initial-owner-startup");
    save_acceptance_report(evidence, report);
    let staged =
        DaisyRoseLoraArtifact::pinned_for_base_sha256(data, Bonsai25Variant::Pq2.sha256()).unwrap();
    assert!(
        staged.is_some(),
        "Stage the exact pinned DaisyRose adapter before selecting this workload."
    );
    assert!(
        staged.is_some_and(|artifact| artifact.path.is_file()),
        "The pinned DaisyRose adapter is missing."
    );
    let owner = start(data, evidence, report, Bonsai25Variant::Pq2, Some(lock)).await;
    let port = owner.port();
    let credential = key(&owner);
    let (stop, stopped) = oneshot::channel();
    let running = spawn_local(owner.run(async { stopped.await.map_err(io::Error::other) }));
    report["adapterEnabled"] = json!(true);

    for (phase, scale) in [
        ("configuredScaleStream", None),
        ("loadedZeroStream", Some(0.0)),
    ] {
        let mut body = short_request(json!([{"role":"user", "content":"Name a flower."}]), true);
        if let Some(scale) = scale {
            body["daisyrose_scale"] = json!(scale);
        }
        report["phase"] = json!(phase);
        let mut observation = json!({"requestedScale":scale});
        power::begin(&mut observation);
        report[phase] = observation;
        save_acceptance_report(evidence, report);
        let summary = streamed_response(&exchange(port, &credential, &body).await);
        report[phase]["stream"] = stream_observation(&summary, SHORT_COMPLETION_CAP);
        power::finish(&mut report[phase]);
        save_acceptance_report(evidence, report);
    }

    report["phase"] = json!("owner-stop");
    save_acceptance_report(evidence, report);
    stop.send(()).unwrap();
    let stopped = timeout(STOP_WAIT, running).await.unwrap().unwrap().unwrap();
    let listener_probe = TcpStream::connect(("127.0.0.1", port)).await;
    power::finish(report);
    save_acceptance_report(evidence, report);
    report["cleanup"] = cleanup_observation(&stopped, RunExit::Shutdown, listener_probe);
    report["phase"] = json!("completed");
    report["allRequestedWorkloadsPassed"] = json!(true);
    report["passed"] = json!(true);
    save_acceptance_report(evidence, report);
}

#[test]
fn native_stalled_consumer_retains_fragmented_prefix_connection_until_dropped() {
    run_timed(Duration::from_secs(10), async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap())
            .await
            .unwrap();
        let (mut peer, _) = listener.accept().await.unwrap();
        peer.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")
            .await
            .unwrap();
        let payload =
            "data: {\"choices\":[{\"delta\":{\"content\":\"cèdre\"},\"finish_reason\":null}]}\n\n";
        let split = payload.find('è').unwrap() + 1;
        for part in [&payload.as_bytes()[..split], &payload.as_bytes()[split..]] {
            peer.write_all(format!("{:X}\r\n", part.len()).as_bytes())
                .await
                .unwrap();
            peer.write_all(part).await.unwrap();
            peer.write_all(b"\r\n").await.unwrap();
        }
        let observed = read_until_content(client).await;
        assert_eq!(observed.1, "cèdre".len());
        {
            let mut byte = [0];
            let mut reading = std::pin::pin!(peer.read(&mut byte));
            assert!(
                std::future::poll_fn(|cx| {
                    std::task::Poll::Ready(reading.as_mut().poll(cx).is_pending())
                })
                .await
            );
        }
        drop(observed);
        assert_eq!(peer.read(&mut [0]).await.unwrap(), 0);
    });
}

#[test]
fn native_stalled_consumer_rejects_error_or_unframed_stream_headers() {
    run_timed(Duration::from_secs(10), async {
        for head in [
            "HTTP/1.1 429 Too Many Requests\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n",
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n",
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: 20\r\n\r\n",
        ] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let client = TcpStream::connect(listener.local_addr().unwrap())
                .await
                .unwrap();
            let (mut peer, _) = listener.accept().await.unwrap();
            peer.write_all(head.as_bytes()).await.unwrap();
            let reading = tokio::spawn(read_until_content(client));
            assert!(reading.await.unwrap_err().is_panic());
        }
    });
}

#[test]
fn native_acceptance_requires_framed_terminal_generation() {
    let content =
        "data: {\"choices\":[{\"delta\":{\"content\":\"cedar\"},\"finish_reason\":null}]}\n\n";
    let terminal = "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n\n";
    let done = "data: [DONE]\n\n";
    streamed_response(&chunked_sse(&format!("{content}{terminal}{done}")));
    let mut truncated = chunked_sse(&format!("{content}{terminal}{done}"));
    truncated.pop();
    for invalid in [
        chunked_sse(&format!("{content}{terminal}")),
        chunked_sse(&format!("{content}{done}")),
        chunked_sse(&format!("{terminal}{done}")),
        chunked_sse(&format!("{content}{terminal}{content}{done}")),
        chunked_sse(&format!("{content}{terminal}{done}{terminal}")),
        truncated,
    ] {
        assert!(std::panic::catch_unwind(|| streamed_response(&invalid)).is_err());
    }
}

#[test]
fn native_acceptance_distinguishes_output_usage_from_delta_count() {
    let content =
        "data: {\"choices\":[{\"delta\":{\"content\":\"cedar\"},\"finish_reason\":null}]}\n\n";
    let terminal = "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n";
    let terminal_usage = "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"completion_tokens\":7}}\n\n";
    let usage = "data: {\"choices\":[],\"usage\":{\"completion_tokens\":7}}\n\n";
    let done = "data: [DONE]\n\n";
    let expected = StreamSummary {
        finish_reason: "stop".into(),
        content_bytes: 5,
        completion_tokens: Some(7),
    };
    for payload in [
        format!("{content}{terminal_usage}{done}"),
        format!("{content}{terminal}{usage}{done}"),
    ] {
        assert_eq!(streamed_response(&chunked_sse(&payload)), expected);
    }
    assert_eq!(
        streamed_response(&chunked_sse(&format!("{content}{terminal}{done}"))),
        StreamSummary {
            finish_reason: "stop".into(),
            content_bytes: 5,
            completion_tokens: None,
        }
    );
    let duplicate = chunked_sse(&format!("{content}{terminal_usage}{usage}{done}"));
    assert!(std::panic::catch_unwind(|| streamed_response(&duplicate)).is_err());
}

#[test]
fn native_lifecycle_observations_separate_generation_usage_and_owned_cleanup() {
    let summary = StreamSummary {
        finish_reason: "length".into(),
        content_bytes: "cèdre".len(),
        completion_tokens: Some(4),
    };
    let observed = stream_observation(&summary, 4);
    assert_eq!(observed["visibleContentBytes"], 6);
    assert_eq!(observed["reportedCompletionTokens"], 4);
    assert_eq!(observed["requestedCompletionCap"], 4);
    assert!(std::panic::catch_unwind(|| stream_observation(&summary, 2)).is_err());
    assert_eq!(
        stream_observation(
            &StreamSummary {
                completion_tokens: None,
                ..summary
            },
            4
        )["reportedCompletionTokens"],
        Value::Null
    );
    let abandoned = RunReport {
        exit: RunExit::AdmissionClosed,
        completed: 0,
        failed: 1,
        peak_in_flight: 1,
        backend_resources: None,
    };
    let refused = || Err(io::ErrorKind::ConnectionRefused.into());
    let cleanup = cleanup_observation(&abandoned, RunExit::AdmissionClosed, refused());
    assert_eq!(cleanup["exit"], "admission-closed");
    assert_eq!(cleanup["completedOperations"], 0);
    assert_eq!(cleanup["failedOperations"], 1);
    assert_eq!(cleanup["ownedJobEmpty"], true);
    assert_eq!(cleanup["listenerReleased"], true);
    assert!(
        std::panic::catch_unwind(|| cleanup_observation(&abandoned, RunExit::Shutdown, refused()))
            .is_err()
    );
    for kind in [
        io::ErrorKind::TimedOut,
        io::ErrorKind::PermissionDenied,
        io::ErrorKind::ConnectionReset,
    ] {
        assert!(
            std::panic::catch_unwind(|| cleanup_observation(
                &abandoned,
                RunExit::AdmissionClosed,
                Err(kind.into())
            ))
            .is_err()
        );
    }
    let failed = RunReport {
        exit: RunExit::AcceptFailure,
        ..abandoned
    };
    assert!(
        std::panic::catch_unwind(|| cleanup_observation(
            &failed,
            RunExit::AcceptFailure,
            refused()
        ))
        .is_err()
    );
}

#[test]
#[ignore = "Actual Bonsai 2.5 lifecycle requires a source-bound, explicitly selected owner workload."]
fn pinned_bonsai25_pq2_row4_streams_recovers_and_restarts() {
    ci_only();
    let budget = case_budget();
    let data = env::var_os("BONSAI_NATIVE_DATA").unwrap();
    let evidence = env::var_os("BONSAI_NATIVE_EVIDENCE").unwrap();
    let mut report = json!({
        "schemaVersion":1,"case":BONSAI25_CASE,"profile":BONSAI25_PROFILE,
        "revision":env::var("GITHUB_SHA").unwrap(),"runId":env::var("GITHUB_RUN_ID").unwrap(),
        "runAttempt":env::var("GITHUB_RUN_ATTEMPT").unwrap(),"runtimeLock":runtime_lock(),
        "scope":"bounded-bonsai25-pq2-adapter-free-broker-lifecycle",
        "modelSha256":Bonsai25Variant::Pq2.sha256(),
        "weightRepresentation":Bonsai25Variant::Pq2.representation_name(),
        "configuredNativeRowWorkers":BONSAI25_ROW_WORKERS,"adapterEnabled":false,
        "requiredNativeSandbox":true,"authenticatedReadiness":[],"ownerPower":{},
        "aggregateModelCaseBudgetSeconds":budget.as_secs(),
        "maximumModelCaseBudgetSeconds":maximum_case_budget().as_secs(),
        "wholeJobMaximumSeconds":whole_job_budget().as_secs(),
        "boundedHistoryRequested":false,"stalledConsumerRequested":false,
        "contextRejection":{"status":"not-requested"},
        "passed":false,"lifecyclePassed":false,"allRequestedWorkloadsPassed":false,
        "fullContextQualified":false,"fullModelNumericalParityQualified":false,
        "performanceQualified":false,"dailyServiceIsolationQualified":false,
        "defaultRuntimeQualified":false,
    });
    run_timed(
        budget,
        acceptance(Path::new(&data), Path::new(&evidence), &mut report),
    );
    assert_eq!(
        report["passed"], true,
        "Bonsai 2.5 lifecycle remains pending."
    );
}

#[test]
#[ignore = "Actual DaisyRose serving requires a source-bound, explicitly selected owner workload."]
fn pinned_bonsai25_pq2_row4_daisyrose_serves_default_and_zero() {
    ci_only();
    let budget = case_budget();
    let data = env::var_os("BONSAI_NATIVE_DATA").unwrap();
    let evidence = env::var_os("BONSAI_NATIVE_EVIDENCE").unwrap();
    let lock = parse_daisyrose_lora_lock(include_str!("../../../config/daisyrose-lora.lock.json"))
        .unwrap();
    assert_eq!(lock.base_model_sha256, Bonsai25Variant::Pq2.sha256());
    assert_eq!(lock.default_scale_tenths, Some(10));
    let mut report = json!({
        "schemaVersion":1,"case":DAISYROSE_CASE,"profile":DAISYROSE_PROFILE,
        "revision":env::var("GITHUB_SHA").unwrap(),"runId":env::var("GITHUB_RUN_ID").unwrap(),
        "runAttempt":env::var("GITHUB_RUN_ATTEMPT").unwrap(),"runtimeLock":runtime_lock(),
        "scope":"bounded-bonsai25-pq2-daisyrose-broker-service",
        "modelSha256":Bonsai25Variant::Pq2.sha256(),"expectedAdapterSha256":lock.sha256,
        "weightRepresentation":Bonsai25Variant::Pq2.representation_name(),
        "configuredNativeRowWorkers":BONSAI25_ROW_WORKERS,"adapterEnabled":false,
        "requiredNativeSandbox":true,"authenticatedReadiness":[],
        "aggregateModelCaseBudgetSeconds":budget.as_secs(),
        "maximumModelCaseBudgetSeconds":maximum_case_budget().as_secs(),
        "wholeJobMaximumSeconds":whole_job_budget().as_secs(),
        "passed":false,"allRequestedWorkloadsPassed":false,
        "fullModelNumericalParityQualified":false,
        "performanceQualified":false,"defaultRuntimeQualified":false,
    });
    run_timed(
        budget,
        daisyrose_service(Path::new(&data), Path::new(&evidence), &mut report, &lock),
    );
    assert_eq!(report["passed"], true, "DaisyRose serving remains pending.");
}

#[test]
#[ignore = "Actual Bonsai 2.5 PTQ1 recovery requires a source-bound, explicitly selected owner workload."]
fn pinned_bonsai25_ptq1_row4_restarts_and_recovers_to_pq2() {
    ci_only();
    let budget = case_budget();
    let data = env::var_os("BONSAI_NATIVE_DATA").unwrap();
    let evidence = env::var_os("BONSAI_NATIVE_EVIDENCE").unwrap();
    let mut report = json!({
        "schemaVersion":1,"case":PTQ1_CASE,"profile":PTQ1_PROFILE,
        "revision":env::var("GITHUB_SHA").unwrap(),"runId":env::var("GITHUB_RUN_ID").unwrap(),
        "runAttempt":env::var("GITHUB_RUN_ATTEMPT").unwrap(),"runtimeLock":runtime_lock(),
        "scope":"bounded-bonsai25-ptq1-service-and-explicit-pq2-recovery",
        "modelSha256":Bonsai25Variant::Ptq1.sha256(),
        "weightRepresentation":Bonsai25Variant::Ptq1.representation_name(),
        "recoveryModelSha256":Bonsai25Variant::Pq2.sha256(),
        "configuredNativeRowWorkers":BONSAI25_ROW_WORKERS,"adapterEnabled":false,
        "requiredNativeSandbox":true,"authenticatedReadiness":[],"ownerPower":{},
        "aggregateModelCaseBudgetSeconds":budget.as_secs(),
        "maximumModelCaseBudgetSeconds":maximum_case_budget().as_secs(),
        "wholeJobMaximumSeconds":whole_job_budget().as_secs(),
        "phase":"starting","passed":false,"allRequestedWorkloadsPassed":false,
        "performanceQualified":false,"defaultRuntimeQualified":false,
    });
    ptq1::run(Path::new(&data), Path::new(&evidence), &mut report, budget);
}

#[test]
fn native_bonsai25_lifecycle_uses_explicit_adapter_free_cpu_profile() {
    for variant in [Bonsai25Variant::Pq2, Bonsai25Variant::Ptq1] {
        let path = env::temp_dir().into_os_string();
        let mut args = lifecycle_arguments("12345", variant, false);
        for pair in [
            ["--profile", "native-chat"],
            ["--bonsai-2-5", variant.as_str()],
            ["--placement", "cpu"],
            ["--native-row-workers", "4"],
            ["--prefill-row-workers", "4"],
        ] {
            assert!(
                args.array_windows()
                    .any(|[flag, value]| flag == pair[0] && value == pair[1])
            );
        }
        for opt_out in [
            "--no-daisyrose-lora",
            "--no-residual-direction",
            "--no-mmproj",
        ] {
            assert!(args.iter().any(|arg| arg == opt_out));
        }
        args.extend([
            "--data-directory".into(),
            path.clone(),
            "--evidence-parent".into(),
            path,
        ]);
        let config = LaunchConfig::parse(args).unwrap();
        assert!(config.uses_native_engine() && config.requires_native_sandbox());
    }
}

#[test]
fn native_daisyrose_service_selects_base_matched_auto_attach() {
    let path = env::temp_dir().into_os_string();
    let mut args = lifecycle_arguments("12345", Bonsai25Variant::Pq2, true);
    assert!(!args.iter().any(|arg| arg == "--no-daisyrose-lora"));
    assert!(!args.iter().any(|arg| arg == "--daisyrose-lora"));
    args.extend([
        "--data-directory".into(),
        path.clone(),
        "--evidence-parent".into(),
        path,
    ]);
    let config = LaunchConfig::parse(args).unwrap();
    assert!(config.uses_native_engine() && config.requires_native_sandbox());
}

#[test]
fn native_case_budget_rejects_missing_unbounded_and_malformed_allowances() {
    for invalid in [
        None,
        Some(""),
        Some("0"),
        Some("241"),
        Some("3600"),
        Some("-1"),
        Some("+120"),
        Some("120.0"),
        Some(" 120"),
        Some("120\n"),
        Some("18446744073709551616"),
    ] {
        assert_eq!(case_budget_setting(invalid, None), None);
    }
    for seconds in [1, 30, 120, 121, 239, 240] {
        let budget = case_budget_setting(Some(&seconds.to_string()), None).unwrap();
        assert_eq!(budget, Duration::from_secs(seconds));
    }
}

#[test]
fn native_case_budget_extension_requires_a_valid_predeclared_total() {
    assert_eq!(whole_job_budget_setting(None), Some(Duration::from_mins(5)));
    assert_eq!(case_budget_setting(Some("241"), None), None);
    for (whole, maximum) in [("300", 240), ("600", 540), ("900", 840)] {
        assert_eq!(
            case_budget_setting(Some(&maximum.to_string()), Some(whole)),
            Some(Duration::from_secs(maximum))
        );
        assert_eq!(
            case_budget_setting(Some(&(maximum + 1).to_string()), Some(whole)),
            None
        );
    }
    for invalid in [
        "",
        "0",
        "299",
        "901",
        "0900",
        "-1",
        "+900",
        "900.0",
        " 900",
        "900\n",
        "18446744073709551616",
    ] {
        assert_eq!(whole_job_budget_setting(Some(invalid)), None);
        assert_eq!(case_budget_setting(Some("1"), Some(invalid)), None);
    }
    assert_eq!(case_budget_setting(None, Some("900")), None);
}

#[test]
fn native_case_budget_cancels_owned_tasks_before_followup() {
    let (owner, dropped) = drop_flag();
    let followed = std::rc::Rc::new(std::cell::Cell::new(false));
    let observed = followed.clone();
    run_paused(async {
        let result = timeout(CASE_BUDGET, async {
            spawn_local(async move {
                let _owner = owner;
                pending::<()>().await;
            });
            tokio::task::yield_now().await;
            pending::<()>().await;
            observed.set(true);
        })
        .await;
        assert!(result.is_err());
    });
    assert!(dropped.get());
    assert!(!followed.get());
}
