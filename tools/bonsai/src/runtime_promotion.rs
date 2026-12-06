//! Offline replay of the original Swift/Orca CPU/FP16 promotion assessment.
//! Keep the originating policy and schema intact for historical replay; this command
//! does not qualify the active Bonsai 2.5 serving profile.

use std::collections::BTreeMap;
use std::io::Read as _;
use std::path::{Component, Path, PathBuf};

use bonsai_artifacts::{open_locked_file, validate_external_path};
use bonsai_cpu_policy::hardware::SnapdragonFamily;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::identity::{is_lower_hex, sha256};

const RUNNER: &str = "symbiogenesis/SnapdragonBonsaiRunner";
const PRISM: &str = "symbiogenesis/prism-inference";
const MANIFEST_LIMIT: u64 = 1024 * 1024;
const REPORT_LIMIT: u64 = 16 * 1024 * 1024;
const HARNESS_LIMIT: u64 = 64 * 1024 * 1024;
const SERVICE_GATE: &str = "released-adapter-service-integration";

struct Gate {
    id: &'static str,
    repository: &'static str,
    device: bool,
    human: bool,
    requirement: &'static str,
}

const GATES: &[Gate] = &[
    Gate {
        id: "released-binary-provenance",
        repository: PRISM,
        device: false,
        human: false,
        requirement: "Reviewed main source, immutable release archive and every executable match the selected lock and required green Foundation run.",
    },
    Gate {
        id: "runtime-foundation",
        repository: PRISM,
        device: false,
        human: false,
        requirement: "Complete required source correctness, feature variants, analyzers and packaging pass on the exact released source revision.",
    },
    Gate {
        id: "runtime-conformance",
        repository: PRISM,
        device: false,
        human: false,
        requirement: "Complete required upstream conformance passes without weakening baselines, assertions, tolerances or unsupported-result handling.",
    },
    Gate {
        id: "runner-foundation",
        repository: RUNNER,
        device: false,
        human: false,
        requirement: "Required application, broker, provisioning and released-runtime integration gates pass on settled main.",
    },
    Gate {
        id: "full-context-numerical-parity",
        repository: PRISM,
        device: true,
        human: false,
        requirement: "Full 8192-token Swift scalar/NEON logits, complete live FP16 KV and recurrent/convolution state match pinned native reference within 1e-3 + 1e-3 * abs(reference).",
    },
    Gate {
        id: "prompt-sampler-termination",
        repository: PRISM,
        device: true,
        human: false,
        requirement: "Exact prompt/template tokens, supplied reasoning history, MT19937 draw ordering, seeded replay and stop/output-limit semantics match the pinned native contract.",
    },
    Gate {
        id: "full-output-lifecycle-recovery",
        repository: RUNNER,
        device: true,
        human: false,
        requirement: "4096-token output at the 8192-token context bound, long conversations, count/generation identity, Stop, abandonment, deadlines, backend loss and fresh retry preserve committed history without replay.",
    },
    Gate {
        id: "full-model-resources",
        repository: RUNNER,
        device: true,
        human: false,
        requirement: "Actual-model full-context peak private/Job/resident/system memory obeys 15.5 GiB admission, 11.5 GiB Job commit and 4 GiB physical reserve without sustained paging; pressure shuts down the owned worker.",
    },
    Gate {
        id: "adapter-basis-and-logits",
        repository: PRISM,
        device: true,
        human: false,
        requirement: "Pinned adapter executes in the full Swift graph with verified residual-writer/SSM basis, loaded-at-zero response/logits identity and nonzero logits application.",
    },
    Gate {
        id: "adapter-standard-scale-throughput",
        repository: RUNNER,
        device: true,
        human: false,
        requirement: "Paired same-engine standard LoRA scale 1.3 trials preserve every required per-prompt decode-TPS gate and bounded adapter memory premium; retain losing outcomes.",
    },
    Gate {
        id: "adapter-standard-scale-quality",
        repository: RUNNER,
        device: true,
        human: true,
        requirement: "Independent human reviews of exact hashed paired scale-1.3 responses pass each required quality dimension without refusal/quality tradeoffs.",
    },
    Gate {
        id: "sandbox-and-transport",
        repository: RUNNER,
        device: true,
        human: false,
        requirement: "Actual-model restricted identity denies unrelated files/credentials/egress and same-user bypass, proves broker-only communication, authenticated numeric-loopback framing, bounded consumption and owned cleanup without weaker fallback.",
    },
    Gate {
        id: "speech-offline-and-recovery",
        repository: RUNNER,
        device: true,
        human: false,
        requirement: "Actual native application qualifies speech/chat overlap, encrypted recovery, offline restart, explicit retry, stalled consumers and descendant cleanup with the released runtime.",
    },
    Gate {
        id: "sustained-device-and-creative-acceptance",
        repository: RUNNER,
        device: true,
        human: true,
        requirement: "Owner-reviewed sustained responsiveness/heat/fan and creative usefulness show no material quality, security, memory or comfort regression versus the retained control.",
    },
    Gate {
        id: "installation-and-rollback",
        repository: RUNNER,
        device: true,
        human: false,
        requirement: "Clean-machine ARM64 install, exact package/dependency notices, offline launch, upgrade/recovery and explicit pinned native fallback reproduce on settled main.",
    },
    Gate {
        id: "paired-target-device-benefit",
        repository: RUNNER,
        device: true,
        human: false,
        requirement: "Matched native/Rust artifact and standard-adapter trials retain cold load, prefill, decode and complete-task latency, resources and losing outcomes; demonstrate at least 10% lower end-to-end latency or a reviewed capacity/energy benefit within accepted latency and quality limits.",
    },
    Gate {
        id: "released-adapter-service-integration",
        repository: PRISM,
        device: true,
        human: false,
        requirement: "The selected released private service and worker explicitly verify the pinned adapter identity, advertise matching readiness and support scale 1.3 plus bounded 0..2 changes with fresh compatible state. Canonical count/generation, zero/nonzero streaming, cancellation, reset and rollback reject stale adapter/scale state. A source-only graph or adapter-disabled service cannot satisfy this gate.",
    },
];

const PTQ1_GATES: &[Gate] = &[
    Gate {
        id: "current-weight-ptq1-packing",
        repository: RUNNER,
        device: false,
        human: false,
        requirement: "Independently verify every current-weight PTQ1 block reconstructs the exact original PQ2 symbols and raw scales, other tensor bytes and tokenizer/transform identities; bind both artifact hashes and the complete export receipt. Packing parity alone establishes no activation, logits or state parity.",
    },
    Gate {
        id: "original-pq2-rollback",
        repository: RUNNER,
        device: true,
        human: false,
        requirement: "Explicitly restore the retained original PQ2 artifact with the pinned released runtime, standard adapter/scale and worker policy, then verify readiness, response and owned cleanup without replay or weaker containment. Preserve the exact original artifact on disk and the unchanged admission/reserve policy.",
    },
];

fn required_gates(ptq1: bool) -> impl Iterator<Item = &'static Gate> {
    GATES.iter().chain(PTQ1_GATES.iter().filter(move |_| ptq1))
}

fn gate_requirement(gate: &Gate, ptq1: bool) -> &'static str {
    if ptq1 && gate.id == "paired-target-device-benefit" {
        "Matched original-PQ2/current-weight-PTQ1 CPU trials on the same pinned runtime, device, standard adapter at 1.3, FP16 cache, reset-every-request and worker policy retain complete responses, cold load, prefill, decode, end-to-end latency, resources and losing outcomes; demonstrate at least 10% lower end-to-end latency or a reviewed capacity/energy benefit within accepted latency and quality limits. This comparison does not qualify automatic X2 NPU placement or packed-cache serving."
    } else {
        gate.requirement
    }
}

#[derive(Clone, Copy, Default, Deserialize, PartialEq, Eq)]
enum WeightRepresentation {
    #[default]
    #[serde(rename = "original-PQ2_0")]
    OriginalPq2,
    #[serde(rename = "current-repacked-PTQ1_0")]
    CurrentRepackedPtq1,
}

#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "kebab-case", deny_unknown_fields)]
enum Request {
    Plan {
        #[serde(rename = "runnerRevision")]
        runner_revision: String,
        #[serde(rename = "nativeRowWorkers", default = "default_row_workers")]
        native_row_workers: u8,
        #[serde(rename = "serviceHarnessRevision")]
        service_harness_revision: Option<String>,
        #[serde(rename = "weightRepresentation", default)]
        weight_representation: WeightRepresentation,
    },
    FileScore {
        #[serde(rename = "runnerRevision")]
        runner_revision: String,
        #[serde(rename = "evidencePath")]
        evidence_path: PathBuf,
        #[serde(rename = "evidenceSha256")]
        evidence_sha256: Option<String>,
        #[serde(rename = "nativeRowWorkers", default = "default_row_workers")]
        native_row_workers: u8,
        #[serde(rename = "serviceHarnessRevision")]
        service_harness_revision: Option<String>,
        #[serde(rename = "weightRepresentation", default)]
        weight_representation: WeightRepresentation,
    },
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Evidence {
    schema_version: u32,
    policy_sha256: String,
    identities: Value,
    gates: Vec<Record>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Record {
    id: String,
    status: Status,
    note: String,
    report: Option<Report>,
    execution: Option<Execution>,
    reviewer_id: Option<String>,
    #[serde(default)]
    human_reviewed: bool,
    tested_runtime: Option<Value>,
    harness: Option<Harness>,
}

#[derive(Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum Status {
    Passed,
    Pending,
    Rejected,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Report {
    file: PathBuf,
    sha256: String,
}

#[derive(Clone, Copy)]
enum RetainedKind {
    Report,
    Harness,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Execution {
    repository: String,
    revision: String,
    git_ref: String,
    run_id: String,
    run_attempt: u32,
    architecture: String,
    device_model: String,
    #[serde(default)]
    processor_name: Option<String>,
    self_hosted: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Harness {
    workflow_path: String,
    artifact_id: String,
    artifact_name: String,
    package: Report,
}

fn require(condition: bool, message: &str) -> crate::Result<()> {
    condition.ok_or_else(|| message.into())
}

const fn default_row_workers() -> u8 {
    1
}

fn policy(
    revision: &str,
    native_row_workers: u8,
    service_harness_revision: Option<&str>,
    weight_representation: WeightRepresentation,
) -> crate::Result<Value> {
    require(
        matches!(native_row_workers, 1 | 4 | 8 | 12),
        "Promotion requires an explicitly supported native row-worker count (1, 4, 8 or 12).",
    )?;
    require(
        is_lower_hex(revision, 40),
        "Runner revision must be a full lowercase Git commit.",
    )?;
    let profile = bonsai_cpu_policy::Profile::SwiftPq2Assessment;
    require(
        profile.required_available_bytes() == 16_642_998_272
            && profile.memory_limit_bytes() == 12_348_030_976,
        "Promotion resource contract needs review after a compiled profile change.",
    )?;
    let runtime: Value =
        serde_json::from_str(include_str!("../../../config/prism-inference.lock.json"))
            .map_err(|error| error.to_string())?;
    let reference: Value =
        serde_json::from_str(include_str!("../../../config/swift-assessment.lock.json"))
            .map_err(|error| error.to_string())?;
    let adapter: Value = serde_json::from_str(include_str!("../../../config/swift-lora.lock.json"))
        .map_err(|error| error.to_string())?;
    let metadata: Value = serde_json::from_str(include_str!("../../../config/swift.metadata.json"))
        .map_err(|error| error.to_string())?;
    let executable = |name| {
        runtime["files"]
            .as_array()
            .and_then(|files| files.iter().find(|file| file["name"] == name))
            .ok_or("Release lock has no required executable identity.")
    };
    let server = executable("prism-inference-server.exe")?;
    let worker = executable("bonsai-swift-worker.exe")?;
    let service_harness_revision = service_harness_revision
        .or_else(|| runtime["commit"].as_str())
        .ok_or("Release lock has no source revision.")?;
    require(
        is_lower_hex(service_harness_revision, 40),
        "Service harness revision must be a full lowercase Git commit.",
    )?;
    for (value, length) in [
        (&runtime["commit"], 40),
        (&reference["runtime"]["commit"], 40),
        (&runtime["asset"]["sha256"], 64),
        (&server["sha256"], 64),
        (&worker["sha256"], 64),
        (&reference["model"]["sha256"], 64),
        (&adapter["adapter"]["sha256"], 64),
        (
            &metadata["EmbeddedTemplates"]["tokenizer.chat_template"]["Sha256"],
            64,
        ),
    ] {
        require(
            value
                .as_str()
                .is_some_and(|identity| is_lower_hex(identity, length)),
            "Promotion policy is missing a complete pinned artifact identity.",
        )?;
    }
    let ptq1 = weight_representation == WeightRepresentation::CurrentRepackedPtq1;
    let mut selected = json!({
        "schemaVersion": 2,
        "profile": "swift-pq2-standard-lora-1.3",
        "serviceHarnessProvenance": [
            {"repository": PRISM, "workflowPath": ".github/workflows/private-service-acceptance.yml",
                "artifactName": "private-service-check-{serviceHarnessRevision}-{runId}-{runAttempt}"},
            {"repository": RUNNER, "workflowPath": ".github/workflows/native-runtime-acceptance.yml",
                "artifactName": "native-acceptance-bin-{runId}-{runAttempt}"}
        ],
        "identities": {
            "runnerRevision": revision, "runtimeRevision": runtime["commit"],
            "serviceHarnessRevision": service_harness_revision,
            "runtimeLockSha256": sha256(include_bytes!("../../../config/prism-inference.lock.json")),
            "assessmentLockSha256": sha256(include_bytes!("../../../config/swift-assessment.lock.json")),
            "adapterLockSha256": sha256(include_bytes!("../../../config/swift-lora.lock.json")),
            "runtimeArchiveSha256": runtime["asset"]["sha256"], "serverSha256": server["sha256"],
            "runtimeVersion": runtime["version"], "workerSha256": worker["sha256"],
            "modelSha256": reference["model"]["sha256"], "referenceRuntimeRevision": reference["runtime"]["commit"],
            "adapterSha256": adapter["adapter"]["sha256"], "adapterScale": 1.3,
            "templateSha256": metadata["EmbeddedTemplates"]["tokenizer.chat_template"]["Sha256"],
            "contextTokens": 8192, "maxCompletionTokens": 4096,
            "admissionBytes": 16_642_998_272_u64, "jobCommitLimitBytes": 12_348_030_976_u64,
            "physicalReserveBytes": 4_294_967_296_u64,
            "nativeRowWorkers": native_row_workers,
            "servingStatePolicy": "reset-every-request",
            "placement": "cpu", "projectionBackend": "cpu", "kvCache": "f16",
            "target": "aarch64-pc-windows-msvc"
        },
        "requiredGates": required_gates(ptq1).map(|gate| json!({"id": gate.id, "repository": gate.repository, "snapdragonRequired": gate.device, "humanReviewRequired": gate.human, "revisionBinding": if gate.id == SERVICE_GATE {"serviceHarnessRevision"} else if gate.repository == PRISM {"runtimeRevision"} else {"runnerRevision"}, "requirement": gate_requirement(gate, ptq1)})).collect::<Vec<_>>()
    });
    if ptq1 {
        select_ptq1(&mut selected, &reference)?;
    }
    Ok(selected)
}

fn validate_ptq1_export(export: &Value, reference: &Value) -> crate::Result<()> {
    let source_bytes = reference["model"]["bytes"]
        .as_u64()
        .ok_or("Original PQ2 model size is missing.")?;
    let output_bytes = export["OutputBytes"]
        .as_u64()
        .ok_or("PTQ1 export output size is missing.")?;
    require(
        export["SchemaVersion"] == 1
            && export["SourceSha256"] == reference["model"]["sha256"]
            && export["SourceBytes"] == reference["model"]["bytes"]
            && export["SourceRevision"] == reference["model"]["revision"]
            && export["SourceRepository"] == reference["model"]["repository"]
            && export["SourceFilename"] == reference["model"]["filename"]
            && export["CodecCommit"] == reference["runtime"]["commit"]
            && export["OutputFilename"] == "Swift-Bonsai-2-current-repacked-PTQ1_0.gguf"
            && export["OutputSha256"]
                .as_str()
                .is_some_and(|digest| is_lower_hex(digest, 64))
            && export["ConvertedTensorCount"] == 402
            && export["ConvertedBlocks"] == 209_920_000_u64
            && export["ExactPq2ReconstructionVerified"] == true
            && export["NonPq2TensorBytesCopiedVerbatim"] == true
            && source_bytes.checked_sub(output_bytes) == Some(1_259_520_000)
            && export["SavingBytes"] == 1_259_520_000_u64,
        "PTQ1 promotion requires the reviewed complete current-weight export and original PQ2 identity.",
    )
}

fn select_ptq1(policy: &mut Value, reference: &Value) -> crate::Result<()> {
    let export: Value =
        serde_json::from_str(include_str!("../../../config/swift.ptq1-export.json"))
            .map_err(|error| error.to_string())?;
    validate_ptq1_export(&export, reference)?;
    policy["profile"] = json!("swift-ptq1-standard-lora-1.3");
    let identity = &mut policy["identities"];
    identity["weightRepresentation"] = json!("current-repacked-PTQ1_0");
    identity["modelSha256"] = export["OutputSha256"].clone();
    identity["modelBytes"] = export["OutputBytes"].clone();
    identity["modelFilename"] = export["OutputFilename"].clone();
    identity["ptq1ExportReceiptSha256"] = json!(sha256(include_bytes!(
        "../../../config/swift.ptq1-export.json"
    )));
    identity["rollback"] = json!({
        "weightRepresentation": "original-PQ2_0",
        "modelSha256": reference["model"]["sha256"],
        "modelBytes": reference["model"]["bytes"],
        "modelFilename": reference["model"]["filename"],
        "runtimeLockSha256": identity["runtimeLockSha256"],
        "adapterSha256": identity["adapterSha256"], "adapterScale": identity["adapterScale"],
        "nativeRowWorkers": identity["nativeRowWorkers"],
        "servingStatePolicy": identity["servingStatePolicy"],
        "placement": identity["placement"], "projectionBackend": identity["projectionBackend"],
        "kvCache": identity["kvCache"]
    });
    Ok(())
}

fn read(path: &Path, limit: u64) -> crate::Result<Vec<u8>> {
    validate_external_path(path).map_err(|error| error.to_string())?;
    let file = open_locked_file(path).map_err(|error| error.to_string())?;
    require(
        file.metadata().map_err(|error| error.to_string())?.len() <= limit,
        "Promotion evidence exceeds its byte bound.",
    )?;
    let mut bytes = Vec::new();
    file.take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| error.to_string())?;
    require(
        u64::try_from(bytes.len()).map_err(|error| error.to_string())? <= limit,
        "Promotion evidence exceeds its byte bound.",
    )?;
    Ok(bytes)
}

fn validate_record(
    gate: &Gate,
    record: &Record,
    policy: &Value,
    directory: &Path,
) -> crate::Result<()> {
    require(
        !record.note.trim().is_empty() && record.note.len() <= 4096,
        "Every supplied promotion gate needs a bounded review note.",
    )?;
    if record.status == Status::Pending {
        return Ok(());
    }
    let report = record
        .report
        .as_ref()
        .ok_or("Completed promotion gate is missing its report.")?;
    validate_report(report, directory, RetainedKind::Report)?;
    let execution = record
        .execution
        .as_ref()
        .ok_or("Completed promotion gate is missing CI provenance.")?;
    let revision_key = if gate.id == SERVICE_GATE {
        "serviceHarnessRevision"
    } else if gate.repository == PRISM {
        "runtimeRevision"
    } else {
        "runnerRevision"
    };
    require(
        (execution.repository == gate.repository
            || (gate.id == SERVICE_GATE && execution.repository == RUNNER))
            && policy["identities"][revision_key].as_str() == Some(&execution.revision)
            && execution.git_ref == "refs/heads/main"
            && execution.run_attempt > 0
            && valid_run_id(&execution.run_id),
        "Promotion gate does not identify the expected exact main CI revision/run.",
    )?;
    if gate.id == SERVICE_GATE {
        validate_service(record, policy, directory)?;
    } else {
        require(
            record.tested_runtime.is_none() && record.harness.is_none(),
            "Separate harness provenance is supported only for the released service gate.",
        )?;
    }
    require(
        !gate.device
            || (execution.architecture == "ARM64"
                && SnapdragonFamily::from_evidence(
                    &execution.device_model,
                    execution.processor_name.as_deref(),
                )
                .is_some()
                && execution.self_hosted),
        "Promotion gate requires matching self-hosted Snapdragon X/X2 Elite ARM64 identity.",
    )?;
    if record.status == Status::Passed {
        require(
            record
                .reviewer_id
                .as_ref()
                .is_some_and(|id| !id.trim().is_empty() && id.len() <= 256),
            "Passed promotion gate requires an identified reviewer.",
        )?;
        require(
            !gate.human || record.human_reviewed,
            "Promotion gate requires direct human review.",
        )?;
    }
    Ok(())
}

fn validate_report(report: &Report, directory: &Path, kind: RetainedKind) -> crate::Result<()> {
    require(
        !report.file.as_os_str().is_empty()
            && report
                .file
                .components()
                .all(|part| matches!(part, Component::Normal(_))),
        "Promotion report must be a relative path without traversal.",
    )?;
    require(
        is_lower_hex(&report.sha256, 64),
        "Promotion report digest is invalid.",
    )?;
    let (limit, require_nonblank) = match kind {
        RetainedKind::Report => (REPORT_LIMIT, true),
        RetainedKind::Harness => (HARNESS_LIMIT, false),
    };
    let bytes = read(&directory.join(&report.file), limit)?;
    require(
        !bytes.is_empty() && sha256(&bytes) == report.sha256,
        "Promotion report is empty or its digest does not match.",
    )?;
    require(
        !require_nonblank
            || !matches!(
                std::str::from_utf8(crate::bounded_input::strip_utf8_bom(&bytes)),
                Ok(text) if text.trim().is_empty()
            ),
        "A whitespace-only report cannot support a completed promotion gate.",
    )?;
    Ok(())
}

fn valid_run_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 24
        && value.bytes().all(|byte| byte.is_ascii_digit())
        && value.bytes().any(|byte| byte != b'0')
}

fn tested_runtime(policy: &Value) -> Value {
    let identity = &policy["identities"];
    json!({
        "revision": identity["runtimeRevision"], "version": identity["runtimeVersion"],
        "archiveSha256": identity["runtimeArchiveSha256"],
        "serverSha256": identity["serverSha256"], "workerSha256": identity["workerSha256"]
    })
}

fn validate_service(record: &Record, policy: &Value, directory: &Path) -> crate::Result<()> {
    require(
        record.tested_runtime.as_ref() == Some(&tested_runtime(policy)),
        "Released service evidence must bind the exact tested release, archive, server and worker.",
    )?;
    let harness = record
        .harness
        .as_ref()
        .ok_or("Missing retained service harness identity.")?;
    let execution = record
        .execution
        .as_ref()
        .ok_or("Missing service harness execution.")?;
    let (workflow, artifact) = match execution.repository.as_str() {
        PRISM => (
            ".github/workflows/private-service-acceptance.yml",
            format!(
                "private-service-check-{}-{}-{}",
                execution.revision, execution.run_id, execution.run_attempt
            ),
        ),
        RUNNER => (
            ".github/workflows/native-runtime-acceptance.yml",
            format!(
                "native-acceptance-bin-{}-{}",
                execution.run_id, execution.run_attempt
            ),
        ),
        _ => return Err("Unsupported released-service harness repository.".into()),
    };
    require(
        harness.workflow_path == workflow
            && valid_run_id(&harness.artifact_id)
            && harness.artifact_name == artifact,
        "Released service evidence must identify the owning workflow and retained harness artifact.",
    )?;
    validate_report(&harness.package, directory, RetainedKind::Harness)
}

fn score(value: Value, policy: &Value, directory: &Path) -> crate::Result<Value> {
    let ptq1 = policy["profile"] == "swift-ptq1-standard-lora-1.3";
    let gates = required_gates(ptq1).collect::<Vec<_>>();
    require(
        value.is_object()
            && value["gates"].as_array().is_some_and(|gates| {
                gates.iter().all(|gate| {
                    gate.is_object()
                        && gate
                            .get("report")
                            .is_none_or(|report| report.is_null() || report.is_object())
                        && gate
                            .get("execution")
                            .is_none_or(|execution| execution.is_null() || execution.is_object())
                        && gate.get("harness").is_none_or(|harness| {
                            harness.is_null()
                                || (harness.is_object() && harness["package"].is_object())
                        })
                })
            }),
        "Promotion evidence, gate records and provenance records must be JSON objects.",
    )?;
    let evidence: Evidence = serde_json::from_value(value).map_err(|error| error.to_string())?;
    require(
        evidence.schema_version == 2
            && evidence.policy_sha256
                == sha256(&serde_json::to_vec(policy).map_err(|error| error.to_string())?)
            && evidence.identities == policy["identities"],
        "Promotion evidence does not match the selected policy and exact artifact identities.",
    )?;
    require(
        evidence.gates.len() <= gates.len(),
        "Too many promotion gate records.",
    )?;
    let mut records = BTreeMap::new();
    for record in &evidence.gates {
        require(
            records.insert(record.id.as_str(), record).is_none(),
            "Duplicate promotion gate record.",
        )?;
        require(
            gates.iter().any(|gate| gate.id == record.id),
            "Unknown promotion gate record.",
        )?;
    }
    let mut status = Status::Passed;
    let mut verdicts = Vec::new();
    let mut device_family = None;
    let mut passed = 0;
    let mut pending = 0;
    let mut rejected = 0;
    for gate in gates {
        let record = records.get(gate.id);
        let verdict = if let Some(record) = record {
            validate_record(gate, record, policy, directory)?;
            if gate.device && record.status != Status::Pending {
                let execution = record
                    .execution
                    .as_ref()
                    .ok_or("Missing completed device execution.")?;
                let family = SnapdragonFamily::from_evidence(
                    &execution.device_model,
                    execution.processor_name.as_deref(),
                )
                .ok_or("Unknown promotion device identity.")?;
                require(
                    device_family.is_none_or(|existing| existing == family),
                    "Device-dependent promotion gates cannot mix Snapdragon families.",
                )?;
                device_family = Some(family);
            }
            record.status
        } else {
            Status::Pending
        };
        if verdict == Status::Rejected || (verdict == Status::Pending && status == Status::Passed) {
            status = verdict;
        }
        match verdict {
            Status::Passed => passed += 1,
            Status::Pending => pending += 1,
            Status::Rejected => rejected += 1,
        }
        let completed_record = record.filter(|record| record.status != Status::Pending);
        let retained_execution = completed_record.and_then(|record| record.execution.as_ref());
        let run_url = retained_execution.map(|execution| {
            format!(
                "https://github.com/{}/actions/runs/{}/attempts/{}",
                execution.repository, execution.run_id, execution.run_attempt
            )
        });
        let retained_report = completed_record.and_then(|record| record.report.as_ref());
        let retained_harness = completed_record.and_then(|record| record.harness.as_ref());
        verdicts.push(json!({"id": gate.id, "status": match verdict {Status::Passed => "passed", Status::Pending => "pending", Status::Rejected => "rejected"}, "repository": gate.repository, "requirement": gate_requirement(gate, ptq1), "snapdragonRequired": gate.device, "humanReviewRequired": gate.human, "note": record.map(|record| &record.note), "reviewerId": completed_record.and_then(|record| record.reviewer_id.as_ref()), "humanReviewed": completed_record.is_some_and(|record| record.human_reviewed), "runUrl": run_url, "executionRepository": retained_execution.map(|execution| &execution.repository), "executionRevision": retained_execution.map(|execution| &execution.revision), "deviceModel": retained_execution.map(|execution| &execution.device_model), "processorName": retained_execution.and_then(|execution| execution.processor_name.as_ref()), "reportFile": retained_report.map(|report| &report.file), "reportSha256": retained_report.map(|report| &report.sha256), "testedRuntime": completed_record.and_then(|record| record.tested_runtime.as_ref()), "harness": retained_harness.map(|harness| json!({"workflowPath": harness.workflow_path, "artifactId": harness.artifact_id, "artifactName": harness.artifact_name, "packageFile": harness.package.file, "packageSha256": harness.package.sha256}))}));
    }
    Ok(
        json!({"schemaVersion": 2, "policySha256": evidence.policy_sha256, "profile": policy["profile"], "identities": policy["identities"], "status": match status {Status::Passed => "passed", Status::Pending => "pending", Status::Rejected => "rejected"}, "promotionReady": status == Status::Passed, "gateCounts": {"passed": passed, "pending": pending, "rejected": rejected}, "deviceFamily": device_family.map(SnapdragonFamily::device_model), "gates": verdicts, "scope": "Offline integrity and reviewer-attested evidence completeness only for the selected representation. CI provenance and human identity require independent review. Does not collect qualification, authenticate attestations or enable serving defaults."}),
    )
}

/// Reconstruct the historical Swift promotion policy or replay a bounded evidence bundle.
/// File scores retain the exact input-byte digest and report paths for archival retrieval.
///
/// # Errors
/// Rejects malformed records, stale identities, unreviewed passes, wrong devices,
/// missing report bytes and report tampering. Missing gates remain pending.
pub fn run(request: Value) -> crate::Result<Value> {
    let request: Request = serde_json::from_value(request).map_err(|error| error.to_string())?;
    match request {
        Request::Plan {
            runner_revision,
            native_row_workers,
            service_harness_revision,
            weight_representation,
        } => {
            let policy = policy(
                &runner_revision,
                native_row_workers,
                service_harness_revision.as_deref(),
                weight_representation,
            )?;
            let digest = sha256(&serde_json::to_vec(&policy).map_err(|error| error.to_string())?);
            Ok(json!({"policySha256": digest, "policy": policy,
                    "evidenceTemplate": {"schemaVersion": 2, "policySha256": digest, "identities": policy["identities"], "gates": required_gates(weight_representation == WeightRepresentation::CurrentRepackedPtq1).map(|gate| json!({"id": gate.id, "status": "pending", "note": "Evidence has not yet been collected and reviewed."})).collect::<Vec<_>>()}}))
        }
        Request::FileScore {
            runner_revision,
            evidence_path,
            evidence_sha256,
            native_row_workers,
            service_harness_revision,
            weight_representation,
        } => {
            let policy = policy(
                &runner_revision,
                native_row_workers,
                service_harness_revision.as_deref(),
                weight_representation,
            )?;
            let manifest = read(&evidence_path, MANIFEST_LIMIT)?;
            let digest = sha256(&manifest);
            require(
                !digest.is_empty() && evidence_sha256.is_none_or(|expected| expected == digest),
                "Promotion manifest differs from its independently retained SHA-256.",
            )?;
            let value = crate::strict_json::decode(crate::bounded_input::strip_utf8_bom(&manifest))
                .map_err(|error| crate::cli::bounded_json_error(&error))?;
            let mut result = score(
                value,
                &policy,
                evidence_path
                    .parent()
                    .ok_or("Promotion evidence needs an external parent directory.")?,
            )?;
            result["evidenceManifest"] = json!({
                "bytes": manifest.len(), "sha256": digest,
                "digestScope": "Exact input file bytes before JSON parsing; not a canonical JSON digest."
            });
            Ok(result)
        }
    }
}

#[cfg(test)]
mod tests;
