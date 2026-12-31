//! Native maintenance, provisioning and qualification commands for Bonsai.
#![forbid(unsafe_code)]

/// A command result suitable for a JSON receipt or a diagnostic on stderr.
pub type Result<T> = std::result::Result<T, String>;

fn require(condition: bool, message: &str) -> Result<()> {
    condition.ok_or_else(|| message.into())
}

const PRISM_INFERENCE_LOCK: &str = include_str!("../../../config/prism-inference.lock.json");

fn inference_lock_sha256(lock: &str) -> String {
    identity::sha256(lock.replace("\r\n", "\n").as_bytes())
}

/// Commands exposed by the maintenance executable and its checked bootstrap receipts.
pub const COMMANDS: &[&str] = &[
    "chat",
    "installed-chat",
    "bundled-chat",
    "chat-bundle",
    "hexagon-tools",
    "build-tools",
    "provision",
    "artifact",
    "doctor",
    "credentials",
    "memory",
    "host-cpu",
    "host-gpu",
    "host-opencl",
    "opencl-projection",
    "cpu-evaluation",
    "cpu-check-plan",
    "cpu-check-report",
    "cpu-check",
    "server-plan",
    "server-policy",
    "runtime-stage",
    "runtime-verify",
    "completion",
    "qualification",
    "creative-review",
    "calibration-manifest",
    "weight-patch",
    "ffn-plan",
    "ffn-surrogate",
    "adapter-edit",
    "adapter-stack",
    "lora-diff-audit",
    "zwz2-screen",
    "steering-extract",
    "weight-edit-eval",
    "runtime-promotion",
    "kv-promotion",
    "evidence-archive",
    "speech-models",
    "inference-lock",
    "inference-capabilities",
    "speech-build",
    "speech-evaluation",
    "speech-lora",
    "source-build",
    "chat-launch",
    "chat-prepare",
    "chat-package",
    "app-update",
    "gguf",
    "ptq1-capture",
    "native-qualification",
    "ptq1-packing",
    "chunk-manifest",
    "host-capabilities",
    "native-acceptance-budget",
    "startup-diagnostics",
    "hexagon-policy",
    "pe-closure",
    "native-link-verify",
    "native-coff-runtime-observe",
    "release-package",
    "release-tool",
    "native-reference",
    "teacher-forced-compare",
    "greedy-trajectory-compare",
    "sampled-continuation-compare",
    "acceptance-driver",
    "ci-report",
    "sandbox-qualification",
];

/// Returns the native maintenance protocol capabilities without reading a request.
#[must_use]
pub fn version() -> serde_json::Value {
    version_with_commands(COMMANDS)
}

/// Returns the protocol capabilities exposed by a particular executable.
#[must_use]
pub fn version_with_commands(commands: &[&str]) -> serde_json::Value {
    let inference: serde_json::Value =
        serde_json::from_str(PRISM_INFERENCE_LOCK).unwrap_or_default();
    serde_json::json!({
        "Name": "bonsai-tools", "Version": env!("CARGO_PKG_VERSION"),
        "ProtocolVersion": 5, "StartupProtocolVersion": 1,
        "BootstrapProtocolVersion": 1, "ChatLaunchProtocolVersion": 1, "Commands": commands,
        "BundleLauncherProtocol": chat_package::bundle::LAUNCHER_PROTOCOL,
        "CompiledInferenceLockSha256": inference_lock_sha256(PRISM_INFERENCE_LOCK),
        "CompiledInference": {"Version": inference["version"], "Commit": inference["commit"],
            "Target": inference["target"], "ArchiveSha256": inference["asset"]["sha256"]}
    })
}

/// Private credential creation through the existing audited Windows boundary.
pub mod credentials;

/// Bounded completion supervision with retained process and artifact ownership.
pub mod completion;

/// Model-free native CPU topology and current-process availability observations.
pub mod host_cpu;

/// Bounded model-free Vulkan adapter observations, without backend selection.
pub mod host_gpu;

/// Bounded model-free `OpenCL` feasibility observations, without backend selection.
pub mod host_opencl;

/// Explicit, fixed-shape original-PQ2 OpenCL projection with scalar replay.
pub mod opencl_projection;

/// Bounded paired CPU tuning plans for the X2 Elite Extreme CI lane.
pub mod cpu_evaluation;

/// Offline runtime verification and bounded probes with retained artifact guards.
pub mod runtime;

/// Offline paired objective checks for the creative review packet.
pub mod creative_review;
/// Fixed qualification plans, canonical identities, and offline gate scoring.
pub mod qualification;

/// Offline, source-bound research fitting for independent rank-one FFN patches.
#[cfg(feature = "linalg")]
pub mod weight_patch;

/// Offline intake and split admission for a bounded Bonsai 2.5 calibration capture.
pub mod calibration_manifest;
/// Scaled floating-point calibration, directional alignment and dispersion metrics.
pub mod calibration_metrics;

/// Offline bounded low-rank fitting of a complete FFN branch replacement.
#[cfg(feature = "linalg")]
pub mod ffn_surrogate;

/// Model-free heterogeneous FFN omission payload and factor accounting.
pub mod ffn_plan;

/// Offline, separately published edits to the approved adapter's F32 A factors.
pub mod adapter_edit;

/// Pure-Rust multi-rank `LoRA` adapter stack auditing, orthogonalization, and calibrated planning.
#[cfg(feature = "linalg")]
pub mod adapter_stack;

/// Read-only BF16 weight-diff and SVD spectrum audit for Gate 1 (`DR1`).
#[cfg(feature = "linalg")]
pub mod lora_diff_audit;

/// Pure-Rust `SB2CAP01`/`SB2STR02` surgical steering vector extraction, inspection, and AC X2 planning.
#[cfg(feature = "linalg")]
pub mod steering_extract;

/// Native W2/W3/W5/W8 three-arm weight-edit evaluator (`plan` and `score`).
pub mod weight_edit_eval;

/// Exact standard-profile promotion policy and offline evidence completeness review.
pub mod runtime_promotion;

/// Practical selected-device compressed-KV comparison plans and offline review.
pub mod kv_promotion;

/// Offline preservation and digest-anchored retrieval of reviewed evidence.
pub mod evidence_archive;

/// Pure server preflight policy shared with the development broker.
pub mod server;

/// Native CPU admission, verification and bounded decode checks.
pub mod cpu_check;

/// Offline runtime archive staging through the shared artifact policy.
pub mod install;

#[path = "speech_lora/asr_base.rs"]
mod asr_base;
/// Native speech artifact plans shared with the provisioning wrappers.
pub mod speech;
mod speech_gguf;

/// Offline review of a release receipt, exact source ZIP and ARM64 bundle.
pub mod inference_lock;

/// Model-free capability discovery from the exact pinned inference release.
pub mod inference_capabilities;

/// Speech compiler pins, model provisioning and companion builds.
pub mod speech_build;

/// CI-only paired speech plans and bounded native memory-capture sessions.
pub mod speech_evaluation;

/// Offline inspection, authoring, and magnitude pruning for TTS/ASR speech `LoRA` artifacts.
#[cfg(feature = "linalg")]
pub mod speech_lora;

/// Checked source builds for the maintenance tool and native chat executables.
pub mod source_build;

/// Native chat validation, provisioning and launch orchestration.
pub mod chat_launch;

/// Installed native chat package selection and integrity checks.
pub mod chat_package;

/// Bounded application release discovery and explicit Windows Installer updates.
pub mod app_update;

/// Verified GGUF file and shard-set inspection, pinned Swift export and hosted fixtures.
pub mod gguf;

/// Source-bound PTQ1 collector receipts and complete unsigned ABI comparisons.
pub mod ptq1_capture;

/// Fixed numerical captures and source request attribution with original owner budgets.
pub mod native_qualification;

/// Independent complete current-weight PTQ1 packing and preserved-byte checks.
pub mod ptq1_packing;

/// Parallel mapped CNG chunk-SHA-256 manifest generation and verification.
pub mod chunk_manifest;

/// Pure host capability projection and canonical CPU observation identities.
pub mod host_capabilities;

/// Aggregate owner and job deadline calculations for native acceptance.
pub mod native_acceptance_budget;

/// Bounded and credential-checked native startup log publication.
pub mod startup_diagnostics;

/// Offline Hexagon plans, source bindings and native evidence validation.
pub mod hexagon_policy;

/// Bounded static ARM64 PE imports and API-set dependency closure.
pub mod pe_closure;

/// Offline binding of retained native link inputs, PE imports and packaged bytes.
pub mod native_link;

/// Contributor release validation, native process supervision and notice policy.
pub mod release_tool;

/// Bounded independent reference format readers and complete-state comparisons.
pub mod native_reference;

/// Native owner-workflow profiles, original-budget bridges and process ownership.
pub mod acceptance_driver;

/// Native source-bound portable packaging and model-free extraction checks.
pub mod release_package;

/// Hosted prebuilt native sandbox controls and bounded owner qualification.
pub mod sandbox_qualification;

/// Retained caller identity for cancellation of native startup work.
pub mod startup_cancel;

/// Direct native command-line input and chat launch options.
pub mod cli;

/// Hosted Hexagon source builds and bounded SDK inventory.
pub mod hexagon_tools;

/// Source-bound engine, capture collector and publisher candidate builds.
pub mod build_tools;

/// Locked-artifact acquisition, verification and explicit runtime provisioning.
pub mod provision;

/// Model-free native host, driver and bounded tool inventory.
pub mod doctor;

/// Pure hosted capability, admission, runtime and fixed-work receipt gates.
pub mod ci_report;

/// Internal icon generation entrypoint; not a public CLI API.
#[doc(hidden)]
pub mod assets;

mod bounded_input;
mod ci_context;
mod data_dir;
#[cfg(feature = "linalg")]
mod dense_linalg;
mod fs_guard;
mod https_transfer;
mod identity;
mod native_startup;
mod pe_format;
#[cfg(windows)]
mod runtime_probe;
mod safetensors;

/// Runtime probe entry points for model-free native integration tests.
#[cfg(all(windows, feature = "test-probe"))]
#[doc(hidden)]
pub mod test_runtime_probe {
    pub use crate::runtime_probe::{Output, graphics_probe, inspect, run};
}

mod startup_cache;
mod startup_download;
mod startup_process;
mod strict_json;
mod zip_entry;
#[cfg(feature = "linalg")]
mod zwz2;
