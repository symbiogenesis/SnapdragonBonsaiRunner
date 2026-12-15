//! Console-only maintenance and qualification commands.

use serde_json::Value;

pub(super) enum MaintenanceCommands {}

impl super::entry::ExtraCommands for MaintenanceCommands {
    const NAMES: &'static [&'static str] = bonsai_tools::COMMANDS;

    fn startup(command: &str, request: &Value) -> bool {
        startup_command(command, request)
    }

    #[cfg(windows)]
    fn needs_caller(command: &str, request: &Value) -> bool {
        needs_caller(command, request)
    }

    fn dispatch(command: &str, request: Value) -> bonsai_tools::Result<Value> {
        dispatch(command, request)
    }
}

fn startup_command(command: &str, request: &Value) -> bool {
    matches!(
        command,
        "source-build"
            | "acceptance-driver"
            | "sandbox-qualification"
            | "hexagon-tools"
            | "build-tools"
            | "provision"
            | "artifact"
            | "doctor"
            | "release-package"
    ) || (command == "zwz2-screen"
        && matches!(
            request["operation"].as_str(),
            Some("discover" | "capture-projector")
        ))
        || (command == "speech-build"
            && matches!(request["operation"].as_str(), Some("models" | "build")))
        || (command == "speech-evaluation" && request["operation"] == "evaluate")
        || (command == "steering-extract" && request["operation"] == "capture")
        || (command == "cpu-evaluation" && request["operation"] == "ci-capture")
}

#[cfg(windows)]
fn needs_caller(command: &str, request: &Value) -> bool {
    matches!(
        command,
        "completion"
            | "runtime-verify"
            | "inference-capabilities"
            | "cpu-check"
            | "server-plan"
            | "native-qualification"
    ) || (command == "cpu-evaluation" && request["operation"] == "capture")
        || (command == "speech-evaluation" && request["operation"] == "session")
}

fn dispatch(command: &str, request: Value) -> bonsai_tools::Result<Value> {
    match command {
        "hexagon-tools" => bonsai_tools::hexagon_tools::run(request),
        "build-tools" => bonsai_tools::build_tools::run(request),
        "provision" => bonsai_tools::provision::run(request),
        "artifact" => bonsai_tools::provision::artifact_run(request),
        "doctor" => bonsai_tools::doctor::run(request),
        "credentials" => bonsai_tools::credentials::run(request),
        "completion" => bonsai_tools::completion::run(request),
        "host-cpu" => bonsai_tools::host_cpu::run(&request),
        "host-gpu" => bonsai_tools::host_gpu::run(&request),
        "host-gpu-query" => bonsai_tools::host_gpu::query(&request),
        "host-opencl" => bonsai_tools::host_opencl::run(&request),
        "host-opencl-query" => bonsai_tools::host_opencl::query(&request),
        "opencl-projection" => bonsai_tools::opencl_projection::run(&request),
        "opencl-projection-worker" => bonsai_tools::opencl_projection::worker(&request),
        "cpu-evaluation" => bonsai_tools::cpu_evaluation::run(request),
        "cpu-check-plan" => bonsai_tools::completion::cpu_check_plan(request),
        "cpu-check-report" => bonsai_tools::completion::cpu_check_report(request),
        "cpu-check" => bonsai_tools::cpu_check::run(request),
        "server-plan" => bonsai_tools::server::plan(request),
        "server-policy" => bonsai_tools::server::run(request),
        "runtime-stage" => bonsai_tools::install::run(request),
        "runtime-verify" => bonsai_tools::runtime::run(request),
        "memory" if request.as_object().is_some_and(serde_json::Map::is_empty) => {
            bonsai_tools::completion::available_memory()
        }
        "qualification" => bonsai_tools::qualification::run(request),
        "creative-review" => bonsai_tools::creative_review::run(request),
        "calibration-manifest" => bonsai_tools::calibration_manifest::run(request),
        "weight-patch" => bonsai_tools::weight_patch::run(request),
        "ffn-plan" => bonsai_tools::ffn_plan::run(request),
        "ffn-surrogate" => bonsai_tools::ffn_surrogate::run(request),
        "adapter-edit" => bonsai_tools::adapter_edit::run(request),
        "adapter-stack" => bonsai_tools::adapter_stack::run(request),
        "lora-diff-audit" => bonsai_tools::lora_diff_audit::run(request),
        "zwz2-screen" => bonsai_tools::lora_diff_audit::zwz2_screen(request),
        "steering-extract" => bonsai_tools::steering_extract::run(request),
        "weight-edit-eval" => bonsai_tools::weight_edit_eval::run(request),
        "runtime-promotion" => bonsai_tools::runtime_promotion::run(request),
        "kv-promotion" => bonsai_tools::kv_promotion::run(request),
        "evidence-archive" => bonsai_tools::evidence_archive::run(request),
        "speech-models" => bonsai_tools::speech::run(request),
        "inference-lock" => bonsai_tools::inference_lock::run(request),
        "inference-capabilities" => bonsai_tools::inference_capabilities::run(request),
        "speech-build" => bonsai_tools::speech_build::run(request),
        "speech-evaluation" => bonsai_tools::speech_evaluation::run(request),
        "speech-lora" => bonsai_tools::speech_lora::run(request),
        "source-build" => bonsai_tools::source_build::run(request),
        "gguf" => bonsai_tools::gguf::run(request),
        "ptq1-capture" => bonsai_tools::ptq1_capture::run(request),
        "native-qualification" => bonsai_tools::native_qualification::run(request),
        "ptq1-packing" => bonsai_tools::ptq1_packing::run(request),
        "chunk-manifest" => bonsai_tools::chunk_manifest::run(request),
        "host-capabilities" => bonsai_tools::host_capabilities::run(&request),
        "native-acceptance-budget" => bonsai_tools::native_acceptance_budget::run(request),
        "hexagon-policy" => bonsai_tools::hexagon_policy::run(request),
        "pe-closure" => bonsai_tools::pe_closure::run(request),
        "native-link-verify" => bonsai_tools::native_link::run(request),
        "native-coff-runtime-observe" => bonsai_tools::native_link::observe_coff_runtime(request),
        "release-tool" => bonsai_tools::release_tool::run(&request),
        "native-reference" => bonsai_tools::native_reference::run(&request),
        "teacher-forced-compare" => bonsai_tools::native_reference::teacher_forced_compare(request),
        "greedy-trajectory-compare" => {
            bonsai_tools::native_reference::compare_greedy_trajectory(request)
        }
        "sampled-continuation-compare" => {
            bonsai_tools::native_reference::compare_sampled_continuation(request)
        }
        "acceptance-driver" => bonsai_tools::acceptance_driver::run(&request),
        "release-package" => bonsai_tools::release_package::run(request),
        "ci-report" => bonsai_tools::ci_report::run(request),
        "sandbox-qualification" => bonsai_tools::sandbox_qualification::run(&request),
        _ => Err("Unknown maintenance command.".into()),
    }
}
