//! Fixed launch arguments and environment-policy regressions; no real model starts.
use bonsai_broker::launch_policy::{
    LaunchPlan, MEMORY_LIMIT_BYTES, PolicyError, REQUIRED_AVAILABLE_BYTES, validate_environment,
};
use std::{ffi::OsString, path::PathBuf};

#[test]
fn inherited_overrides_are_case_insensitive_and_value_free() {
    for name in [
        "LLAMA_MODEL",
        "llamacpp_port",
        "GGML_BACKEND_PATH",
        "AIP_MODEL",
        "MTMD_MODEL",
        "HF_TOKEN",
        "HF_ENDPOINT",
        "MODEL_ENDPOINT",
    ] {
        assert_eq!(
            validate_environment([OsString::from(name)]),
            Err(PolicyError::Environment)
        );
    }
    assert!(validate_environment([OsString::from("PATH"), OsString::from("HF_HOME")]).is_ok());
}

#[test]
fn native_plans_validate_model_paths_without_a_publisher_backend() -> Result<(), PolicyError> {
    use bonsai_cpu_policy::{
        Bonsai25Variant, NariqVariant, bonsai25_model_artifact, nariq_model_artifact,
    };

    let data = std::env::temp_dir().join("Bonsai native policy unused data");
    let key = data.join("backend.key");
    for variant in [Bonsai25Variant::Pq2, Bonsai25Variant::Ptq1] {
        let plan = LaunchPlan::for_bonsai25(&data, 49152, &key, variant)?;
        let model =
            bonsai25_model_artifact(&data, variant).map_err(|_| PolicyError::Configuration)?;
        assert_eq!(plan.model_path, model.path);
        assert!(plan.reference_backend.is_none());
        assert_eq!(
            u64::try_from(plan.memory_limit_bytes),
            Ok(plan.required_available_bytes - 4 * 1024 * 1024 * 1024)
        );
        assert!(LaunchPlan::for_bonsai25(&data, 80, &key, variant).is_err());
    }
    let variant = NariqVariant::Bpw2_5;
    let plan = LaunchPlan::for_nariq(&data, 49152, &key, variant)?;
    let model = nariq_model_artifact(&data, variant).map_err(|_| PolicyError::Configuration)?;
    assert_eq!(plan.model_path, model.path);
    assert!(plan.reference_backend.is_none());
    Ok(())
}

#[test]
fn pinned_plan_uses_independent_tokens_and_fixed_memory_budget() {
    let data = std::env::temp_dir().join("Bonsai launch policy unused data");
    let key = std::env::temp_dir()
        .join("Bonsai launch policy unused key")
        .join("backend.key");
    let plan = LaunchPlan::reference(&data, 49152, &key);
    assert!(plan.is_ok());
    let Ok(plan) = plan else {
        return;
    };
    assert_eq!(plan.memory_limit_bytes, MEMORY_LIMIT_BYTES);
    assert_eq!(plan.required_available_bytes, REQUIRED_AVAILABLE_BYTES);
    assert_eq!(MEMORY_LIMIT_BYTES, 18 * 1024 * 1024 * 1024);
    assert_eq!(REQUIRED_AVAILABLE_BYTES, 22 * 1024 * 1024 * 1024);
    let Some(reference) = plan.reference_backend.as_ref() else {
        panic!("Reference plan lacked a verified runtime location");
    };
    assert_eq!(
        reference.executable,
        reference.runtime_directory.join("llama-server.exe")
    );
    assert_eq!(
        reference.archive_path,
        data.join("downloads/llama-b11840-bin-win-cpu-arm64.zip")
    );
    assert_eq!(reference.arguments[0], "--model");
    assert_eq!(PathBuf::from(&reference.arguments[1]), plan.model_path);
    assert_eq!(reference.arguments[6], "--api-key-file");
    assert_eq!(PathBuf::from(&reference.arguments[7]), key);
    assert!(reference.arguments.iter().any(|arg| arg == "--offline"));
    assert!(reference.arguments.iter().any(|arg| arg == "--no-ui"));
    assert!(reference.arguments.iter().any(|arg| arg == "--no-agent"));
    for expected in [
        ["--reasoning", "on"],
        ["--reasoning-effort", "xhigh"],
        ["--reasoning-budget", "-1"],
        ["--presence-penalty", "0.0"],
        ["--frequency-penalty", "0.0"],
        ["--repeat-penalty", "1.0"],
        ["--ctx-size", "8192"],
        ["--n-predict", "4096"],
        ["--cache-type-k", "f16"],
        ["--cache-type-v", "f16"],
    ] {
        assert!(
            reference
                .arguments
                .array_windows()
                .any(|pair| pair == &expected)
        );
    }
    assert!(
        !reference
            .arguments
            .iter()
            .any(|arg| arg == "--system-prompt")
    );
    assert!(
        !reference
            .arguments
            .iter()
            .any(|arg| arg == "--reasoning-max-tokens-floor")
    );
    assert!(LaunchPlan::reference(&data, 80, &key).is_err());
    assert!(LaunchPlan::reference(&PathBuf::from("relative"), 49152, &key).is_err());
}
