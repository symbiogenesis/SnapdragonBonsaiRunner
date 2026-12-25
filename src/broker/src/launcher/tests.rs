use super::{LaunchConfig, LaunchError, LaunchProfile, validate_health, validate_models_pair};
use std::ffi::OsString;

#[test]
fn startup_failure_evidence_contains_only_fixed_stage_error_and_exit_fields() -> std::io::Result<()>
{
    for (stage, status, expected) in [
        (
            super::StartupStage::AuthenticatedReadiness,
            Ok(Some(0xC000_0142)),
            "Native backend startup failure: stage=authenticated-readiness, error=Backend, process=exited-0xC0000142\n",
        ),
        (
            super::StartupStage::NativeIdentity,
            Ok(None),
            "Native backend startup failure: stage=native-identity, error=Backend, process=running\n",
        ),
        (
            super::StartupStage::AuthenticatedReadiness,
            Err(std::io::Error::other(
                "private credential and path must never be formatted",
            )),
            "Native backend startup failure: stage=authenticated-readiness, error=Backend, process=status-unavailable\n",
        ),
    ] {
        let mut evidence = Vec::new();
        super::write_startup_failure(&mut evidence, stage, LaunchError::Backend, &status)?;
        assert_eq!(evidence, expected.as_bytes());
    }
    Ok(())
}

#[test]
fn sandbox_failure_evidence_preserves_validation_and_windows_causes() -> std::io::Result<()> {
    for error in [
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "native sandbox requires 1..128 explicit read-only grants",
        ),
        std::io::Error::from_raw_os_error(5),
    ] {
        let mut evidence = Vec::new();
        super::write_sandbox_failure(&mut evidence, &error)?;
        let evidence = String::from_utf8(evidence).map_err(std::io::Error::other)?;
        assert!(evidence.contains(&error.to_string()));
        assert!(evidence.contains(&format!("kind={:?}", error.kind())));
        assert!(evidence.contains(&format!("os={:?}", error.raw_os_error())));
    }
    Ok(())
}
#[test]
fn sandbox_preflight_distinguishes_parent_credentials_from_native_support() {
    assert_eq!(
        LaunchConfig::sandbox_support_error(std::io::ErrorKind::InvalidInput),
        LaunchError::SandboxEnvironment
    );
    for kind in [std::io::ErrorKind::Unsupported, std::io::ErrorKind::Other] {
        assert_eq!(
            LaunchConfig::sandbox_support_error(kind),
            LaunchError::SandboxUnavailable
        );
    }
}

#[test]
fn sandbox_start_classification_separates_unavailable_credentials_and_policy() {
    assert_eq!(
        LaunchConfig::classify_sandbox_start_error(&std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "native PSEC containment: API set is not implemented",
        )),
        LaunchError::SandboxUnavailable
    );
    assert_eq!(
        LaunchConfig::classify_sandbox_start_error(&std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "sandbox launch rejects inherited credential environment variables",
        )),
        LaunchError::SandboxEnvironment
    );
    assert_eq!(
        LaunchConfig::classify_sandbox_start_error(&std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "native sandbox requires 1..128 explicit read-only grants",
        )),
        LaunchError::Sandbox
    );
    assert_eq!(
        LaunchConfig::classify_sandbox_start_error(&std::io::Error::from_raw_os_error(5)),
        LaunchError::Sandbox
    );
}

fn args_with(extra: &[&str]) -> Vec<OsString> {
    let mut args = arguments();
    args.extend(extra.iter().map(OsString::from));
    args
}

fn has_flag_pair(args: &[OsString], flag: &str, value: &std::ffi::OsStr) -> bool {
    args.array_windows().any(|[f, v]| f == flag && v == value)
}

fn bonsai25_pq2_plan_for(
    data: &std::path::Path,
    key: &std::path::Path,
) -> Result<super::LaunchPlan, LaunchError> {
    super::LaunchPlan::for_bonsai25(data, 8081, key, bonsai_cpu_policy::Bonsai25Variant::Pq2)
        .map_err(|_| LaunchError::Policy)
}

fn arguments() -> Vec<OsString> {
    [
        "--launch-development",
        "--allow-unisolated-backend",
        "--data-directory",
        "C:\\ExternalData",
        "--evidence-parent",
        "C:\\ExternalEvidence",
        "--frontend-port",
        "0",
        "--backend-port",
        "8081",
    ]
    .into_iter()
    .map(OsString::from)
    .collect()
}

#[test]
fn installed_weight_edits_follow_base_and_yield_to_explicit_choices() -> std::io::Result<()> {
    use bonsai_cpu_policy::Bonsai25Variant;
    use bonsai_cpu_policy::chat_startup::weight_edits::{self, Pin, Role, Stack};
    let dir = crate::test_util::TempDir::new("Bonsai-LocalEdits")?;
    let data = dir.path();
    let mut args = arguments();
    args[3] = data.as_os_str().to_owned();
    args.extend(["--profile", "native-chat", "--bonsai-2-5", "pq2"].map(OsString::from));
    let pq2 = Bonsai25Variant::Pq2;
    let pin = |digit: &str| Pin {
        bytes: 100,
        sha256: digit.repeat(64),
    };
    let stack = Stack {
        primary: None,
        extras: vec![pin("b"), pin("a")],
        plan: Some(pin("c")),
        recovery: None,
        steering: Some(pin("d")),
    };
    let path = weight_edits::selection_path(data, pq2);
    let bytes = weight_edits::encode(pq2, Some(stack.clone())).map_err(std::io::Error::other)?;
    std::fs::write(
        &path,
        bonsai_windows_credentials::protect_private_data(&bytes)?,
    )?;
    let parse =
        |args| LaunchConfig::parse(args).map_err(|err| std::io::Error::other(format!("{err:?}")));
    let config = parse(args.clone())?;
    assert!(config.no_daisyrose_lora);
    assert_eq!(
        config.extra_loras[0],
        pin("b")
            .path(data, Role::Adapter)
            .map_err(std::io::Error::other)?
    );
    assert_eq!(config.installed_edits, Some(stack));
    let mut trial = args.clone();
    trial.extend(["--placement", "vulkan", "--vulkan-compact-sampled-top-k"].map(OsString::from));
    assert_eq!(
        LaunchConfig::parse_for_host_with_all_capabilities(
            trial, None, None, true, true, true, true
        )
        .err(),
        Some(LaunchError::Arguments)
    );
    let mut ptq1 = args.clone();
    ptq1.pop();
    ptq1.push("ptq1".into());
    assert!(parse(ptq1)?.installed_edits.is_none());
    std::fs::write(path, b"corrupt")?;
    assert!(matches!(
        LaunchConfig::parse(args.clone()),
        Err(LaunchError::Adapter)
    ));
    for flag in ["--no-daisyrose-lora", "--no-residual-direction"] {
        let mut bypass = args.clone();
        bypass.push(flag.into());
        assert!(parse(bypass)?.installed_edits.is_none());
    }
    Ok(())
}

#[test]
fn native_sandbox_requires_an_exclusive_explicit_launch_selection() {
    let mut sandboxed = arguments();
    sandboxed[1] = "--require-native-sandbox".into();
    assert!(
        LaunchConfig::parse(sandboxed.clone()).is_ok_and(|config| config.requires_native_sandbox())
    );
    assert!(LaunchConfig::parse(arguments()).is_ok_and(|config| !config.requires_native_sandbox()));
    for extra in ["--allow-unisolated-backend", "--require-native-sandbox"] {
        let mut conflicting = sandboxed.clone();
        conflicting.push(extra.into());
        assert_eq!(
            LaunchConfig::parse(conflicting).err(),
            Some(LaunchError::Arguments)
        );
    }
    sandboxed.remove(0);
    assert_eq!(
        LaunchConfig::parse(sandboxed).err(),
        Some(LaunchError::Arguments)
    );
}

#[test]
fn reset_on_cancel_is_explicit_native_chat_only() -> Result<(), LaunchError> {
    let default = LaunchConfig::parse(arguments())?;
    assert!(!default.reset_on_cancel);

    let mut native = arguments();
    native.extend(["--profile", "native-chat", "--native-engine"].map(OsString::from));
    assert!(!LaunchConfig::parse(native.clone())?.reset_on_cancel);

    let mut enabled = native;
    enabled.push("--reset-on-cancel".into());
    assert!(LaunchConfig::parse(enabled.clone())?.reset_on_cancel);

    let mut duplicate = enabled;
    duplicate.push("--reset-on-cancel".into());
    assert_eq!(
        LaunchConfig::parse(duplicate).err(),
        Some(LaunchError::Arguments)
    );

    let mut reference = arguments();
    reference.push("--reset-on-cancel".into());
    assert_eq!(
        LaunchConfig::parse(reference).err(),
        Some(LaunchError::Arguments)
    );

    Ok(())
}

#[test]
fn launch_requires_explicit_opt_ins_and_rejects_overrides() {
    assert!(LaunchConfig::parse(arguments()).is_ok());
    let mut missing = arguments();
    missing.remove(1);
    assert_eq!(
        LaunchConfig::parse(missing).err(),
        Some(LaunchError::Arguments)
    );
    for extra in [
        vec!["--model", "C:\\OtherModel"],
        vec!["--frontend-port", "5173"],
        vec!["--max-waiting", "9"],
        vec!["--allow-unverified-key-files"],
    ] {
        let mut args = arguments();
        args.extend(extra.into_iter().map(OsString::from));
        assert_eq!(
            LaunchConfig::parse(args).err(),
            Some(LaunchError::Arguments)
        );
    }
    let mut collision = arguments();
    collision[7] = OsString::from("8081");
    assert_eq!(
        LaunchConfig::parse(collision).err(),
        Some(LaunchError::Arguments)
    );
}

#[test]
fn native_row_workers_are_explicit_bounded_and_reach_only_the_native_child()
-> Result<(), LaunchError> {
    let mut native = arguments();
    native.extend(["--profile", "native-chat", "--native-engine"].map(OsString::from));
    assert_eq!(LaunchConfig::parse(native.clone())?.native_row_workers, 4);
    for invalid in ["0", "2", "3", "5", "16", "01", "+4", "4.0", " 4"] {
        let mut rejected = native.clone();
        rejected.extend(["--native-row-workers", invalid].map(OsString::from));
        assert_eq!(
            LaunchConfig::parse(rejected).err(),
            Some(LaunchError::Arguments)
        );
    }
    let mut missing = native.clone();
    missing.push("--native-row-workers".into());
    assert_eq!(
        LaunchConfig::parse(missing).err(),
        Some(LaunchError::Arguments)
    );
    let mut repeated = native.clone();
    repeated.extend(["--native-row-workers", "1", "--native-row-workers", "4"].map(OsString::from));
    assert_eq!(
        LaunchConfig::parse(repeated).err(),
        Some(LaunchError::Arguments)
    );
    for workers in ["4", "8", "12"] {
        let mut reference = arguments();
        reference.extend(["--native-row-workers", workers].map(OsString::from));
        assert_eq!(
            LaunchConfig::parse(reference).err(),
            Some(LaunchError::Arguments)
        );
    }
    let data = std::env::temp_dir().join("Bonsai-row-routing");
    let key = data.join("backend.key");
    let plan =
        super::LaunchPlan::for_bonsai25(&data, 8081, &key, bonsai_cpu_policy::Bonsai25Variant::Pq2)
            .map_err(|_| LaunchError::Policy)?;
    for workers in ["1", "4", "8", "12"] {
        let mut args = native.clone();
        args.extend(["--native-row-workers", workers].map(OsString::from));
        let config = LaunchConfig::parse(args)?;
        let child = config.native_arguments(&plan, Some(&key));
        let expected_flag = workers != "1";
        assert_eq!(
            child.iter().filter(|arg| *arg == "--row-workers").count(),
            usize::from(expected_flag)
        );
        if expected_flag {
            assert!(
                child
                    .array_windows()
                    .any(|[flag, value]| flag == "--row-workers" && value == workers)
            );
        }
        assert!(!child.iter().any(|arg| arg == "--abliterate-lora"));
        assert!(!child.iter().any(|arg| arg == "--use-repacked-ptq1"));
    }
    for family in ["x1", "x2"] {
        let mut args = native.clone();
        args.extend(["--native-row-workers", "1", "--cpu-family", family].map(OsString::from));
        let child = LaunchConfig::parse(args)?.native_arguments(&plan, None);
        for [name, value] in [["--row-workers", "1"], ["--cpu-family", family]] {
            assert!(
                child
                    .array_windows()
                    .any(|[flag, argument]| flag == name && argument == value)
            );
        }
    }
    Ok(())
}

#[test]
fn daisyrose_lora_cli_gate_and_native_arguments_wire_sections_and_flags() -> Result<(), LaunchError>
{
    let data = std::env::temp_dir().join("Bonsai-daisyrose-args");
    let key = data.join("backend.key");
    let daisy_path = std::env::temp_dir().join("daisyrose-vet.gguf");
    let daisy_sha = "e".repeat(64);
    let daisy_flag = daisy_path.to_string_lossy().into_owned();

    // Promoted v0.1.34 release pin admits --daisyrose-lora for native Bonsai launches.
    let admitted_daisy = LaunchConfig::parse(args_with(&[
        "--profile",
        "native-chat",
        "--native-engine",
        "--daisyrose-lora",
        &daisy_flag,
    ]))?;
    assert_eq!(
        admitted_daisy.daisyrose_lora.as_deref(),
        Some(daisy_path.as_path())
    );

    let mut config =
        LaunchConfig::parse(args_with(&["--profile", "native-chat", "--native-engine"]))?;
    config.daisyrose_lora = Some(daisy_path.clone());
    let mut plan = bonsai25_pq2_plan_for(&data, &key)?;
    let initial_limit = plan.working_set_limit_bytes;
    let daisy_reserve =
        usize::try_from(8_000_000 + bonsai_cpu_policy::DAISYROSE_SCRATCH_HEADROOM_BYTES)
            .map_err(|_| LaunchError::Policy)?;
    plan.working_set_limit_bytes = initial_limit + daisy_reserve;
    plan.enable_daisyrose_lora(crate::launch_policy::DaisyRoseLoraPlan {
        path: daisy_path.clone(),
        bytes: 8_000_000,
        sha256: daisy_sha.clone(),
        max_rank: 16,
    })
    .map_err(|_| LaunchError::Policy)?;
    assert_eq!(plan.native_child_memory_limit_bytes(), initial_limit);

    let pipe_args = config.native_arguments(&plan, None);
    assert!(has_flag_pair(
        &pipe_args,
        "--verified-sections",
        std::ffi::OsStr::new("2")
    ));
    assert!(has_flag_pair(
        &pipe_args,
        "--daisyrose-lora",
        daisy_path.as_os_str()
    ));
    assert!(has_flag_pair(
        &pipe_args,
        "--daisyrose-lora-bytes",
        std::ffi::OsStr::new("8000000")
    ));
    assert!(has_flag_pair(
        &pipe_args,
        "--daisyrose-lora-sha256",
        std::ffi::OsStr::new(daisy_sha.as_str())
    ));
    Ok(())
}

fn build_test_daisyrose_gguf(path: &std::path::Path, rank: u16) -> std::io::Result<String> {
    let mut kv = Vec::new();
    let push_str = |out: &mut Vec<u8>, s: &str| {
        let len = u64::try_from(s.len()).unwrap_or(0);
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    };
    let push_kv_str = |out: &mut Vec<u8>, key: &str, val: &str| {
        push_str(out, key);
        out.extend_from_slice(&8_u32.to_le_bytes());
        push_str(out, val);
    };
    let push_kv_f32 = |out: &mut Vec<u8>, key: &str, val: f32| {
        push_str(out, key);
        out.extend_from_slice(&6_u32.to_le_bytes());
        out.extend_from_slice(&val.to_le_bytes());
    };
    let push_kv_u32 = |out: &mut Vec<u8>, key: &str, val: u32| {
        push_str(out, key);
        out.extend_from_slice(&4_u32.to_le_bytes());
        out.extend_from_slice(&val.to_le_bytes());
    };
    push_kv_str(&mut kv, "general.type", "adapter");
    push_kv_str(&mut kv, "adapter.type", "lora");
    push_kv_f32(&mut kv, "adapter.lora.alpha", 16.0);
    push_kv_f32(&mut kv, "adapter.lora_alpha", 16.0);
    push_kv_u32(&mut kv, "general.alignment", 32);

    let r_u64 = u64::from(rank);
    let a_data = [0x00_u8, 0x3c].repeat(4 * usize::from(rank));
    let b_data = [0x00_u8, 0x3c].repeat(usize::from(rank) * 3);
    let tensors = [
        ("blk.0.ffn_down.weight.lora_a", [4_u64, r_u64], a_data),
        ("blk.0.ffn_down.weight.lora_b", [r_u64, 3_u64], b_data),
    ];

    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3_u32.to_le_bytes());
    out.extend_from_slice(&2_u64.to_le_bytes());
    out.extend_from_slice(&5_u64.to_le_bytes());
    out.extend_from_slice(&kv);

    let mut offset = 0_usize;
    for (name, dims, data) in &tensors {
        push_str(&mut out, name);
        out.extend_from_slice(&2_u32.to_le_bytes());
        out.extend_from_slice(&dims[0].to_le_bytes());
        out.extend_from_slice(&dims[1].to_le_bytes());
        out.extend_from_slice(&1_u32.to_le_bytes());
        out.extend_from_slice(&(u64::try_from(offset).unwrap_or(0)).to_le_bytes());
        offset += data.len().next_multiple_of(32);
    }
    let header_padded = out.len().next_multiple_of(32);
    out.resize(header_padded, 0);
    for (_, _, data) in &tensors {
        out.extend_from_slice(data);
        let padded = data.len().next_multiple_of(32);
        out.resize(out.len() + (padded - data.len()), 0);
    }
    std::fs::write(path, &out)?;
    let expected = bonsai_artifacts::verify_multi_rank_lora_gguf(
        path,
        64,
        u64::try_from(out.len()).map_err(std::io::Error::other)?,
        bonsai_artifacts::MultiRankEnvelope::NpuFriendly,
    )
    .map_err(|error| std::io::Error::other(format!("{error:?}")))?;
    Ok(expected.sha256().to_owned())
}

#[test]
fn daisyrose_no_flag_and_promoted_selection_rules() -> Result<(), LaunchError> {
    let mut no_daisy = arguments();
    no_daisy.extend(
        [
            "--profile",
            "native-chat",
            "--native-engine",
            "--no-daisyrose-lora",
        ]
        .map(OsString::from),
    );
    let no_daisy_cfg = LaunchConfig::parse(no_daisy.clone())?;
    assert!(no_daisy_cfg.no_daisyrose_lora);

    let mut duplicate_no_daisy = no_daisy.clone();
    duplicate_no_daisy.push("--no-daisyrose-lora".into());
    assert_eq!(
        LaunchConfig::parse(duplicate_no_daisy).err(),
        Some(LaunchError::Arguments)
    );

    let mut conflict = no_daisy;
    conflict.extend([
        OsString::from("--daisyrose-lora"),
        OsString::from(r"C:\ExternalData\daisy.gguf"),
    ]);
    assert_eq!(
        LaunchConfig::parse(conflict).err(),
        Some(LaunchError::Arguments)
    );

    let mut ref_no_daisy = arguments();
    ref_no_daisy.push("--no-daisyrose-lora".into());
    assert_eq!(
        LaunchConfig::parse(ref_no_daisy).err(),
        Some(LaunchError::Arguments)
    );

    let promoted_path = std::path::PathBuf::from(r"C:\ExternalData\adapters\rev\daisy.gguf");
    let promoted = bonsai_cpu_policy::DaisyRoseLoraArtifact {
        path: promoted_path.clone(),
        bytes: 1024,
        sha256: "a".repeat(64),
        base_model_sha256: bonsai_cpu_policy::Bonsai25Variant::Pq2.sha256().into(),
        envelope: "npu-friendly".into(),
        dtype: "f16".into(),
        max_rank: 16,
        target_count: 1,
        repository: "symbiogenesis/DaisyRose-Swift-LoRA".into(),
        revision: "0123456789abcdef0123456789abcdef01234567".into(),
        release: None,
        filename: "daisy.gguf".into(),
        url: "https://huggingface.co/symbiogenesis/DaisyRose-Swift-LoRA/resolve/0123456789abcdef0123456789abcdef01234567/daisy.gguf".into(),
        default_enabled: true,
        default_scale_tenths: Some(10),
    };
    let mut unpromoted = promoted.clone();
    unpromoted.default_enabled = false;
    let mut wrong_base = promoted.clone();
    wrong_base.base_model_sha256 = "0".repeat(64);

    let mut base_args = arguments();
    base_args.extend(["--profile", "native-chat"].map(OsString::from));
    let base_cfg = LaunchConfig::parse(base_args)?;

    assert_eq!(
        base_cfg.resolve_daisyrose_selection_with(Some(unpromoted.clone())),
        None
    );
    assert_eq!(
        base_cfg.resolve_daisyrose_selection_with(Some(wrong_base)),
        None
    );
    assert_eq!(
        base_cfg.resolve_daisyrose_selection_with(Some(promoted.clone())),
        Some(super::DaisyRoseSelection::Pinned {
            artifact: Box::new(promoted.clone()),
            explicitly_passed: false,
        })
    );
    assert_eq!(
        no_daisy_cfg.resolve_daisyrose_selection_with(Some(promoted.clone())),
        None
    );

    let mut explicit_matching = LaunchConfig::parse({
        let mut args = arguments();
        args.extend(["--profile", "native-chat"].map(OsString::from));
        args
    })?;
    explicit_matching.daisyrose_lora = Some(std::path::PathBuf::from(
        r"c:/externaldata/adapters/rev/daisy.gguf",
    ));
    assert_eq!(
        explicit_matching.resolve_daisyrose_selection_with(Some(promoted.clone())),
        Some(super::DaisyRoseSelection::Pinned {
            artifact: Box::new(promoted.clone()),
            explicitly_passed: true,
        })
    );
    assert_eq!(
        explicit_matching.resolve_daisyrose_selection_with(Some(unpromoted.clone())),
        Some(super::DaisyRoseSelection::Pinned {
            artifact: Box::new(unpromoted),
            explicitly_passed: true,
        })
    );

    let other_path = std::path::PathBuf::from(r"C:\ExternalData\other.gguf");
    explicit_matching.daisyrose_lora = Some(other_path.clone());
    assert_eq!(
        explicit_matching.resolve_daisyrose_selection_with(Some(promoted)),
        Some(super::DaisyRoseSelection::Explicit {
            path: other_path,
            base_sha256: bonsai_cpu_policy::Bonsai25Variant::Pq2.sha256(),
        })
    );
    Ok(())
}

#[test]
fn daisyrose_active_cache_aliases_preserve_explicit_pin() -> std::io::Result<()> {
    let launch_error = |error| std::io::Error::other(format!("{error:?}"));
    let dir = crate::test_util::TempDir::new("Bonsai-daisyrose-cache-aliases")?;
    let mut args = arguments();
    args.extend(["--profile", "native-chat"].map(OsString::from));
    let mut config = LaunchConfig::parse(args).map_err(launch_error)?;
    config.data = dir.path().to_path_buf();

    let revision = "1".repeat(40);
    let hosted = config
        .data
        .join("adapters")
        .join(&revision)
        .join("hosted.gguf");
    std::fs::create_dir_all(
        hosted
            .parent()
            .ok_or_else(|| std::io::Error::other("Missing hosted adapter parent"))?,
    )?;
    let sha256 = build_test_daisyrose_gguf(&hosted, 4)?;
    let bytes = std::fs::metadata(&hosted)?.len();
    let local = config
        .data
        .join("adapters")
        .join(&sha256)
        .join("daisyrose-npu-r16-drw1.gguf");
    std::fs::create_dir_all(
        local
            .parent()
            .ok_or_else(|| std::io::Error::other("Missing SHA-keyed adapter parent"))?,
    )?;
    std::fs::copy(&hosted, &local)?;

    let mut promoted = bonsai_cpu_policy::DaisyRoseLoraArtifact {
        path: hosted.clone(),
        bytes,
        sha256: sha256.clone(),
        base_model_sha256: bonsai_cpu_policy::Bonsai25Variant::Pq2.sha256().into(),
        envelope: "npu-friendly".into(),
        dtype: "f16".into(),
        max_rank: 4,
        target_count: 1,
        repository: "example/DaisyRose".into(),
        revision: revision.clone(),
        release: None,
        filename: "hosted.gguf".into(),
        url: format!("https://raw.githubusercontent.com/example/DaisyRose/{revision}/hosted.gguf"),
        default_enabled: true,
        default_scale_tenths: Some(10),
    };

    // The hosted destination exists, but naming the older SHA-keyed copy still uses the lock.
    config.daisyrose_lora = Some(local.clone());
    let pinned_local = config
        .resolve_daisyrose_selection_with(Some(promoted.clone()))
        .ok_or_else(|| std::io::Error::other("Missing explicit local adapter selection"))?;
    let verified = LaunchConfig::verify_daisyrose_selection(&pinned_local)
        .map_err(launch_error)?
        .ok_or_else(|| std::io::Error::other("Missing verified local adapter"))?;
    assert_eq!(verified.guard.path(), local);
    assert_eq!(verified.guard.sha256(), sha256);
    assert_eq!(verified.default_scale_tenths, 10);
    assert!(!verified.sheddable);
    drop(verified);

    let mut modified = std::fs::read(&local)?;
    modified
        .last_chunk_mut::<32>()
        .ok_or_else(|| std::io::Error::other("Missing final fixture tensor"))?[0] = 1;
    std::fs::write(&local, &modified)?;
    assert_eq!(
        LaunchConfig::verify_daisyrose_selection(&pinned_local).err(),
        Some(LaunchError::Adapter)
    );

    let custom = dir.path().join("custom.gguf");
    std::fs::write(&custom, modified)?;
    config.daisyrose_lora = Some(custom.clone());
    let custom_selection = config
        .resolve_daisyrose_selection_with(Some(promoted.clone()))
        .ok_or_else(|| std::io::Error::other("Missing custom adapter selection"))?;
    assert_eq!(
        custom_selection,
        super::DaisyRoseSelection::Explicit {
            path: custom,
            base_sha256: bonsai_cpu_policy::Bonsai25Variant::Pq2.sha256(),
        }
    );
    assert_eq!(
        LaunchConfig::verify_daisyrose_selection(&custom_selection)
            .map_err(launch_error)?
            .ok_or_else(|| std::io::Error::other("Missing verified custom adapter"))?
            .default_scale_tenths,
        10
    );

    // A hosted file can appear after selection resolved to the local cache path.
    config.daisyrose_lora = Some(hosted.clone());
    promoted.path = local;
    let pinned_hosted = config
        .resolve_daisyrose_selection_with(Some(promoted))
        .ok_or_else(|| std::io::Error::other("Missing explicit hosted adapter selection"))?;
    let verified = LaunchConfig::verify_daisyrose_selection(&pinned_hosted)
        .map_err(launch_error)?
        .ok_or_else(|| std::io::Error::other("Missing verified hosted adapter"))?;
    assert_eq!(verified.guard.path(), hosted);
    assert_eq!(verified.default_scale_tenths, 10);
    Ok(())
}

#[test]
fn automatic_quarter_edit_uses_a_separate_cache_and_yields_to_rollback() -> std::io::Result<()> {
    use bonsai_cpu_policy::Bonsai25Variant;
    use bonsai_cpu_policy::chat_startup::weight_edits::{self, Pin, Role};
    let dir = crate::test_util::TempDir::new("Bonsai-W2-Defaults")?;
    let data = dir.path();
    let mut args = arguments();
    args[3] = data.as_os_str().to_owned();
    args.extend(["--profile", "native-chat", "--bonsai-2-5", "pq2"].map(OsString::from));
    let variant = Bonsai25Variant::Pq2;
    let parent = bonsai_cpu_policy::DaisyRoseLoraArtifact::local_install_destination(data)
        .map_err(std::io::Error::other)?;
    std::fs::create_dir_all(
        parent
            .path
            .parent()
            .ok_or_else(|| std::io::Error::other("parent"))?,
    )?;
    std::fs::write(&parent.path, b"unverified parent")?;
    let pin = Pin {
        bytes: 100,
        sha256: "c".repeat(64),
    };
    let path = pin
        .path(data, Role::Adapter)
        .map_err(std::io::Error::other)?;
    let receipt = weight_edits::automatic_daisyrose_path(data);
    let clear =
        weight_edits::encode_automatic_daisyrose(pin.clone()).map_err(std::io::Error::other)?;
    std::fs::write(
        &receipt,
        bonsai_windows_credentials::protect_private_data(&clear)?,
    )?;
    let config =
        LaunchConfig::parse(args).map_err(|err| std::io::Error::other(format!("{err:?}")))?;
    let resolve = || {
        config
            .resolve_daisyrose_selection()
            .map_err(|err| std::io::Error::other(format!("{err:?}")))
    };
    let selected = resolve()?.ok_or_else(|| std::io::Error::other("No candidate"))?;
    assert!(
        matches!(&selected, super::DaisyRoseSelection::Generated { candidate, .. }
        if candidate.path == path && candidate.sha256 == pin.sha256)
    );
    assert!(matches!(
        LaunchConfig::verify_daisyrose_selection(&selected),
        Ok(None)
    ));
    std::fs::write(
        weight_edits::selection_path(data, variant),
        bonsai_windows_credentials::protect_private_data(
            &weight_edits::encode(variant, None).map_err(std::io::Error::other)?,
        )?,
    )?;
    assert!(matches!(
        resolve()?,
        Some(super::DaisyRoseSelection::Pinned { .. })
    ));
    Ok(())
}

#[test]
fn daisyrose_pinned_verification_recovers_optional_local_copy() -> std::io::Result<()> {
    let dir = crate::test_util::TempDir::new("Bonsai-daisyrose-verify")?;
    let gguf_path = dir.path().join("daisy-test.gguf");
    let sha256 = build_test_daisyrose_gguf(&gguf_path, 4)?;
    let bytes = std::fs::metadata(&gguf_path)?.len();

    let promoted = bonsai_cpu_policy::DaisyRoseLoraArtifact {
        path: gguf_path.clone(),
        bytes,
        sha256: sha256.clone(),
        base_model_sha256: "b".repeat(64),
        envelope: "npu-friendly".into(),
        dtype: "f16".into(),
        max_rank: 4,
        target_count: 1,
        repository: "symbiogenesis/DaisyRose-Swift-LoRA".into(),
        revision: "0123456789abcdef0123456789abcdef01234567".into(),
        release: None,
        filename: "daisy-test.gguf".into(),
        url: "https://huggingface.co/symbiogenesis/DaisyRose-Swift-LoRA/resolve/0123456789abcdef0123456789abcdef01234567/daisy-test.gguf".into(),
        default_enabled: true,
        default_scale_tenths: Some(10),
    };

    let verify = |artifact: bonsai_cpu_policy::DaisyRoseLoraArtifact, explicit: bool| {
        LaunchConfig::verify_daisyrose_selection(&super::DaisyRoseSelection::Pinned {
            artifact: Box::new(artifact),
            explicitly_passed: explicit,
        })
    };

    let verified = verify(promoted.clone(), false)
        .map_err(|error| std::io::Error::other(format!("{error:?}")))?
        .ok_or_else(|| std::io::Error::other("Expected verified DaisyRose"))?;
    assert_eq!(verified.default_scale_tenths, 10);
    assert!(verified.sheddable);
    assert_eq!(verified.guard.sha256(), sha256);
    assert_eq!(verified.guard.bytes(), bytes);
    drop(verified);

    let mutations: [fn(&mut bonsai_cpu_policy::DaisyRoseLoraArtifact); 6] = [
        |a| a.sha256 = "0".repeat(64),
        |a| a.bytes = a.bytes.saturating_sub(1),
        |a| a.target_count = 2,
        |a| a.max_rank = 3,
        |a| a.max_rank = 5,
        |a| a.dtype = "f32".to_owned(),
    ];
    for mutate in mutations {
        let mut candidate = promoted.clone();
        mutate(&mut candidate);
        assert_eq!(verify(candidate, false).err(), Some(LaunchError::Adapter));
    }

    let mut local = promoted.clone();
    local.url.clear();
    let mut generated = local.clone();
    generated.sha256 = "d".repeat(64);
    let fallback =
        LaunchConfig::verify_daisyrose_selection(&super::DaisyRoseSelection::Generated {
            candidate: Box::new(generated),
            original: Box::new(local.clone()),
        })
        .map_err(|err| std::io::Error::other(format!("{err:?}")))?
        .ok_or_else(|| std::io::Error::other("Expected original after cache mismatch"))?;
    assert_eq!(fallback.guard.sha256(), sha256);
    assert!(fallback.sheddable);
    drop(fallback);
    for explicit in [false, true] {
        let verified = verify(local.clone(), explicit)
            .map_err(|error| std::io::Error::other(format!("{error:?}")))?
            .ok_or_else(|| std::io::Error::other("Expected verified local DaisyRose"))?;
        assert_eq!(verified.default_scale_tenths, 10);
        assert_eq!(verified.guard.sha256(), sha256);
        assert_eq!(verified.sheddable, !explicit);
    }

    // Change a finite factor value in the final aligned tensor, retaining the file length.
    let mut corrupted = std::fs::read(&gguf_path)?;
    corrupted
        .last_chunk_mut::<32>()
        .ok_or_else(|| std::io::Error::other("Missing final fixture tensor"))?[0] = 1;
    std::fs::write(&gguf_path, &corrupted)?;
    assert!(matches!(verify(local.clone(), false), Ok(None)));
    assert_eq!(
        verify(local.clone(), true).err(),
        Some(LaunchError::Adapter)
    );
    assert_eq!(
        verify(promoted.clone(), false).err(),
        Some(LaunchError::Adapter)
    );
    assert_eq!(std::fs::read(&gguf_path)?, corrupted);

    // Restoring the same locked bytes makes the adapter available on the next attempt.
    assert_eq!(build_test_daisyrose_gguf(&gguf_path, 4)?, sha256);
    assert!(matches!(verify(local.clone(), false), Ok(Some(_))));

    std::fs::remove_file(&gguf_path)?;
    assert!(matches!(verify(local.clone(), false), Ok(None)));
    assert_eq!(verify(local, true).err(), Some(LaunchError::Adapter));
    assert_eq!(verify(promoted, false).err(), Some(LaunchError::Adapter));
    Ok(())
}

#[test]
fn daisyrose_tight_ram_sheds_promoted_but_rejects_explicit() -> Result<(), LaunchError> {
    let mut args = arguments();
    args.extend(["--profile", "native-chat"].map(OsString::from));
    let config = LaunchConfig::parse(args)?;
    let daisy_reserve = 80 * 1024 * 1024_u64;
    let max_probe = 64 * 1024 * 1024 * 1024_u64;

    fn find_min_budget(max_probe: u64, probe: impl Fn(u64) -> bool) -> u64 {
        let mut lo = 1_u64;
        let mut hi = max_probe;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if probe(mid) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        lo
    }

    let min_calibrated = find_min_budget(max_probe, |bytes| {
        config
            .calibrated_context_plan_with_daisyrose(bytes, false, 0)
            .is_ok()
    });
    assert_eq!(
        config
            .resolve_calibrated_daisyrose_admission(min_calibrated - 1, false, daisy_reserve, true,)
            .err(),
        Some(LaunchError::Memory)
    );
    for boundary in [min_calibrated, min_calibrated + daisy_reserve - 1] {
        let (_plan, admitted) =
            config.resolve_calibrated_daisyrose_admission(boundary, false, daisy_reserve, true)?;
        assert!(!admitted);
        assert_eq!(
            config
                .resolve_calibrated_daisyrose_admission(boundary, false, daisy_reserve, false)
                .err(),
            Some(LaunchError::Memory)
        );
    }
    let (_plan, admitted) = config.resolve_calibrated_daisyrose_admission(
        min_calibrated + daisy_reserve,
        false,
        daisy_reserve,
        true,
    )?;
    assert!(admitted);

    Ok(())
}

#[test]
fn snapdragon_x1_host_defaults_native_row_workers_to_eight() -> Result<(), LaunchError> {
    use bonsai_cpu_policy::hardware::SnapdragonFamily;

    let mut native_args = arguments();
    native_args.extend(["--profile", "native-chat"].map(OsString::from));
    assert_eq!(
        LaunchConfig::parse_for_family(native_args.clone(), Some(SnapdragonFamily::XElite))?
            .native_row_workers,
        8
    );
    assert_eq!(
        LaunchConfig::parse_for_family(
            native_args.clone(),
            Some(SnapdragonFamily::X2EliteExtreme)
        )?
        .native_row_workers,
        8
    );
    assert_eq!(
        LaunchConfig::parse_for_family(native_args.clone(), None)?.native_row_workers,
        4
    );
    let mut explicit = native_args.clone();
    explicit.extend(["--native-row-workers", "12"].map(OsString::from));
    assert_eq!(
        LaunchConfig::parse_for_family(explicit, Some(SnapdragonFamily::XElite))?
            .native_row_workers,
        12
    );
    assert_eq!(
        LaunchConfig::parse_for_family(arguments(), Some(SnapdragonFamily::XElite))?
            .native_row_workers,
        1
    );
    Ok(())
}

#[test]
fn host_memory_constraint_selects_ptq1_dynamically_while_respecting_cache_and_overrides()
-> Result<(), LaunchError> {
    use bonsai_cpu_policy::{Bonsai25MemorySnapshot, Bonsai25Variant, bonsai25_model_artifact};

    const GIB: u64 = 1024 * 1024 * 1024;
    let healthy = Some(Bonsai25MemorySnapshot {
        total_physical_bytes: 32 * GIB,
        available_physical_bytes: 20 * GIB,
    });
    let constrained_16g = Some(Bonsai25MemorySnapshot {
        total_physical_bytes: 16 * GIB,
        available_physical_bytes: 15 * GIB,
    });
    let constrained_32g = Some(Bonsai25MemorySnapshot {
        total_physical_bytes: 32 * GIB,
        available_physical_bytes: 11 * GIB,
    });

    let root = std::env::temp_dir().join(format!("Bonsai-broker-dyn-ptq1-{}", std::process::id()));
    if root.exists() {
        std::fs::remove_dir_all(&root).map_err(|_| LaunchError::Path)?;
    }
    std::fs::create_dir_all(&root).map_err(|_| LaunchError::Path)?;
    let data = root.join("data");
    std::fs::create_dir_all(&data).map_err(|_| LaunchError::Path)?;

    let make_args = |extra: &[&str]| -> Vec<OsString> {
        let mut out = vec![
            "--launch-development".into(),
            "--require-native-sandbox".into(),
            "--profile".into(),
            "native-chat".into(),
            "--data-directory".into(),
            data.clone().into_os_string(),
            "--evidence-parent".into(),
            root.clone().into_os_string(),
            "--frontend-port".into(),
            "0".into(),
            "--backend-port".into(),
            "8081".into(),
        ];
        out.extend(extra.iter().map(OsString::from));
        out
    };

    // No files cached yet: constrained hosts select PTQ1, healthy hosts keep PQ2.
    assert_eq!(
        LaunchConfig::parse_for_host(make_args(&[]), None, constrained_16g)?.bonsai25_variant(),
        Some(Bonsai25Variant::Ptq1)
    );
    assert_eq!(
        LaunchConfig::parse_for_host(make_args(&[]), None, constrained_32g)?.bonsai25_variant(),
        Some(Bonsai25Variant::Ptq1)
    );
    assert_eq!(
        LaunchConfig::parse_for_host(make_args(&[]), None, healthy)?.bonsai25_variant(),
        Some(Bonsai25Variant::Pq2)
    );

    // Explicit flags override host memory.
    assert_eq!(
        LaunchConfig::parse_for_host(make_args(&["--bonsai-2-5", "pq2"]), None, constrained_16g)?
            .bonsai25_variant(),
        Some(Bonsai25Variant::Pq2)
    );
    assert_eq!(
        LaunchConfig::parse_for_host(make_args(&["--bonsai-2-5", "ptq1"]), None, healthy)?
            .bonsai25_variant(),
        Some(Bonsai25Variant::Ptq1)
    );

    // Single cached PTQ1 file stays selected even with healthy RAM.
    let ptq1_path = bonsai25_model_artifact(&data, Bonsai25Variant::Ptq1)
        .map_err(|_| LaunchError::Policy)?
        .path;
    std::fs::create_dir_all(ptq1_path.parent().ok_or(LaunchError::Path)?)
        .map_err(|_| LaunchError::Path)?;
    std::fs::write(&ptq1_path, b"placeholder").map_err(|_| LaunchError::Path)?;
    assert_eq!(
        LaunchConfig::parse_for_host(make_args(&[]), None, healthy)?.bonsai25_variant(),
        Some(Bonsai25Variant::Ptq1)
    );

    // Both cached: switches back to dynamic memory constraint selection.
    let pq2_path = bonsai25_model_artifact(&data, Bonsai25Variant::Pq2)
        .map_err(|_| LaunchError::Policy)?
        .path;
    std::fs::write(&pq2_path, b"placeholder").map_err(|_| LaunchError::Path)?;
    assert_eq!(
        LaunchConfig::parse_for_host(make_args(&[]), None, healthy)?.bonsai25_variant(),
        Some(Bonsai25Variant::Pq2)
    );
    assert_eq!(
        LaunchConfig::parse_for_host(make_args(&[]), None, constrained_32g)?.bonsai25_variant(),
        Some(Bonsai25Variant::Ptq1)
    );

    std::fs::remove_dir_all(&root).map_err(|_| LaunchError::Path)?;
    Ok(())
}

#[test]
fn prompt_reuse_is_explicit_native_only_and_reaches_the_owned_child() -> Result<(), LaunchError> {
    use crate::inference::PromptReuseMode;
    let mut native = arguments();
    native.extend(["--profile", "native-chat"].map(OsString::from));
    assert_eq!(
        LaunchConfig::parse(native.clone())?.prompt_reuse,
        PromptReuseMode::Disabled
    );
    let data = std::env::temp_dir().join("Bonsai-prefix-routing");
    let key = data.join("backend.key");
    let plan =
        super::LaunchPlan::for_bonsai25(&data, 8081, &key, bonsai_cpu_policy::Bonsai25Variant::Pq2)
            .map_err(|_| LaunchError::Policy)?;
    for (name, mode) in [
        ("disabled", PromptReuseMode::Disabled),
        ("latest", PromptReuseMode::Latest),
        ("prompt-end-and-latest", PromptReuseMode::PromptEndAndLatest),
    ] {
        let mut selected = native.clone();
        selected.extend(["--prompt-reuse", name].map(OsString::from));
        let config = LaunchConfig::parse(selected.clone())?;
        assert_eq!(config.prompt_reuse, mode);
        let child = config.native_arguments(&plan, Some(&key));
        assert_eq!(
            child
                .array_windows()
                .filter(|[flag, value]| flag == "--prompt-reuse" && value == mode.as_str())
                .count(),
            usize::from(mode.enabled())
        );
        selected.extend(["--prompt-reuse", name].map(OsString::from));
        assert_eq!(
            LaunchConfig::parse(selected).err(),
            Some(LaunchError::Arguments)
        );
    }
    for value in ["Latest", "true", "", "snapshot", "approximate"] {
        let mut invalid = native.clone();
        invalid.extend(["--prompt-reuse", value].map(OsString::from));
        assert_eq!(
            LaunchConfig::parse(invalid).err(),
            Some(LaunchError::Arguments)
        );
    }
    let mut reference = arguments();
    reference.extend(["--prompt-reuse", "latest"].map(OsString::from));
    assert_eq!(
        LaunchConfig::parse(reference).err(),
        Some(LaunchError::Arguments)
    );
    Ok(())
}

#[test]
fn kv_cache_selection_rejects_unsupported_pins_and_reaches_only_the_native_child()
-> Result<(), LaunchError> {
    use crate::inference::KvCache;
    let mut native = arguments();
    native.extend(["--profile", "native-chat"].map(OsString::from));
    assert_eq!(
        LaunchConfig::parse(native.clone())?.kv_cache,
        Some(KvCache::Rsq4Kvf)
    );
    let mut selected = native.clone();
    selected.extend(["--kv-cache", "f16"].map(OsString::from));
    assert_eq!(LaunchConfig::parse(selected)?.kv_cache, Some(KvCache::F16));
    selected = native.clone();
    selected.extend(["--kv-cache", "rsq4"].map(OsString::from));
    assert_eq!(LaunchConfig::parse(selected)?.kv_cache, Some(KvCache::Rsq4));
    for suffix in [
        vec!["--kv-cache", "F16"],
        vec!["--kv-cache"],
        vec!["--kv-cache", "f16", "--kv-cache", "f16"],
    ] {
        let mut rejected = native.clone();
        rejected.extend(suffix.into_iter().map(OsString::from));
        assert_eq!(
            LaunchConfig::parse(rejected).err(),
            Some(LaunchError::Arguments)
        );
    }
    let mut rsq4kvf = native.clone();
    rsq4kvf.extend(["--kv-cache", "rsq4kvf"].map(OsString::from));
    assert_eq!(
        LaunchConfig::parse(rsq4kvf)?.kv_cache,
        Some(KvCache::Rsq4Kvf)
    );
    let mut unsupported = native.clone();
    unsupported.extend(["--kv-cache", "rsq4k3v"].map(OsString::from));
    assert_eq!(
        LaunchConfig::parse(unsupported).err(),
        Some(LaunchError::NativeRuntime),
        "rsq4k3v ({:?}) should wait for its reviewed release pin",
        KvCache::Rsq4K3v
    );
    let data = std::env::temp_dir().join("Bonsai-kv-routing");
    let key = data.join("backend.key");
    let plan =
        super::LaunchPlan::for_bonsai25(&data, 8081, &key, bonsai_cpu_policy::Bonsai25Variant::Pq2)
            .map_err(|_| LaunchError::Policy)?;
    let mut config = LaunchConfig::parse(native)?;
    for policy in [
        KvCache::Rsq4,
        KvCache::Rsq4Kvf,
        KvCache::F16,
        KvCache::Rsq4K3v,
    ] {
        config.kv_cache = Some(policy);
        let child = config.native_arguments(&plan, Some(&key));
        assert_eq!(
            child
                .array_windows::<2>()
                .filter(|[flag, value]| flag == "--kv-cache" && value == policy.as_str())
                .count(),
            1
        );
    }
    Ok(())
}

#[test]
fn placement_selection_is_native_only_gated_and_reaches_the_owned_child() -> Result<(), LaunchError>
{
    use crate::inference::Placement;
    let mut native = arguments();
    native.extend(["--profile", "native-chat"].map(OsString::from));
    let mut config = LaunchConfig::parse(native.clone())?;
    assert_eq!(config.placement, Placement::Auto);
    let mut selected = native.clone();
    selected.extend(["--placement", "auto"].map(OsString::from));
    assert_eq!(LaunchConfig::parse(selected)?.placement, Placement::Auto);
    selected = native.clone();
    selected.extend(["--placement", "cpu"].map(OsString::from));
    assert_eq!(LaunchConfig::parse(selected)?.placement, Placement::Cpu);
    for suffix in [
        vec!["--placement"],
        vec!["--placement", "CPU"],
        vec!["--placement", ""],
        vec!["--placement", "npu"],
        vec!["--placement", "auto", "--placement", "cpu"],
    ] {
        let mut rejected = native.clone();
        rejected.extend(suffix.into_iter().map(OsString::from));
        assert_eq!(
            LaunchConfig::parse(rejected).err(),
            Some(LaunchError::Arguments)
        );
    }
    for (flag, expected) in [
        ("vulkan", Placement::Vulkan),
        ("composite", Placement::Composite),
    ] {
        let mut admitted = native.clone();
        admitted.extend(["--placement", flag].map(OsString::from));
        assert_eq!(LaunchConfig::parse(admitted)?.placement, expected);
    }
    for placement in ["auto", "cpu", "vulkan", "composite"] {
        let mut rejected = arguments();
        rejected.extend(["--placement", placement].map(OsString::from));
        assert_eq!(
            LaunchConfig::parse(rejected).err(),
            Some(LaunchError::Arguments)
        );
    }
    let data = std::env::temp_dir().join("Bonsai-placement-routing");
    let key = data.join("backend.key");
    let plan =
        super::LaunchPlan::for_bonsai25(&data, 8081, &key, bonsai_cpu_policy::Bonsai25Variant::Pq2)
            .map_err(|_| LaunchError::Policy)?;
    let admitted = config.native_context_plan(20 * 1024 * 1024 * 1024)?;
    for placement in [
        Placement::Auto,
        Placement::Cpu,
        Placement::Vulkan,
        Placement::Composite,
    ] {
        // Model-free routing control for the exact reviewed source-bound release.
        config.placement = placement;
        let child = config.native_arguments(&plan, Some(&key));
        let expected =
            (placement != Placement::Auto).then_some(std::ffi::OsStr::new(placement.as_str()));
        assert_eq!(
            child
                .array_windows::<2>()
                .filter(|[flag, _]| flag == "--placement")
                .map(|[_, value]| value.as_os_str())
                .collect::<Vec<_>>(),
            expected.into_iter().collect::<Vec<_>>()
        );
        assert_eq!(
            config.native_context_plan(20 * 1024 * 1024 * 1024)?,
            admitted
        );
    }
    let pipe_child = config.native_arguments(&plan, None);
    assert!(pipe_child.iter().any(|arg| arg == "--broker-pipe"));
    assert!(
        !pipe_child
            .iter()
            .any(|arg| arg == "--port" || arg == "--key-file")
    );
    Ok(())
}

#[test]
fn accelerator_trials_require_reviewed_release_and_matching_placement() -> Result<(), LaunchError> {
    use crate::inference::AcceleratorTrial;
    let mut base = arguments();
    base.extend(["--profile", "native-chat", "--bonsai-2-5", "pq2"].map(OsString::from));
    base.push("--no-daisyrose-lora".into());
    let parse = |args: Vec<OsString>, admitted| {
        LaunchConfig::parse_for_host_with_all_capabilities(
            args, None, None, true, true, true, admitted,
        )
    };
    let data = std::env::temp_dir().join("Bonsai-accelerator-trial-routing");
    let key = data.join("backend.key");
    let plan =
        super::LaunchPlan::for_bonsai25(&data, 8081, &key, bonsai_cpu_policy::Bonsai25Variant::Pq2)
            .map_err(|_| LaunchError::Policy)?;
    for (trial, flags) in [
        (
            AcceleratorTrial::SerialHybridPrefill,
            vec![
                "--placement",
                "composite",
                "--cpu-prefill-tokens",
                "16",
                "--no-mmproj",
            ],
        ),
        (
            AcceleratorTrial::VulkanCompactSampledTopK,
            vec!["--placement", "vulkan"],
        ),
    ] {
        let mut selected = base.clone();
        selected.extend(flags.into_iter().map(OsString::from));
        // Exercise production parsing with the compiled pin. Ordinary placements
        // remain usable, but neither trial is approved for the current release.
        assert_eq!(
            LaunchConfig::parse(selected.clone())?.accelerator_trial,
            None
        );
        selected.push(trial.flag().into());
        assert_eq!(
            LaunchConfig::parse(selected.clone()).err(),
            Some(LaunchError::NativeRuntime)
        );
        assert_eq!(
            parse(selected.clone(), false).err(),
            Some(LaunchError::NativeRuntime)
        );
        let config = parse(selected.clone(), true)?;
        assert_eq!(config.accelerator_trial, Some(trial));
        for key_path in [Some(key.as_path()), None] {
            let child = config.native_arguments(&plan, key_path);
            assert_eq!(child.iter().filter(|arg| *arg == trial.flag()).count(), 1);
        }
        selected.push(trial.flag().into());
        assert_eq!(parse(selected, true).err(), Some(LaunchError::Arguments));
    }
    for flags in [
        vec!["--vulkan-compact-sampled-top-k", "--placement", "cpu"],
        vec![
            "--serial-hybrid-prefill",
            "--placement",
            "composite",
            "--no-mmproj",
        ],
        vec![
            "--serial-hybrid-prefill",
            "--placement",
            "composite",
            "--cpu-prefill-tokens",
            "16",
        ],
        vec![
            "--serial-hybrid-prefill",
            "--placement",
            "composite",
            "--cpu-prefill-tokens",
            "16",
            "--no-mmproj",
            "--cpu-prefill-gdn",
            "wy-f32",
        ],
        vec![
            "--serial-hybrid-prefill",
            "--placement",
            "composite",
            "--cpu-prefill-tokens",
            "16",
            "--no-mmproj",
            "--spec-type",
            "suffix",
        ],
        vec!["--vulkan-compact-sampled-top-k", "--serial-hybrid-prefill"],
    ] {
        let mut selected = base.clone();
        selected.extend(flags.into_iter().map(OsString::from));
        assert_eq!(parse(selected, true).err(), Some(LaunchError::Arguments));
    }
    Ok(())
}

#[test]
fn opt_in_accelerator_flags_mtp_and_family_budgets_validate_and_forward() -> Result<(), LaunchError>
{
    use crate::inference::{AcceleratorTrialOptions, SpeculativeMode};
    use bonsai_cpu_policy::hardware::SnapdragonFamily;

    let mut base = arguments();
    base.extend(["--profile", "native-chat", "--bonsai-2-5", "pq2"].map(OsString::from));
    base.push("--no-daisyrose-lora".into());
    let parse = |args: Vec<OsString>, admitted| {
        LaunchConfig::parse_for_host_with_all_capabilities(
            args, None, None, true, true, true, admitted,
        )
    };
    let data = std::env::temp_dir().join("Bonsai-opt-in-trial-routing");
    let key = data.join("backend.key");
    let plan =
        super::LaunchPlan::for_bonsai25(&data, 8081, &key, bonsai_cpu_policy::Bonsai25Variant::Pq2)
            .map_err(|_| LaunchError::Policy)?;

    // Defaults remain off and preserve X1 (8/12) and X2 (8/16) worker budgets.
    let default_cfg = LaunchConfig::parse(base.clone())?;
    assert_eq!(default_cfg.spec_type, None);
    assert_eq!(
        default_cfg.accelerator_trial_options,
        AcceleratorTrialOptions::default()
    );
    let x1_cfg = LaunchConfig::parse_for_family(base.clone(), Some(SnapdragonFamily::XElite))?;
    assert_eq!(x1_cfg.native_row_workers, 8);
    assert_eq!(x1_cfg.prefill_row_workers, Some(12));
    let x2_cfg =
        LaunchConfig::parse_for_family(base.clone(), Some(SnapdragonFamily::X2EliteExtreme))?;
    assert_eq!(x2_cfg.native_row_workers, 8);
    assert_eq!(x2_cfg.prefill_row_workers, Some(16));

    // Each opt-in accelerator flag gates on admitted release and forwards exactly once.
    for (flag, extra) in [
        ("--hexagon-full-residency", vec!["--placement", "auto"]),
        (
            "--hexagon-prefill-n-gt-1",
            vec!["--placement", "composite", "--cpu-prefill-tokens", "16"],
        ),
        ("--vulkan-coopmat-prefill", vec!["--placement", "vulkan"]),
        ("--vulkan-chunkwise-gdn", vec!["--placement", "vulkan"]),
    ] {
        let mut selected = base.clone();
        selected.extend(extra.into_iter().map(OsString::from));
        selected.push(flag.into());
        assert_eq!(
            LaunchConfig::parse(selected.clone()).err(),
            Some(LaunchError::NativeRuntime),
            "{flag}"
        );
        assert_eq!(
            parse(selected.clone(), false).err(),
            Some(LaunchError::NativeRuntime),
            "{flag}"
        );
        let cfg = parse(selected.clone(), true)?;
        assert!(cfg.accelerator_trial_options.any_enabled(), "{flag}");
        let child = cfg.native_arguments(&plan, None);
        assert_eq!(child.iter().filter(|arg| *arg == flag).count(), 1, "{flag}");
        selected.push(flag.into());
        assert_eq!(
            parse(selected, true).err(),
            Some(LaunchError::Arguments),
            "duplicate {flag}"
        );
    }

    // Incompatible placement/prefill/speculation combinations fail closed.
    for bad in [
        vec!["--hexagon-full-residency", "--placement", "cpu"],
        vec!["--hexagon-full-residency", "--placement", "vulkan"],
        vec![
            "--hexagon-full-residency",
            "--cpu-prefill-tokens",
            "16",
            "--spec-type",
            "mtp",
        ],
        vec!["--hexagon-prefill-n-gt-1", "--placement", "auto"],
        vec![
            "--hexagon-prefill-n-gt-1",
            "--placement",
            "vulkan",
            "--cpu-prefill-tokens",
            "16",
        ],
        vec!["--vulkan-coopmat-prefill", "--placement", "cpu"],
        vec!["--vulkan-chunkwise-gdn", "--placement", "auto"],
    ] {
        let mut selected = base.clone();
        selected.extend(bad.into_iter().map(OsString::from));
        assert_eq!(parse(selected, true).err(), Some(LaunchError::Arguments));
    }

    // Opt-in --spec-type mtp validates B25-2 constraints and forwards --spec-type mtp.
    let mut mtp_args = base.clone();
    mtp_args.extend(["--cpu-prefill-tokens", "16", "--spec-type", "mtp"].map(OsString::from));
    let mtp_cfg = parse(mtp_args, true)?;
    assert_eq!(mtp_cfg.spec_type, Some(SpeculativeMode::Mtp));
    assert_eq!(mtp_cfg.effective_speculation_tokens(), Some(4));
    let mut mtp_plan = plan;
    mtp_plan.cpu_speculation = Some((4, 1_024, 2_048));
    let mtp_child = mtp_cfg.native_arguments(&mtp_plan, None);
    assert!(
        mtp_child
            .array_windows::<2>()
            .any(|pair| pair[0] == "--spec-type" && pair[1] == "mtp")
    );
    let mut mtp_no_prefill = base;
    mtp_no_prefill.extend(["--spec-type", "mtp"].map(OsString::from));
    assert_eq!(
        parse(mtp_no_prefill, true).err(),
        Some(LaunchError::Arguments)
    );
    Ok(())
}

#[test]
fn native_context_sizing_preserves_packed_and_f16_admission() -> Result<(), LaunchError> {
    use crate::inference::KvCache;
    let mut args = arguments();
    args.extend(["--profile", "native-chat"].map(OsString::from));
    let mut config = LaunchConfig::parse(args)?;
    // The exact reviewed release implements paired launch flags and the
    // selected-cache accounting contract. Other identities remain rejected.
    assert!(config.memory_context_supported());
    let gib = 1024 * 1024 * 1024_u64;
    let available = 20 * gib;
    // Under promoted 0.1.34 calibrated-CoW admission, full 262,144 K4/V4 context fits at 20 GiB,
    // while constrained 18 GiB scales back cleanly below 262,144.
    let packed_18g = config.native_context_plan(18 * gib)?;
    assert!(packed_18g.context_tokens < 262_144);
    let packed = config.native_context_plan(available)?;
    assert_eq!(packed.context_tokens, 262_144);
    assert_eq!(
        config.native_context_plan(24 * gib)?.context_tokens,
        262_144
    );
    config.kv_cache = Some(KvCache::Rsq4K3v);
    let capacity = config.native_context_plan(available)?;
    assert_eq!(capacity.context_tokens, 262_144);
    assert!(config.memory_context_supported());
    config.kv_cache = Some(KvCache::F16);
    let f16 = config.native_context_plan(available)?;
    assert!(f16.context_tokens < packed.context_tokens);
    assert!(config.native_context_plan(0).is_err());
    config.kv_cache = None;
    assert_eq!(config.native_context_plan(available)?, f16);

    Ok(())
}

#[test]
fn native_chat_accepts_legacy_profile_alias_and_rejects_swift_publisher() {
    for profile in ["native-chat", "swift-pq2-assessment"] {
        let mut native = arguments();
        native.extend(["--profile", profile].map(OsString::from));
        assert!(LaunchConfig::parse(native.clone()).is_ok_and(|config| {
            config.uses_native_engine()
                && config.native_row_workers == 4
                && config.bonsai25_variant() == Some(bonsai_cpu_policy::Bonsai25Variant::Pq2)
        }));
        for (engine, expected) in [
            ("--native-engine", None),
            ("--publisher-engine", Some(LaunchError::RetiredPublisher)),
        ] {
            let mut selected = native.clone();
            selected.push(engine.into());
            assert_eq!(LaunchConfig::parse(selected.clone()).err(), expected);
            selected.push(engine.into());
            assert_eq!(
                LaunchConfig::parse(selected).err(),
                Some(LaunchError::Arguments)
            );
        }
    }
    let mut reference = arguments();
    reference.push("--publisher-engine".into());
    assert!(
        LaunchConfig::parse(reference)
            .is_ok_and(|config| { !config.uses_native_engine() && config.native_row_workers == 1 })
    );
    let mut invalid_reference = arguments();
    invalid_reference.push("--native-engine".into());
    assert_eq!(
        LaunchConfig::parse(invalid_reference).err(),
        Some(LaunchError::Arguments)
    );
}

#[test]
fn native_readiness_requires_exact_model_template_runtime_context_and_seed() -> std::io::Result<()>
{
    use bonsai_cpu_policy::Bonsai25Variant;
    use serde_json::json;
    let workers = super::WorkerReadiness::new(4);
    let variant = Bonsai25Variant::Pq2;
    let model = json!({
        "id": variant.model_id(),
        "object": "model",
        "model_sha256": variant.sha256(),
        "template_sha256": crate::inference::TEMPLATE_SHA256,
        "runtime": "prism-inference",
        "weight_representation": variant.representation_name(),
        "context_tokens": 8192,
        "seed": 42,
        "row_workers": 4,
        "prefill_row_workers": 4,
        "kv_cache": "rsq4",
        "startup_graph_identity": format!(
            "{}:qwen35-text-v1:nonflash-f16:kv-rsq4-d256-rht3-v1:gdn-f32:prism-arm64-fused-v1",
            variant.sha256()
        ),
        "startup_projection": {
            "schema_version": 1,
            "requested": "auto",
            "effective": "cpu",
            "identity": null,
            "resident_tensors": 0,
            "resident_weight_bytes": 0,
            "host_metadata_bytes": 0
        }
    });
    let repr = super::WeightRepresentation::Bonsai25(variant);
    let body = serde_json::to_string(&json!({"data":[model]}))?;
    assert!(
        super::identity::validate_native_identity_for_representation(
            &response(&body),
            repr,
            super::WorkerReadiness {
                kv_cache: Some(crate::inference::KvCache::Rsq4),
                ..workers
            }
        )
        .is_ok()
    );
    assert!(
        super::identity::validate_native_identity_for_representation(
            &response(&body),
            super::WeightRepresentation::Source,
            workers
        )
        .is_err()
    );
    for (field, changed) in [
        ("id", json!("foreign")),
        ("object", json!("list")),
        ("model_sha256", json!("0".repeat(64))),
        ("template_sha256", json!("0".repeat(64))),
        ("runtime", json!("Prism")),
        ("context_tokens", json!(8193)),
        ("seed", json!(43)),
        ("prefill_row_workers", json!(8)),
        ("prefill_row_workers", json!(null)),
        ("weight_representation", json!(null)),
    ] {
        let mut changed_model = model.clone();
        changed_model[field] = changed;
        let body = serde_json::to_string(&json!({"data":[changed_model]}))?;
        assert!(
            super::identity::validate_native_identity_for_representation(
                &response(&body),
                repr,
                super::WorkerReadiness {
                    kv_cache: Some(crate::inference::KvCache::Rsq4),
                    ..workers
                }
            )
            .is_err(),
            "{field}"
        );
    }
    for data in [
        json!([]),
        json!([model.clone(), model]),
        json!([["positional"]]),
    ] {
        let body = serde_json::to_string(&json!({"data":data}))?;
        assert!(
            super::identity::validate_native_identity_for_representation(
                &response(&body),
                repr,
                super::WorkerReadiness {
                    kv_cache: Some(crate::inference::KvCache::Rsq4),
                    ..workers
                }
            )
            .is_err()
        );
    }
    let duplicate = body.replace("\"seed\":42", "\"seed\":42,\"seed\":42");
    assert!(
        super::identity::validate_native_identity_for_representation(
            &response(&duplicate),
            repr,
            super::WorkerReadiness {
                kv_cache: Some(crate::inference::KvCache::Rsq4),
                ..workers
            }
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn native_readiness_rejects_legacy_abliteration_adapter_fields() -> std::io::Result<()> {
    use bonsai_cpu_policy::Bonsai25Variant;
    use serde_json::json;
    let variant = Bonsai25Variant::Pq2;
    let workers = super::WorkerReadiness {
        kv_cache: Some(crate::inference::KvCache::Rsq4),
        ..super::WorkerReadiness::new(4)
    };
    for field in [
        "adapter_sha256",
        "supports_abliteration_scale",
        "abliteration_scale_range",
    ] {
        let model = json!({
            "id": variant.model_id(),
            "object": "model",
            "model_sha256": variant.sha256(),
            "template_sha256": crate::inference::TEMPLATE_SHA256,
            "runtime": "prism-inference",
            "weight_representation": variant.representation_name(),
            "context_tokens": 8192,
            "seed": 42,
            "row_workers": 4,
            "prefill_row_workers": 4,
            "kv_cache": "rsq4",
            "startup_graph_identity": format!(
                "{}:qwen35-text-v1:nonflash-f16:kv-rsq4-d256-rht3-v1:gdn-f32:prism-arm64-fused-v1",
                variant.sha256()
            ),
            "startup_projection": {
                "schema_version": 1,
                "requested": "auto",
                "effective": "cpu",
                "identity": null,
                "resident_tensors": 0,
                "resident_weight_bytes": 0,
                "host_metadata_bytes": 0
            },
            field: null
        });
        let body = serde_json::to_string(&json!({"data":[model]}))?;
        assert!(
            super::identity::validate_native_identity_for_representation(
                &response(&body),
                super::WeightRepresentation::Bonsai25(variant),
                workers
            )
            .is_err(),
            "{field}"
        );
    }
    Ok(())
}

#[test]
fn profiles_are_explicit_exact_unique_and_default_to_reference() {
    let default = LaunchConfig::parse(arguments());
    assert_eq!(
        default.map(|config| config.profile()),
        Ok(LaunchProfile::ReferenceCpu)
    );
    for profile in [LaunchProfile::ReferenceCpu, LaunchProfile::NativeChat] {
        let mut args = arguments();
        args.extend([OsString::from("--profile"), OsString::from(profile.name())]);
        assert_eq!(
            LaunchConfig::parse(args).map(|config| config.profile()),
            Ok(profile)
        );
    }
    for extra in [
        vec!["--profile"],
        vec!["--profile", ""],
        vec!["--profile", "Swift-pq2-assessment"],
        vec!["--profile", "swift-ptq1-assessment"],
        vec!["--profile", "C:\\ExternalProfile.json"],
        vec!["--profile", "native-chat", "--profile", "reference-cpu"],
        vec!["--profile", "native-chat", "--lora", "C:\\Adapter.gguf"],
        vec!["--profile", "native-chat", "--model", "C:\\Other.gguf"],
        vec!["--profile", "native-chat", "--runtime", "C:\\Other.exe"],
        vec!["--profile", "native-chat", "--batch-size", "256"],
    ] {
        let mut args = arguments();
        args.extend(extra.into_iter().map(OsString::from));
        assert_eq!(
            LaunchConfig::parse(args).err(),
            Some(LaunchError::Arguments)
        );
    }
}

fn response(body: &str) -> Vec<u8> {
    crate::test_util::http_json_response(body)
}

#[test]
fn readiness_requires_bounded_complete_unambiguous_json() {
    assert!(validate_health(&response(r#"{"status":"ok"}"#)).is_ok());
    assert!(validate_health(&response(r#"{"status":"loading model"}"#)).is_err());
    assert!(validate_health(&response(r#"{"status":"ok","extra":true}"#)).is_err());
    assert!(validate_health(&response(r#"["ok"]"#)).is_err());
    assert!(validate_health(&response(r#"{"status":"ok"}garbage"#)).is_err());
    let complete = response(r#"{"status":"ok"}"#);
    let complete = String::from_utf8_lossy(&complete);
    assert!(
        validate_health(
            complete
                .replace("Content-Length: 15", "Content-Length: 00015")
                .as_bytes()
        )
        .is_ok()
    );
    for length in ["+15", "15x", "99999999999999999999999999999999999999"] {
        assert!(
            validate_health(
                complete
                    .replace("Content-Length: 15", &format!("Content-Length: {length}"))
                    .as_bytes()
            )
            .is_err()
        );
    }
    for message in [
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 15\r\nContent-Length: 15\r\n\r\n{\"status\":\"ok\"}",
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 16\r\n\r\n{\"status\":\"ok\"}",
        "HTTP/1.1 503 Busy\r\nContent-Type: application/json\r\nContent-Length: 15\r\n\r\n{\"status\":\"ok\"}",
    ] {
        assert!(validate_health(message.as_bytes()).is_err());
    }
    assert!(validate_health(&vec![b' '; 20 * 1024 + 1]).is_err());
}

#[test]
fn model_readiness_requires_one_data_array_and_denied_unauthenticated_probe() {
    let denied = b"HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}";
    let allowed = response(r#"{"object":"list","data":[{"id":"reference"}]}"#);
    assert!(validate_models_pair(denied, &allowed).is_ok());
    assert!(validate_models_pair(&allowed, &allowed).is_err());
    for body in [
        r#"{"object":"list"}"#,
        r#"{"data":null}"#,
        r#"{"data":{},"data":[]}"#,
        r#"{"data":[],"d\u0061ta":[]}"#,
        r#"[[{"id":"reference"}]]"#,
    ] {
        assert!(
            validate_models_pair(denied, &response(body)).is_err(),
            "{body}"
        );
    }
}

#[test]
fn no_mmproj_and_mmproj_guard_enforce_native_fallback_and_integrity() -> Result<(), LaunchError> {
    let mut native_args = arguments();
    native_args.extend(["--profile", "native-chat"].map(OsString::from));
    let native = LaunchConfig::parse(native_args.clone())?;
    assert!(native.runtime_supports_vision());

    let mut opt_out = native_args;
    opt_out.push("--no-mmproj".into());
    let parsed_opt_out = LaunchConfig::parse(opt_out.clone())?;
    assert!(parsed_opt_out.no_mmproj);
    assert!(!parsed_opt_out.runtime_supports_vision());
    assert!(parsed_opt_out.mmproj_guard(1)?.is_none());

    // Duplicate --no-mmproj and reference-cpu --no-mmproj are rejected.
    let mut dup = opt_out;
    dup.push("--no-mmproj".into());
    assert_eq!(LaunchConfig::parse(dup).err(), Some(LaunchError::Arguments));
    let mut reference = arguments();
    reference.push("--no-mmproj".into());
    assert_eq!(
        LaunchConfig::parse(reference).err(),
        Some(LaunchError::Arguments)
    );

    // Real temp data directory: missing mmproj falls back cleanly to None;
    // wrong bytes at the locked mmproj path fails closed with Artifacts.
    let temp_dir = crate::test_util::TempDir::new("Bonsai-mmproj-guard-test")
        .map_err(|_| LaunchError::Path)?;
    let temp = temp_dir.path();
    let evidence = temp.join("evidence");
    std::fs::create_dir_all(&evidence).map_err(|_| LaunchError::Path)?;
    let mut temp_cfg = LaunchConfig::parse([
        OsString::from("--launch-development"),
        "--allow-unisolated-backend".into(),
        "--profile".into(),
        "native-chat".into(),
        "--data-directory".into(),
        temp.as_os_str().to_owned(),
        "--evidence-parent".into(),
        evidence.as_os_str().to_owned(),
        "--frontend-port".into(),
        "0".into(),
        "--backend-port".into(),
        "8081".into(),
    ])?;
    assert!(temp_cfg.mmproj_guard(1)?.is_none());

    let artifact = bonsai_cpu_policy::vision_projector_artifact(temp, temp_cfg.vision_projector)
        .map_err(|_| LaunchError::Policy)?;
    if let Some(parent) = artifact.path.parent() {
        std::fs::create_dir_all(parent).map_err(|_| LaunchError::Path)?;
    }
    std::fs::write(&artifact.path, b"not the genuine mmproj").map_err(|_| LaunchError::Path)?;
    assert_eq!(temp_cfg.mmproj_guard(1).err(), Some(LaunchError::Artifacts));
    temp_cfg.no_mmproj = true;
    assert!(temp_cfg.mmproj_guard(1)?.is_none());
    Ok(())
}

#[test]
fn require_broker_pipe_enforces_sandbox_native_engine_and_reviewed_release()
-> Result<(), LaunchError> {
    let sandboxed_args = |isolation: &str, extra: &[&str]| -> Vec<OsString> {
        let mut args = vec![
            "--launch-development",
            isolation,
            "--require-broker-pipe",
            "--data-directory",
            "C:\\ExternalData",
            "--evidence-parent",
            "C:\\ExternalEvidence",
            "--frontend-port",
            "0",
        ];
        args.extend_from_slice(extra);
        args.into_iter().map(OsString::from).collect()
    };
    let mut valid = sandboxed_args("--require-native-sandbox", &["--profile", "native-chat"]);
    let parsed = LaunchConfig::parse(valid.clone())?;
    assert!(parsed.uses_broker_pipe_transport());

    // Duplicate flag is rejected as Arguments.
    let mut dup = valid.clone();
    dup.push("--require-broker-pipe".into());
    assert_eq!(LaunchConfig::parse(dup).err(), Some(LaunchError::Arguments));

    // Optional explicit --backend-port also succeeds with --require-broker-pipe.
    valid.extend(["--backend-port", "8081"].map(OsString::from));
    let with_port = LaunchConfig::parse(valid)?;
    assert!(with_port.uses_broker_pipe_transport());

    // Invalid combinations reject with Arguments before release gating.
    for bad in [
        sandboxed_args("--allow-unisolated-backend", &["--profile", "native-chat"]),
        sandboxed_args("--require-native-sandbox", &[]),
    ] {
        assert_eq!(LaunchConfig::parse(bad).err(), Some(LaunchError::Arguments));
    }

    // Omitting --backend-port without --require-broker-pipe still rejects.
    let missing_port = [
        "--launch-development",
        "--require-native-sandbox",
        "--profile",
        "native-chat",
        "--data-directory",
        "C:\\ExternalData",
        "--evidence-parent",
        "C:\\ExternalEvidence",
        "--frontend-port",
        "0",
    ]
    .into_iter()
    .map(OsString::from)
    .collect::<Vec<_>>();
    assert_eq!(
        LaunchConfig::parse(missing_port).err(),
        Some(LaunchError::Arguments)
    );
    Ok(())
}

#[test]
fn native_arguments_with_vision_pass_base_memory_limit_without_double_counting_mmproj_reserve()
-> Result<(), LaunchError> {
    use crate::inference::KvCache;
    use bonsai_cpu_policy::{
        MMPROJ_RESERVE_BYTES,
        context::{BonsaiContextPlan, HOST_RESERVE_BYTES, STARTUP_RESERVE_BYTES},
    };

    let mut args = arguments();
    args.extend(["--profile", "native-chat"].map(OsString::from));
    let mut config = LaunchConfig::parse(args)?;
    let data = std::env::temp_dir().join("Bonsai-vision-memory-limit-routing");
    let key = data.join("backend.key");
    let mmproj =
        bonsai_cpu_policy::bonsai25_mmproj_artifact(&data).map_err(|_| LaunchError::Policy)?;
    let gib = 1024 * 1024 * 1024_u64;

    for policy in [
        KvCache::Rsq4,
        KvCache::Rsq4Kvf,
        KvCache::F16,
        KvCache::Rsq4K3v,
    ] {
        config.kv_cache = Some(policy);
        let profile = config.native_context_profile();
        for available in [17 * gib, 18 * gib, 20 * gib, 22 * gib, 24 * gib, 48 * gib] {
            let (vision_context, vision_admitted) =
                BonsaiContextPlan::for_profile_with_vision(available, profile, true)
                    .map_err(|_| LaunchError::Memory)?;
            assert!(vision_admitted, "expected vision admission at {available}");
            let base_context =
                BonsaiContextPlan::for_profile(available - MMPROJ_RESERVE_BYTES, profile)
                    .map_err(|_| LaunchError::Memory)?;
            assert_eq!(vision_context.context_tokens, base_context.context_tokens);

            let mut plan = super::LaunchPlan::for_bonsai25(
                &data,
                8081,
                &key,
                bonsai_cpu_policy::Bonsai25Variant::Pq2,
            )
            .map_err(|_| LaunchError::Policy)?;
            plan.apply_context_plan(vision_context);
            plan.enable_vision_projector(mmproj.clone())
                .map_err(|_| LaunchError::Policy)?;

            // Windows Job ceiling retains the full vision reserve, while the child's
            // --memory-limit-bytes receives the base text memory limit so adding
            // 4 GiB + 768 MiB inside the child matches required_available_bytes.
            assert_eq!(plan.memory_limit_bytes, vision_context.memory_limit_bytes);
            assert_eq!(
                plan.native_child_memory_limit_bytes(),
                base_context.memory_limit_bytes
            );
            let child = config.native_arguments(&plan, Some(&key));
            let child_limit = child
                .array_windows::<2>()
                .find_map(|[flag, value]| {
                    (flag == "--memory-limit-bytes")
                        .then(|| value.to_str()?.parse::<u64>().ok())
                        .flatten()
                })
                .ok_or(LaunchError::Arguments)?;
            assert_eq!(
                child_limit,
                u64::try_from(base_context.memory_limit_bytes).map_err(|_| LaunchError::Memory)?
            );
            let child_required_available = child_limit + HOST_RESERVE_BYTES + MMPROJ_RESERVE_BYTES;
            assert_eq!(child_required_available, plan.required_available_bytes);
            assert!(child_required_available + STARTUP_RESERVE_BYTES <= available);
        }
    }
    Ok(())
}

#[test]
fn child_startup_stderr_classification_maps_value_free_stages_and_resets_worker_files()
-> std::io::Result<()> {
    use super::{
        ChildStartupStage, StartupStage, parse_child_startup_failure, refine_backend_startup_error,
        reset_worker_attempt_files, write_startup_failure,
    };

    for (line, expected_stage, expected_error, expected_marker) in [
        (
            b"private-inference-startup-failed stage=memory errorKind=Other osCode=none\n"
                .as_slice(),
            ChildStartupStage::Memory,
            LaunchError::Memory,
            "error=Memory",
        ),
        (
            b"private-inference-startup-failed stage=environment errorKind=PermissionDenied osCode=none\n".as_slice(),
            ChildStartupStage::Environment,
            LaunchError::Policy,
            "error=Backend",
        ),
        (
            b"private-inference-startup-failed stage=key errorKind=PermissionDenied osCode=5\n".as_slice(),
            ChildStartupStage::Key,
            LaunchError::Credentials,
            "error=Backend",
        ),
        (
            b"private-inference-startup-failed stage=listener errorKind=AddrInUse osCode=10048\n".as_slice(),
            ChildStartupStage::Listener,
            LaunchError::Port,
            "error=Backend",
        ),
        (
            b"private-inference-startup-failed stage=arguments errorKind=InvalidInput osCode=none\n".as_slice(),
            ChildStartupStage::Arguments,
            LaunchError::Backend,
            "error=Backend",
        ),
        (
            b"private-inference-startup-failed stage=model errorKind=InvalidData osCode=-1\n".as_slice(),
            ChildStartupStage::Model,
            LaunchError::Backend,
            "error=Backend",
        ),
    ] {
        let parsed = parse_child_startup_failure(line);
        assert_eq!(parsed, Some(expected_stage));
        assert_eq!(expected_stage.launch_error(), expected_error);
        let mut marker = Vec::new();
        write_startup_failure(
            &mut marker,
            StartupStage::AuthenticatedReadiness,
            expected_error,
            &Ok(Some(1)),
        )?;
        let marker = String::from_utf8(marker).map_err(std::io::Error::other)?;
        assert!(marker.contains(expected_marker), "{marker}");
    }

    for rejected in [
        b"".as_slice(),
        b"arbitrary stderr line\n".as_slice(),
        b"private-inference-startup-failed stage=memory\n".as_slice(),
        b"private-inference-startup-failed stage=memory errorKind=Other osCode=none extra\n"
            .as_slice(),
        b"private-inference-startup-failed stage=forged errorKind=Other osCode=none\n".as_slice(),
        b"private-inference-startup-failed stage=memory errorKind=Other! osCode=none\n".as_slice(),
        b"private-inference-startup-failed stage=memory errorKind=Other osCode=abc\n".as_slice(),
    ] {
        assert_eq!(parse_child_startup_failure(rejected), None);
    }

    let temp = crate::test_util::TempDir::new("Bonsai-child-stderr-classify")?;
    let dir = temp.path();
    std::fs::create_dir_all(dir.join("worker/nested"))?;
    std::fs::write(dir.join("frontend.key"), b"retained-frontend-key")?;
    std::fs::write(dir.join("backend.key"), b"retained-backend-key")?;
    std::fs::write(dir.join("worker/nested/state.bin"), b"scratch")?;
    std::fs::write(dir.join("backend.stdout"), b"stdout")?;
    let stderr_path = dir.join("backend.stderr");
    std::fs::write(
        &stderr_path,
        b"private-inference-startup-failed stage=memory errorKind=Other osCode=none\r\n",
    )?;
    assert_eq!(
        refine_backend_startup_error(LaunchError::Backend, &stderr_path),
        (LaunchError::Memory, Some(ChildStartupStage::Memory))
    );
    assert_eq!(
        refine_backend_startup_error(LaunchError::Cancelled, &stderr_path),
        (LaunchError::Cancelled, None)
    );
    reset_worker_attempt_files(dir).map_err(|_| std::io::Error::other("reset failed"))?;
    assert!(!dir.join("worker").exists());
    assert!(!dir.join("backend.stdout").exists());
    assert!(!dir.join("backend.stderr").exists());
    assert!(dir.join("frontend.key").is_file());
    assert!(dir.join("backend.key").is_file());
    Ok(())
}

#[test]
fn child_startup_memory_retry_requires_one_complete_bounded_marker() -> std::io::Result<()> {
    use super::{ChildStartupStage, MAX_CHILD_STDERR_CLASSIFY_BYTES, refine_backend_startup_error};

    let dir = crate::test_util::TempDir::new("Bonsai-retry-marker")?;
    let path = dir.path().join("backend.stderr");
    let prefix = "private-inference-startup-failed stage=memory errorKind=Other osCode=";
    let memory = format!("{prefix}none\n");
    let limit = usize::try_from(MAX_CHILD_STDERR_CLASSIFY_BYTES).map_err(std::io::Error::other)?;
    let at_limit = format!("{}\n{memory}", "x".repeat(limit - memory.len() - 1));
    std::fs::write(&path, &at_limit)?;
    assert_eq!(
        refine_backend_startup_error(LaunchError::Backend, &path),
        (LaunchError::Memory, Some(ChildStartupStage::Memory))
    );
    for rejected in [
        format!("{prefix}none"),
        format!("{prefix}-\n"),
        format!("{prefix}2147483648\n"),
        format!("{memory}{memory}"),
        format!("{memory}{prefix}none"),
        format!("{prefix}invalid\n{memory}"),
        format!("{memory}{}", memory.replace("stage=memory", "stage=key")),
        format!("x{at_limit}"),
        format!("{at_limit}x"),
    ] {
        std::fs::write(&path, rejected)?;
        assert_eq!(
            refine_backend_startup_error(LaunchError::Backend, &path),
            (LaunchError::Backend, None)
        );
    }
    Ok(())
}

#[test]
fn native_identity_failure_evidence_emits_closed_value_free_reasons() -> std::io::Result<()> {
    use super::{NativeIdentityError, write_native_identity_failure};

    let all = [
        (NativeIdentityError::Framing, "framing"),
        (NativeIdentityError::Schema, "schema"),
        (NativeIdentityError::Model, "model"),
        (NativeIdentityError::ContextTokens, "context-tokens"),
        (NativeIdentityError::RowWorkers, "row-workers"),
        (NativeIdentityError::PromptReuse, "prompt-reuse"),
        (NativeIdentityError::KvCacheGraph, "kv-cache-graph"),
        (NativeIdentityError::Placement, "placement"),
        (NativeIdentityError::StartupProjection, "startup-projection"),
        (NativeIdentityError::Adapter, "adapter"),
        (NativeIdentityError::Vision, "vision"),
    ];
    for (variant, expected_reason) in all {
        assert_eq!(variant.reason(), expected_reason);
        let mut buffer = Vec::new();
        write_native_identity_failure(&mut buffer, variant)?;
        assert_eq!(
            String::from_utf8(buffer).map_err(std::io::Error::other)?,
            format!("Native identity verification failed: reason={expected_reason}.\n")
        );
    }
    Ok(())
}

#[test]
fn initial_guard_error_preserves_memory_and_sandbox_classifications() {
    use super::classify_initial_guard_error;

    assert_eq!(
        classify_initial_guard_error(LaunchError::Memory, None),
        LaunchError::Memory
    );
    assert_eq!(
        classify_initial_guard_error(LaunchError::Memory, Some(LaunchError::Sandbox)),
        LaunchError::Memory
    );
    assert_eq!(
        classify_initial_guard_error(LaunchError::Sandbox, None),
        LaunchError::Sandbox
    );
    assert_eq!(
        classify_initial_guard_error(LaunchError::Backend, Some(LaunchError::Sandbox)),
        LaunchError::Sandbox
    );
    assert_eq!(
        classify_initial_guard_error(LaunchError::Backend, None),
        LaunchError::Backend
    );
}

#[test]
fn child_startup_stderr_classification_tolerates_invalid_utf8_and_long_preambles()
-> std::io::Result<()> {
    use super::{ChildStartupStage, parse_child_startup_failure, refine_backend_startup_error};

    let mut payload = vec![0xFF_u8, 0xFE, b'\n'];
    payload.extend(std::iter::repeat_n(b'a', 12_000));
    payload.push(b'\n');
    payload.extend_from_slice(
        b"private-inference-startup-failed stage=memory errorKind=Other osCode=none\r\n",
    );
    assert_eq!(
        parse_child_startup_failure(&payload),
        Some(ChildStartupStage::Memory)
    );

    let dir = crate::test_util::TempDir::new("Bonsai-long-stderr-classify")?;
    let stderr_path = dir.path().join("backend.stderr");
    std::fs::write(&stderr_path, &payload)?;
    assert_eq!(
        refine_backend_startup_error(LaunchError::Backend, &stderr_path),
        (LaunchError::Memory, Some(ChildStartupStage::Memory))
    );
    Ok(())
}

#[test]
fn occupied_frontend_port_is_rejected_as_service_error() -> std::io::Result<()> {
    use super::preflight_frontend_port;
    use std::net::{Ipv4Addr, TcpListener};

    assert_eq!(preflight_frontend_port(0), Ok(()));
    let occupied = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
    let port = occupied.local_addr()?.port();
    assert_eq!(preflight_frontend_port(port), Err(LaunchError::Service));
    drop(occupied);
    assert_eq!(preflight_frontend_port(port), Ok(()));
    Ok(())
}

#[test]
fn cpu_prefill_tokens_require_native_chat_and_emit_paired_scratch_bytes() -> Result<(), LaunchError>
{
    use bonsai_cpu_policy::context::{
        BonsaiContextPlan, BonsaiContextProfile, FIXED_RUNTIME_BYTES,
        bonsai_tiled_prefill_scratch_bytes,
    };

    let gib = 1024 * 1024 * 1024_u64;
    for (tokens, value) in [(8_u8, "8"), (16, "16"), (32, "32")] {
        let mut args = arguments();
        args.extend(
            ["--profile", "native-chat", "--cpu-prefill-tokens", value].map(OsString::from),
        );
        let config = LaunchConfig::parse(args.clone())?;
        assert_eq!(config.cpu_prefill_tokens, Some(tokens));
        let (plan, scratch) = BonsaiContextPlan::for_profile_with_prefill(
            24 * gib,
            BonsaiContextProfile::NativeRsq4Full,
            Some(usize::from(tokens)),
        )
        .map_err(|_| LaunchError::Memory)?;
        let scratch = scratch.ok_or(LaunchError::Memory)?;
        assert_eq!(
            u64::try_from(scratch).ok(),
            bonsai_tiled_prefill_scratch_bytes(
                usize::from(tokens),
                plan.context_tokens,
                bonsai_cpu_policy::context::BonsaiKvCacheFormat::Rsq4,
            )
        );
        assert!(u64::try_from(plan.memory_limit_bytes - scratch).ok() >= Some(FIXED_RUNTIME_BYTES));
        let data = std::env::temp_dir().join("Bonsai-prefill-args");
        let key = data.join("backend.key");
        let mut launch_plan = super::LaunchPlan::for_bonsai25(
            &data,
            8081,
            &key,
            bonsai_cpu_policy::Bonsai25Variant::Pq2,
        )
        .map_err(|_| LaunchError::Policy)?;
        launch_plan.apply_context_plan(plan);
        launch_plan.cpu_prefill = Some((tokens, scratch));
        let child_args = config.native_arguments(&launch_plan, Some(&key));
        assert!(
            child_args
                .array_windows::<2>()
                .any(|pair| pair[0] == "--cpu-prefill-tokens" && pair[1] == value)
        );
        assert!(child_args.array_windows::<2>().any(|pair| {
            pair[0] == "--cpu-prefill-scratch-bytes" && pair[1] == scratch.to_string().as_str()
        }));
        args.extend(["--cpu-prefill-tokens", value].map(OsString::from));
        assert_eq!(
            LaunchConfig::parse(args).err(),
            Some(LaunchError::Arguments)
        );
    }
    for invalid in ["0", "4", "12", "eight"] {
        let mut args = arguments();
        args.extend(
            ["--profile", "native-chat", "--cpu-prefill-tokens", invalid].map(OsString::from),
        );
        assert_eq!(
            LaunchConfig::parse(args).err(),
            Some(LaunchError::Arguments)
        );
    }
    let mut admitted_64 = arguments();
    admitted_64
        .extend(["--profile", "native-chat", "--cpu-prefill-tokens", "64"].map(OsString::from));
    assert_eq!(
        LaunchConfig::parse(admitted_64)?.cpu_prefill_tokens,
        Some(64)
    );
    let mut reference = arguments();
    reference.extend(["--cpu-prefill-tokens", "8"].map(OsString::from));
    assert_eq!(
        LaunchConfig::parse(reference).err(),
        Some(LaunchError::Arguments)
    );
    Ok(())
}

#[test]
fn native_arguments_emit_verified_sections_for_broker_pipe_and_omit_for_loopback()
-> Result<(), LaunchError> {
    let mut args = arguments();
    args.extend(["--profile", "native-chat"].map(OsString::from));
    let config = LaunchConfig::parse(args)?;
    let data = std::env::temp_dir().join("Bonsai-verified-sections-args");
    let key = data.join("backend.key");
    let mmproj =
        bonsai_cpu_policy::bonsai25_mmproj_artifact(&data).map_err(|_| LaunchError::Policy)?;

    for (with_mmproj, expected_count) in [(false, "1"), (true, "2")] {
        let mut plan = super::LaunchPlan::for_bonsai25(
            &data,
            8081,
            &key,
            bonsai_cpu_policy::Bonsai25Variant::Pq2,
        )
        .map_err(|_| LaunchError::Policy)?;
        if with_mmproj {
            plan.enable_vision_projector(mmproj.clone())
                .map_err(|_| LaunchError::Policy)?;
        }

        let pipe_args = config.native_arguments(&plan, None);
        assert!(pipe_args.iter().any(|arg| arg == "--broker-pipe"));
        assert!(
            pipe_args
                .array_windows::<2>()
                .any(|pair| pair[0] == "--verified-sections" && pair[1] == expected_count)
        );
        assert!(!pipe_args.iter().any(|arg| arg == "--key-file"));

        let loopback_args = config.native_arguments(&plan, Some(&key));
        assert!(!loopback_args.iter().any(|arg| arg == "--broker-pipe"));
        assert!(!loopback_args.iter().any(|arg| arg == "--verified-sections"));
        assert!(loopback_args.iter().any(|arg| arg == "--key-file"));
    }
    Ok(())
}

#[test]
fn hexagon_runtime_readonly_paths_selects_present_runtime_files_only() -> std::io::Result<()> {
    let root = crate::test_util::TempDir::new("Bonsai-hexagon-readonly-paths")?;
    assert!(super::hexagon_runtime_readonly_paths(root.path()).is_empty());

    let runtime_dir = root.path().join("hexagon").join("runtime");
    std::fs::create_dir_all(&runtime_dir)?;
    std::fs::write(runtime_dir.join("libggml-htp-v81.so"), b"so81")?;
    std::fs::write(runtime_dir.join("hexagon-runtime.receipt.json"), b"{}")?;
    std::fs::write(runtime_dir.join("unrelated.bin"), b"ignored")?;

    let selected = super::hexagon_runtime_readonly_paths(root.path());
    assert_eq!(
        selected,
        vec![
            runtime_dir.join("libggml-htp-v81.so"),
            runtime_dir.join("hexagon-runtime.receipt.json"),
        ]
    );
    Ok(())
}

#[test]
fn calibrated_cow_default_admission_credits_mapped_weights_and_splits_child_limits()
-> Result<(), LaunchError> {
    let mut args = arguments();
    args.extend(["--profile", "native-chat"].map(OsString::from));
    let config = LaunchConfig::parse(args)?;
    let gib = 1024 * 1024 * 1024_u64;
    let calibrated = config.calibrated_context_plan(24 * gib, true)?;
    assert_eq!(calibrated.context_plan.context_tokens, 262_144);
    assert!(calibrated.vision_admitted);
    assert!(calibrated.context_plan.memory_limit_bytes < calibrated.working_set_limit_bytes);

    let data = std::env::temp_dir().join("Bonsai-calibrated-cow-args");
    let key = data.join("backend.key");
    let mmproj =
        bonsai_cpu_policy::bonsai25_mmproj_artifact(&data).map_err(|_| LaunchError::Policy)?;
    let mut plan =
        super::LaunchPlan::for_bonsai25(&data, 8081, &key, bonsai_cpu_policy::Bonsai25Variant::Pq2)
            .map_err(|_| LaunchError::Policy)?;
    plan.apply_calibrated_context_plan(&calibrated);
    plan.enable_vision_projector(mmproj)
        .map_err(|_| LaunchError::Policy)?;

    let mmproj_reserve = usize::try_from(bonsai_cpu_policy::MMPROJ_RESERVE_BYTES)
        .map_err(|_| LaunchError::Memory)?;
    assert_eq!(
        plan.native_child_memory_limit_bytes() + mmproj_reserve,
        plan.working_set_limit_bytes
    );

    let child = config.native_arguments(&plan, None);
    assert!(
        child
            .array_windows::<2>()
            .any(|pair| pair[0] == "--admission-policy" && pair[1] == "calibrated-cow")
    );
    assert!(child.array_windows::<2>().any(|pair| {
        pair[0] == "--memory-limit-bytes"
            && pair[1] == plan.native_child_memory_limit_bytes().to_string().as_str()
    }));
    Ok(())
}

#[test]
fn session_options_0_1_32_validate_reserves_vision_suppression_and_child_arguments()
-> Result<(), LaunchError> {
    use crate::inference::{CpuFamily, CpuPrefillGdn, PromptReuseMode, SpeculativeMode};
    let mut native = arguments();
    native.extend(["--profile", "native-chat"].map(OsString::from));

    let mut branch_args = native.clone();
    branch_args.extend(
        [
            "--prompt-reuse",
            "prompt-end-and-latest",
            "--prompt-reuse-checkpoints",
            "4",
            "--cpu-prefill-tokens",
            "16",
            "--kv-cache",
            "f16",
            "--cpu-prefill-gdn",
            "wy-f32",
            "--cpu-family",
            "x1",
        ]
        .map(OsString::from),
    );
    let branch = LaunchConfig::parse(branch_args)?;
    assert_eq!(branch.prompt_reuse, PromptReuseMode::PromptEndAndLatest);
    assert_eq!(branch.prompt_reuse_checkpoints, Some(4));
    assert_eq!(branch.cpu_prefill_tokens, Some(16));
    assert_eq!(branch.cpu_prefill_gdn, Some(CpuPrefillGdn::WyF32));
    assert_eq!(branch.cpu_family, Some(CpuFamily::X1));
    assert_eq!(branch.native_row_workers, 8);
    assert!(branch.runtime_supports_vision());

    let gib = 1024 * 1024 * 1024_u64;
    let calibrated_branch = branch.calibrated_context_plan(48 * gib, true)?;
    let mut branch_plan = super::LaunchPlan::for_bonsai25(
        &branch.data,
        8081,
        &branch.evidence_parent.join("backend.key"),
        bonsai_cpu_policy::Bonsai25Variant::Pq2,
    )
    .map_err(|_| LaunchError::Policy)?;
    branch_plan.apply_calibrated_context_plan(&calibrated_branch);
    branch_plan.cpu_prefill = branch
        .cpu_prefill_tokens
        .zip(calibrated_branch.prefill_scratch_bytes);
    let branch_child = branch.native_arguments(&branch_plan, None);
    for [flag, value] in [
        ["--cpu-family", "x1"],
        ["--prompt-reuse", "prompt-end-and-latest"],
        ["--prompt-reuse-checkpoints", "4"],
        ["--cpu-prefill-gdn", "wy-f32"],
    ] {
        assert!(
            branch_child
                .array_windows::<2>()
                .any(|pair| pair[0] == flag && pair[1] == value),
            "missing [{flag}, {value}] in {branch_child:?}"
        );
    }

    let mut spec_args = native.clone();
    spec_args.extend(
        [
            "--cpu-prefill-tokens",
            "16",
            "--spec-type",
            "suffix",
            "--draft-max",
            "6",
            "--cpu-family",
            "x2",
            "--native-row-workers",
            "4",
        ]
        .map(OsString::from),
    );
    let spec = LaunchConfig::parse(spec_args.clone())?;
    assert_eq!(spec.spec_type, Some(SpeculativeMode::Suffix));
    assert_eq!(spec.draft_max, Some(6));
    assert_eq!(spec.effective_speculation_tokens(), Some(6));
    assert_eq!(spec.native_row_workers, 4);
    assert_eq!(
        spec.runtime_supports_vision(),
        crate::inference::supports_v0_1_50_features()
    );
    let legacy_spec = LaunchConfig::parse_with_v0_1_50_capabilities(spec_args, false)?;
    assert!(
        !legacy_spec.runtime_supports_vision(),
        "pre-0.1.50 suffix speculation must automatically suppress optional mmproj"
    );
    let calibrated_spec = spec.calibrated_context_plan(24 * gib, false)?;
    let mut spec_plan = super::LaunchPlan::for_bonsai25(
        &spec.data,
        8081,
        &spec.evidence_parent.join("backend.key"),
        bonsai_cpu_policy::Bonsai25Variant::Pq2,
    )
    .map_err(|_| LaunchError::Policy)?;
    spec_plan.apply_calibrated_context_plan(&calibrated_spec);
    spec_plan.cpu_prefill = spec
        .cpu_prefill_tokens
        .zip(calibrated_spec.prefill_scratch_bytes);
    spec_plan.cpu_speculation = spec
        .effective_speculation_tokens()
        .zip(calibrated_spec.speculation_reserves)
        .map(|(tokens, (verify, checkpoint))| (tokens, verify, checkpoint));
    let spec_child = spec.native_arguments(&spec_plan, None);
    assert!(
        spec_child
            .array_windows::<2>()
            .any(|pair| pair[0] == "--spec-type" && pair[1] == "suffix")
    );
    assert!(
        spec_child
            .array_windows::<2>()
            .any(|pair| pair[0] == "--draft-max" && pair[1] == "6")
    );
    assert!(
        spec_child
            .iter()
            .all(|flag| flag != "--cpu-speculative-tokens")
    );
    assert!(
        spec_child
            .iter()
            .any(|flag| flag == "--cpu-verification-scratch-bytes")
    );
    assert!(
        spec_child
            .iter()
            .any(|flag| flag == "--cpu-speculative-checkpoint-bytes")
    );

    for invalid in [
        vec!["--prompt-reuse-checkpoints", "2"],
        vec![
            "--prompt-reuse",
            "disabled",
            "--prompt-reuse-checkpoints",
            "2",
        ],
        vec![
            "--prompt-reuse",
            "latest",
            "--prompt-reuse-checkpoints",
            "0",
        ],
        vec![
            "--prompt-reuse",
            "latest",
            "--prompt-reuse-checkpoints",
            "9",
        ],
        vec![
            "--prompt-reuse",
            "latest",
            "--prompt-reuse-checkpoints",
            "02",
        ],
        vec![
            "--prompt-reuse",
            "latest",
            "--prompt-reuse-checkpoint-bytes",
            "0",
        ],
        vec!["--cpu-prefill-gdn", "wy-f32"],
        vec!["--draft-max", "4"],
        vec!["--spec-type", "none", "--draft-max", "4"],
        vec!["--spec-type", "suffix"],
        vec!["--cpu-family", "x3"],
    ] {
        let mut rejected = native.clone();
        rejected.extend(invalid.into_iter().map(OsString::from));
        assert_eq!(
            LaunchConfig::parse(rejected).err(),
            Some(LaunchError::Arguments)
        );
    }
    let mut coexist = native.clone();
    coexist.extend(
        [
            "--cpu-prefill-tokens",
            "16",
            "--kv-cache",
            "f16",
            "--cpu-prefill-gdn",
            "wy-f32",
            "--spec-type",
            "suffix",
        ]
        .map(OsString::from),
    );
    assert_eq!(
        LaunchConfig::parse_with_v0_1_50_capabilities(coexist.clone(), false).err(),
        Some(LaunchError::Arguments)
    );
    assert_eq!(
        LaunchConfig::parse(coexist).is_ok(),
        crate::inference::supports_v0_1_50_features()
    );
    for admitted in [
        vec!["--cpu-prefill-tokens", "16", "--cpu-prefill-gdn", "wy-f32"],
        vec![
            "--cpu-prefill-tokens",
            "16",
            "--kv-cache",
            "rsq4",
            "--cpu-prefill-gdn",
            "wy-f32",
        ],
    ] {
        let mut parsed_args = native.clone();
        parsed_args.extend(admitted.into_iter().map(OsString::from));
        let parsed = LaunchConfig::parse(parsed_args)?;
        assert_eq!(parsed.cpu_prefill_gdn, Some(CpuPrefillGdn::WyF32));
    }
    let mut rsq4k3v_rejected = native.clone();
    rsq4k3v_rejected.extend(
        [
            "--cpu-prefill-tokens",
            "16",
            "--kv-cache",
            "rsq4k3v",
            "--cpu-prefill-gdn",
            "wy-f32",
        ]
        .into_iter()
        .map(OsString::from),
    );
    assert_eq!(
        LaunchConfig::parse(rsq4k3v_rejected).err(),
        Some(LaunchError::NativeRuntime)
    );
    Ok(())
}

#[test]
fn hexagon_arena_cache_validates_paths_rejects_incompatible_options_and_emits_args()
-> std::io::Result<()> {
    let temp = crate::test_util::TempDir::new("Bonsai-hexagon-arena-cache")?;
    let existing_dir = temp.path().join("arena-cache-existing");
    std::fs::create_dir(&existing_dir)?;
    let leaf_dir = temp.path().join("arena-cache-leaf");
    let existing_file = temp.path().join("not-a-directory");
    std::fs::write(&existing_file, b"file")?;

    let existing_str = existing_dir.to_string_lossy().into_owned();
    let leaf_str = leaf_dir.to_string_lossy().into_owned();
    let file_str = existing_file.to_string_lossy().into_owned();

    assert!(super::LAUNCH_USAGE.contains("--hexagon-arena-cache"));

    let mut native = arguments();
    native.extend(["--profile", "native-chat"].map(OsString::from));
    let default_cfg = LaunchConfig::parse(native.clone())
        .map_err(|error| std::io::Error::other(format!("{error:?}")))?;
    assert_eq!(default_cfg.hexagon_arena_cache, None);

    // Promoted 0.1.34 admits `--hexagon-arena-cache` for unisolated native launches with valid dirs.
    for valid_dir in [&existing_str, &leaf_str] {
        let mut admitted = native.clone();
        admitted.extend(["--hexagon-arena-cache", valid_dir].map(OsString::from));
        let parsed = LaunchConfig::parse(admitted)
            .map_err(|error| std::io::Error::other(format!("{error:?}")))?;
        assert_eq!(
            parsed.hexagon_arena_cache.as_deref(),
            Some(std::path::Path::new(valid_dir))
        );
    }

    // Incompatible option combinations reject with LaunchError::Arguments.
    for bad_args in [
        vec!["--hexagon-arena-cache"],
        vec![
            "--hexagon-arena-cache",
            &existing_str,
            "--hexagon-arena-cache",
            &leaf_str,
        ],
        vec!["--placement", "cpu", "--hexagon-arena-cache", &existing_str],
        vec![
            "--placement",
            "vulkan",
            "--hexagon-arena-cache",
            &existing_str,
        ],
    ] {
        let mut rejected = native.clone();
        rejected.extend(bad_args.into_iter().map(OsString::from));
        assert_eq!(
            LaunchConfig::parse(rejected).err(),
            Some(LaunchError::Arguments)
        );
    }

    // Default reference-cpu profile rejects `--hexagon-arena-cache`.
    let mut ref_rejected = arguments();
    ref_rejected.extend(["--hexagon-arena-cache", &existing_str].map(OsString::from));
    assert_eq!(
        LaunchConfig::parse(ref_rejected).err(),
        Some(LaunchError::Arguments)
    );

    // Sandbox containment rejects `--hexagon-arena-cache` at parse time and specification time.
    let mut sandboxed = native.clone();
    sandboxed[1] = "--require-native-sandbox".into();
    let mut sandbox_cfg = LaunchConfig::parse(sandboxed.clone())
        .map_err(|error| std::io::Error::other(format!("{error:?}")))?;
    sandboxed.extend(["--hexagon-arena-cache", &existing_str].map(OsString::from));
    assert_eq!(
        LaunchConfig::parse(sandboxed).err(),
        Some(LaunchError::Arguments)
    );

    // Invalid path spellings and non-directory files reject with LaunchError::Path.
    let nul_path = format!("{}\\bad\0leaf", temp.path().display());
    let repo_inside = std::env::current_dir()?;
    let repo_inside_str = repo_inside.to_string_lossy().into_owned();
    for invalid_path in [
        "",
        "relative-cache",
        "C:\\",
        "\\\\server\\share\\cache",
        "C:\\Users\\%USERNAME%\\arena-cache",
        &nul_path,
        &file_str,
        &repo_inside_str,
    ] {
        let mut rejected = native.clone();
        rejected.extend(["--hexagon-arena-cache", invalid_path].map(OsString::from));
        assert_eq!(
            LaunchConfig::parse(rejected).err(),
            Some(LaunchError::Path),
            "expected Path error for {invalid_path:?}"
        );
    }

    // When symlink creation is permitted on the host, verify symlinked cache dir is rejected.
    let symlink_path = temp.path().join("arena-cache-symlink");
    if std::os::windows::fs::symlink_dir(&existing_dir, &symlink_path).is_ok() {
        let symlink_str = symlink_path.to_string_lossy().into_owned();
        let mut rejected = native.clone();
        rejected.extend(["--hexagon-arena-cache", &symlink_str].map(OsString::from));
        assert_eq!(LaunchConfig::parse(rejected).err(), Some(LaunchError::Path));
    }

    // Verify unisolated argument emission, validate_paths, and specification behavior.
    let mut unisolated_cfg =
        LaunchConfig::parse(native).map_err(|error| std::io::Error::other(format!("{error:?}")))?;
    unisolated_cfg.data = temp.path().to_path_buf();
    unisolated_cfg.evidence_parent = temp.path().to_path_buf();
    unisolated_cfg.hexagon_arena_cache = Some(existing_dir.clone());
    unisolated_cfg
        .validate_paths()
        .map_err(|error| std::io::Error::other(format!("{error:?}")))?;

    let creds = super::PrivateCredentials::create(temp.path())?;
    let plan = bonsai25_pq2_plan_for(temp.path(), creds.backend_path())
        .map_err(|error| std::io::Error::other(format!("{error:?}")))?;
    let child_args = unisolated_cfg.native_arguments(&plan, None);
    assert!(has_flag_pair(
        &child_args,
        "--hexagon-arena-cache",
        existing_dir.as_os_str()
    ));
    let spec = unisolated_cfg
        .specification(
            plan,
            &creds,
            Some(std::path::Path::new("C:\\ExternalData\\prism.exe")),
            true,
        )
        .map_err(|error| std::io::Error::other(format!("{error:?}")))?;
    assert!(has_flag_pair(
        &spec.arguments,
        "--hexagon-arena-cache",
        existing_dir.as_os_str()
    ));

    // Even if mutated directly on a sandboxed config, specification must deny it.
    sandbox_cfg.hexagon_arena_cache = Some(existing_dir);
    let sandbox_plan = bonsai25_pq2_plan_for(temp.path(), creds.backend_path())
        .map_err(|error| std::io::Error::other(format!("{error:?}")))?;
    assert_eq!(
        sandbox_cfg
            .specification(
                sandbox_plan,
                &creds,
                Some(std::path::Path::new("C:\\ExternalData\\prism.exe")),
                true,
            )
            .err(),
        Some(LaunchError::Sandbox)
    );
    Ok(())
}

#[test]
fn nariq_options_validate_conflicts_and_release_gate() {
    assert!(super::LAUNCH_USAGE.contains("--nariq"));
    let mut native = arguments();
    native.extend(["--profile", "native-chat"].map(OsString::from));

    for bad_extra in [
        vec!["--nariq", "invalid"],
        vec!["--nariq", "2.5bpw", "--nariq", "3.0bpw"],
        vec!["--use-repacked-ptq1", "--nariq", "2.5bpw"],
        vec!["--use-original-pq2", "--nariq", "2.5bpw"],
        vec!["--use-abliterate-lora", "--nariq", "2.5bpw"],
        vec!["--placement", "vulkan", "--nariq", "2.5bpw"],
        vec!["--placement", "composite", "--nariq", "2.5bpw"],
    ] {
        let mut rejected = native.clone();
        rejected.extend(bad_extra.into_iter().map(OsString::from));
        assert_eq!(
            LaunchConfig::parse(rejected).err(),
            Some(LaunchError::Arguments)
        );
    }

    let mut promoted = native;
    promoted.extend(["--nariq", "2.5bpw"].map(OsString::from));
    assert_eq!(
        LaunchConfig::parse(promoted).map(|cfg| cfg.weight_representation),
        Ok(super::WeightRepresentation::NariQ(
            bonsai_cpu_policy::NariqVariant::Bpw2_5
        ))
    );
}

#[test]
fn bonsai25_options_validate_conflicts_release_gate_and_stacking() -> std::io::Result<()> {
    assert!(super::LAUNCH_USAGE.contains("--bonsai-2-5"));
    let mut native = arguments();
    native.extend(["--profile", "native-chat"].map(OsString::from));

    for bad_extra in [
        vec!["--bonsai-2-5", "invalid"],
        vec!["--bonsai-2-5", "pq2", "--bonsai-2-5", "ptq1"],
        vec!["--use-repacked-ptq1", "--bonsai-2-5", "pq2"],
        vec!["--use-original-pq2", "--bonsai-2-5", "ptq1"],
        vec!["--nariq", "2.5bpw", "--bonsai-2-5", "pq2"],
    ] {
        let mut rejected = native.clone();
        rejected.extend(bad_extra.into_iter().map(OsString::from));
        assert_eq!(
            LaunchConfig::parse(rejected).err(),
            Some(LaunchError::Arguments)
        );
    }

    // Promoted v0.1.35 release pin admits `--bonsai-2-5` with placements and DaisyRose parsing.
    for (extra, expected_variant, expected_placement) in [
        (
            vec!["--bonsai-2-5", "pq2"],
            bonsai_cpu_policy::Bonsai25Variant::Pq2,
            crate::inference::Placement::Auto,
        ),
        (
            vec!["--bonsai-2-5", "ptq1"],
            bonsai_cpu_policy::Bonsai25Variant::Ptq1,
            crate::inference::Placement::Auto,
        ),
        (
            vec!["--bonsai-2-5", "ptq1", "--placement", "composite"],
            bonsai_cpu_policy::Bonsai25Variant::Ptq1,
            crate::inference::Placement::Composite,
        ),
    ] {
        let mut promoted = native.clone();
        promoted.extend(extra.into_iter().map(OsString::from));
        let parsed = LaunchConfig::parse(promoted)
            .map_err(|error| std::io::Error::other(format!("{error:?}")))?;
        assert_eq!(
            parsed.weight_representation,
            super::WeightRepresentation::Bonsai25(expected_variant)
        );
        assert_eq!(parsed.placement, expected_placement);
    }

    let temp = crate::test_util::TempDir::new("Bonsai-bonsai25-launcher")?;
    for variant in [
        bonsai_cpu_policy::Bonsai25Variant::Pq2,
        bonsai_cpu_policy::Bonsai25Variant::Ptq1,
    ] {
        let mut cfg = LaunchConfig::parse(native.clone())
            .map_err(|error| std::io::Error::other(format!("{error:?}")))?;
        cfg.data = temp.path().to_path_buf();
        cfg.evidence_parent = temp.path().to_path_buf();
        cfg.kv_cache = Some(crate::inference::KvCache::Rsq4);
        cfg.weight_representation = super::WeightRepresentation::Bonsai25(variant);
        assert!(cfg.runtime_supports_vision());

        // Foreign-base DaisyRose locks (such as legacy Swift PQ2) never auto-attach onto Bonsai 2.5.
        let foreign_promoted = bonsai_cpu_policy::DaisyRoseLoraArtifact {
            path: temp.path().join("pq2-promoted.gguf"),
            bytes: 1024,
            sha256: "a".repeat(64),
            base_model_sha256: "5912bb739217cf25b4283a098c7b893d9baff36bdf2e72d3dbf4cb999d5633d5".into(),
            envelope: "npu-friendly".into(),
            dtype: "f16".into(),
            max_rank: 16,
            target_count: 1,
            repository: "symbiogenesis/DaisyRose-Swift-LoRA".into(),
            revision: "0123456789abcdef0123456789abcdef01234567".into(),
            release: None,
            filename: "pq2-promoted.gguf".into(),
            url: "https://huggingface.co/symbiogenesis/DaisyRose-Swift-LoRA/resolve/0123456789abcdef0123456789abcdef01234567/pq2-promoted.gguf".into(),
            default_enabled: true,
            default_scale_tenths: Some(10),
        };
        assert_eq!(
            cfg.resolve_daisyrose_selection_with(Some(foreign_promoted.clone())),
            None
        );
        let mut b25_pq2_promoted = foreign_promoted;
        b25_pq2_promoted.base_model_sha256 =
            bonsai_cpu_policy::Bonsai25Variant::Pq2.sha256().into();
        let resolved_b25 = cfg.resolve_daisyrose_selection_with(Some(b25_pq2_promoted));
        assert_eq!(
            resolved_b25.is_some(),
            variant == bonsai_cpu_policy::Bonsai25Variant::Pq2
        );

        let creds = super::PrivateCredentials::create(temp.path())?;
        let plan = cfg
            .build_launch_plan(cfg.backend_port, creds.backend_path())
            .map_err(|error| std::io::Error::other(format!("{error:?}")))?;
        assert!(plan.model_path.ends_with(variant.filename()));
        let args = cfg.native_arguments(&plan, None);
        assert!(has_flag_pair(
            &args,
            "--bonsai-2-5",
            std::ffi::OsStr::new(variant.as_str())
        ));
    }
    Ok(())
}

#[test]
fn nariq_configuration_plans_args_memory_and_disables_vision() -> std::io::Result<()> {
    let temp = crate::test_util::TempDir::new("Bonsai-nariq-launcher")?;
    let mut native = arguments();
    native.extend(["--profile", "native-chat"].map(OsString::from));
    let mut cfg =
        LaunchConfig::parse(native).map_err(|error| std::io::Error::other(format!("{error:?}")))?;
    cfg.data = temp.path().to_path_buf();
    cfg.evidence_parent = temp.path().to_path_buf();
    cfg.kv_cache = Some(crate::inference::KvCache::Rsq4);
    cfg.weight_representation =
        super::WeightRepresentation::NariQ(bonsai_cpu_policy::NariqVariant::Bpw2_5);

    assert!(!cfg.runtime_supports_vision());
    let creds = super::PrivateCredentials::create(temp.path())?;
    let plan = cfg
        .build_launch_plan(cfg.backend_port, creds.backend_path())
        .map_err(|error| std::io::Error::other(format!("{error:?}")))?;
    assert!(plan.model_path.ends_with("Qwen3.8-27B-NariQ-2.5bpw.gguf"));
    let args = cfg.native_arguments(&plan, None);
    assert!(has_flag_pair(
        &args,
        "--nariq",
        std::ffi::OsStr::new("2.5bpw")
    ));
    assert!(!args.iter().any(|arg| arg == "--use-repacked-ptq1"));

    let calibrated = cfg
        .calibrated_context_plan(32 * 1024 * 1024 * 1024, false)
        .map_err(|error| std::io::Error::other(format!("{error:?}")))?;
    let fixed_runtime = bonsai_cpu_policy::context::BonsaiWeightPacking::from_nariq(
        bonsai_cpu_policy::NariqVariant::Bpw2_5,
    )
    .calibrated_fixed_runtime_bytes();
    let fixed_runtime_usize =
        usize::try_from(fixed_runtime).map_err(|error| std::io::Error::other(error.to_string()))?;
    let nariq_weight_bytes =
        usize::try_from(bonsai_cpu_policy::NariqVariant::Bpw2_5.weight_bytes())
            .map_err(|error| std::io::Error::other(error.to_string()))?;
    assert!(calibrated.working_set_limit_bytes > fixed_runtime_usize);
    assert_eq!(
        calibrated.working_set_limit_bytes - calibrated.context_plan.memory_limit_bytes,
        nariq_weight_bytes
    );
    Ok(())
}

#[test]
fn daisyrose_stacks_with_nariq_cow_reserve_and_ignores_pq2_pinned_lock() -> std::io::Result<()> {
    let temp = crate::test_util::TempDir::new("Bonsai-nariq-daisyrose")?;
    let gguf_path = temp.path().join("nariq-daisy.gguf");
    let sha256 = build_test_daisyrose_gguf(&gguf_path, 8)?;
    let bytes = std::fs::metadata(&gguf_path)?.len();

    let mut args = arguments();
    args.extend(
        [
            "--profile",
            "native-chat",
            "--daisyrose-lora",
            gguf_path
                .to_str()
                .ok_or_else(|| std::io::Error::other("utf8 path"))?,
        ]
        .map(OsString::from),
    );
    let mut cfg = LaunchConfig::parse(args).map_err(|e| std::io::Error::other(format!("{e:?}")))?;
    cfg.data = temp.path().to_path_buf();
    cfg.evidence_parent = temp.path().to_path_buf();
    cfg.kv_cache = Some(crate::inference::KvCache::Rsq4);
    cfg.weight_representation =
        super::WeightRepresentation::NariQ(bonsai_cpu_policy::NariqVariant::Bpw2_5);

    // Even if a future PQ2 DaisyRose lock is promoted, NariQ must never auto-attach it.
    let pq2_promoted = bonsai_cpu_policy::DaisyRoseLoraArtifact {
        path: temp.path().join("pq2-promoted.gguf"),
        bytes: 1024,
        sha256: "a".repeat(64),
        base_model_sha256: "b".repeat(64),
        envelope: "npu-friendly".into(),
        dtype: "f16".into(),
        max_rank: 16,
        target_count: 1,
        repository: "symbiogenesis/DaisyRose-Swift-LoRA".into(),
        revision: "0123456789abcdef0123456789abcdef01234567".into(),
        release: None,
        filename: "pq2-promoted.gguf".into(),
        url: "https://huggingface.co/symbiogenesis/DaisyRose-Swift-LoRA/resolve/0123456789abcdef0123456789abcdef01234567/pq2-promoted.gguf".into(),
        default_enabled: true,
        default_scale_tenths: Some(10),
    };
    let mut implicit_nariq =
        LaunchConfig::parse([arguments(), vec!["--profile".into(), "native-chat".into()]].concat())
            .map_err(|e| std::io::Error::other(format!("{e:?}")))?;
    implicit_nariq.weight_representation =
        super::WeightRepresentation::NariQ(bonsai_cpu_policy::NariqVariant::Bpw2_5);
    assert_eq!(
        implicit_nariq.resolve_daisyrose_selection_with(Some(pq2_promoted.clone())),
        None
    );

    let selection = cfg.resolve_daisyrose_selection_with(Some(pq2_promoted));
    assert_eq!(
        selection,
        Some(super::DaisyRoseSelection::Explicit {
            path: gguf_path.clone(),
            base_sha256: bonsai_cpu_policy::NariqVariant::Bpw2_5.sha256(),
        })
    );
    let verified = selection
        .as_ref()
        .map(LaunchConfig::verify_daisyrose_selection)
        .transpose()
        .map_err(|e| std::io::Error::other(format!("{e:?}")))?
        .flatten()
        .ok_or_else(|| std::io::Error::other("missing verified daisyrose"))?;
    assert!(!verified.sheddable);
    assert_eq!(verified.default_scale_tenths, 10);
    let reserve = verified.reserve_bytes();
    assert_eq!(
        reserve,
        bytes + bonsai_cpu_policy::DAISYROSE_SCRATCH_HEADROOM_BYTES
    );

    fn find_min_budget(max_probe: u64, probe: impl Fn(u64) -> bool) -> u64 {
        let mut lo = 1_u64;
        let mut hi = max_probe;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if probe(mid) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        lo
    }

    let min_nariq_budget = find_min_budget(64 * 1024 * 1024 * 1024_u64, |bytes| {
        cfg.calibrated_context_plan_with_daisyrose(bytes, false, 0)
            .is_ok()
    });
    let boundary = min_nariq_budget.saturating_add(reserve);
    let (stacked, admitted) = cfg
        .resolve_calibrated_daisyrose_admission(boundary, false, reserve, verified.sheddable)
        .map_err(|e| std::io::Error::other(format!("{e:?}")))?;
    assert!(admitted);
    // Explicit DaisyRose on NariQ is non-sheddable: 1 byte short rejects rather than dropping.
    assert_eq!(
        cfg.resolve_calibrated_daisyrose_admission(
            boundary - 1,
            false,
            reserve,
            verified.sheddable,
        )
        .err(),
        Some(LaunchError::Memory)
    );

    let creds = super::PrivateCredentials::create(temp.path())?;
    let mut plan = cfg
        .build_launch_plan(cfg.backend_port, creds.backend_path())
        .map_err(|e| std::io::Error::other(format!("{e:?}")))?;
    assert!(plan.mmproj.is_none());
    plan.apply_calibrated_context_plan(&stacked);
    plan.enable_daisyrose_lora(crate::launch_policy::DaisyRoseLoraPlan {
        path: verified.guard.path().to_path_buf(),
        bytes,
        sha256: sha256.clone(),
        max_rank: verified.guard.max_rank(),
    })
    .map_err(|e| std::io::Error::other(format!("{e:?}")))?;

    let reserve_usize = usize::try_from(reserve).map_err(std::io::Error::other)?;
    assert_eq!(
        plan.native_child_memory_limit_bytes() + reserve_usize,
        plan.working_set_limit_bytes
    );

    let child_args = cfg.native_arguments(&plan, None);
    assert!(has_flag_pair(
        &child_args,
        "--nariq",
        std::ffi::OsStr::new("2.5bpw")
    ));
    assert!(has_flag_pair(
        &child_args,
        "--daisyrose-lora",
        gguf_path.as_os_str()
    ));
    assert!(has_flag_pair(
        &child_args,
        "--daisyrose-lora-sha256",
        std::ffi::OsStr::new(&sha256),
    ));
    assert!(!child_args.iter().any(|arg| arg == "--abliterate-lora"));
    Ok(())
}

#[test]
fn daisyrose_stacks_with_vulkan_and_with_composite_suffix_speculation() -> std::io::Result<()> {
    let temp = crate::test_util::TempDir::new("Bonsai-suffix-placement-daisy")?;
    let gguf_path = temp.path().join("daisy-stack.gguf");
    let sha256 = build_test_daisyrose_gguf(&gguf_path, 16)?;
    let bytes = std::fs::metadata(&gguf_path)?.len();
    let verified = LaunchConfig::verify_daisyrose_selection(&super::DaisyRoseSelection::Explicit {
        path: gguf_path.clone(),
        base_sha256: bonsai_cpu_policy::Bonsai25Variant::Pq2.sha256(),
    })
    .map_err(|e| std::io::Error::other(format!("{e:?}")))?
    .ok_or_else(|| std::io::Error::other("missing verified daisyrose"))?;
    let reserve = verified.reserve_bytes();

    let htp_dir = temp.path().join("hexagon").join("runtime");
    std::fs::create_dir_all(&htp_dir)?;
    let htp_so = htp_dir.join("libggml-htp-v81.so");
    std::fs::write(&htp_so, b"htp-v81")?;
    let creds = super::PrivateCredentials::create(temp.path())?;
    let artifacts = super::VerifiedArtifacts::synthetic_for_test();
    let exe = temp.path().join("prism-inference.exe");

    for (placement, expects_hexagon) in [("vulkan", false), ("composite", true)] {
        let mut args = arguments();
        args.extend(
            [
                "--profile",
                "native-chat",
                "--placement",
                placement,
                "--daisyrose-lora",
                gguf_path
                    .to_str()
                    .ok_or_else(|| std::io::Error::other("utf8 path"))?,
            ]
            .map(OsString::from),
        );
        if expects_hexagon {
            args.extend(
                [
                    "--cpu-prefill-tokens",
                    "16",
                    "--spec-type",
                    "suffix",
                    "--draft-max",
                    "6",
                ]
                .map(OsString::from),
            );
        }
        let mut cfg =
            LaunchConfig::parse(args).map_err(|e| std::io::Error::other(format!("{e:?}")))?;
        cfg.data = temp.path().to_path_buf();
        cfg.evidence_parent = temp.path().to_path_buf();
        assert_eq!(
            cfg.runtime_supports_vision(),
            expects_hexagon && crate::inference::supports_v0_1_50_features()
        );

        let (calibrated, admitted) = cfg
            .resolve_calibrated_daisyrose_admission(
                24 * 1024 * 1024 * 1024_u64,
                false,
                reserve,
                false,
            )
            .map_err(|e| std::io::Error::other(format!("{e:?}")))?;
        assert!(admitted);

        let mut plan = cfg
            .build_launch_plan(cfg.backend_port, creds.backend_path())
            .map_err(|e| std::io::Error::other(format!("{e:?}")))?;
        plan.apply_calibrated_context_plan(&calibrated);
        plan.cpu_prefill = cfg.cpu_prefill_tokens.zip(calibrated.prefill_scratch_bytes);
        plan.cpu_speculation = cfg
            .effective_speculation_tokens()
            .zip(calibrated.speculation_reserves)
            .map(|(tokens, (verify, checkpoint))| (tokens, verify, checkpoint));
        plan.enable_daisyrose_lora(crate::launch_policy::DaisyRoseLoraPlan {
            path: verified.guard.path().to_path_buf(),
            bytes,
            sha256: sha256.clone(),
            max_rank: verified.guard.max_rank(),
        })
        .map_err(|e| std::io::Error::other(format!("{e:?}")))?;

        let reserve_usize = usize::try_from(reserve).map_err(std::io::Error::other)?;
        assert_eq!(
            plan.native_child_memory_limit_bytes() + reserve_usize,
            plan.working_set_limit_bytes
        );

        let child_args = cfg.native_arguments(&plan, None);
        assert_eq!(
            has_flag_pair(&child_args, "--spec-type", std::ffi::OsStr::new("suffix")),
            expects_hexagon
        );
        assert_eq!(
            has_flag_pair(&child_args, "--draft-max", std::ffi::OsStr::new("6")),
            expects_hexagon
        );
        assert!(has_flag_pair(
            &child_args,
            "--placement",
            std::ffi::OsStr::new(placement),
        ));
        assert!(has_flag_pair(
            &child_args,
            "--daisyrose-lora",
            gguf_path.as_os_str(),
        ));

        let readonly = cfg.sandbox_readonly_paths(
            &exe,
            &artifacts,
            Some(&verified.guard),
            &[],
            None,
            None,
            None,
            None,
            &creds,
            true,
        );
        assert!(readonly.contains(&gguf_path));
        assert_eq!(readonly.contains(&htp_so), expects_hexagon);
    }
    Ok(())
}

#[test]
fn readiness_probe_coalesces_request_head_into_single_write() -> std::io::Result<()> {
    use std::{
        pin::Pin,
        task::{Context, Poll},
    };
    use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};

    struct ProbeStream {
        written: Vec<u8>,
        write_calls: usize,
        flush_calls: usize,
        response: std::io::Cursor<Vec<u8>>,
    }

    impl AsyncRead for ProbeStream {
        fn poll_read(
            mut self: Pin<&mut Self>,
            _: &mut Context<'_>,
            buf: &mut ReadBuf<'_>,
        ) -> Poll<std::io::Result<()>> {
            let n = std::io::Read::read(&mut self.response, buf.initialize_unfilled())?;
            buf.advance(n);
            Poll::Ready(Ok(()))
        }
    }

    impl AsyncWrite for ProbeStream {
        fn poll_write(
            mut self: Pin<&mut Self>,
            _: &mut Context<'_>,
            buf: &[u8],
        ) -> Poll<std::io::Result<usize>> {
            self.write_calls += 1;
            self.written.extend_from_slice(buf);
            Poll::Ready(Ok(buf.len()))
        }

        fn poll_flush(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<std::io::Result<()>> {
            self.flush_calls += 1;
            Poll::Ready(Ok(()))
        }

        fn poll_shutdown(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<std::io::Result<()>> {
            Poll::Ready(Ok(()))
        }
    }

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    runtime.block_on(async {
        for key in [None, Some("0123456789abcdef")] {
            let mut stream = ProbeStream {
                written: Vec::new(),
                write_calls: 0,
                flush_calls: 0,
                response: std::io::Cursor::new(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{\"status\":\"ok\"}"
                        .to_vec(),
                ),
            };
            let reply = super::exchange_http(&mut stream, 8192, "/health", key).await?;
            assert!(reply.ends_with(b"{\"status\":\"ok\"}"));
            assert_eq!(stream.write_calls, 1);
            assert_eq!(stream.flush_calls, 1);
            let expected = match key {
                Some(secret) => format!(
                    "GET /health HTTP/1.1\r\nHost: 127.0.0.1:8192\r\nAuthorization: Bearer {secret}\r\nConnection: close\r\n\r\n"
                ),
                None => {
                    "GET /health HTTP/1.1\r\nHost: 127.0.0.1:8192\r\nConnection: close\r\n\r\n"
                        .to_owned()
                }
            };
            assert_eq!(stream.written, expected.as_bytes());
        }
        Ok(())
    })
}

#[test]
fn join_guard_handle_handles_none_spawn_error_panic_and_value() {
    assert!(matches!(
        LaunchConfig::join_guard_handle::<u32>(None, LaunchError::NativeRuntime),
        Ok(None)
    ));
    assert!(matches!(
        LaunchConfig::join_guard_handle::<u32>(
            Some(Err(LaunchError::Adapter)),
            LaunchError::NativeRuntime,
        ),
        Err(LaunchError::Adapter)
    ));
    std::thread::scope(|scope| {
        let panicked = std::thread::Builder::new()
            .spawn_scoped(scope, || -> Result<Option<u32>, LaunchError> {
                std::panic::resume_unwind(Box::new("guard panic"))
            })
            .map_err(|_| LaunchError::Artifacts);
        assert!(matches!(
            LaunchConfig::join_guard_handle(Some(panicked), LaunchError::Artifacts),
            Err(LaunchError::Artifacts)
        ));

        let ok_handle = std::thread::Builder::new()
            .spawn_scoped(scope, || Ok(Some(42_u32)))
            .map_err(|_| LaunchError::Adapter);
        assert!(matches!(
            LaunchConfig::join_guard_handle(Some(ok_handle), LaunchError::Adapter),
            Ok(Some(42))
        ));
    });
}

#[test]
fn remove_worker_directory_removes_nested_dirs_and_rejects_excess_depth() -> std::io::Result<()> {
    let root = std::env::temp_dir().join(format!(
        "BonsaiWorkerCleanup-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(std::io::Error::other)?
            .as_nanos()
    ));
    std::fs::create_dir(&root)?;
    let worker = root.join("worker");
    let nested = worker.join("a").join("b").join("c");
    std::fs::create_dir_all(&nested)?;
    std::fs::write(nested.join("temp.bin"), b"data")?;
    super::remove_worker_directory(&worker).map_err(|_| std::io::Error::other("cleanup failed"))?;
    assert!(!worker.exists());

    let mut deep = worker.clone();
    for idx in 0..=super::MAX_WORKER_CLEANUP_DEPTH {
        deep = deep.join(format!("d{idx}"));
    }
    std::fs::create_dir_all(&deep)?;
    assert_eq!(
        super::remove_worker_directory(&worker),
        Err(LaunchError::Path)
    );

    std::fs::remove_dir_all(&root)
}

#[test]
fn scrub_bytes_zeroes_secret_on_drop() {
    let secret = b"Authorization: Bearer 0123456789abcdef\r\n".to_vec();
    let mut guard = super::ScrubBytes(secret);
    guard.0[0] = b'A';
    drop(guard);
    let mut buf = b"secret-key-bytes".to_vec();
    crate::scrub_bytes(&mut buf);
    assert!(buf.iter().all(|&b| b == 0));
}

#[test]
fn failed_frontend_setup_stops_process_before_pipe_teardown() -> std::io::Result<()> {
    use crate::{
        pipe_transport::{PipeBackend, PipeTeardown},
        service::{LocalChatService, ServiceError, bound_loopback_socket},
    };
    use std::cell::RefCell;
    use std::io;

    struct RecordDrop<'a> {
        events: &'a RefCell<Vec<&'static str>>,
        _retained_pipe: Option<PipeTeardown>,
    }
    impl Drop for RecordDrop<'_> {
        fn drop(&mut self) {
            self.events.borrow_mut().push("drop-pipe");
        }
    }

    const FRONTEND_KEY: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const BACKEND_KEY: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    let events = RefCell::new(Vec::new());
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let _runtime = runtime.enter();
    let occupied = bound_loopback_socket(0)?.listen(1)?;
    let port = occupied.local_addr()?.port();
    let backend = PipeBackend::from_io(io::empty(), io::sink(), BACKEND_KEY)
        .map_err(|error| io::Error::other(format!("Pipe fixture creation failed: {error:?}")))?;
    let teardown = backend.retain_teardown();
    let bound =
        LocalChatService::bind_pipe_with_socket(port, None, FRONTEND_KEY, BACKEND_KEY, backend, 0);
    assert!(matches!(&bound, Err(ServiceError::Io)));
    let err = super::finish_frontend_setup(
        bound.map_err(|_| LaunchError::Service),
        || {
            events.borrow_mut().push("stop");
            Ok(())
        },
        Some(RecordDrop {
            events: &events,
            _retained_pipe: Some(teardown),
        }),
    )
    .err();
    assert_eq!(err, Some(LaunchError::Service));
    assert_eq!(*events.borrow(), vec!["stop", "drop-pipe"]);

    events.borrow_mut().clear();
    let stop_err = super::finish_frontend_setup(
        Err::<(), _>(LaunchError::Service),
        || {
            events.borrow_mut().push("stop");
            Err(std::io::Error::other("stop failed"))
        },
        Some(RecordDrop {
            events: &events,
            _retained_pipe: None,
        }),
    )
    .err();
    assert_eq!(stop_err, Some(LaunchError::Stop));
    assert_eq!(*events.borrow(), vec!["stop", "drop-pipe"]);

    events.borrow_mut().clear();
    let success = super::finish_frontend_setup(
        Ok(42),
        || {
            events.borrow_mut().push("stop");
            Ok(())
        },
        Some(RecordDrop {
            events: &events,
            _retained_pipe: None,
        }),
    );
    assert_eq!(success, Ok(42));
    assert_eq!(*events.borrow(), vec!["drop-pipe"]);
    Ok(())
}

#[test]
fn reserve_frontend_port_holds_port_exclusively_and_allows_ephemeral_zero() -> std::io::Result<()> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    runtime.block_on(async {
        assert!(super::reserve_frontend_port(0).is_ok_and(|sock| sock.is_none()));
        let probe = crate::service::bound_loopback_socket(0)?;
        let free_port = probe.local_addr()?.port();
        drop(probe);

        let reserved = super::reserve_frontend_port(free_port)
            .map_err(|_| std::io::Error::other("reserve failed"))?
            .ok_or_else(|| std::io::Error::other("expected reserved socket"))?;
        assert_eq!(reserved.local_addr()?.port(), free_port);
        assert_eq!(
            super::reserve_frontend_port(free_port).err(),
            Some(LaunchError::Service)
        );
        drop(reserved);

        let reacquired = super::reserve_frontend_port(free_port)
            .map_err(|_| std::io::Error::other("re-reserve failed"))?;
        assert!(reacquired.is_some());
        Ok(())
    })
}

#[test]
fn retry_transient_remove_retries_transient_codes_and_accepts_not_found() -> std::io::Result<()> {
    for code in [5_i32, 32, 33, 145] {
        let mut attempts = 0_usize;
        super::retry_transient_remove(|| {
            attempts += 1;
            if attempts < 3 {
                Err(std::io::Error::from_raw_os_error(code))
            } else {
                Ok(())
            }
        })?;
        assert_eq!(attempts, 3);
    }

    let mut not_found_attempts = 0_usize;
    super::retry_transient_remove(|| {
        not_found_attempts += 1;
        Err(std::io::Error::from(std::io::ErrorKind::NotFound))
    })?;
    assert_eq!(not_found_attempts, 1);

    let mut permanent_attempts = 0_usize;
    let err = super::retry_transient_remove(|| {
        permanent_attempts += 1;
        Err(std::io::Error::from(std::io::ErrorKind::InvalidInput))
    })
    .err()
    .ok_or_else(|| std::io::Error::other("expected permanent failure"))?;
    assert_eq!(permanent_attempts, 1);
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    Ok(())
}

#[test]
fn remove_worker_directory_rejects_directory_junction_without_deleting_target()
-> std::io::Result<()> {
    let root = std::env::temp_dir().join(format!(
        "BonsaiWorkerJunction-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(std::io::Error::other)?
            .as_nanos()
    ));
    let worker = root.join("worker");
    let target = root.join("outside-target");
    let sentinel = target.join("sentinel.txt");
    std::fs::create_dir_all(&worker)?;
    std::fs::create_dir_all(&target)?;
    std::fs::write(&sentinel, b"must-survive")?;

    let junction = worker.join("redirect");
    let output = std::process::Command::new("cmd")
        .args([
            "/c",
            "mklink",
            "/J",
            &junction.to_string_lossy(),
            &target.to_string_lossy(),
        ])
        .output()?;
    assert!(output.status.success(), "mklink /J failed");

    let remove_res = super::remove_worker_directory(&worker);
    assert_eq!(remove_res, Err(LaunchError::Path));
    assert!(sentinel.is_file(), "junction target file must survive");

    let _ = std::fs::remove_dir(&junction);
    std::fs::remove_dir_all(&root)
}

#[test]
fn exchange_http_cancellation_drops_scrubbed_request_cleanly() -> std::io::Result<()> {
    use std::pin::Pin;
    use std::task::{Context, Poll, Waker};

    struct PendingWriteStream;
    impl tokio::io::AsyncRead for PendingWriteStream {
        fn poll_read(
            self: Pin<&mut Self>,
            _cx: &mut Context<'_>,
            _buf: &mut tokio::io::ReadBuf<'_>,
        ) -> Poll<std::io::Result<()>> {
            Poll::Pending
        }
    }
    impl tokio::io::AsyncWrite for PendingWriteStream {
        fn poll_write(
            self: Pin<&mut Self>,
            _cx: &mut Context<'_>,
            _buf: &[u8],
        ) -> Poll<std::io::Result<usize>> {
            Poll::Pending
        }
        fn poll_flush(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
            Poll::Pending
        }
        fn poll_shutdown(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
            Poll::Pending
        }
    }

    super::LAST_SCRUB_ALL_ZERO.with(|cell| cell.set(None));
    let mut fut = Box::pin(super::exchange_http(
        PendingWriteStream,
        8080,
        "/health",
        Some("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"),
    ));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(fut.as_mut().poll(&mut cx).is_pending());
    assert_eq!(super::LAST_SCRUB_ALL_ZERO.with(|cell| cell.get()), None);
    drop(fut);
    assert_eq!(
        super::LAST_SCRUB_ALL_ZERO.with(|cell| cell.get()),
        Some(true)
    );
    Ok(())
}

#[test]
fn residual_projection_flags_v0141_guard_and_native_child_arguments() -> Result<(), LaunchError> {
    let data = std::env::temp_dir().join("Bonsai-residual-args");
    let key = data.join("backend.key");
    let dir_path = std::env::temp_dir().join("refusal_dir_fp32.bin");
    let dir_sha = "06ab5afef2529d9302748507c85913d55dff53b7b739ccc98d8db7716ebd36b2";
    let dir_flag = dir_path.to_string_lossy().into_owned();

    let mut cfg = LaunchConfig::parse(args_with(&["--profile", "native-chat", "--native-engine"]))?;
    // v0.1.41 rejects explicit residual direction. v0.1.42 admits it.
    cfg.residual_direction = Some(dir_path.clone());
    assert_eq!(
        cfg.validate_selection_with(false),
        Err(LaunchError::NativeRuntime)
    );
    cfg.validate_selection_with(true)?;
    cfg.residual_direction = None;

    let conflict = args_with(&[
        "--profile",
        "native-chat",
        "--native-engine",
        "--residual-direction",
        &dir_flag,
        "--no-residual-direction",
    ]);
    assert_eq!(
        LaunchConfig::parse(conflict).err(),
        Some(LaunchError::Arguments)
    );

    let no_rp = LaunchConfig::parse(args_with(&[
        "--profile",
        "native-chat",
        "--native-engine",
        "--no-residual-direction",
    ]))?;
    assert!(no_rp.no_residual_direction);
    no_rp.validate_selection_with(false)?;

    let artifact = bonsai_cpu_policy::pinned_residual_projection_artifact(&data)
        .map_err(|_| LaunchError::Policy)?;
    // v0.1.41 auto-selection omits residual direction completely.
    assert_eq!(
        cfg.resolve_residual_projection_selection_with(Some(artifact.clone()), false),
        None
    );
    // v0.1.42+ auto-selection attaches pinned artifact cleanly with NariQ opt-in false.
    let selected_b25 = cfg.resolve_residual_projection_selection_with(Some(artifact.clone()), true);
    assert!(matches!(
        selected_b25,
        Some(super::ResidualProjectionSelection::Pinned {
            default_enabled: false,
            explicitly_passed: false,
            ..
        })
    ));
    cfg.weight_representation =
        super::WeightRepresentation::NariQ(bonsai_cpu_policy::NariqVariant::Bpw2_5);
    let selected_nariq = cfg.resolve_residual_projection_selection_with(Some(artifact), true);
    assert!(matches!(
        selected_nariq,
        Some(super::ResidualProjectionSelection::Pinned {
            default_enabled: false,
            explicitly_passed: false,
            ..
        })
    ));
    assert_eq!(
        no_rp.resolve_residual_projection_selection_with(None, true),
        None
    );

    let mut plan = bonsai25_pq2_plan_for(&data, &key)?;
    plan.enable_residual_projection(crate::launch_policy::ResidualProjectionPlan {
        path: dir_path.clone(),
        bytes: 20_480,
        sha256: dir_sha.to_owned(),
        default_enabled: false,
        default_scale_tenths: 10,
        default_norm_preserving: true,
    })
    .map_err(|_| LaunchError::Policy)?;
    let pipe_args = cfg.native_arguments(&plan, None);
    // --verified-sections stays 1 (residual direction is not added to verified-sections count).
    assert!(has_flag_pair(
        &pipe_args,
        "--verified-sections",
        std::ffi::OsStr::new("1")
    ));
    assert!(has_flag_pair(
        &pipe_args,
        "--residual-direction",
        dir_path.as_os_str()
    ));
    assert!(has_flag_pair(
        &pipe_args,
        "--residual-direction-bytes",
        std::ffi::OsStr::new("20480")
    ));
    assert!(has_flag_pair(
        &pipe_args,
        "--residual-direction-sha256",
        std::ffi::OsStr::new(dir_sha)
    ));
    Ok(())
}

#[test]
fn residual_projection_v1_and_v2_bundle_verification_and_fail_closed_gates() -> std::io::Result<()>
{
    use crate::inference::Placement;
    use crate::test_util::TempDir;

    let dir = TempDir::new("Bonsai-ResidualV2Verify")?;
    let v1_path = dir.path().join("v1.bin");
    let mut v1_bytes = Vec::with_capacity(20_480);
    v1_bytes.extend_from_slice(&1.0_f32.to_le_bytes());
    v1_bytes.resize(20_480, 0);
    std::fs::write(&v1_path, &v1_bytes)?;

    let v1_selection = super::ResidualProjectionSelection::Explicit {
        path: v1_path,
        default_enabled: false,
        default_scale_tenths: 10,
        default_norm_preserving: true,
    };
    let verified_v1 = LaunchConfig::verify_residual_projection_selection_with(
        &v1_selection,
        Placement::Vulkan,
        false,
    )
    .map_err(|err| std::io::Error::other(format!("v1 verify failed: {err:?}")))?
    .ok_or_else(|| std::io::Error::other("missing v1 guard"))?;
    assert!(!verified_v1.is_v2);
    assert_eq!(verified_v1.bytes, 20_480);
    assert!(verified_v1.default_norm_preserving);

    // Minimal valid SB2STR02 v2 bundle (dim=5120, num_layers=64, entry_count=1, rank=1, default_norm_preserving=false).
    let mut v2_bytes = Vec::new();
    v2_bytes.extend_from_slice(bonsai_cpu_policy::residual_projection::SB2STR02_MAGIC);
    v2_bytes.extend_from_slice(&2_u32.to_le_bytes());
    v2_bytes.extend_from_slice(&5_120_u32.to_le_bytes());
    v2_bytes.extend_from_slice(&64_u32.to_le_bytes());
    v2_bytes.extend_from_slice(&1_u32.to_le_bytes());
    v2_bytes.extend_from_slice(&0_u32.to_le_bytes()); // flags = 0 (default_norm_preserving = false)
    v2_bytes.extend_from_slice(&0_u32.to_le_bytes()); // withdrawal_tokens = 0
    v2_bytes.extend_from_slice(&24_u32.to_le_bytes()); // layer_idx = 24
    v2_bytes.push(14); // site_mask
    v2_bytes.push(1); // rank
    v2_bytes.push(0); // has_cast_gate
    v2_bytes.push(1); // rectified_half_space
    v2_bytes.extend_from_slice(&0.0_f32.to_le_bytes()); // cast_threshold
    v2_bytes.extend_from_slice(&1.0_f32.to_le_bytes()); // alpha[0]
    v2_bytes.extend_from_slice(&0.25_f32.to_le_bytes()); // threshold[0]
    v2_bytes.extend_from_slice(&1.0_f32.to_le_bytes()); // basis[0][0] = 1.0
    v2_bytes.resize(v2_bytes.len() + 5_119 * 4, 0);

    let v2_path = dir.path().join("v2.bin");
    std::fs::write(&v2_path, &v2_bytes)?;
    let v2_selection = super::ResidualProjectionSelection::Explicit {
        path: v2_path.clone(),
        default_enabled: false,
        default_scale_tenths: 10,
        default_norm_preserving: true,
    };

    // Fail-closed when pinned Prism < 0.1.49 (supports_v2 == false).
    assert_eq!(
        LaunchConfig::verify_residual_projection_selection_with(
            &v2_selection,
            Placement::Auto,
            false
        )
        .err(),
        Some(LaunchError::NativeRuntime)
    );
    // Fail-closed when placement is Vulkan even if supports_v2 == true.
    assert_eq!(
        LaunchConfig::verify_residual_projection_selection_with(
            &v2_selection,
            Placement::Vulkan,
            true
        )
        .err(),
        Some(LaunchError::Adapter)
    );
    // Admitted on non-Vulkan placements when supports_v2 == true.
    let expected_v2_len =
        u64::try_from(v2_bytes.len()).map_err(|_| std::io::Error::other("len overflow"))?;
    for placement in [Placement::Auto, Placement::Cpu, Placement::Composite] {
        let verified_v2 =
            LaunchConfig::verify_residual_projection_selection_with(&v2_selection, placement, true)
                .map_err(|err| std::io::Error::other(format!("v2 verify failed: {err:?}")))?
                .ok_or_else(|| std::io::Error::other("missing v2 guard"))?;
        assert!(verified_v2.is_v2);
        assert!(verified_v2.default_enabled);
        assert_eq!(verified_v2.bytes, expected_v2_len);
        assert!(!verified_v2.default_norm_preserving);
        assert_eq!(verified_v2.guard.path(), v2_path.as_path());
    }

    // Malformed SB2STR02 is rejected even when supports_v2 == true.
    let mut bad_v2 = v2_bytes;
    bad_v2.push(0);
    std::fs::write(&v2_path, &bad_v2)?;
    assert_eq!(
        LaunchConfig::verify_residual_projection_selection_with(
            &v2_selection,
            Placement::Cpu,
            true
        )
        .err(),
        Some(LaunchError::Adapter)
    );
    Ok(())
}

#[test]
fn hexagon_poll_ms_gates_placement_bounds_and_child_arguments() -> Result<(), LaunchError> {
    let data = std::env::temp_dir().join("Bonsai-hexagon-poll-args");
    let key = data.join("backend.key");
    let data_arg = data.to_string_lossy().into_owned();
    let args_with = |extra: &[&str]| {
        let mut argv = vec![
            OsString::from("--launch-development"),
            OsString::from("--allow-unisolated-backend"),
            OsString::from("--data-directory"),
            OsString::from(&data_arg),
            OsString::from("--evidence-parent"),
            OsString::from(&data_arg),
            OsString::from("--frontend-port"),
            OsString::from("4123"),
            OsString::from("--backend-port"),
            OsString::from("4124"),
        ];
        argv.extend(extra.iter().map(OsString::from));
        argv
    };

    assert!(super::LAUNCH_USAGE.contains("--hexagon-poll-ms"));

    for bad in [
        vec!["--profile", "native-chat", "--hexagon-poll-ms"],
        vec!["--profile", "native-chat", "--hexagon-poll-ms", "501"],
        vec!["--profile", "native-chat", "--hexagon-poll-ms", "01"],
        vec![
            "--profile",
            "native-chat",
            "--placement",
            "cpu",
            "--hexagon-poll-ms",
            "10",
        ],
        vec![
            "--profile",
            "native-chat",
            "--placement",
            "vulkan",
            "--hexagon-poll-ms",
            "10",
        ],
        vec![
            "--profile",
            "native-chat",
            "--nariq",
            "2.5bpw",
            "--hexagon-poll-ms",
            "10",
        ],
        vec!["--hexagon-poll-ms", "10"],
    ] {
        assert_eq!(
            LaunchConfig::parse_with_capabilities(args_with(&bad), true, true).err(),
            Some(LaunchError::Arguments)
        );
    }

    // Independent of live lock version: `--hexagon-poll-ms` is rejected when
    // `supports_poll_ms = false` and accepted when `supports_poll_ms = true`.
    assert_eq!(
        LaunchConfig::parse_with_capabilities(
            args_with(&[
                "--profile",
                "native-chat",
                "--native-engine",
                "--hexagon-poll-ms",
                "250",
            ]),
            true,
            false,
        )
        .err(),
        Some(LaunchError::NativeRuntime)
    );
    let parsed_poll = LaunchConfig::parse_with_capabilities(
        args_with(&[
            "--profile",
            "native-chat",
            "--native-engine",
            "--hexagon-poll-ms",
            "250",
        ]),
        true,
        true,
    )?;
    assert_eq!(parsed_poll.hexagon_poll_ms, Some(250));

    let mut cfg = LaunchConfig::parse_with_capabilities(
        args_with(&["--profile", "native-chat", "--native-engine"]),
        true,
        false,
    )?;
    cfg.hexagon_poll_ms = Some(250);
    assert_eq!(
        cfg.validate_selection_with_flags(true, false),
        Err(LaunchError::NativeRuntime)
    );
    cfg.validate_selection_with_flags(true, true)?;

    let plan = bonsai25_pq2_plan_for(&data, &key)?;
    let pipe_args = cfg.native_arguments(&plan, None);
    assert!(has_flag_pair(
        &pipe_args,
        "--hexagon-poll-ms",
        std::ffi::OsStr::new("250")
    ));
    Ok(())
}

#[test]
fn v0_1_50_coexistence_extra_loras_compacted_ffn_and_vulkan_steering_gate_cleanly()
-> Result<(), LaunchError> {
    use crate::inference::{KvCache, Placement};
    use crate::launch_policy::DaisyRoseLoraPlan;
    use crate::service::LocalChatService;

    let temp = std::env::temp_dir().join("Bonsai-v0-1-50-broker-gate");
    std::fs::create_dir_all(&temp).map_err(|_| LaunchError::Path)?;
    let lora_a = temp.join("extra-a.gguf");
    let lora_b = temp.join("extra-b.gguf");
    let ffn_plan = temp.join("ffn-plan.json");
    let ffn_comp = temp.join("ffn-comp.json");
    std::fs::write(&lora_a, b"dummy").map_err(|_| LaunchError::Path)?;
    std::fs::write(&lora_b, b"dummy").map_err(|_| LaunchError::Path)?;
    std::fs::write(&ffn_plan, br#"{"layers":[]}"#).map_err(|_| LaunchError::Path)?;
    std::fs::write(&ffn_comp, br#"{"scales":[]}"#).map_err(|_| LaunchError::Path)?;

    let mut base = arguments();
    base.extend(["--profile", "native-chat", "--native-engine"].map(OsString::from));

    // wy-f32 + suffix rejected when v0_1_50_supported = false, allowed + keeps mmproj when true.
    let mut coexist = base.clone();
    coexist.extend(
        [
            "--cpu-prefill-tokens",
            "16",
            "--cpu-prefill-gdn",
            "wy-f32",
            "--spec-type",
            "suffix",
            "--draft-max",
            "4",
        ]
        .map(OsString::from),
    );
    assert_eq!(
        LaunchConfig::parse_with_v0_1_50_capabilities(coexist.clone(), false).err(),
        Some(LaunchError::Arguments)
    );
    let parsed_coexist = LaunchConfig::parse_with_v0_1_50_capabilities(coexist, true)?;
    assert_eq!(parsed_coexist.kv_cache, Some(KvCache::Rsq4Kvf));
    assert!(parsed_coexist.runtime_supports_vision());

    // --extra-lora, --compacted-ffn-plan, --ffn-compensation require v0_1_50_supported.
    let mut v50_args = base.clone();
    v50_args.push(OsString::from("--extra-lora"));
    v50_args.push(lora_a.clone().into_os_string());
    v50_args.push(OsString::from("--extra-lora"));
    v50_args.push(lora_b.clone().into_os_string());
    v50_args.push(OsString::from("--compacted-ffn-plan"));
    v50_args.push(ffn_plan.clone().into_os_string());
    v50_args.push(OsString::from("--ffn-compensation"));
    v50_args.push(ffn_comp.clone().into_os_string());

    assert_eq!(
        LaunchConfig::parse_with_v0_1_50_capabilities(v50_args.clone(), false).err(),
        Some(LaunchError::NativeRuntime)
    );
    assert_eq!(
        LaunchConfig::parse_with_v0_1_50_capabilities(v50_args.clone(), true).err(),
        Some(LaunchError::Arguments)
    );
    v50_args.push(OsString::from("--no-daisyrose-lora"));
    let parsed_v50 = LaunchConfig::parse_with_v0_1_50_capabilities(v50_args, true)?;
    assert_eq!(parsed_v50.extra_loras.len(), 2);

    // Maximum of 3 --extra-lora flags enforced.
    let mut too_many = base;
    for index in 0..4 {
        too_many.push(OsString::from("--extra-lora"));
        too_many.push(temp.join(format!("extra-{index}.gguf")).into_os_string());
    }
    assert_eq!(
        LaunchConfig::parse_with_v0_1_50_capabilities(too_many, true).err(),
        Some(LaunchError::Arguments)
    );

    // Verified JSON and Plan memory budgeting + child flags.
    let (_p, _guard) = LaunchConfig::verify_compacted_ffn_json_file(
        &ffn_plan,
        bonsai_artifacts::MAX_COMPACTED_FFN_PLAN_BYTES,
    )?;
    let data = temp.join("data");
    let key = temp.join("backend.key");
    let mut plan =
        super::LaunchPlan::for_bonsai25(&data, 8081, &key, bonsai_cpu_policy::Bonsai25Variant::Pq2)
            .map_err(|_| LaunchError::Policy)?;
    let base_limit = plan.native_child_memory_limit_bytes();
    let extra_plan = DaisyRoseLoraPlan {
        path: lora_a.clone(),
        bytes: 8 * 1024 * 1024,
        sha256: "a".repeat(64),
        max_rank: 16,
    };
    let expected_reserve = extra_plan.reserve_bytes().unwrap_or(0);
    let alias = DaisyRoseLoraPlan {
        path: lora_b.clone(),
        ..extra_plan.clone()
    };
    plan.enable_extra_lora(extra_plan)
        .map_err(|_| LaunchError::Policy)?;
    assert_eq!(
        plan.enable_extra_lora(alias.clone()),
        Err(crate::launch_policy::PolicyError::Configuration)
    );
    assert_eq!(
        plan.enable_daisyrose_lora(alias.clone()),
        Err(crate::launch_policy::PolicyError::Configuration)
    );
    let mut primary_plan =
        super::LaunchPlan::for_bonsai25(&data, 8081, &key, bonsai_cpu_policy::Bonsai25Variant::Pq2)
            .map_err(|_| LaunchError::Policy)?;
    primary_plan
        .enable_daisyrose_lora(alias.clone())
        .map_err(|_| LaunchError::Policy)?;
    assert_eq!(
        primary_plan.enable_extra_lora(alias),
        Err(crate::launch_policy::PolicyError::Configuration)
    );
    plan.enable_compacted_ffn_plan(ffn_plan.clone())
        .map_err(|_| LaunchError::Policy)?;
    plan.enable_ffn_compensation(ffn_comp.clone())
        .map_err(|_| LaunchError::Policy)?;
    assert_eq!(
        usize::try_from(expected_reserve).unwrap_or(0) + plan.native_child_memory_limit_bytes(),
        base_limit
    );

    let child_args = parsed_v50.native_arguments(&plan, None);
    assert!(
        child_args
            .windows(2)
            .any(|w| { w[0] == "--verified-sections" && w[1] == std::ffi::OsStr::new("2") })
    );
    assert!(
        child_args
            .windows(2)
            .any(|w| w[0] == "--extra-lora" && w[1] == lora_a)
    );
    assert!(
        child_args
            .windows(2)
            .any(|w| w[0] == "--compacted-ffn-plan" && w[1] == ffn_plan)
    );
    assert!(
        child_args
            .windows(2)
            .any(|w| w[0] == "--ffn-compensation" && w[1] == ffn_comp)
    );

    // Vulkan threshold & v2 steering gate: blocked when v0_1_50_supported=false, allowed when true.
    assert!(
        !LocalChatService::residual_projection_threshold_supported_with_vulkan(
            true, false, true, false
        )
    );
    assert!(
        LocalChatService::residual_projection_threshold_supported_with_vulkan(
            true, false, true, true
        )
    );
    let _ = Placement::Vulkan;
    let _ = std::fs::remove_dir_all(&temp);
    Ok(())
}

#[test]
fn vision_projector_cli_gates_and_routes_mmproj_guard_cleanly() -> Result<(), LaunchError> {
    use bonsai_cpu_policy::VisionProjector;

    let mut native_args = arguments();
    native_args.extend(["--profile", "native-chat"].map(OsString::from));

    let default_cfg = LaunchConfig::parse_with_zwz2_mmproj_capabilities(native_args.clone(), true)?;
    assert_eq!(
        default_cfg.vision_projector,
        bonsai_cpu_policy::default_vision_projector().map_err(|_| LaunchError::Policy)?
    );
    assert!(!default_cfg.explicit_vision_projector);

    // Explicit `bonsai` works regardless of ZwZ2 runtime support.
    let mut bonsai_args = native_args.clone();
    bonsai_args.extend(["--vision-projector", "bonsai"].map(OsString::from));
    let bonsai_cfg = LaunchConfig::parse_with_zwz2_mmproj_capabilities(bonsai_args.clone(), false)?;
    assert_eq!(bonsai_cfg.vision_projector, VisionProjector::Bonsai);
    assert!(bonsai_cfg.explicit_vision_projector);

    // Explicit `zwz2` requires >= 0.1.55 runtime support.
    let mut zwz2_args = native_args.clone();
    zwz2_args.extend(["--vision-projector", "zwz2"].map(OsString::from));
    assert_eq!(
        LaunchConfig::parse_with_zwz2_mmproj_capabilities(zwz2_args.clone(), false).err(),
        Some(LaunchError::NativeRuntime)
    );
    let zwz2_cfg = LaunchConfig::parse_with_zwz2_mmproj_capabilities(zwz2_args.clone(), true)?;
    assert_eq!(zwz2_cfg.vision_projector, VisionProjector::Zwz2);
    assert!(zwz2_cfg.explicit_vision_projector);

    // `--no-mmproj` alone stays valid, while explicit `--vision-projector` conflicts with `--no-mmproj`.
    let mut no_mmproj_only = native_args.clone();
    no_mmproj_only.push("--no-mmproj".into());
    assert!(LaunchConfig::parse_with_zwz2_mmproj_capabilities(no_mmproj_only, false).is_ok());

    for projector in ["bonsai", "zwz2"] {
        let mut conflict = native_args.clone();
        conflict.extend(["--no-mmproj", "--vision-projector", projector].map(OsString::from));
        assert_eq!(
            LaunchConfig::parse_with_zwz2_mmproj_capabilities(conflict, true).err(),
            Some(LaunchError::Arguments)
        );

        let mut reference_rejected = arguments();
        reference_rejected.extend(["--vision-projector", projector].map(OsString::from));
        assert_eq!(
            LaunchConfig::parse_with_zwz2_mmproj_capabilities(reference_rejected, true).err(),
            Some(LaunchError::Arguments)
        );

        let mut nariq_rejected = native_args.clone();
        nariq_rejected
            .extend(["--nariq", "2.5bpw", "--vision-projector", projector].map(OsString::from));
        assert_eq!(
            LaunchConfig::parse_with_zwz2_mmproj_capabilities(nariq_rejected, true).err(),
            Some(LaunchError::Arguments)
        );

        let mut vulkan = native_args.clone();
        vulkan
            .extend(["--placement", "vulkan", "--vision-projector", projector].map(OsString::from));
        assert_eq!(
            LaunchConfig::parse_with_zwz2_mmproj_capabilities(vulkan, true).err(),
            Some(LaunchError::Arguments)
        );
    }

    // Duplicate, missing value, and invalid projector names fail closed.
    for bad_suffix in [
        vec!["--vision-projector"],
        vec!["--vision-projector", "Bonsai"],
        vec!["--vision-projector", "zwz"],
        vec!["--vision-projector", "invalid"],
        vec!["--vision-projector", "bonsai", "--vision-projector", "zwz2"],
    ] {
        let mut bad = native_args.clone();
        bad.extend(bad_suffix.into_iter().map(OsString::from));
        assert_eq!(
            LaunchConfig::parse_with_zwz2_mmproj_capabilities(bad, true).err(),
            Some(LaunchError::Arguments)
        );
    }

    // `mmproj_guard` verifies the selected projector path independently.
    let temp_dir = crate::test_util::TempDir::new("Bonsai-zwz2-mmproj-guard-test")
        .map_err(|_| LaunchError::Path)?;
    let temp = temp_dir.path();
    let evidence = temp.join("evidence");
    std::fs::create_dir_all(&evidence).map_err(|_| LaunchError::Path)?;
    let mut temp_zwz2 = LaunchConfig::parse_with_zwz2_mmproj_capabilities(
        [
            OsString::from("--launch-development"),
            "--allow-unisolated-backend".into(),
            "--profile".into(),
            "native-chat".into(),
            "--vision-projector".into(),
            "zwz2".into(),
            "--data-directory".into(),
            temp.as_os_str().to_owned(),
            "--evidence-parent".into(),
            evidence.as_os_str().to_owned(),
            "--frontend-port".into(),
            "0".into(),
            "--backend-port".into(),
            "8081".into(),
        ],
        true,
    )?;
    assert!(temp_zwz2.mmproj_guard(1)?.is_none());

    // Corrupt Bonsai file does not interfere with ZwZ2 selection; corrupt ZwZ2 file fails closed.
    let bonsai_artifact =
        bonsai_cpu_policy::vision_projector_artifact(temp, VisionProjector::Bonsai)
            .map_err(|_| LaunchError::Policy)?;
    if let Some(parent) = bonsai_artifact.path.parent() {
        std::fs::create_dir_all(parent).map_err(|_| LaunchError::Path)?;
    }
    std::fs::write(&bonsai_artifact.path, b"corrupt bonsai mmproj")
        .map_err(|_| LaunchError::Path)?;
    assert!(temp_zwz2.mmproj_guard(1)?.is_none());

    let zwz2_artifact = bonsai_cpu_policy::vision_projector_artifact(temp, VisionProjector::Zwz2)
        .map_err(|_| LaunchError::Policy)?;
    if let Some(parent) = zwz2_artifact.path.parent() {
        std::fs::create_dir_all(parent).map_err(|_| LaunchError::Path)?;
    }
    std::fs::write(&zwz2_artifact.path, b"corrupt zwz2 mmproj").map_err(|_| LaunchError::Path)?;
    assert_eq!(
        temp_zwz2.mmproj_guard(1).err(),
        Some(LaunchError::Artifacts)
    );

    temp_zwz2.no_mmproj = true;
    assert!(temp_zwz2.mmproj_guard(1)?.is_none());
    Ok(())
}

#[test]
fn vision_projector_default_only_requires_support_for_vision_launches() -> Result<(), LaunchError> {
    let parse = |options: &[&str], coexistence| {
        let mut args = arguments();
        args.extend(["--profile", "native-chat"].map(OsString::from));
        args.extend(options.iter().copied().map(OsString::from));
        LaunchConfig::parse_for_host_with_vision_default(
            args,
            None,
            None,
            true,
            true,
            coexistence,
            false,
            false,
            Some(bonsai_cpu_policy::VisionProjector::Zwz2),
        )
    };

    let suffix = ["--cpu-prefill-tokens", "16", "--spec-type", "suffix"];
    for options in [
        &["--placement", "vulkan"][..],
        &["--nariq", "2.5bpw"],
        &["--no-mmproj"],
        &suffix,
    ] {
        let config = parse(options, false)?;
        assert!(!config.runtime_supports_vision());
        assert!(config.mmproj_guard(1)?.is_none());
    }

    // Prism 0.1.50 through 0.1.54 allows suffix plus vision but cannot load ZwZ2.
    assert_eq!(parse(&suffix, true).err(), Some(LaunchError::Policy));
    let mut explicit = suffix.to_vec();
    explicit.extend(["--vision-projector", "zwz2"]);
    assert_eq!(
        parse(&explicit, false).err(),
        Some(LaunchError::NativeRuntime)
    );
    assert_eq!(
        parse(
            &["--placement", "vulkan", "--vision-projector", "zwz2"],
            false
        )
        .err(),
        Some(LaunchError::Arguments)
    );
    Ok(())
}

#[test]
fn vision_projector_readiness_declaration_and_v0_1_55_default_gate() -> Result<(), LaunchError> {
    use bonsai_cpu_policy::VisionProjector;

    assert_eq!(
        super::vision_projector_declaration(Some(VisionProjector::Bonsai)),
        "bonsai"
    );
    assert_eq!(
        super::vision_projector_declaration(Some(VisionProjector::Zwz2)),
        "zwz2"
    );
    assert_eq!(super::vision_projector_declaration(None), "none");

    let mut native_args = arguments();
    native_args.extend(["--profile", "native-chat"].map(OsString::from));

    // When `defaultEnabled: true` (`Zwz2`), `< 0.1.55` fails closed unless overridden.
    assert_eq!(
        LaunchConfig::parse_with_default_vision_projector_and_capabilities(
            native_args.clone(),
            VisionProjector::Zwz2,
            false,
        )
        .err(),
        Some(LaunchError::Policy)
    );

    // On `>= 0.1.55`, `defaultEnabled: true` resolves to `Zwz2` without an explicit flag.
    let zwz2_default_cfg = LaunchConfig::parse_with_default_vision_projector_and_capabilities(
        native_args.clone(),
        VisionProjector::Zwz2,
        true,
    )?;
    assert_eq!(zwz2_default_cfg.vision_projector, VisionProjector::Zwz2);
    assert!(!zwz2_default_cfg.explicit_vision_projector);

    // Explicit `--vision-projector bonsai` override succeeds even on `< 0.1.55`.
    let mut bonsai_override = native_args.clone();
    bonsai_override.extend(["--vision-projector", "bonsai"].map(OsString::from));
    let bonsai_cfg = LaunchConfig::parse_with_default_vision_projector_and_capabilities(
        bonsai_override,
        VisionProjector::Zwz2,
        false,
    )?;
    assert_eq!(bonsai_cfg.vision_projector, VisionProjector::Bonsai);
    assert!(bonsai_cfg.explicit_vision_projector);

    // `--no-mmproj` also succeeds when `defaultEnabled: true` on `< 0.1.55`.
    let mut no_mmproj_args = native_args.clone();
    no_mmproj_args.push("--no-mmproj".into());
    let no_mmproj_cfg = LaunchConfig::parse_with_default_vision_projector_and_capabilities(
        no_mmproj_args,
        VisionProjector::Zwz2,
        false,
    )?;
    assert!(no_mmproj_cfg.no_mmproj);

    // Explicit `--vision-projector zwz2` on `< 0.1.55` still reports `NativeRuntime`.
    let mut explicit_zwz2 = native_args;
    explicit_zwz2.extend(["--vision-projector", "zwz2"].map(OsString::from));
    assert_eq!(
        LaunchConfig::parse_with_default_vision_projector_and_capabilities(
            explicit_zwz2,
            VisionProjector::Zwz2,
            false,
        )
        .err(),
        Some(LaunchError::NativeRuntime)
    );

    Ok(())
}
