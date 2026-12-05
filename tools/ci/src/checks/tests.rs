use super::*;

const PINNED_TOOLCHAIN: &str = "nightly-2026-11-29-aarch64-pc-windows-msvc";

fn fixture(name: &str, restricted: bool) -> Package {
    Package {
        name: name.into(),
        features: if restricted { vec![] } else { vec!["*".into()] },
        compatibility_compile_features: restricted.then(|| vec!["native-loader".into()]),
        native_features: restricted.then(|| vec!["*".into()]),
    }
}

#[test]
fn cargo_target_environment_keeps_intermediate_and_final_outputs_together() -> Result<()> {
    let target = std::env::temp_dir().join("External Cargo Target");
    let environment = cargo_target_environment(&target)?;
    let target_path = target.to_str().ok_or("Fixture target must be Unicode.")?;
    assert_eq!(environment["CARGO_TARGET_DIR"], target_path);
    assert_eq!(environment["CARGO_BUILD_BUILD_DIR"], target_path);
    assert!(cargo_target_environment(&target.join("{workspace-root}")).is_err());
    assert!(cargo_target_environment(&target.join("target}")).is_err());
    Ok(())
}

#[test]
fn timing_plans_preserve_production_arguments_and_require_build_only() -> Result<()> {
    let mut command = ["rust-plan", "--phase", "build"]
        .map(OsString::from)
        .to_vec();
    let package = fixture("all", false);
    let ordinary = plan(&parse(&command)?, &[&package], PINNED_TOOLCHAIN)?;
    command.push("--build-timings".into());
    let timed = plan(&parse(&command)?, &[&package], PINNED_TOOLCHAIN)?;
    assert_eq!(timed.len(), 1);
    let (flag, production) = timed[0]
        .arguments
        .split_last()
        .ok_or("No Cargo arguments.")?;
    assert_eq!(flag, "--timings");
    assert_eq!(production, ordinary[0].arguments.as_slice());
    for extra in [&["--phase", "test"][..], &["--github-release"]] {
        let mut invalid = command.clone();
        invalid.extend(extra.iter().map(OsString::from));
        assert!(parse(&invalid).is_err());
    }
    assert!(parse(&["rust-plan".into(), "--build-timings".into()]).is_err());
    Ok(())
}

#[test]
fn timing_execution_is_limited_to_the_hosted_manual_foundation_job() {
    let environment = std::collections::BTreeMap::from([
        ("GITHUB_ACTIONS", "true"),
        ("RUNNER_ENVIRONMENT", "github-hosted"),
        ("RUNNER_OS", "Windows"),
        ("RUNNER_ARCH", "ARM64"),
        ("GITHUB_REPOSITORY", "symbiogenesis/SnapdragonBonsaiRunner"),
        ("GITHUB_REF", "refs/heads/main"),
        ("GITHUB_EVENT_NAME", "workflow_dispatch"),
        (
            "GITHUB_WORKFLOW_REF",
            "symbiogenesis/SnapdragonBonsaiRunner/.github/workflows/foundation.yml@refs/heads/main",
        ),
        ("GITHUB_JOB", "build-timings"),
    ]);
    assert!(github_build_timings_context(|name| environment[name].into()));
    for removed in environment.keys() {
        assert!(!github_build_timings_context(|name| {
            if &name == removed {
                String::new()
            } else {
                environment[name].into()
            }
        }));
    }
}

#[test]
fn restricted_features_remain_separate_and_formatting_has_no_features() -> Result<()> {
    let all = fixture("all", false);
    let restricted = fixture("restricted", true);
    for phase in ["clippy", "doc", "build"] {
        let arguments = arguments(
            &[&restricted],
            phase,
            "Compatibility",
            PINNED_TOOLCHAIN,
            "Cargo.toml",
            false,
            false,
        )?;
        assert!(arguments.contains(&"native-loader".into()));
        assert!(!arguments.contains(&"--all-features".into()));
    }
    let check = arguments(
        &[&restricted],
        "test",
        "Compatibility",
        PINNED_TOOLCHAIN,
        "Cargo.toml",
        false,
        false,
    )?;
    assert!(!check.contains(&"--features".into()));
    assert!(!check.contains(&"--all-features".into()));
    let check = arguments(
        &[&restricted],
        "clippy",
        "Native",
        PINNED_TOOLCHAIN,
        "Cargo.toml",
        false,
        false,
    )?;
    assert!(check.contains(&"--all-features".into()));
    let check = arguments(
        &[&all, &restricted],
        "fmt",
        "Native",
        PINNED_TOOLCHAIN,
        "Cargo.toml",
        false,
        false,
    )?;
    assert!(check.contains(&"--check".into()));
    assert!(!check.contains(&"--all-features".into()));
    assert!(
        arguments(
            &[&all, &restricted],
            "test",
            "Compatibility",
            PINNED_TOOLCHAIN,
            "Cargo.toml",
            false,
            false,
        )
        .is_err()
    );
    let mut options = parse(&[
        "rust-plan".into(),
        "--phase".into(),
        "fmt".into(),
        "--phase".into(),
        "test".into(),
        "--profile".into(),
        "Compatibility".into(),
    ])?;
    options.root = PathBuf::from("workspace");
    let checks = plan(&options, &[&all, &restricted], PINNED_TOOLCHAIN)?;
    assert_eq!(checks.len(), 3);
    assert_eq!(checks[0].packages, ["all", "restricted"]);
    assert_eq!(checks[1].packages, ["all"]);
    assert_eq!(checks[2].packages, ["restricted"]);
    Ok(())
}

#[test]
fn asr_foundation_covers_replay_and_production_selects_the_service() -> Result<()> {
    let root = crate::command::test_workspace_root();
    let packages = registry(&root)?;
    for profile in ["Foundation", "Native"] {
        let command = [
            "rust-plan",
            "--profile",
            profile,
            "--package",
            "bonsai-speech-asr",
            "--full-tests",
            "--build",
        ];
        let mut options = parse(&command.map(OsString::from))?;
        options.root.clone_from(&root);
        let selected = select(&packages, &options.packages, &options.group)?;
        let checks = plan(&options, &selected, PINNED_TOOLCHAIN)?;
        assert_eq!(checks.len(), PHASES.len());
        for check in checks {
            let all = check.arguments.iter().any(|arg| arg == "--all-features");
            let service = check
                .arguments
                .windows(2)
                .any(|args| args == ["--features", "rust-service"]);
            assert_eq!(all, profile == "Foundation" && check.phase != "fmt");
            assert_eq!(service, profile == "Native" && check.phase != "fmt");
        }
    }
    Ok(())
}

#[test]
fn production_batches_preserve_explicit_package_coverage_and_release_policy() -> Result<()> {
    let root = crate::command::test_workspace_root();
    let packages = registry(&root)?;
    verify_workspace_registry(&root)?;
    assert!(packages.len() >= 13);
    for group in ["All", "Broker"] {
        for profile in ["Foundation", "Compatibility", "Native"] {
            let mut cli = vec![
                "rust-plan".into(),
                "--offline".into(),
                "--profile".into(),
                profile.into(),
            ];
            for phase in PHASES.iter().chain(std::iter::once(&"fmt")) {
                cli.extend(["--phase".into(), (*phase).into()]);
            }
            let mut options = parse(&cli)?;
            options.root.clone_from(&root);
            let toolchain = toolchain(&options)?;
            let selected = select(&packages, &[], group)?;
            let plan = plan(&options, &selected, &toolchain)?;
            let selected_names: Vec<_> = selected
                .iter()
                .map(|package| package.name.clone())
                .collect();
            let (asr, other): (Vec<_>, Vec<_>) = selected_names
                .iter()
                .cloned()
                .partition(|name| name == "bonsai-speech-asr");
            let mut expected_batches = Vec::new();
            for &phase in PHASES {
                if profile == "Native" && phase != "fmt" {
                    expected_batches.extend([(phase, other.as_slice()), (phase, asr.as_slice())]);
                } else {
                    expected_batches.push((phase, selected_names.as_slice()));
                }
            }
            let actual_batches: Vec<_> = plan
                .iter()
                .map(|check| (check.phase.as_str(), check.packages.as_slice()))
                .collect();
            assert_eq!(actual_batches, expected_batches, "{group} {profile}");
            for check in plan {
                assert_eq!(check.arguments[0], format!("+{toolchain}"));
                assert!(!check.arguments.contains(&"--workspace".into()));
                assert!(!check.arguments.contains(&"--all".into()));
                let names = check
                    .arguments
                    .array_windows::<2>()
                    .filter(|pair| pair[0] == "--package")
                    .map(|pair| pair[1].clone())
                    .collect::<Vec<_>>();
                assert_eq!(names, check.packages);
                let service_only = profile == "Native" && check.packages == ["bonsai-speech-asr"];
                assert_eq!(
                    check.arguments.contains(&"--all-features".into()),
                    check.phase != "fmt" && !service_only
                );
                assert_eq!(
                    check
                        .arguments
                        .array_windows::<2>()
                        .find(|pair| pair[0] == "--features")
                        .map(|pair| pair[1].as_str()),
                    service_only.then_some("rust-service")
                );
                if check.phase == "fmt" {
                    assert!(check.arguments.contains(&"--check".into()));
                    assert!(!check.arguments.contains(&"--target".into()));
                    assert!(!check.arguments.contains(&"--config".into()));
                    continue;
                }
                assert_eq!(
                    check
                        .arguments
                        .array_windows::<2>()
                        .filter(|pair| pair[0] == "--target")
                        .map(|pair| pair[1].as_str())
                        .collect::<Vec<_>>(),
                    ["aarch64-pc-windows-msvc"]
                );
                assert!(
                    check
                        .arguments
                        .array_windows::<2>()
                        .any(|pair| pair[0] == "--config"
                            && pair[1] == root.join(".cargo/config.toml").to_string_lossy())
                );
                for required in ["--locked", "--offline"] {
                    assert!(check.arguments.contains(&required.into()));
                }
                assert_eq!(
                    check.arguments.contains(&"--release".into()),
                    check.phase != "test"
                );
                if check.phase == "clippy" {
                    assert!(check.arguments.ends_with(&[
                        "--all-targets".into(),
                        "--".into(),
                        "-D".into(),
                        "warnings".into()
                    ]));
                }
                if check.phase == "doc" {
                    assert!(check.arguments.ends_with(&[
                        "--no-deps".into(),
                        "-Z".into(),
                        "unstable-options".into(),
                        "--output-format".into(),
                        "json".into()
                    ]));
                } else {
                    assert!(!check.arguments.contains(&"--output-format".into()));
                }
                if check.phase == "test" {
                    assert!(check.arguments.ends_with(&[
                        "--no-fail-fast".into(),
                        "--".into(),
                        "-Z".into(),
                        "unstable-options".into(),
                        "--report-time".into(),
                    ]));
                } else {
                    assert!(!check.arguments.contains(&"--report-time".into()));
                }
            }
        }
    }
    Ok(())
}

#[test]
fn static_runtime_compile_plans_reject_nonmatching_compiler_hosts() {
    let package = fixture("application", false);
    for toolchain in [
        "nightly-2026-11-29-x86_64-pc-windows-msvc",
        "nightly-2026-11-29-aarch64-unknown-linux-gnu",
        "nightly-2026-11-29",
    ] {
        for phase in ["clippy", "doc", "test", "build"] {
            assert_eq!(
                arguments(
                    &[&package],
                    phase,
                    "Native",
                    toolchain,
                    "Cargo.toml",
                    false,
                    false
                ),
                Err("Native Rust checks require a Windows ARM64 compiler host.".into())
            );
        }
    }
}

#[test]
fn complete_suites_require_main_actions_before_creating_outputs() -> Result<()> {
    for extra in [vec!["--phase", "test"], vec!["--full-tests"]] {
        let options = parse(
            &std::iter::once("rust-check")
                .chain(extra)
                .map(Into::into)
                .collect::<Vec<_>>(),
        )?;
        for (actions, reference) in [
            ("false", "refs/heads/main"),
            ("true", "refs/pull/1/merge"),
            ("", ""),
        ] {
            assert_eq!(
                suite_allowed(&options.phases, actions, reference),
                Err("Complete Rust suites run only in GitHub Actions on main.".into())
            );
        }
        assert!(suite_allowed(&options.phases, "true", "refs/heads/main").is_ok());
    }
    assert!(suite_allowed(&["build".into()], "false", "").is_ok());
    Ok(())
}

#[test]
fn lane_selection_rejects_unknown_packages_and_never_expands_empty_sets() -> Result<()> {
    let packages = [fixture("first", false), fixture("second", false)];
    let both = vec!["second".into(), "first".into()];
    assert_eq!(
        select_lane(&packages, &both, &["second".into()], "maintenance")?,
        ["second"]
    );
    assert_eq!(
        select_lane(&packages, &[], &both, "core")?,
        Vec::<String>::new()
    );
    assert_eq!(
        select_lane(&packages, &both, &[], "core")?,
        Vec::<String>::new()
    );
    assert!(select_lane(&packages, &["missing".into()], &both, "core").is_err());
    assert!(select_lane(&packages, &both, &["missing".into()], "core").is_err());
    assert!(select_lane(&packages, &both, &both, "bad\nname").is_err());
    Ok(())
}

#[test]
fn invalid_phases_profiles_and_execution_flags_are_rejected() {
    for values in [
        vec!["rust-plan", "--phase", "bench"],
        vec!["rust-plan", "--profile", "unsafe"],
        vec!["rust-check", "--timeout-seconds", "0"],
        vec!["rust-check", "--timeout-seconds", "3601"],
        vec!["rust-select", "--full-tests"],
        vec!["rust-plan", "--packages-json", "{}"],
        vec!["rust-plan", "--packages-json", "[]"],
    ] {
        assert!(parse(&values.into_iter().map(Into::into).collect::<Vec<_>>()).is_err());
    }
}

#[test]
fn focused_cases_bind_one_package_target_and_exact_test_invocations() -> Result<()> {
    let package = fixture("application", false);
    let mut options = parse(&[
        "rust-plan".into(),
        "--package".into(),
        "application".into(),
        "--test-case".into(),
        "module::first".into(),
        "--test-case".into(),
        "module::second".into(),
        "--test-kind".into(),
        "bin".into(),
        "--test-target".into(),
        "application".into(),
    ])?;
    options.root = PathBuf::from("workspace");
    assert_eq!(options.phases, ["test"]);
    let checks = plan(&options, &[&package], PINNED_TOOLCHAIN)?;
    assert_eq!(checks.len(), 2);
    for (index, check) in checks.iter().enumerate() {
        let case = &options.focused.cases[index];
        assert_eq!(check.test_case.as_ref(), Some(case));
        assert_eq!(check.name, format!("application-test-{}", index + 1));
        assert_eq!(check.packages, ["application"]);
        assert!(
            check
                .arguments
                .array_windows::<2>()
                .any(|pair| pair[0] == "--bin" && pair[1] == "application")
        );
        assert!(check.arguments.ends_with(&[
            case.clone(),
            "--".into(),
            "--exact".into(),
            "-Z".into(),
            "unstable-options".into(),
            "--report-time".into(),
        ]));
        for rejected in [
            "--no-fail-fast",
            "--ignored",
            "--workspace",
            "--doc",
            "--tests",
        ] {
            assert!(!check.arguments.contains(&rejected.into()));
        }
    }
    options.focused.kind = None;
    options.focused.target = None;
    let checks = plan(&options, &[&package], PINNED_TOOLCHAIN)?;
    assert!(checks[0].arguments.contains(&"--lib".into()));
    options.focused.kind = Some("test".into());
    options.focused.target = Some("native_isolation".into());
    let checks = plan(&options, &[&package], PINNED_TOOLCHAIN)?;
    assert!(
        checks[0]
            .arguments
            .array_windows::<2>()
            .any(|pair| pair[0] == "--test" && pair[1] == "native_isolation")
    );
    assert!(plan(&options, &[&package, &package], PINNED_TOOLCHAIN).is_err());
    Ok(())
}

#[test]
fn focused_cases_reject_ambiguous_targets_suite_flags_and_filter_injection() -> Result<()> {
    let base = ["rust-check", "--package", "application"];
    for tail in [
        vec!["--test-kind", "bin"],
        vec!["--test-target", "application"],
        vec!["--test-case", "module::case", "--test-kind", "bin"],
        vec![
            "--test-case",
            "module::case",
            "--test-target",
            "application",
        ],
        vec!["--test-case", "module::case", "--test-kind", "unsafe"],
        vec![
            "--test-case",
            "module::case",
            "--test-kind",
            "bin",
            "--test-target",
            "--ignored",
        ],
        vec!["--test-case", "module::case", "--full-tests"],
        vec!["--test-case", "module::case", "--phase", "clippy"],
        vec!["--test-case", "module::case", "--test-case", "module::case"],
        vec!["--test-case", "module::case", "--package", "other"],
    ] {
        let arguments = base
            .iter()
            .copied()
            .chain(tail)
            .map(Into::into)
            .collect::<Vec<_>>();
        assert!(parse(&arguments).is_err(), "accepted {arguments:?}");
    }
    for case in [
        "",
        "--ignored",
        "module::",
        "::case",
        "m::*",
        "mod::case\n",
        "m::bad-name",
        "m::é",
    ] {
        let arguments = base
            .iter()
            .copied()
            .chain(["--test-case", case])
            .map(Into::into)
            .collect::<Vec<_>>();
        assert!(parse(&arguments).is_err(), "accepted {case:?}");
    }
    assert!(
        parse(&[
            "rust-check".into(),
            "--test-case".into(),
            "module::case".into()
        ])
        .is_err()
    );
    let mut options = parse(
        &base
            .iter()
            .copied()
            .chain(["--test-case", "root_case"])
            .map(Into::into)
            .collect::<Vec<_>>(),
    )?;
    options.focused.cases = (0..17)
        .map(|index| format!("module::case_{index}"))
        .collect();
    assert!(validate_focused_tests(&options, false).is_err());
    Ok(())
}

#[test]
fn focused_case_verdict_requires_the_exact_successful_case_and_summary() -> Result<()> {
    let mut check = Check {
        name: "package-test-1".into(),
        phase: "test".into(),
        packages: vec!["package".into()],
        arguments: Vec::new(),
        test_case: Some("module::case".into()),
    };
    let passed = "running 1 test\ntest module::case ... ok\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 9 filtered out; finished in 0.00s\n";
    assert_eq!(focused_test_result(&check, 0, passed)?, Some(1));
    let timed = passed.replace("... ok", "... ok <0.000s>");
    assert_eq!(focused_test_result(&check, 0, &timed)?, Some(1));
    for stdout in [
        String::new(),
        passed.replace("test module::case ... ok\n", ""),
        passed.replace("module::case", "module::other"),
        passed.replace("... ok", "... FAILED"),
        timed.replace("<0.000s>", "<NaNs>"),
        format!("test module::other ... ok\n{passed}"),
        format!("test module::case ... ok\n{passed}"),
        format!("{passed}test module::case ... ok\n"),
        passed.replace("test module::case ... ok\n", "") + "test module::case ... ok\n",
        passed.replace("1 passed", "0 passed"),
        passed.replace("1 passed", "2 passed"),
        passed.replace("0 ignored", "1 ignored"),
        passed.replace("0 failed", "1 failed"),
        format!("{passed}{passed}"),
        passed.replace("finished in 0.00s", "finished in NaNs"),
    ] {
        assert!(focused_test_result(&check, 0, &stdout).is_err());
    }
    for exit in [1, 101, u32::MAX] {
        assert!(focused_test_result(&check, exit, passed).is_err());
    }
    check.test_case = None;
    assert_eq!(focused_test_result(&check, 0, "compiler output")?, None);
    Ok(())
}

#[test]
fn local_focused_failure_stops_and_retains_pending_selections() -> Result<()> {
    let package = fixture("application", false);
    let mut options = parse(&[
        "rust-check".into(),
        "--package".into(),
        "application".into(),
        "--test-case".into(),
        "module::first".into(),
        "--test-case".into(),
        "module::second".into(),
    ])?;
    options.root = PathBuf::from("workspace");
    let mut checks = plan(&options, &[&package], PINNED_TOOLCHAIN)?;
    let passed = serde_json::json!({"Name": "previous-check", "Passed": true});
    for record in [
        serde_json::json!({"Passed": false, "ExitCode": 101, "TestPassed": null}),
        serde_json::json!({"Passed": false, "ExitCode": 0, "Error": "zero matches"}),
        serde_json::json!({"Passed": false, "ExitCode": null, "Error": "deadline"}),
    ] {
        let mut report = serde_json::json!({"Checks": [passed.clone()], "SkippedChecks": []});
        assert!(record_check_result(
            true,
            &mut report,
            &checks[0],
            &checks[1..],
            record.clone()
        )?);
        assert_eq!(report["Checks"], serde_json::json!([passed, record]));
        assert_eq!(
            report["SkippedChecks"],
            serde_json::json!([{
                "Name": "application-test-2", "Phase": "test", "Packages": ["application"],
                "TestCase": "module::second", "Status": "pending",
                "Reason": "earlier-focused-check-failed"
            }])
        );
    }
    for (owner, passed) in [(false, false), (false, true), (true, true)] {
        let mut report = serde_json::json!({"Checks": [], "SkippedChecks": []});
        assert!(!record_check_result(
            owner,
            &mut report,
            &checks[0],
            &checks[1..],
            serde_json::json!({"Passed": passed})
        )?);
        assert_eq!(report["Checks"].as_array().map(Vec::len), Some(1));
        assert_eq!(report["SkippedChecks"], serde_json::json!([]));
    }
    checks[0].test_case = None;
    let mut report = serde_json::json!({"Checks": [], "SkippedChecks": []});
    assert!(!record_check_result(
        true,
        &mut report,
        &checks[0],
        &checks[1..],
        serde_json::json!({"Passed": false})
    )?);
    assert_eq!(report["SkippedChecks"], serde_json::json!([]));
    Ok(())
}

#[test]
fn release_deadlines_require_the_explicit_exact_hosted_workflow() {
    let environment = std::collections::BTreeMap::from([
        ("BONSAI_RELEASE_BUILD", "true"),
        ("GITHUB_ACTIONS", "true"),
        ("RUNNER_ENVIRONMENT", "github-hosted"),
        ("RUNNER_OS", "Windows"),
        ("RUNNER_ARCH", "ARM64"),
        ("GITHUB_REPOSITORY", "symbiogenesis/SnapdragonBonsaiRunner"),
        ("GITHUB_REF", "refs/heads/main"),
        (
            "GITHUB_WORKFLOW_REF",
            "symbiogenesis/SnapdragonBonsaiRunner/.github/workflows/release.yml@refs/heads/main",
        ),
    ]);
    assert!(github_release_context(|name| environment[name].into()));
    for key in environment.keys() {
        for replacement in ["", "false", "self-hosted", "refs/heads/release"] {
            assert!(!github_release_context(|name| {
                if name == *key {
                    replacement.into()
                } else {
                    environment[name].into()
                }
            }));
        }
    }
    assert!(!github_release_context(|_| String::new()));
}

#[test]
fn workspace_registry_rejects_missing_extra_or_mismatched_packages() -> Result<()> {
    use std::time::{SystemTime, UNIX_EPOCH};

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| error.to_string())?
        .as_nanos();
    let scratch =
        std::env::temp_dir().join(format!("bonsai-ci-registry-{}-{nonce}", std::process::id()));
    fs::create_dir_all(&scratch).map_err(|error| error.to_string())?;
    let result = (|| {
        let create_crate = |directory: &str, name: &str| -> Result<()> {
            let dir = scratch.join(directory);
            fs::create_dir_all(&dir).map_err(|error| error.to_string())?;
            fs::write(
                dir.join("Cargo.toml"),
                format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n"),
            )
            .map_err(|error| error.to_string())
        };
        create_crate("crates/alpha", "crate-alpha")?;
        create_crate("crates/beta", "crate-beta")?;
        create_crate("crates/extra", "crate-extra")?;
        fs::create_dir_all(scratch.join("config")).map_err(|error| error.to_string())?;
        fs::create_dir_all(scratch.join(".github/ci")).map_err(|error| error.to_string())?;
        fs::write(
            scratch.join("Cargo.toml"),
            "[workspace]\nresolver = \"3\"\nmembers = [\"crates/alpha\", \"crates/beta\"]\n",
        )
        .map_err(|error| error.to_string())?;
        let valid_registry = serde_json::json!({
            "Packages": [
                {"Name": "crate-alpha", "Manifest": "crates/alpha/Cargo.toml", "Group": "Broker", "Features": ["*"]},
                {"Name": "crate-beta", "Manifest": "crates/beta/Cargo.toml", "Group": "Broker", "Features": ["*"]}
            ]
        });
        let write_registry = |value: &serde_json::Value| -> Result<()> {
            fs::write(
                scratch.join("config/rust-packages.json"),
                serde_json::to_vec(value).map_err(|error| error.to_string())?,
            )
            .map_err(|error| error.to_string())
        };
        let valid_impact = serde_json::json!({
            "groups": {
                "all": {"packages": ["crate-alpha", "crate-beta"]}
            }
        });
        let impact_path = scratch.join(".github/ci/impact.json");
        fs::write(
            &impact_path,
            serde_json::to_vec(&valid_impact).map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        write_registry(&valid_registry)?;
        verify_workspace_registry(&scratch)?;

        // Missing workspace member in rust-packages.json
        write_registry(&serde_json::json!({
            "Packages": [
                {"Name": "crate-alpha", "Manifest": "crates/alpha/Cargo.toml", "Group": "Broker", "Features": ["*"]}
            ]
        }))?;
        assert!(verify_workspace_registry(&scratch).is_err());

        // Extra crate in rust-packages.json not in workspace members
        write_registry(&serde_json::json!({
            "Packages": [
                {"Name": "crate-alpha", "Manifest": "crates/alpha/Cargo.toml", "Group": "Broker", "Features": ["*"]},
                {"Name": "crate-beta", "Manifest": "crates/beta/Cargo.toml", "Group": "Broker", "Features": ["*"]},
                {"Name": "crate-extra", "Manifest": "crates/extra/Cargo.toml", "Group": "Broker", "Features": ["*"]}
            ]
        }))?;
        assert!(verify_workspace_registry(&scratch).is_err());

        // Mismatched manifest directory while package.name happens to match
        write_registry(&valid_registry)?;
        create_crate("crates/beta-alias", "crate-beta")?;
        write_registry(&serde_json::json!({
            "Packages": [
                {"Name": "crate-alpha", "Manifest": "crates/alpha/Cargo.toml", "Group": "Broker", "Features": ["*"]},
                {"Name": "crate-beta", "Manifest": "crates/beta-alias/Cargo.toml", "Group": "Broker", "Features": ["*"]}
            ]
        }))?;
        assert!(verify_workspace_registry(&scratch).is_err());

        // impact.json references unknown package
        write_registry(&valid_registry)?;
        fs::write(
            &impact_path,
            serde_json::to_vec(&serde_json::json!({
                "groups": {"all": {"packages": ["crate-missing"]}}
            }))
            .map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        assert!(verify_workspace_registry(&scratch).is_err());
        verify_workspace_registry(&crate::command::test_workspace_root())?;
        Ok(())
    })();
    let _ = fs::remove_dir_all(&scratch);
    result
}

#[test]
fn test_phase_uses_test_profile_by_default_and_release_with_opt_in() -> Result<()> {
    let package = fixture("application", false);
    let mut default_options = parse(&[
        "rust-plan".into(),
        "--phase".into(),
        "clippy".into(),
        "--phase".into(),
        "test".into(),
    ])?;
    default_options.root = PathBuf::from("workspace");
    let default_checks = plan(&default_options, &[&package], PINNED_TOOLCHAIN)?;
    assert_eq!(default_checks.len(), 2);
    assert!(default_checks[0].arguments.contains(&"--release".into()));
    assert!(!default_checks[1].arguments.contains(&"--release".into()));

    let mut release_options = parse(&[
        "rust-plan".into(),
        "--phase".into(),
        "test".into(),
        "--release-tests".into(),
    ])?;
    release_options.root = PathBuf::from("workspace");
    let release_checks = plan(&release_options, &[&package], PINNED_TOOLCHAIN)?;
    assert_eq!(release_checks.len(), 1);
    assert!(release_checks[0].arguments.contains(&"--release".into()));

    let mut focused_default = parse(&[
        "rust-plan".into(),
        "--package".into(),
        "application".into(),
        "--test-case".into(),
        "module::first".into(),
    ])?;
    focused_default.root = PathBuf::from("workspace");
    let focused_checks = plan(&focused_default, &[&package], PINNED_TOOLCHAIN)?;
    assert!(!focused_checks[0].arguments.contains(&"--release".into()));

    let mut focused_release = parse(&[
        "rust-plan".into(),
        "--package".into(),
        "application".into(),
        "--test-case".into(),
        "module::first".into(),
        "--release-tests".into(),
    ])?;
    focused_release.root = PathBuf::from("workspace");
    let focused_release_checks = plan(&focused_release, &[&package], PINNED_TOOLCHAIN)?;
    assert!(
        focused_release_checks[0]
            .arguments
            .contains(&"--release".into())
    );
    Ok(())
}

fn read_toml(path: &Path) -> Result<toml::Value> {
    let text = fs::read_to_string(path).map_err(|error| error.to_string())?;
    toml::from_str(&text).map_err(|error| error.to_string())
}

#[test]
fn cargo_config_keeps_parallel_rustdoc_and_host_flag_isolation() -> Result<()> {
    let root = crate::command::test_workspace_root();
    let config = read_toml(&root.join(".cargo/config.toml"))?;
    assert_eq!(
        config
            .get("target-applies-to-host")
            .and_then(toml::Value::as_bool),
        Some(false)
    );
    assert_eq!(
        config
            .get("unstable")
            .and_then(|value| value.get("target-applies-to-host"))
            .and_then(toml::Value::as_bool),
        Some(true)
    );
    assert_eq!(
        config
            .get("unstable")
            .and_then(|value| value.get("host-config"))
            .and_then(toml::Value::as_bool),
        Some(true)
    );
    let host = config
        .get("host")
        .and_then(|value| value.as_table())
        .ok_or("Missing native host configuration.")?;
    assert_eq!(host.len(), 1, "Windows linker must not affect Linux hosts");
    let native_host = host
        .get(NATIVE_TARGET)
        .ok_or("Missing native host entry.")?;
    assert_eq!(
        native_host.get("linker").and_then(toml::Value::as_str),
        Some("rust-lld")
    );
    assert_eq!(
        native_host.get("rustflags").and_then(toml::Value::as_array),
        Some(&vec![
            toml::Value::String("-C".into()),
            toml::Value::String("linker-flavor=lld-link".into()),
        ])
    );

    let rustdocflags: Vec<&str> = config
        .get("build")
        .and_then(|value| value.get("rustdocflags"))
        .and_then(toml::Value::as_array)
        .ok_or("Missing build.rustdocflags in .cargo/config.toml.")?
        .iter()
        .filter_map(toml::Value::as_str)
        .collect();
    assert!(rustdocflags.iter().any(|flag| flag.starts_with("threads=")));
    assert!(rustdocflags.contains(&"--html-no-source"));

    let rustflags: Vec<&str> = config
        .get("target")
        .and_then(|value| value.get(NATIVE_TARGET))
        .and_then(|value| value.get("rustflags"))
        .and_then(toml::Value::as_array)
        .ok_or("Missing native target rustflags in .cargo/config.toml.")?
        .iter()
        .filter_map(toml::Value::as_str)
        .collect();
    assert!(rustflags.contains(&"target-feature=+crt-static"));
    assert!(rustflags.iter().any(|flag| flag.starts_with("threads=")));
    assert!(rustflags.contains(&"linker=rust-lld"));
    assert_eq!(
        config
            .get("target")
            .and_then(|value| value.get(NATIVE_TARGET))
            .and_then(|value| value.get("linker"))
            .and_then(toml::Value::as_str),
        Some("rust-lld"),
        "Rustdoc doctests also need the Cargo linker setting"
    );
    Ok(())
}

#[test]
fn workspace_profiles_keep_dev_and_test_build_overrides_aligned() -> Result<()> {
    let root = crate::command::test_workspace_root();
    let manifest = read_toml(&root.join("Cargo.toml"))?;
    let profile = manifest
        .get("profile")
        .ok_or("Missing [profile] in root Cargo.toml.")?;
    for name in ["dev", "test"] {
        let entry = profile
            .get(name)
            .ok_or_else(|| format!("Missing [profile.{name}] in root Cargo.toml."))?;
        let override_table = entry
            .get("build-override")
            .ok_or_else(|| format!("Missing [profile.{name}.build-override]."))?;
        assert_eq!(
            override_table
                .get("opt-level")
                .and_then(toml::Value::as_integer),
            Some(0)
        );
        assert_eq!(
            override_table
                .get("debug")
                .and_then(toml::Value::as_integer),
            Some(0)
        );
    }
    assert_eq!(
        profile["dev"].get("package"),
        profile["test"].get("package")
    );
    Ok(())
}

#[test]
fn library_package_binaries_disable_redundant_rustdoc() -> Result<()> {
    let root = crate::command::test_workspace_root();
    let canonical = root.canonicalize().map_err(|error| error.to_string())?;
    let workspace = crate::impact::workspace::read(&canonical)?;
    for (name, member) in &workspace.packages {
        let manifest = read_toml(&member.path.join("Cargo.toml"))?;
        let has_lib = manifest.get("lib").is_some() || member.path.join("src/lib.rs").is_file();
        if let Some(lib_doc) = manifest
            .get("lib")
            .and_then(|value| value.get("doc"))
            .and_then(toml::Value::as_bool)
        {
            assert!(lib_doc, "{name} [lib] must remain documented");
        }
        let bins = manifest
            .get("bin")
            .and_then(toml::Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        for bin in bins {
            let bin_name = bin
                .get("name")
                .and_then(toml::Value::as_str)
                .unwrap_or("<unnamed>");
            let doc = bin.get("doc").and_then(toml::Value::as_bool);
            if has_lib {
                assert_eq!(
                    doc,
                    Some(false),
                    "{name} binary {bin_name} duplicates [lib] rustdoc work; set doc = false"
                );
            } else {
                assert_ne!(
                    doc,
                    Some(false),
                    "bin-only package {name} binary {bin_name} must remain documented"
                );
            }
        }
    }
    Ok(())
}
