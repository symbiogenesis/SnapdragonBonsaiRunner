//! Typed shared regression selection with complete admission before execution.
use crate::Result;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeSet, ffi::OsString, path::PathBuf};

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Request {
    root: PathBuf,
    target_directory: PathBuf,
    package: String,
    toolchain: String,
    target_kind: String,
    target_name: String,
    selections: Vec<Selection>,
    #[serde(default)]
    plan_only: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Selection {
    name: String,
    exact: bool,
    #[serde(rename = "expected-passed")]
    #[serde(deserialize_with = "count")]
    expected_passed: Option<u32>,
}
fn count<'de, D: serde::Deserializer<'de>>(
    decoder: D,
) -> std::result::Result<Option<u32>, D::Error> {
    Option::<u32>::deserialize(decoder)
}
#[derive(Serialize)]
struct Control {
    name: String,
    arguments: Vec<String>,
    expected_passed: Option<u32>,
}

impl Control {
    fn exact(&self) -> bool {
        self.arguments.last().is_some_and(|arg| arg == "--exact")
    }

    fn admit_output(&self, code: u32, output: &str) -> Result<u32> {
        use super::super::native_acceptance_guard as guard;

        let lines = output.lines().map(str::to_owned).collect::<Vec<_>>();
        let code = i32::try_from(code)
            .map_err(|_| "Regression exit status exceeds signed command range.")?;
        if self.exact() {
            guard::test_case_output(&lines, code, &self.name)
        } else {
            guard::test_output(&lines, code, self.expected_passed)
        }
    }
}

fn name(value: &str, colon: bool) -> bool {
    value.len() <= 1024
        && value
            .bytes()
            .next()
            .is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || (colon && b == b':'))
}

fn cargo_test_arguments(request: &Request) -> Result<Vec<String>> {
    let manifest = request.root.join("Cargo.toml");
    let mut arguments = vec![
        format!("+{}", request.toolchain),
        "test".into(),
        "--locked".into(),
        "--release".into(),
        "--manifest-path".into(),
        manifest
            .to_str()
            .ok_or("Regression source paths must be Unicode.")?
            .into(),
        "--package".into(),
        request.package.clone(),
    ];
    #[cfg(windows)]
    arguments.extend(super::native_target_arguments(&request.root));
    arguments.push(format!("--{}", request.target_kind));
    if request.target_kind != "lib" {
        arguments.push(request.target_name.clone());
    }
    Ok(arguments)
}

fn compile_arguments(request: &Request) -> Result<Vec<String>> {
    let mut arguments = cargo_test_arguments(request)?;
    arguments.extend([
        "--no-run".into(),
        "--message-format=json-render-diagnostics".into(),
    ]);
    Ok(arguments)
}

fn plan(request: &Request) -> Result<Vec<Control>> {
    if !request.root.is_absolute()
        || !request.target_directory.is_absolute()
        || request.target_directory.to_string_lossy().contains('%')
        || crate::impact::workspace::paths_overlap(&request.root, &request.target_directory)
    {
        return Err("Regression build outputs must be external and not overlap source.".into());
    }
    let package = request
        .package
        .strip_prefix("bonsai-")
        .ok_or("An explicit Bonsai package is required.")?;
    if package.is_empty()
        || !package
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
    {
        return Err("Invalid regression package.".into());
    }
    let channel = if cfg!(windows) {
        request
            .toolchain
            .strip_suffix("-aarch64-pc-windows-msvc")
            .filter(|value| value.starts_with("nightly-"))
            .ok_or("An explicit native compiler is required.")?
    } else {
        let stripped = request
            .toolchain
            .strip_suffix("-aarch64-unknown-linux-gnu")
            .unwrap_or(request.toolchain.as_str());
        if !stripped.starts_with("nightly-") {
            return Err("An explicit nightly compiler is required.".into());
        }
        stripped
    };
    if !crate::impact::workspace::is_dated_nightly_channel(channel) {
        return Err("Invalid native compiler pin.".into());
    }
    match request.target_kind.as_str() {
        "lib" if request.target_name.is_empty() => {}
        "bin" | "test"
            if name(&request.target_name.replace('-', "_"), false)
                && request
                    .target_name
                    .bytes()
                    .next()
                    .is_some_and(|b| b.is_ascii_lowercase())
                && request.target_name.bytes().all(|b| {
                    b.is_ascii_lowercase() || b.is_ascii_digit() || b"_-".contains(&b)
                }) => {}
        _ => return Err("Invalid Cargo regression target selection.".into()),
    }
    if !(1..=128).contains(&request.selections.len()) {
        return Err("Select one to 128 explicit regression controls.".into());
    }
    let cargo_arguments = cargo_test_arguments(request)?;
    let mut seen = BTreeSet::new();
    let mut controls = Vec::new();
    for selection in &request.selections {
        if !name(&selection.name, true)
            || !seen.insert(&selection.name)
            || selection.expected_passed == Some(0)
            || (selection.exact && selection.expected_passed != Some(1))
        {
            return Err("Malformed or duplicate regression selection.".into());
        }
        let mut arguments = cargo_arguments.clone();
        arguments.push(selection.name.clone());
        if selection.exact {
            arguments.extend(["--".into(), "--exact".into()]);
        }
        controls.push(Control {
            name: selection.name.clone(),
            arguments,
            expected_passed: selection.expected_passed,
        });
    }
    Ok(controls)
}

pub(super) fn extract_test_executable(
    stdout: &str,
    package: &str,
    target_kind: &str,
    target_name: &str,
) -> Result<PathBuf> {
    let expected_name = if target_kind == "lib" {
        package.replace('-', "_")
    } else {
        target_name.to_owned()
    };
    let pkg_hash = format!("#{package}@");
    let pkg_hash_suffix = format!("#{package}");
    let pkg_prefix = format!("{package} ");
    let mut selected = None;
    for line in stdout.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let Ok(value) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        if value["reason"].as_str() != Some("compiler-artifact")
            || value["profile"]["test"].as_bool() != Some(true)
        {
            continue;
        }
        let pkg_id = value["package_id"].as_str().unwrap_or_default();
        let pkg_matches = pkg_id.contains(&pkg_hash)
            || pkg_id.ends_with(&pkg_hash_suffix)
            || pkg_id.starts_with(&pkg_prefix);
        if !pkg_matches || value["target"]["name"].as_str() != Some(expected_name.as_str()) {
            continue;
        }
        let kind_matches = value["target"]["kind"].as_array().is_some_and(|kinds| {
            kinds.iter().any(|kind| match kind.as_str() {
                Some(kind) if target_kind == "lib" => {
                    matches!(kind, "lib" | "rlib" | "cdylib" | "staticlib" | "proc-macro")
                }
                Some(kind) => kind == target_kind,
                None => false,
            })
        });
        if !kind_matches {
            continue;
        }
        if let Some(executable) = value["executable"].as_str().filter(|path| !path.is_empty())
            && selected.replace(PathBuf::from(executable)).is_some()
        {
            return Err(format!(
                "Ambiguous compiler artifacts for {package} ({target_kind} {expected_name})."
            ));
        }
    }
    selected.ok_or_else(|| {
        format!("Missing compiled test executable for {package} ({target_kind} {expected_name}).")
    })
}

#[cfg(windows)]
fn compile_test_binary(
    cargo: &std::path::Path,
    request: &Request,
    scratch: &std::path::Path,
    environment: &std::collections::BTreeMap<String, String>,
    allowance: Option<std::time::Duration>,
) -> Result<PathBuf> {
    use bonsai_windows_process::ToolProcessSpec;
    use std::fs;

    let stdout = scratch.join("compile.stdout");
    let stderr = scratch.join("compile.stderr");
    let log = scratch.join("compile.log");
    let spec = ToolProcessSpec {
        executable: cargo.to_path_buf(),
        arguments: compile_arguments(request)?
            .into_iter()
            .map(Into::into)
            .collect(),
        working_directory: scratch.to_path_buf(),
        stdout: stdout.clone(),
        stderr: stderr.clone(),
        environment: environment.clone(),
    };
    let (code, _) = super::execute::run_command(&spec, allowance, &log)?;
    if code != 0 {
        super::execute::write_failure_logs(&mut std::io::stderr().lock(), &spec);
        for path in [&stdout, &stderr] {
            fs::remove_file(path).map_err(|e| e.to_string())?;
        }
        if fs::metadata(&log).map_err(|e| e.to_string())?.len() == 0 {
            fs::write(
                &log,
                "Regression compilation failed with empty output log.\n",
            )
            .map_err(|e| e.to_string())?;
        }
        return Err(format!(
            "Regression compilation failed with exit status {code}. Evidence: {}",
            log.display()
        ));
    }
    let output = raw_stdout(&stdout)?;
    for path in [&stdout, &stderr, &log] {
        fs::remove_file(path).map_err(|e| e.to_string())?;
    }
    extract_test_executable(
        &output,
        &request.package,
        &request.target_kind,
        &request.target_name,
    )
}

fn selected(
    controls: &[Control],
    mut execute: impl FnMut(&Control) -> Result<(u32, String)>,
) -> Result<String> {
    let mut counts = Vec::new();
    for control in controls {
        let (code, output) = execute(control)?;
        let count = control.admit_output(code, &output)?;
        counts.push(serde_json::json!({"name":control.name,"passed":count}));
    }
    serde_json::to_string(&serde_json::json!({"Passed":true,"Controls":counts}))
        .map_err(|e| e.to_string())
}

#[cfg(windows)]
fn execute(request: &Request, controls: &[Control]) -> Result<String> {
    use bonsai_windows_process::ToolProcessSpec;
    use std::{
        fs,
        time::{Duration, SystemTime, UNIX_EPOCH},
    };
    super::execute::validate_external_output_path(&request.target_directory)?;
    if std::env::consts::ARCH != "aarch64" || !request.root.join("Cargo.toml").is_file() {
        return Err(
            "Native regression execution requires Windows ARM64 and a source workspace.".into(),
        );
    }
    let mut environment = super::cargo_target_environment(&request.target_directory)?;
    environment.extend([
        ("CARGO_UNSTABLE_CHECKSUM_FRESHNESS".into(), "true".into()),
        ("CARGO_BUILD_FINGERPRINT".into(), "content".into()),
    ]);
    let cargo = std::env::split_paths(&std::env::var_os("PATH").ok_or("PATH unavailable.")?)
        .filter(|path| path.is_absolute())
        .map(|path| path.join("cargo.exe"))
        .find(|path| path.is_file())
        .ok_or("Cargo executable missing.")?;
    let serial = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_nanos();
    let scratch = std::env::temp_dir().join(format!(
        "bonsai-regressions-{}-{serial}",
        std::process::id()
    ));
    fs::create_dir(&scratch).map_err(|e| e.to_string())?;
    let mut index = 0;
    let allowance = if super::github_release_context(|name| std::env::var(name).unwrap_or_default())
    {
        None
    } else {
        Some(Duration::from_mins(15))
    };
    let result = (|| -> Result<String> {
        let test_binary = compile_test_binary(&cargo, request, &scratch, &environment, allowance)?;
        selected(controls, |control| {
            index += 1;
            let stdout = scratch.join(format!("{index}.stdout"));
            let stderr = scratch.join(format!("{index}.stderr"));
            let log = scratch.join(format!("{index}.log"));
            let mut arguments = vec![OsString::from(&control.name)];
            if control.exact() {
                arguments.push(OsString::from("--exact"));
            }
            let spec = ToolProcessSpec {
                executable: test_binary.clone(),
                arguments,
                working_directory: scratch.clone(),
                stdout: stdout.clone(),
                stderr: stderr.clone(),
                environment: environment.clone(),
            };
            let result = super::execute::run_command(&spec, allowance, &log)?;
            let result = (result.0, raw_stdout(&stdout)?);
            let disposition = control.admit_output(result.0, &result.1);
            if disposition.is_err() && result.0 == 0 {
                super::execute::write_failure_logs(&mut std::io::stderr().lock(), &spec);
            }
            // One combined diagnostic is sufficient after a completed failure;
            // passing controls retain no successful build chatter or empty captures.
            for path in [&stdout, &stderr] {
                fs::remove_file(path).map_err(|e| e.to_string())?;
            }
            if disposition.is_ok() {
                fs::remove_file(&log).map_err(|e| e.to_string())?;
            } else if fs::metadata(&log).map_err(|e| e.to_string())?.len() == 0 {
                fs::write(
                    &log,
                    "Regression produced no typed test result; empty output is not success.\n",
                )
                .map_err(|e| e.to_string())?;
            }
            disposition.map_err(|error| format!("{error} Evidence: {}", log.display()))?;
            Ok(result)
        })
    })();
    if fs::read_dir(&scratch)
        .map_err(|e| e.to_string())?
        .next()
        .is_none()
    {
        fs::remove_dir(&scratch).map_err(|e| e.to_string())?;
    }
    result
}

#[cfg(windows)]
fn raw_stdout(path: &std::path::Path) -> Result<String> {
    String::from_utf8(super::execute::read_log(path)?).map_err(|error| error.to_string())
}

#[cfg(not(windows))]
fn execute(request: &Request, controls: &[Control]) -> Result<String> {
    use std::process::Command;

    if !request.root.join("Cargo.toml").is_file() {
        return Err("Regression execution requires a Cargo workspace root.".into());
    }
    let compiled = Command::new("cargo")
        .envs(super::cargo_target_environment(&request.target_directory)?)
        .args(compile_arguments(request)?)
        .output()
        .map_err(|error| format!("Cannot run cargo regression build: {error}"))?;
    if !compiled.status.success() {
        let stderr = String::from_utf8_lossy(&compiled.stderr);
        return Err(format!("Regression compilation failed: {stderr}"));
    }
    let stdout = String::from_utf8(compiled.stdout).map_err(|e| e.to_string())?;
    let test_binary = extract_test_executable(
        &stdout,
        &request.package,
        &request.target_kind,
        &request.target_name,
    )?;
    if !test_binary.is_file() {
        return Err(format!(
            "Compiled test binary is missing: {}",
            test_binary.display()
        ));
    }
    selected(controls, |control| {
        let exact = control.exact();
        if exact {
            let listed = Command::new(&test_binary)
                .args([&control.name, "--exact", "--list"])
                .output()
                .map_err(|error| {
                    format!("Cannot list regression case {}: {error}", control.name)
                })?;
            if !listed.status.success() {
                return Err(format!("Failed listing regression case {}.", control.name));
            }
            let list_text = String::from_utf8(listed.stdout).map_err(|e| e.to_string())?;
            let expected_line = format!("{}: test", control.name);
            if !list_text
                .lines()
                .map(|line| line.strip_suffix('\r').unwrap_or(line))
                .any(|line| line == expected_line)
            {
                return Err(format!(
                    "Required focused regression is missing: {}",
                    control.name
                ));
            }
        }
        let mut run_args = vec![control.name.as_str()];
        if exact {
            run_args.push("--exact");
        }
        let output = Command::new(&test_binary)
            .args(&run_args)
            .output()
            .map_err(|error| format!("Cannot execute regression case {}: {error}", control.name))?;
        let code = u32::try_from(
            output
                .status
                .code()
                .ok_or("Regression process terminated by signal.")?,
        )
        .map_err(|_| "Regression exited with invalid status code.")?;
        let out_text = String::from_utf8(output.stdout).map_err(|e| e.to_string())?;
        Ok((code, out_text))
    })
}

pub(super) fn run(arguments: &[OsString]) -> Result<String> {
    const USAGE: &str = "Use native-regressions --request - or --json OBJECT.";
    let mut cursor = crate::command::ArgCursor::new(arguments, USAGE);
    cursor.skip_command()?;
    let raw = match cursor.next_str()? {
        "--request" => {
            cursor.expect_flag("-")?;
            crate::impact::workspace::read_bounded_stream(
                std::io::stdin(),
                1_048_576,
                "Regression request exceeds byte bound.",
            )?
        }
        "--json" => {
            let bytes = cursor
                .next_os()?
                .to_str()
                .ok_or("Regression request must be Unicode.")?
                .as_bytes()
                .to_vec();
            if bytes.len() > 1_048_576 {
                return Err("Regression request exceeds byte bound.".into());
            }
            bytes
        }
        _ => return Err(USAGE.into()),
    };
    cursor.finish()?;
    let request: Request = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
    let controls = plan(&request)?;
    if request.plan_only {
        return serde_json::to_string(&controls).map_err(|e| e.to_string());
    }
    execute(&request, &controls)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    const FIXTURE_TOOLCHAIN: &str = "nightly-2026-11-29-aarch64-pc-windows-msvc";
    #[cfg(not(windows))]
    const FIXTURE_TOOLCHAIN: &str = "nightly-2026-11-29";

    #[cfg(windows)]
    #[test]
    fn captured_stdout_preserves_whitespace_before_result_admission() -> Result<()> {
        use std::{fs, io::Write as _};
        let scratch = crate::impact::workspace::ScratchDir::new("bonsai-regression-output")?;
        let path = scratch.join("output.txt");
        let raw = "  test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n";
        fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .and_then(|mut file| file.write_all(raw.as_bytes()))
            .map_err(|e| e.to_string())?;
        let output = raw_stdout(&path)?;
        assert_eq!(output, raw);
        assert!(selected(&plan(&fixture())?, |_| Ok((0, output.clone()))).is_err());
        Ok(())
    }
    fn fixture() -> Request {
        Request {
            root: std::env::temp_dir().join("source"),
            target_directory: std::env::temp_dir().join("compiler"),
            package: "bonsai-tools".into(),
            toolchain: FIXTURE_TOOLCHAIN.into(),
            target_kind: "lib".into(),
            target_name: String::new(),
            selections: vec![
                Selection {
                    name: "module::exact_case".into(),
                    exact: true,
                    expected_passed: Some(1),
                },
                Selection {
                    name: "owner_shutdown_".into(),
                    exact: false,
                    expected_passed: None,
                },
            ],
            plan_only: true,
        }
    }
    #[test]
    fn exact_grouped_arguments_and_typed_counts() -> Result<()> {
        let plan = plan(&fixture())?;
        assert_eq!(
            &plan[0].arguments[..4],
            [
                format!("+{FIXTURE_TOOLCHAIN}"),
                "test".into(),
                "--locked".into(),
                "--release".into()
            ]
        );
        assert_eq!(
            &plan[0].arguments[plan[0].arguments.len() - 4..],
            ["--lib", "module::exact_case", "--", "--exact"]
        );
        assert_eq!(plan[1].expected_passed, None);
        assert_eq!(
            &plan[1].arguments[plan[1].arguments.len() - 2..],
            ["--lib", "owner_shutdown_"]
        );
        Ok(())
    }
    #[test]
    fn binary_target_without_ignored_tests() -> Result<()> {
        let mut request = fixture();
        request.target_kind = "bin".into();
        request.target_name = "bonsai-chat".into();
        let controls = plan(&request)?;
        assert!(controls[0].arguments.iter().any(|arg| arg == "--bin"));
        assert!(!controls[0].arguments.iter().any(|arg| arg == "--ignored"));
        Ok(())
    }
    #[test]
    fn compilation_and_plan_share_the_checkout_target_policy() -> Result<()> {
        let request = fixture();
        let compile = compile_arguments(&request)?;
        let (options, suffix) = compile.split_at(compile.len() - 2);
        assert_eq!(
            suffix,
            ["--no-run", "--message-format=json-render-diagnostics"]
        );
        for control in plan(&request)? {
            assert!(control.arguments.starts_with(options));
        }

        let config = options
            .array_windows::<2>()
            .find(|pair| pair[0] == "--config")
            .map(|pair| pair[1].as_str());
        let target = options
            .array_windows::<2>()
            .find(|pair| pair[0] == "--target")
            .map(|pair| pair[1].as_str());
        let checkout_config = request.root.join(".cargo/config.toml");
        let checkout_config = checkout_config
            .to_str()
            .ok_or("Fixture source must be Unicode.")?;
        assert_eq!(config, cfg!(windows).then_some(checkout_config));
        assert_eq!(target, cfg!(windows).then_some("aarch64-pc-windows-msvc"));
        Ok(())
    }
    #[test]
    fn complete_selection_validated_before_execution() {
        for bad in ["--ignored", "a b", ""] {
            let mut request = fixture();
            request.selections[1].name = bad.into();
            assert!(plan(&request).is_err());
        }
        let mut request = fixture();
        request.selections[1].name = request.selections[0].name.clone();
        assert!(plan(&request).is_err());
        let mut request = fixture();
        request.selections[0].expected_passed = None;
        assert!(plan(&request).is_err());
    }
    #[test]
    fn toolchain_pin_matches_regression_host() -> Result<()> {
        let mut request = fixture();
        let linux = "nightly-2026-11-29-aarch64-unknown-linux-gnu";
        let windows = "nightly-2026-11-29-aarch64-pc-windows-msvc";
        let (native, foreign) = if cfg!(windows) {
            (windows, linux)
        } else {
            (linux, windows)
        };
        request.toolchain = native.into();
        plan(&request)?;
        for invalid in [foreign, "nightly", "stable"] {
            request.toolchain = invalid.into();
            assert!(plan(&request).is_err(), "admitted {invalid}");
        }
        Ok(())
    }
    #[test]
    fn cargo_failure_reaches_guard_and_stops() -> Result<()> {
        let controls = plan(&fixture())?;
        let mut calls = 0;
        assert!(selected(&controls,|_| {calls+=1;Ok((9,"test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s".into()))}).is_err());
        assert_eq!(calls, 1);
        Ok(())
    }
    #[test]
    fn guard_failure_stops_action() -> Result<()> {
        let controls = plan(&fixture())?;
        let mut calls = 0;
        assert!(selected(&controls,|_| {calls+=1;Ok((0,"test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s".into()))}).is_err());
        assert_eq!(calls, 1);
        Ok(())
    }

    #[test]
    fn selected_exact_case_verdict_uses_the_printed_case_name() -> Result<()> {
        let controls = plan(&fixture())?;
        let summary = "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s";
        for actual in ["module::other_case", "module::exact_case_suffix"] {
            assert!(
                selected(&controls[..1], |_| {
                    Ok((0, format!("test {actual} ... ok\n{summary}\n")))
                })
                .is_err()
            );
        }
        let proof = selected(&controls[..1], |_| {
            Ok((0, format!("test module::exact_case ... ok\n{summary}\n")))
        })?;
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&proof).map_err(|e| e.to_string())?,
            serde_json::json!({"Controls":[{"name":"module::exact_case","passed":1}],"Passed":true})
        );
        assert_eq!(controls[1].admit_output(0, summary)?, 1);
        Ok(())
    }
    #[test]
    fn extract_test_executable_selects_matching_target_and_rejects_missing_or_ambiguous()
    -> Result<()> {
        let artifacts = [
            serde_json::json!({
                "reason": "compiler-artifact",
                "package_id": "path+file:///repo/tools/bonsai#bonsai-tools@0.3.7",
                "target": { "kind": ["lib"], "name": "bonsai_tools" },
                "profile": { "test": true },
                "executable": "C:/target/release/deps/bonsai_tools-lib.exe"
            }),
            serde_json::json!({
                "reason": "compiler-artifact",
                "package_id": "path+file:///repo/tools/bonsai#bonsai-tools@0.3.7",
                "target": { "kind": ["lib"], "name": "bonsai_tools" },
                "profile": { "test": false },
                "executable": "C:/target/release/deps/ignored-nontest.exe"
            }),
            serde_json::json!({
                "reason": "compiler-artifact",
                "package_id": "path+file:///repo/src/chat-ui#bonsai-chat@0.3.7",
                "target": { "kind": ["bin"], "name": "bonsai-chat" },
                "profile": { "test": true },
                "executable": "C:/target/release/deps/bonsai_chat-bin.exe"
            }),
            serde_json::json!({
                "reason": "compiler-artifact",
                "package_id": "path+file:///repo/tools/ci#bonsai-ci@0.3.7",
                "target": { "kind": ["test"], "name": "routing" },
                "profile": { "test": true },
                "executable": "C:/target/release/deps/routing-test.exe"
            }),
        ]
        .into_iter()
        .map(|entry| entry.to_string())
        .collect::<Vec<_>>()
        .join("\n");

        assert_eq!(
            extract_test_executable(&artifacts, "bonsai-tools", "lib", "")?,
            PathBuf::from("C:/target/release/deps/bonsai_tools-lib.exe")
        );
        assert_eq!(
            extract_test_executable(&artifacts, "bonsai-chat", "bin", "bonsai-chat")?,
            PathBuf::from("C:/target/release/deps/bonsai_chat-bin.exe")
        );
        assert_eq!(
            extract_test_executable(&artifacts, "bonsai-ci", "test", "routing")?,
            PathBuf::from("C:/target/release/deps/routing-test.exe")
        );
        assert!(extract_test_executable(&artifacts, "bonsai-ci", "lib", "").is_err());

        let ambiguous = format!(
            "{artifacts}\n{}",
            serde_json::json!({
                "reason": "compiler-artifact",
                "package_id": "path+file:///repo/tools/bonsai#bonsai-tools@0.3.7",
                "target": { "kind": ["lib"], "name": "bonsai_tools" },
                "profile": { "test": true },
                "executable": "C:/target/release/deps/bonsai_tools-other.exe"
            })
        );
        assert!(extract_test_executable(&ambiguous, "bonsai-tools", "lib", "").is_err());

        let repeated = format!("{artifacts}\n{artifacts}");
        assert!(extract_test_executable(&repeated, "bonsai-tools", "lib", "").is_err());
        Ok(())
    }
}
