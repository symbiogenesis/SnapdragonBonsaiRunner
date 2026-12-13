//! Native release process controls; no model, shell, network or installation.

use serde_json::json;

fn run_probe(request: &serde_json::Value) -> bonsai_tools::Result<serde_json::Value> {
    let _launch = super::CHILD_LAUNCH.write().map_err(|e| e.to_string())?;
    bonsai_tools::release_tool::run(request)
}

fn invoke(arguments: &[&str]) -> bonsai_tools::Result<serde_json::Value> {
    run_probe(
        &json!({"operation":"invoke","filePath":env!("CARGO_BIN_EXE_bonsai-release-test-probe"),"arguments":arguments}),
    )
}

#[test]
fn release_command_preserves_exact_unicode_success_and_separate_stderr() -> bonsai_tools::Result<()>
{
    let output = invoke(&["success"])?;
    assert_eq!(output["stdout"], "exact-\u{03b2}\nsecond line\n");
    assert_eq!(output["stderr"], "success diagnostic-\u{03b2}\n");
    Ok(())
}
#[test]
fn release_command_preserves_failure_exit_codes_and_explicit_empty_output() {
    let failure = invoke(&["failure"]).err().unwrap_or_default();
    assert!(failure.contains("exit code 17:"));
    assert!(failure.contains("stdout: Native diagnostic-\u{03b2}"));
    assert!(failure.contains("stderr: stderr diagnostic-\u{03b2}"));
    let empty = invoke(&["empty"]).err().unwrap_or_default();
    assert!(empty.contains("exit code 19:"));
    assert!(empty.contains("stdout: <empty>"));
    assert!(empty.contains("stderr: <empty>"));
}
#[test]
fn release_command_retains_bounded_first_and_last_failure_context() {
    let large = invoke(&["large"]).err().unwrap_or_default();
    for marker in [
        "exit code 23:",
        "stdout-head",
        "stdout-tail",
        "stderr-head",
        "stderr-tail",
        "[... output truncated ...]",
    ] {
        assert!(large.contains(marker));
    }
    assert!(large.len() < 9000);
}
#[test]
fn release_command_preserves_exact_arguments_and_isolates_child_environment()
-> bonsai_tools::Result<()> {
    let expected = [
        "path with spaces",
        "{\"quoted\":\"value\"}",
        "trailing\\",
        "semicolon;literal",
        "Unicode-\u{03b2}",
    ];
    let mut arguments = vec!["echo-args"];
    arguments.extend(expected);
    let output = invoke(&arguments)?;
    let stdout = output["stdout"]
        .as_str()
        .ok_or("Missing echo-args stdout.")?;
    let actual: Vec<String> = serde_json::from_str(stdout).map_err(|error| error.to_string())?;
    assert_eq!(actual, expected);

    let before = std::env::var_os("BONSAI_RELEASE_ENV_PROBE");
    let env_output = run_probe(&json!({
        "operation": "invoke",
        "filePath": env!("CARGO_BIN_EXE_bonsai-release-test-probe"),
        "arguments": ["env-probe"],
        "environment": { "BONSAI_RELEASE_ENV_PROBE": "child only" }
    }))?;
    assert_eq!(env_output["stdout"], "child only");
    assert_eq!(std::env::var_os("BONSAI_RELEASE_ENV_PROBE"), before);

    let rejected = invoke(&["exit-7"]).err().unwrap_or_default();
    assert!(rejected.contains("exit code 7:"));
    Ok(())
}
