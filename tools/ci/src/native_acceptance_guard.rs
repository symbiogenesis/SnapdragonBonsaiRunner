//! Shared libtest result admission for native regression and sandbox checks.

use std::ffi::OsString;

use serde::Deserialize;
use serde_json::json;

use crate::Result;

#[derive(Deserialize)]
#[serde(
    tag = "operation",
    rename_all = "kebab-case",
    rename_all_fields = "camelCase",
    deny_unknown_fields
)]
enum Request {
    TestOutput {
        output: Vec<String>,
        exit_code: i32,
        expected_passed: Option<u32>,
    },
}

fn require(condition: bool, message: &str) -> Result<()> {
    condition.then_some(()).ok_or_else(|| message.into())
}

pub(super) fn test_output(
    output: &[String],
    exit_code: i32,
    expected_passed: Option<u32>,
) -> Result<u32> {
    let summaries = output
        .iter()
        .filter(|line| line.starts_with("test result:"))
        .collect::<Vec<_>>();
    require(
        exit_code == 0 && summaries.len() == 1,
        "Test command must succeed with exactly one summary.",
    )?;
    let (passed, suffix) = summaries[0]
        .trim_end_matches('\r')
        .strip_prefix("test result: ok. ")
        .and_then(|summary| summary.split_once(" passed; 0 failed; 0 ignored;"))
        .ok_or("Test summary must report positive passes, zero failures and zero ignored tests.")?;
    let passed = passed
        .parse::<u32>()
        .ok()
        .filter(|passed| *passed > 0)
        .ok_or("Test summary must report positive passes, zero failures and zero ignored tests.")?;
    require(
        summary_suffix(suffix),
        "Test summary suffix is malformed or contains trailing output.",
    )?;
    require(
        expected_passed.is_none_or(|expected| passed == expected),
        "Exact test count differs.",
    )?;
    Ok(passed)
}

fn summary_suffix(value: &str) -> bool {
    value
        .strip_prefix(" 0 measured; ")
        .and_then(|tail| tail.split_once(" filtered out; finished in "))
        .is_some_and(|(filtered, elapsed)| {
            filtered.parse::<u32>().is_ok()
                && elapsed
                    .strip_suffix('s')
                    .and_then(|elapsed| elapsed.parse::<f64>().ok())
                    .is_some_and(|elapsed| elapsed.is_finite() && elapsed >= 0.0)
        })
}

pub(super) fn run(arguments: &[OsString]) -> Result<String> {
    const USAGE: &str = "Use native-acceptance-guard --json REQUEST.";
    let mut cursor = super::ArgCursor::new(arguments, USAGE);
    cursor.skip_command()?;
    cursor.expect_flag("--json")?;
    let request_os = cursor.next_os()?;
    cursor.finish()?;
    let request = request_os.to_str().ok_or("Guard request must be UTF-8.")?;
    require(
        request.len() <= 1024 * 1024,
        "Guard request exceeds its one-MiB bound.",
    )?;
    let Request::TestOutput {
        output,
        exit_code,
        expected_passed,
    } = serde_json::from_str(request).map_err(|error| error.to_string())?;
    let passed = test_output(&output, exit_code, expected_passed)?;
    serde_json::to_string(&json!({"SchemaVersion": 1, "Success": true, "Passed": passed}))
        .map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admits_only_complete_successful_output() -> Result<()> {
        let passed = "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 42 filtered out; finished in 0.00s";
        test_output(&[passed.into()], 0, Some(1))?;
        test_output(&["test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 42 filtered out; finished in 0.00s".into()], 0, None)?;
        let rejected = [
            (
                vec!["test result: ok. 0 passed; 0 failed; 0 ignored;"],
                0,
                Some(1),
            ),
            (
                vec!["test result: FAILED. 0 passed; 1 failed; 0 ignored;"],
                0,
                Some(1),
            ),
            (
                vec!["test result: ok. 0 passed; 0 failed; 1 ignored;"],
                0,
                Some(1),
            ),
            (
                vec!["test result: ok. 1 passed; 0 failed; 1 ignored;"],
                0,
                Some(1),
            ),
            (
                vec![
                    "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 42 filtered out; finished in 0.00s",
                ],
                0,
                Some(1),
            ),
            (vec![passed], 1, Some(1)),
            (vec![], 0, Some(1)),
            (vec![passed, passed], 0, Some(1)),
            (
                vec![
                    passed,
                    "test result: FAILED. 0 passed; 1 failed; 0 ignored;",
                ],
                0,
                Some(1),
            ),
            (
                vec!["test result: ok. 1 passed; 0 failed; 1 ignored;"],
                0,
                None,
            ),
            (
                vec![
                    "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 42 filtered out; finished in 0.00s; test result: FAILED",
                ],
                0,
                Some(1),
            ),
        ];
        for (output, code, expected) in rejected {
            let output = output.into_iter().map(String::from).collect::<Vec<_>>();
            require(
                test_output(&output, code, expected).is_err(),
                "Test-output negative fixture was admitted.",
            )?;
        }
        Ok(())
    }

    #[test]
    fn cli_admits_only_the_typed_test_output_request() -> Result<()> {
        let run_json = |request: &str| {
            run(&[
                "native-acceptance-guard".into(),
                "--json".into(),
                request.into(),
            ])
        };
        let request = json!({
            "operation": "test-output",
            "output": ["test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 42 filtered out; finished in 0.00s"],
            "exitCode": 0,
            "expectedPassed": 1
        });
        let result: serde_json::Value = serde_json::from_str(&run_json(&request.to_string())?)
            .map_err(|error| error.to_string())?;
        assert_eq!(
            result,
            json!({"SchemaVersion": 1, "Success": true, "Passed": 1})
        );

        let mut extra = request;
        extra["extra"] = true.into();
        assert!(run_json(&extra.to_string()).is_err());
        assert!(
            run(&[
                "native-acceptance-guard".into(),
                "--unknown".into(),
                "{}".into()
            ])
            .is_err()
        );
        Ok(())
    }
}
