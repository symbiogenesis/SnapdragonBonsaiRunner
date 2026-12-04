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
        expected_case: Option<String>,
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

pub(super) fn test_case_output(output: &[String], exit_code: i32, case: &str) -> Result<u32> {
    let passed = test_output(output, exit_code, Some(1))?;
    let mut results = output.iter().enumerate().filter_map(|(index, line)| {
        let (name, outcome) = line
            .trim_end_matches('\r')
            .strip_prefix("test ")?
            .split_once(" ... ")?;
        Some((index, name, outcome))
    });
    let (index, name, outcome) = results.next().ok_or("Missing named test result.")?;
    let successful = outcome == "ok"
        || outcome
            .strip_prefix("ok <")
            .and_then(|elapsed| elapsed.strip_suffix('>'))
            .is_some_and(test_elapsed);
    require(
        !case.is_empty()
            && name == case
            && successful
            && results.next().is_none()
            && !output[..index]
                .iter()
                .any(|line| line.starts_with("test result:")),
        "Expected one successful result for the selected test before the summary.",
    )?;
    Ok(passed)
}

fn test_elapsed(value: &str) -> bool {
    value
        .strip_suffix('s')
        .and_then(|elapsed| elapsed.parse::<f64>().ok())
        .is_some_and(|elapsed| elapsed.is_finite() && elapsed >= 0.0)
}

fn summary_suffix(value: &str) -> bool {
    value
        .strip_prefix(" 0 measured; ")
        .and_then(|tail| tail.split_once(" filtered out; finished in "))
        .is_some_and(|(filtered, elapsed)| filtered.parse::<u32>().is_ok() && test_elapsed(elapsed))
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
        expected_case,
    } = serde_json::from_str(request).map_err(|error| error.to_string())?;
    let passed = if let Some(case) = expected_case {
        require(
            expected_passed.is_none_or(|count| count == 1),
            "A named test result requires one pass.",
        )?;
        test_case_output(&output, exit_code, &case)?
    } else {
        test_output(&output, exit_code, expected_passed)?
    };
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

        let mut named = request.clone();
        named["expectedCase"] = "module::case".into();
        let summary = named["output"][0].clone();
        assert!(run_json(&named.to_string()).is_err());
        named["output"] = json!(["test module::case ... ok <0.001s>\r", summary]);
        assert!(run_json(&named.to_string()).is_ok());
        named["expectedPassed"] = 2.into();
        assert!(run_json(&named.to_string()).is_err());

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
