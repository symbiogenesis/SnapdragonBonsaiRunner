//! Native UI test execution with libtest start and result evidence.

use std::{collections::BTreeSet, fmt::Write as _, io::Write as _};

use super::{
    Check, Execution, Instant, Path, Value, console_excerpt, describe_exit_code,
    extract_prefix_highlights, fs, is_link, json, run_command_with_deadline,
    validate_external_output_path,
};
use crate::Result;

#[cfg(target_arch = "aarch64")]
pub(super) mod crash;

const PACKAGE: &str = "bonsai-chat";

pub(super) fn owns_check(check: &Check) -> bool {
    check.phase == "test" && check.test_case.is_none() && check.packages.as_slice() == [PACKAGE]
}

impl Execution<'_> {
    pub(super) fn run_ui_tests(
        &self,
        cargo: &Path,
        check: &Check,
        log: &Path,
        record: &mut Value,
    ) -> Result<(u32, String)> {
        let deadline = self
            .allowance(self.options.timeout_seconds)
            .map(|remaining| Instant::now() + remaining);
        #[cfg(target_arch = "aarch64")]
        let capture_deadline = deadline.filter(|_| crash::hosted());
        #[cfg(target_arch = "aarch64")]
        if let Some(deadline) = capture_deadline {
            self.qualify_ui_dump(deadline, record)?;
        }
        let boundary = check
            .arguments
            .iter()
            .position(|word| word == "--")
            .ok_or("The native UI test plan omitted the libtest arguments.")?;
        let mut compile = check.arguments[..boundary].to_vec();
        compile.retain(|argument| argument != "--no-fail-fast");
        compile.extend([
            "--bin".into(),
            PACKAGE.into(),
            "--no-run".into(),
            "--message-format=json-render-diagnostics".into(),
        ]);
        #[cfg(target_arch = "aarch64")]
        if capture_deadline.is_some() {
            compile.extend(["--config".into(), debug_line_tables_config(&compile).into()]);
        }
        let mut test_arguments = check.arguments[boundary + 1..].to_vec();
        test_arguments.push("--format=json".into());

        let compile_name = format!("{}-compile", check.name);
        let compile_log = self.evidence.join(format!("{compile_name}.log"));
        let compile_spec = self.spec(
            cargo.to_path_buf(),
            compile.iter().map(Into::into).collect(),
            &compile_name,
        )?;
        record["Compile"] = json!({
            "Executable": cargo,
            "Arguments": compile,
            "ExitCode": null,
            "Log": &compile_log,
        });
        record["Log"] = Value::Null;
        let (compile_code, messages) =
            run_command_with_deadline(&compile_spec, deadline, &[], &[], false, &compile_log)?;
        record["Compile"]["ExitCode"] = compile_code.into();
        if compile_code != 0 {
            return Err(format!(
                "Native UI test compilation failed with exit status {compile_code}."
            ));
        }
        let executable =
            super::super::regressions::extract_test_executable(&messages, PACKAGE, "bin", PACKAGE)?;
        validate_external_output_path(&executable)?;
        let metadata = fs::symlink_metadata(&executable).map_err(|error| error.to_string())?;
        let canonical = fs::canonicalize(&executable).map_err(|error| error.to_string())?;
        let canonical_target = fs::canonicalize(self.target).map_err(|error| error.to_string())?;
        if !metadata.is_file()
            || metadata.len() == 0
            || is_link(&metadata)
            || !canonical.starts_with(canonical_target)
            || executable.extension().is_none_or(|value| value != "exe")
        {
            return Err("Cargo emitted a UI test executable outside its target storage.".into());
        }
        #[cfg(target_arch = "aarch64")]
        let symbols = capture_deadline
            .map(|_| crash::find_symbols(&messages, &executable, &self.options.root))
            .transpose()?;
        for path in [&compile_spec.stdout, &compile_spec.stderr, &compile_log] {
            fs::remove_file(path).map_err(|error| error.to_string())?;
        }
        record["Compile"]["Log"] = Value::Null;

        let mut spec = self.spec(
            executable.clone(),
            test_arguments.iter().map(Into::into).collect(),
            &check.name,
        )?;
        // Cargo unit tests normally run from the package manifest directory.
        spec.working_directory = self.options.root.join("src/chat-ui");
        record["Executable"] = json!(executable);
        record["Arguments"] = json!(test_arguments);
        record["Log"] = json!(log);
        #[cfg(target_arch = "aarch64")]
        if let (Some(deadline), Some(symbols)) = (capture_deadline, symbols) {
            return self.run_debugged_ui(&spec, &symbols, deadline, log, record);
        }
        run_command_with_deadline(&spec, deadline, &[], &[], false, log)
    }
}

#[derive(Default)]
struct TestEvents {
    expected: Option<u64>,
    started: BTreeSet<String>,
    in_flight: BTreeSet<String>,
    passed: u64,
    ignored: u64,
    failed: Vec<String>,
    success: Option<bool>,
    assertion_details: String,
}

impl TestEvents {
    fn complete(&self) -> usize {
        self.started.len() - self.in_flight.len()
    }

    fn observe(&mut self, event: &Value) -> Result<()> {
        let protocol = (event["type"].as_str(), event["event"].as_str());
        match protocol {
            (Some("suite"), Some("started")) if self.expected.is_none() => {
                self.expected = Some(
                    event["test_count"]
                        .as_u64()
                        .filter(|count| *count > 0)
                        .ok_or("UI libtest did not select any tests.")?,
                );
            }
            (Some("test"), Some(disposition))
                if self.expected.is_some() && self.success.is_none() =>
            {
                let name = event["name"]
                    .as_str()
                    .filter(|name| !name.is_empty() && !name.chars().any(char::is_control))
                    .ok_or("UI libtest event omitted a valid test name.")?;
                match disposition {
                    "started" if self.started.insert(name.into()) => {
                        self.in_flight.insert(name.into());
                    }
                    "timeout" if self.in_flight.contains(name) => {}
                    "ok" | "ignored" | "failed" if self.in_flight.remove(name) => match disposition
                    {
                        "ok" => self.passed += 1,
                        "ignored" => self.ignored += 1,
                        _ => {
                            self.failed.push(name.into());
                            self.retain_assertion(name, event);
                        }
                    },
                    _ => return Err("UI libtest reported an invalid test state transition.".into()),
                }
            }
            (Some("suite"), Some(result @ ("ok" | "failed")))
                if self.expected.and_then(|count| usize::try_from(count).ok())
                    == Some(self.complete())
                    && self.in_flight.is_empty()
                    && self.success.is_none()
                    && event["passed"].as_u64() == Some(self.passed)
                    && event["ignored"].as_u64() == Some(self.ignored)
                    && event["failed"]
                        .as_u64()
                        .and_then(|count| usize::try_from(count).ok())
                        == Some(self.failed.len())
                    && event["filtered_out"].as_u64() == Some(0)
                    && event["measured"].as_u64() == Some(0)
                    && (result == "ok") == self.failed.is_empty() =>
            {
                self.success = Some(result == "ok" && self.passed > 0);
            }
            (Some("test" | "suite"), _) => {
                return Err("UI libtest reported an invalid suite state transition.".into());
            }
            _ => {}
        }
        Ok(())
    }

    fn retain_assertion(&mut self, name: &str, event: &Value) {
        if self.assertion_details.len() >= super::MAX_HIGHLIGHT_BYTES {
            return;
        }
        let _ = writeln!(self.assertion_details, "---- {name} ----");
        for field in ["stdout", "message"] {
            if let Some(text) = event[field].as_str()
                && let Ok(highlights) = extract_prefix_highlights(text.as_bytes())
            {
                let _ = write!(self.assertion_details, "{}", console_excerpt(&highlights));
            }
        }
    }
}

pub(super) fn record_test_events(stdout: &str, code: u32, record: &mut Value) {
    let mut events = TestEvents::default();
    // Native fixture output can coexist with libtest lines. Only documented
    // test and suite transitions contribute to the verdict.
    for event in stdout
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
    {
        if let Err(error) = events.observe(&event) {
            record["Error"] = error.into();
            break;
        }
    }
    if !events.failed.is_empty() {
        record["FailedTests"] = json!(events.failed);
    }
    if !events.assertion_details.is_empty() {
        let _ = write!(std::io::stderr().lock(), "{}", events.assertion_details);
    }
    if code != 0 && events.success.is_none() {
        let expected = events
            .expected
            .map_or_else(|| "unknown".into(), |count| count.to_string());
        let in_flight = events
            .in_flight
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>();
        let shown = in_flight
            .iter()
            .take(super::MAX_SUMMARY_FAILURES)
            .copied()
            .collect::<Vec<_>>();
        let diagnostic = format!(
            "Native UI test process exited with {} after {}/{expected} completed tests. Tests started without a result (showing {} of {}): {}.",
            describe_exit_code(code),
            events.complete(),
            shown.len(),
            in_flight.len(),
            shown.join(", ")
        );
        let _ = writeln!(
            std::io::stderr().lock(),
            "  | [crash diagnostic] {diagnostic}"
        );
        record["CrashDiagnostic"] = diagnostic.into();
        record["UnfinishedTests"] = json!(in_flight);
    }
    if code == 0 {
        if events.success == Some(true) && record["Error"].is_null() {
            record["Passed"] = true.into();
        } else if record["Error"].is_null() {
            record["Error"] =
                "UI test process exited without a complete passing suite result.".into();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn receipt() -> Value {
        json!({"Passed": false, "Error": null})
    }

    #[test]
    fn ui_test_capture_identifies_concurrent_unfinished_cases_on_native_fault() {
        let stdout = concat!(
            "{\"type\":\"suite\",\"event\":\"started\",\"test_count\":4}\n",
            "{\"type\":\"test\",\"event\":\"started\",\"name\":\"ui::first\"}\n",
            "{\"type\":\"test\",\"event\":\"started\",\"name\":\"ui::second\"}\n",
            "{\"type\":\"test\",\"event\":\"ok\",\"name\":\"ui::first\"}\n",
            "{\"type\":\"test\",\"event\":\"started\",\"name\":\"ui::third\"}\n",
        );
        let mut record = receipt();
        record_test_events(stdout, 0xC000_0005, &mut record);
        assert_eq!(record["Passed"], false);
        assert_eq!(
            record["UnfinishedTests"],
            json!(["ui::second", "ui::third"])
        );
        assert!(record["CrashDiagnostic"].as_str().is_some_and(|detail| {
            detail.contains("STATUS_ACCESS_VIOLATION") && detail.contains("1/4")
        }));
    }

    #[test]
    fn ui_test_capture_requires_a_complete_suite_result() {
        let before_summary = concat!(
            "{\"type\":\"suite\",\"event\":\"started\",\"test_count\":2}\n",
            "{\"type\":\"test\",\"event\":\"started\",\"name\":\"ui::first\"}\n",
            "{\"type\":\"test\",\"event\":\"ok\",\"name\":\"ui::first\"}\n",
            "{\"type\":\"test\",\"event\":\"started\",\"name\":\"ui::probe\"}\n",
            "{\"type\":\"test\",\"event\":\"ignored\",\"name\":\"ui::probe\"}\n",
        );
        let mut record = receipt();
        record_test_events(before_summary, 0, &mut record);
        assert_eq!(record["Passed"], false);
        assert!(record["Error"].is_string());

        let stdout = format!(
            "{before_summary}{}\n",
            r#"{"type":"suite","event":"ok","passed":1,"failed":0,"ignored":1,"measured":0,"filtered_out":0}"#
        );
        let mut record = receipt();
        record_test_events(&stdout, 0, &mut record);
        assert_eq!(record["Passed"], true);
    }

    #[test]
    fn ui_debug_line_tables_config_tracks_release_flag() {
        assert_eq!(
            debug_line_tables_config(&["test".into(), "--locked".into()]),
            r#"profile.test.package.bonsai-chat.debug="line-tables-only""#
        );
        assert_eq!(
            debug_line_tables_config(&["test".into(), "--locked".into(), "--release".into()]),
            r#"profile.release.package.bonsai-chat.debug="line-tables-only""#
        );
    }
}

#[cfg(any(target_arch = "aarch64", test))]
fn debug_line_tables_config(compile_arguments: &[String]) -> &'static str {
    if compile_arguments
        .iter()
        .any(|argument| argument == "--release")
    {
        r#"profile.release.package.bonsai-chat.debug="line-tables-only""#
    } else {
        r#"profile.test.package.bonsai-chat.debug="line-tables-only""#
    }
}
