//! Fail-closed aggregation of the selected GitHub Actions jobs.

use std::collections::BTreeMap;
use std::fmt::{self, Write as _};
use std::marker::PhantomData;

use serde::de::{self, MapAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::Value;
use serde_json::value::RawValue;

struct UniqueMap<T>(BTreeMap<String, T>);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for UniqueMap<T> {
    fn deserialize<D: Deserializer<'de>>(input: D) -> Result<Self, D::Error> {
        struct MapVisitor<T>(PhantomData<T>);

        impl<'de, T: Deserialize<'de>> Visitor<'de> for MapVisitor<T> {
            type Value = UniqueMap<T>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("an object with unique keys")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut entries: A) -> Result<Self::Value, A::Error> {
                let mut map = BTreeMap::new();
                while let Some((key, value)) = entries.next_entry()? {
                    if map.insert(key, value).is_some() {
                        return Err(de::Error::custom("duplicate CI evidence field"));
                    }
                }
                Ok(UniqueMap(map))
            }
        }

        input.deserialize_map(MapVisitor(PhantomData))
    }
}

type Object<'a> = UniqueMap<&'a RawValue>;

impl<'a> Object<'a> {
    fn field(&self, key: &str) -> Option<&'a str> {
        self.0.get(key).map(|value| value.get())
    }
}

fn job_evidence<'a>(needs: Option<&Object<'a>>, name: &str) -> Result<Object<'a>, &'static str> {
    let raw = needs.and_then(|needs| needs.field(name)).ok_or("missing")?;
    serde_json::from_str(raw).map_err(|_| "invalid")
}

fn result_label(evidence: &Result<Object<'_>, &'static str>) -> &'static str {
    let job = match evidence {
        Ok(job) => job,
        Err(status) => return status,
    };
    let result = job
        .field("result")
        .and_then(|raw| serde_json::from_str::<String>(raw).ok());
    match result.as_deref() {
        Some("success") => "success",
        Some("failure") => "failure",
        Some("cancelled") => "cancelled",
        Some("skipped") => "skipped",
        _ => "invalid",
    }
}

fn selected_groups(planner: &Object<'_>) -> Result<UniqueMap<bool>, &'static str> {
    let raw_outputs = planner.field("outputs").ok_or("missing plan")?;
    let outputs: Object<'_> = serde_json::from_str(raw_outputs).map_err(|_| "invalid plan")?;
    let raw_plan = outputs.field("plan").ok_or("missing plan")?;
    let plan: String = serde_json::from_str(raw_plan).map_err(|_| "invalid plan")?;
    let plan: Object<'_> = serde_json::from_str(&plan).map_err(|_| "invalid plan")?;
    let groups = plan.field("groups").ok_or("invalid plan")?;
    serde_json::from_str(groups).map_err(|_| "invalid plan")
}

/// Per-job decisions and aggregate failures from the same gate evaluation.
pub struct Report {
    /// Causes that block the gate, including missing or invalid evidence.
    pub failures: Vec<String>,
    /// Markdown step summary with the reported decision for every expected job.
    pub summary: String,
}

/// Compare the raw Actions needs context with the configured job inventory.
#[must_use]
pub fn evaluate(workflow: &str, raw_needs: Option<&str>, jobs: &Value) -> Report {
    let mut failures = Vec::new();
    let mut summary = format!("### CI Gate (`{workflow}`)\n\n");
    let needs = raw_needs.and_then(|raw| serde_json::from_str::<Object<'_>>(raw).ok());
    if needs.is_none() {
        let status = if raw_needs.is_some() {
            "invalid"
        } else {
            "missing"
        };
        let message = format!("CI needs evidence is {status}.");
        let _ = writeln!(summary, "{message}\n");
        failures.push(message);
    }
    let Some(jobs) = jobs.as_object() else {
        let message = "CI job policy is invalid.";
        let _ = writeln!(summary, "{message}");
        failures.push(message.into());
        return Report { failures, summary };
    };
    if let Some(needs) = &needs {
        let unexpected = needs
            .0
            .keys()
            .filter(|job| job.as_str() != "changes" && !jobs.contains_key(*job))
            .collect::<Vec<_>>();
        if !unexpected.is_empty() {
            let _ = writeln!(
                summary,
                "CI needs evidence contains {} unexpected job record(s).\n",
                unexpected.len()
            );
            failures.push(format!("Unexpected CI job records: {unexpected:?}."));
        }
    }
    let planner = job_evidence(needs.as_ref(), "changes");
    let planner_result = result_label(&planner);
    let groups = match planner.as_ref() {
        Ok(planner) if planner_result == "success" => selected_groups(planner),
        _ => Err(planner_result),
    };
    let (plan_status, planner_verdict) = match &groups {
        Ok(_) => ("success", "PASS"),
        Err(status) => {
            failures.push(format!(
                "CI impact selection did not succeed (changes.result={status})."
            ));
            (*status, "FAIL")
        }
    };
    summary.push_str("| Job | Group | Selected | Result | Verdict |\n");
    summary.push_str("| --- | --- | --- | --- | --- |\n");
    let _ = writeln!(
        summary,
        "| `changes` | `(planner)` | `true` | `{plan_status}` | `{planner_verdict}` |"
    );
    for (job, selection) in jobs {
        let (group, selected) = match selection {
            Value::Bool(true) => ("(always)", Some(true)),
            Value::String(group) => (
                group.as_str(),
                groups
                    .as_ref()
                    .ok()
                    .and_then(|groups| groups.0.get(group))
                    .copied(),
            ),
            _ => ("invalid", None),
        };
        let selected_label = match selected {
            Some(true) => "true",
            Some(false) => "false",
            None => "unknown",
        };
        let evidence = job_evidence(needs.as_ref(), job);
        let result = result_label(&evidence);
        let verdict = match (selected, result) {
            (Some(_), "success") => "PASS",
            (Some(false), "skipped") => "SKIP",
            _ => {
                failures.push(format!(
                    "{job} (group={group}): selected={selected_label}, result={result}"
                ));
                "FAIL"
            }
        };
        let _ = writeln!(
            summary,
            "| `{job}` | `{group}` | `{selected_label}` | `{result}` | `{verdict}` |"
        );
    }
    Report { failures, summary }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::evaluate;

    #[test]
    fn gate_summary_renders_selected_skipped_and_failed_verdicts() {
        let needs = json!({
            "changes": {
                "result": "success",
                "outputs": {
                    "plan": json!({"groups": {"core": true, "tts": false}}).to_string()
                }
            },
            "broker": {"result": "failure"},
            "speech-tts": {"result": "skipped"}
        });
        let jobs = json!({"broker": "core", "speech-tts": "tts"});
        let report = evaluate("foundation", Some(&needs.to_string()), &jobs);
        assert!(
            report
                .summary
                .contains("| `changes` | `(planner)` | `true` | `success` | `PASS` |")
        );
        assert!(
            report
                .summary
                .contains("| `broker` | `core` | `true` | `failure` | `FAIL` |")
        );
        assert!(
            report
                .summary
                .contains("| `speech-tts` | `tts` | `false` | `skipped` | `SKIP` |")
        );
        assert_eq!(
            report.failures,
            ["broker (group=core): selected=true, result=failure"]
        );
    }

    #[test]
    fn gate_requires_orchestration_even_with_no_selected_lanes() {
        let mut needs = json!({
            "changes": {
                "result": "success",
                "outputs": {"plan": json!({"groups": {"core": false}}).to_string()}
            },
            "broker": {"result": "skipped"},
            "orchestration": {"result": "success"}
        });
        let jobs = json!({"broker": "core", "orchestration": true});
        let report = evaluate("foundation", Some(&needs.to_string()), &jobs);
        assert!(report.failures.is_empty());
        assert!(
            report
                .summary
                .contains("| `orchestration` | `(always)` | `true` | `success` | `PASS` |")
        );
        for result in ["failure", "cancelled", "skipped"] {
            needs["orchestration"]["result"] = json!(result);
            let report = evaluate("foundation", Some(&needs.to_string()), &jobs);
            assert_eq!(
                report.failures,
                [format!(
                    "orchestration (group=(always)): selected=true, result={result}"
                )]
            );
        }
        let malformed_policy = json!({"broker": "core", "orchestration": false});
        let report = evaluate("foundation", Some(&needs.to_string()), &malformed_policy);
        assert_eq!(
            report.failures,
            ["orchestration (group=invalid): selected=unknown, result=skipped"]
        );
    }

    #[test]
    fn gate_keeps_missing_and_invalid_evidence_visible() {
        let jobs = json!({"broker": "core", "orchestration": true});
        let report = evaluate("foundation", None, &jobs);
        assert!(report.summary.contains("CI needs evidence is missing."));
        assert!(
            report
                .summary
                .contains("| `broker` | `core` | `unknown` | `missing` | `FAIL` |")
        );
        let needs = json!({
            "changes": {"result": "success", "outputs": {"plan": r#"{"groups":{"core":true}}"#}},
            "orchestration": {"result": "success"},
            "unexpected": {"result": "success"}
        });
        let report = evaluate("foundation", Some(&needs.to_string()), &jobs);
        assert!(
            report
                .summary
                .contains("contains 1 unexpected job record(s)")
        );
        assert!(
            report
                .summary
                .contains("| `broker` | `core` | `true` | `missing` | `FAIL` |")
        );
        assert_eq!(
            report.failures,
            [
                "Unexpected CI job records: [\"unexpected\"].",
                "broker (group=core): selected=true, result=missing",
            ]
        );
    }

    #[test]
    fn gate_rejects_duplicate_job_result_and_selection_evidence() {
        let jobs = json!({"broker": "core"});
        let duplicate_selection = r#"{"changes":{"result":"success","outputs":{"plan":"{\"groups\":{\"core\":true,\"core\":false}}"}},"broker":{"result":"skipped"}}"#;
        let duplicate_result = r#"{"changes":{"result":"success","outputs":{"plan":"{\"groups\":{\"core\":true}}"}},"broker":{"result":"failure","result":"success"}}"#;
        let duplicate_job = r#"{"changes":{"result":"success","outputs":{"plan":"{\"groups\":{\"core\":true}}"}},"broker":{"result":"failure"},"broker":{"result":"success"}}"#;
        for (needs, diagnostic) in [
            (duplicate_selection, "`invalid plan` | `FAIL`"),
            (duplicate_result, "`invalid` | `FAIL`"),
            (duplicate_job, "CI needs evidence is invalid."),
        ] {
            let report = evaluate("foundation", Some(needs), &jobs);
            assert!(!report.failures.is_empty());
            assert!(report.summary.contains(diagnostic), "{}", report.summary);
        }
    }
}
