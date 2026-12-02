//! Pure post-bootstrap report gates shared by hosted workflow adapters.
use crate::Result;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::{fs::OpenOptions, io::Write as _, path::PathBuf};

#[derive(Deserialize)]
#[serde(
    tag = "operation",
    rename_all = "kebab-case",
    rename_all_fields = "camelCase",
    deny_unknown_fields
)]
enum Request {
    RuntimeCapabilities {
        report: Value,
    },
    AdmissionOnly {
        report: Value,
    },
    RuntimeServerPlan {
        report: Value,
    },
    CapturePlan {
        report: Value,
        expected_capture_mode: String,
    },
    TtsSummary {
        report_path: PathBuf,
        #[serde(default)]
        summary_path: Option<PathBuf>,
    },
}
struct Record<'a>(&'a Value);
impl Record<'_> {
    fn equal(&self, pointer: &str, expected: &Value) -> Result<()> {
        if self.0.pointer(pointer) != Some(expected) {
            return Err(format!(
                "Hosted report violates its fixed contract: {pointer}"
            ));
        }
        Ok(())
    }
    fn flag(&self, name: &str, expected: bool) -> Result<()> {
        self.equal(&format!("/{name}"), &Value::Bool(expected))
    }
    fn count(&self, name: &str, expected: u64) -> Result<()> {
        if self.0.get(name).and_then(Value::as_u64) != Some(expected) {
            return Err(format!("Hosted report requires an exact integer: {name}"));
        }
        Ok(())
    }
    fn no_model(&self) -> Result<()> {
        self.flag("ModelProcessStarted", false)
    }
    fn text(&self, name: &str) -> Result<&str> {
        self.0
            .get(name)
            .and_then(Value::as_str)
            .ok_or_else(|| format!("Hosted report requires text: {name}"))
    }
}
fn require(valid: bool, message: &str) -> Result<()> {
    if valid {
        Ok(())
    } else {
        Err(message.to_owned())
    }
}

/// Validate one fixed hosted report and return its original fields unchanged.
///
/// # Errors
/// Rejects missing, coerced or changed fields, unexpected model launch, altered
/// memory counts and broadened work. This performs no host or model operation.
pub fn run(request: Value) -> Result<Value> {
    let request: Request = serde_json::from_value(request).map_err(|error| error.to_string())?;
    let report = match request {
        Request::RuntimeCapabilities { report } => {
            let record = Record(&report);
            record.equal("/CapabilityVerification/Status", &Value::from("verified"))?;
            record.equal("/Capabilities/qualification", &Value::from("unqualified"))?;
            record.equal(
                "/Capabilities/runtime/target/architecture",
                &Value::from("aarch64"),
            )?;
            report
        }
        Request::AdmissionOnly { report } => {
            let record = Record(&report);
            record.no_model()?;
            require(
                report["AvailablePhysicalBytesAtAdmission"]
                    .as_u64()
                    .is_some_and(|bytes| bytes > 0),
                "Admission-only report requires positive observed available memory.",
            )?;
            report
        }
        Request::RuntimeServerPlan { report } => {
            let record = Record(&report);
            record.no_model()?;
            record.flag("LaunchEnabled", false)?;
            require(
                record
                    .text("RuntimeHelpVerification")?
                    .starts_with("all-planned-switches-advertised")
                    && record
                        .text("ArtifactVerification")?
                        .ends_with("model-not-checked"),
                "Runtime-only server preflight contract changed.",
            )?;
            report
        }
        Request::CapturePlan {
            report,
            expected_capture_mode,
        } => {
            require(
                ["numerical", "request-timing"].contains(&expected_capture_mode.as_str()),
                "Unsupported fixed capture mode.",
            )?;
            let record = Record(&report);
            record.no_model()?;
            record.flag("DefaultMayChange", false)?;
            require(
                record.text("CaptureMode")? == expected_capture_mode,
                "Capture plan differs from its selected mode.",
            )?;
            if expected_capture_mode == "request-timing" {
                for (field, count) in [
                    ("NativeSamples", 0),
                    ("RustSamples", 1),
                    ("OutputTokens", 1),
                ] {
                    record.count(field, count)?;
                }
            }
            report
        }
        Request::TtsSummary {
            report_path,
            summary_path,
        } => {
            let file =
                bonsai_artifacts::open_locked_file(&report_path).map_err(|e| e.to_string())?;
            let raw = crate::bounded_input::read(file, 4 * 1024 * 1024)
                .map_err(|error| error.into_message("TTS report exceeds its byte bound."))?;
            let report: Value = serde_json::from_slice(&raw).map_err(|error| error.to_string())?;
            let record = Record(&report);
            let cpu = record.text("Cpu")?;
            let packet = record.text("SpeechPacket")?;
            let text_sha = record.text("TextSha256")?;
            let verdict = record.text("QualityVerdict")?;
            let records = report["Records"]
                .as_array()
                .ok_or("TTS report requires Records array.")?;
            let projected: Vec<Value> = records
                .iter()
                .map(|entry| {
                    let obj = entry
                        .as_object()
                        .ok_or("TTS report record must be an object.")?;
                    let mut out = Map::new();
                    for key in [
                        "Quantization",
                        "Threads",
                        "Iteration",
                        "PairPosition",
                        "Phase",
                        "ColdReadyMs",
                        "FirstBodyMs",
                        "InferenceMs",
                        "AudioSeconds",
                        "RealTimeFactor",
                    ] {
                        if let Some(val) = obj.get(key) {
                            out.insert(key.to_owned(), val.clone());
                        }
                    }
                    Ok(Value::Object(out))
                })
                .collect::<Result<_>>()?;
            let comparisons = report
                .get("Comparisons")
                .ok_or("TTS report requires Comparisons field.")?;
            let records_json =
                serde_json::to_string_pretty(&projected).map_err(|e| e.to_string())?;
            let comparisons_json =
                serde_json::to_string_pretty(comparisons).map_err(|e| e.to_string())?;
            let rendered = format!(
                "CPU: {cpu}\n\
                 Speech packet: {packet}; text SHA-256: {text_sha}\n\
                 These measurements describe this runner only. Hosted ARM64 results do not qualify Snapdragon performance.\n\
                 Q8_0 remains the default. Voice quality requires independent listening to the retained synthetic WAV clips.\n\
                 Phase private/working-set maxima are sampled every 25 ms; the working-set and Job high-water counters cover each complete process lifetime.\n\
                 Design and Base never coexist; their file reductions must not be added as RAM savings.\n\
                 Quality verdict: {verdict}\n\
                 {records_json}\n\
                 {comparisons_json}\n"
            );
            if let Some(path) = summary_path.filter(|path| !path.as_os_str().is_empty()) {
                OpenOptions::new()
                    .append(true)
                    .create(true)
                    .open(&path)
                    .and_then(|mut file| file.write_all(rendered.as_bytes()))
                    .map_err(|error| format!("Cannot append TTS step summary: {error}"))?;
            }
            json!({ "ReportPath": report_path, "Summary": rendered })
        }
    };
    require(report.is_object(), "Hosted report must be an object.")?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn fixtures() -> Vec<(&'static str, Value)> {
        vec![
            (
                "runtime-capabilities",
                json!({"CapabilityVerification":{"Status":"verified"},"Capabilities":{"qualification":"unqualified","runtime":{"target":{"architecture":"aarch64"}}}}),
            ),
            (
                "admission-only",
                json!({"ModelProcessStarted":false,"AvailablePhysicalBytesAtAdmission":1}),
            ),
            (
                "runtime-server-plan",
                json!({"ModelProcessStarted":false,"LaunchEnabled":false,"RuntimeHelpVerification":"all-planned-switches-advertised;checked","ArtifactVerification":"runtime-verified;model-not-checked"}),
            ),
            (
                "capture-plan",
                json!({"ModelProcessStarted":false,"DefaultMayChange":false,"CaptureMode":"request-timing","NativeSamples":0,"RustSamples":1,"OutputTokens":1}),
            ),
        ]
    }
    fn request(operation: &str, report: &Value) -> Value {
        let mut value = json!({"operation":operation,"report":report});
        if operation == "capture-plan" {
            value["expectedCaptureMode"] = json!("request-timing");
        }
        value
    }
    #[test]
    fn hosted_report_gates_preserve_verified_fields_without_host_operations() -> Result<()> {
        for (operation, report) in fixtures() {
            assert_eq!(run(request(operation, &report))?, report);
        }
        Ok(())
    }
    #[test]
    fn hosted_report_gates_reject_changed_coerced_and_missing_contract_fields() -> Result<()> {
        for (operation, pointer, value) in [
            (
                "runtime-capabilities",
                "/Capabilities/runtime/target/architecture",
                json!("x86_64"),
            ),
            (
                "runtime-capabilities",
                "/Capabilities/qualification",
                json!("qualified"),
            ),
            (
                "runtime-capabilities",
                "/CapabilityVerification/Status",
                json!(null),
            ),
            (
                "admission-only",
                "/AvailablePhysicalBytesAtAdmission",
                json!(0),
            ),
            (
                "admission-only",
                "/AvailablePhysicalBytesAtAdmission",
                json!("1"),
            ),
            ("runtime-server-plan", "/LaunchEnabled", json!(true)),
            (
                "runtime-server-plan",
                "/RuntimeHelpVerification",
                json!("unchecked"),
            ),
            (
                "runtime-server-plan",
                "/ArtifactVerification",
                json!("model-checked"),
            ),
            ("capture-plan", "/CaptureMode", json!("numerical")),
            ("capture-plan", "/DefaultMayChange", json!(true)),
            ("capture-plan", "/NativeSamples", json!(1)),
            ("capture-plan", "/RustSamples", json!(0)),
            ("capture-plan", "/OutputTokens", json!(2)),
        ] {
            let (_, mut report) = fixtures()
                .into_iter()
                .find(|(kind, _)| *kind == operation)
                .ok_or("Missing hosted report fixture.")?;
            *report
                .pointer_mut(pointer)
                .ok_or("Missing fixture pointer.")? = value;
            assert!(
                run(request(operation, &report)).is_err(),
                "{operation}: {pointer}"
            );
        }
        for (operation, mut report) in fixtures()
            .into_iter()
            .filter(|(_, value)| value.get("ModelProcessStarted").is_some())
        {
            report["ModelProcessStarted"] = json!(true);
            assert!(run(request(operation, &report)).is_err());
        }
        assert!(run(json!({"operation":"admission-only","report":{}})).is_err());
        Ok(())
    }

    #[test]
    fn tts_summary_renders_projected_fields_and_appends_step_summary() -> Result<()> {
        let scratch = std::env::temp_dir().join(format!(
            "bonsai-tts-summary-{}",
            crate::startup_process::unique()
        ));
        std::fs::create_dir(&scratch).map_err(|error| error.to_string())?;
        let _guard = crate::fs_guard::TempDirGuard::new(scratch.clone());
        let report_path = scratch.join("tts-evaluation.json");
        let summary_path = scratch.join("step-summary.md");
        let report = json!({
            "Cpu": "Fixture ARM64",
            "SpeechPacket": "hello",
            "TextSha256": "a".repeat(64),
            "QualityVerdict": "pass",
            "Records": [{
                "Quantization": "Q8_0",
                "Threads": 4,
                "Iteration": 1,
                "PairPosition": 0,
                "Phase": "design",
                "ColdReadyMs": 12.0,
                "FirstBodyMs": 5.0,
                "InferenceMs": 42.0,
                "AudioSeconds": 1.2,
                "RealTimeFactor": 0.035,
                "SecretExtraField": "omitted"
            }],
            "Comparisons": [{ "Speedup": 1.0 }]
        });
        std::fs::write(
            &report_path,
            serde_json::to_vec(&report).map_err(|e| e.to_string())?,
        )
        .map_err(|error| error.to_string())?;

        let rendered = run(json!({
            "operation": "tts-summary",
            "reportPath": report_path,
            "summaryPath": summary_path,
        }))?;
        let text = rendered["Summary"]
            .as_str()
            .ok_or("Expected formatted Summary string.")?;
        assert!(text.contains("CPU: Fixture ARM64"));
        assert!(text.contains("Quality verdict: pass"));
        assert!(text.contains("Quantization"));
        assert!(!text.contains("SecretExtraField"));
        assert_eq!(
            std::fs::read_to_string(&summary_path).map_err(|error| error.to_string())?,
            text
        );
        assert!(
            run(json!({
                "operation": "tts-summary",
                "reportPath": scratch.join("missing.json"),
            }))
            .is_err()
        );
        Ok(())
    }
}
