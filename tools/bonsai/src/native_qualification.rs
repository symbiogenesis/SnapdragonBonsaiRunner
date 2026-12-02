//! Retained PTQ1 control metadata, Rust row captures and source request attribution.

use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::{Value, json};

mod request_timing;
#[cfg(windows)]
mod windows;

#[cfg(any(windows, test))]
const LIMIT: u64 = 1_048_576;
pub(super) const CHANNEL: &str = "nightly-2026-11-29-aarch64-pc-windows-msvc";
const PENDING: &[&str] = &[
    "no-adapter",
    "loaded-zero-identity",
    "nonzero-change",
    "scalar",
    "explicit-neon",
    "writer-authoring-basis",
    "quality",
    "performance",
    "full-context",
    "service",
];

#[derive(Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum Kind {
    #[default]
    Ptq1,
    Rows,
}

#[derive(Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
enum CaptureMode {
    #[default]
    Numerical,
    RequestTiming,
}

impl CaptureMode {
    const fn name(self) -> &'static str {
        match self {
            Self::Numerical => "numerical",
            Self::RequestTiming => "request-timing",
        }
    }
}

#[derive(Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
enum AdapterCondition {
    #[default]
    Standard,
    LoadedZero,
    NoAdapter,
}

impl AdapterCondition {
    const fn name(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::LoadedZero => "loaded-zero",
            Self::NoAdapter => "no-adapter",
        }
    }

    const fn scale(self) -> f64 {
        match self {
            Self::Standard => 1.3,
            Self::LoadedZero | Self::NoAdapter => 0.0,
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "kebab-case")]
enum Operation {
    Plan,
    Capture,
    SourcePins,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
#[cfg_attr(
    not(windows),
    expect(
        dead_code,
        reason = "Capture requests are decoded consistently, but execution is Windows-only."
    )
)]
struct Request {
    operation: Operation,
    #[serde(default)]
    kind: Kind,
    #[serde(default)]
    capture_mode: CaptureMode,
    repository_directory: PathBuf,
    #[serde(default = "auto_backend")]
    rust_backend: String,
    #[serde(default = "one_worker")]
    row_workers: u8,
    #[serde(default)]
    adapter_condition: AdapterCondition,
    bonsai25_variant: Option<bonsai_cpu_policy::Bonsai25Variant>,
    capture_tools_sha256: Option<String>,
    data_directory: Option<PathBuf>,
    capture_tools_directory: Option<PathBuf>,
    work_budget_seconds: Option<u64>,
    work_deadline_tick: Option<u64>,
    parent_process_id: Option<u32>,
    parent_creation_time_file_time: Option<u64>,
}

fn auto_backend() -> String {
    "auto".into()
}
const fn one_worker() -> u8 {
    1
}

fn read_bounded(path: &Path, limit: u64) -> crate::Result<Vec<u8>> {
    if !path.is_absolute() {
        return Err("Qualification paths must be expanded and absolute.".into());
    }
    crate::bounded_input::read_regular_file(
        path,
        limit,
        "Qualification input exceeds its ordinary-file byte bound.",
    )
}

fn read_json(path: &Path, limit: u64) -> crate::Result<Value> {
    serde_json::from_slice(&read_bounded(path, limit)?).map_err(|error| error.to_string())
}

fn source_pins(repository: &Path, kind: Kind) -> crate::Result<Value> {
    let pins = read_json(
        &repository.join(match kind {
            Kind::Ptq1 => "tools/native-reference/pins.json",
            Kind::Rows => "tools/row-parallel/pins.json",
        }),
        65_536,
    )?;
    let source = &pins["rustSource"];
    let commit = source["commit"].as_str().ok_or("Missing source commit.")?;
    if !crate::identity::is_lower_hex(commit, 40)
        || !source["sha256"]
            .as_str()
            .is_some_and(|value| crate::identity::is_lower_hex(value, 64))
        || !source["bytes"]
            .as_u64()
            .is_some_and(|value| (1..=67_108_864).contains(&value))
        || source["url"]
            != format!("https://github.com/symbiogenesis/prism-inference/archive/{commit}.zip")
    {
        return Err("Reviewed exact Prism source archive pins are required.".into());
    }
    if kind == Kind::Ptq1 {
        let runtime = read_json(&repository.join("config/prism-inference.lock.json"), 65_536)?;
        require_runtime_source(source, &runtime)?;
    }
    Ok(pins)
}

fn require_runtime_source(source: &Value, runtime: &Value) -> crate::Result<()> {
    if source["commit"] != runtime["commit"]
        || source["commit"] != runtime["Source"]["Commit"]
        || source["url"] != runtime["Source"]["Url"]
        || source["bytes"] != runtime["Source"]["Bytes"]
        || source["sha256"] != runtime["Source"]["Sha256"]
    {
        return Err("PTQ1 numerical source differs from the pinned Rust runtime; update and review capture pins first.".into());
    }
    Ok(())
}

fn plan(request: &Request, pins: &Value) -> Value {
    if let Some(variant) = request.bonsai25_variant {
        return request_timing::plan(request, pins, variant);
    }
    let mut value = json!({"Status": "plan-only", "ModelProcessStarted": false,
        "CaptureMode": request.capture_mode.name(),
        "SuppliedTokens": [248_045], "AdapterScale": request.adapter_condition.scale(), "RustBackend": request.rust_backend,
        "WorkBudgetSeconds": 240, "WholeJobMinutes": 5, "RequiredFreeDiskBytes": 1_073_741_824,
        "ContextTokens": 8192, "JobBytes": 12_348_030_976_u64, "AdmissionBytes": 16_642_998_272_u64,
        "PhysicalReserveBytes": 4_294_967_296_u64, "RustSource": pins["rustSource"],
        "WriterBasisQualified": false, "DefaultMayChange": false });
    if request.kind == Kind::Ptq1 {
        value["Representation"] = json!("current-repacked-PTQ1_0");
        value["RustRowWorkers"] = json!(request.row_workers);
        value["AdapterCondition"] = json!(request.adapter_condition.name());
        value["AdapterLoaded"] = json!(request.adapter_condition != AdapterCondition::NoAdapter);
        value["Status"] = json!("retained-reference-only");
        value["NativeSamples"] = json!(0);
        value["RustSamples"] = json!(0);
        value["RetainedReferenceOperation"] = json!("retained-audit");
        value["EstimatedSnapshotBytes"] = json!(315_971_136);
        value["NativeSource"] = pins["nativeSource"].clone();
        value["PendingControls"] = json!(PENDING);
    } else {
        value["Representation"] = json!("PQ2_0");
        value["Conditions"] =
            json!([{"Name": "serial", "RowWorkers": 1}, {"Name": "parallel", "RowWorkers": 4}]);
        value["EstimatedSnapshotBytes"] = json!(316_035_072);
        value["SourcePinsAvailable"] = json!(true);
        value["AppTpsQualified"] = json!(false);
    }
    value
}

#[cfg(any(windows, test))]
fn row_sample_arguments(admission: &Value, lane: &Path, workers: u8) -> Value {
    json!([
        "--row-workers",
        workers.to_string(),
        "--rank-one-adapter",
        admission["AdapterPath"],
        "1.3",
        "forward",
        admission["ModelPath"],
        lane,
        "auto",
        "248045",
    ])
}

#[cfg(any(windows, test))]
pub(crate) fn save_report(path: &Path, report: &Value) -> crate::Result<()> {
    bonsai_artifacts::validate_external_path(path).map_err(|error| error.to_string())?;
    let bytes = serde_json::to_vec_pretty(report).map_err(|error| error.to_string())?;
    if u64::try_from(bytes.len()).map_err(|error| error.to_string())? > LIMIT {
        return Err("Numerical qualification receipt exceeds its fixed byte bound.".into());
    }
    crate::bounded_input::write_atomic_synced(path, &bytes)
}

#[cfg(any(windows, test))]
fn remaining_seconds(
    cap: std::time::Duration,
    elapsed: std::time::Duration,
    deadline: u64,
    now: u64,
    frequency: u64,
) -> crate::Result<u64> {
    if frequency == 0 {
        return Err("Invalid monotonic frequency.".into());
    }
    let remaining = cap
        .saturating_sub(elapsed)
        .as_secs()
        .min(deadline.saturating_sub(now) / frequency);
    if remaining == 0 {
        return Err("The original complete numerical qualification budget is exhausted.".into());
    }
    Ok(remaining)
}

/// Describe retained PTQ1 conditions or run a fixed Rust row capture or source attribution.
///
/// Captures require source-bound hosted tools, main-only owner CI and an original
/// monotonic deadline. The command never builds tools or downloads models.
///
/// # Errors
/// Rejects stale pins, invalid options, untrusted bundles, missing owner clocks,
/// exhausted budgets, failed owned processes and incomplete comparisons.
pub fn run(value: Value) -> crate::Result<Value> {
    if matches!(
        value["operation"].as_str(),
        Some("daisyrose-cpu-capture" | "daisyrose-rollback-capture")
    ) {
        #[cfg(windows)]
        return crate::native_reference::capture_daisyrose(value);
        #[cfg(not(windows))]
        return Err(
            "DaisyRose CPU capture requires native Windows ARM64 on a target Snapdragon.".into(),
        );
    }
    let request: Request = serde_json::from_value(value).map_err(|error| error.to_string())?;
    if !["auto", "scalar", "neon"].contains(&request.rust_backend.as_str())
        || !matches!(request.row_workers, 1 | 4)
        || (request.kind == Kind::Rows
            && (request.rust_backend != "auto"
                || request.row_workers != 1
                || request.adapter_condition != AdapterCondition::Standard))
    {
        return Err("Select one supported backend and exact one/four-worker PTQ1 policy; row qualification fixes both worker conditions.".into());
    }
    if request.capture_mode == CaptureMode::RequestTiming {
        if request.kind != Kind::Ptq1
            || request.bonsai25_variant.is_none()
            || request.adapter_condition != AdapterCondition::NoAdapter
        {
            return Err("Request timing requires explicit Bonsai 2.5 pq2 or ptq1 and adapterCondition no-adapter.".into());
        }
        if matches!(request.operation, Operation::Capture)
            && !request
                .capture_tools_sha256
                .as_deref()
                .is_some_and(|digest| crate::identity::is_lower_hex(digest, 64))
        {
            return Err("Request timing capture requires the independently reviewed capture-tools receipt SHA-256.".into());
        }
    } else if request.bonsai25_variant.is_some() || request.capture_tools_sha256.is_some() {
        return Err(
            "Bonsai 2.5 and checker receipt selection apply only to request timing.".into(),
        );
    }
    if matches!(request.operation, Operation::Capture)
        && request.kind == Kind::Ptq1
        && request.capture_mode == CaptureMode::Numerical
    {
        return Err("Live publisher PTQ1 capture is retired. Replay the original observations with native-reference retained-audit.".into());
    }
    let pins = source_pins(&request.repository_directory, request.kind)?;
    match request.operation {
        Operation::SourcePins => Ok(pins),
        Operation::Plan => Ok(plan(&request, &pins)),
        Operation::Capture => {
            #[cfg(windows)]
            {
                windows::capture(&request, &pins)
            }
            #[cfg(not(windows))]
            {
                Err("Native qualification requires Windows ARM64 owner CI.".into())
            }
        }
    }
}

#[cfg(test)]
mod tests;
