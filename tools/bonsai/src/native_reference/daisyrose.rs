//! Offline replay of one fixed active-PQ2 DaisyRose CPU control.

use std::path::Path;

use serde_json::{Value, json};

use super::{decode, directory, integer, inventory, native, path, read, read_match, require, text};
use crate::identity::{is_lower_hex, sha256};

mod backends;
mod basis;
#[cfg(windows)]
pub(in crate::native_reference) mod capture;
mod owner;
mod provenance;
mod rollback;

pub(super) fn writer_basis(request: &Value) -> crate::Result<Value> {
    basis::verify(request)
}

pub(super) fn compare_rollback(request: &Value) -> crate::Result<Value> {
    rollback::replay(request)
}

const TOKEN: u64 = 248_045;
const VOCABULARY: u64 = 248_320;
const LOGITS: &str = "logits-0.f32le";
const GRAPH_CONTRACT: &str = "qwen35-text-v1:nonflash-f16:kv-f16:gdn-f32:prism-arm64-fused-v1";

struct Contract<'a> {
    model: &'a Value,
    adapter: &'a Value,
    backend: &'a str,
    workers: u64,
}

/// Verify the selected capture-tool receipt's declared source and checker image.
/// The caller obtains the receipt digest independently from its owning build.
fn checker(receipt: &Value, runtime: &Value, revision: &str, workers: u8) -> crate::Result<Value> {
    let source = &receipt["RustSource"];
    require(
        matches!(receipt["SchemaVersion"].as_u64(), Some(3 | 4))
            && receipt["RunnerRevision"] == revision
            && source["commit"] == runtime["commit"]
            && source["commit"] == runtime["Source"]["Commit"]
            && source["url"] == runtime["Source"]["Url"]
            && source["bytes"] == runtime["Source"]["Bytes"]
            && source["sha256"] == runtime["Source"]["Sha256"],
        "DaisyRose checker receipt differs from the current pinned Prism source or selected Runner build",
    )?;
    crate::ptq1_capture::validate_checker_capability(receipt, workers)?;
    crate::ptq1_capture::validate_binary_inventory(receipt)?;
    receipt["Files"]
        .as_array()
        .and_then(|images| {
            images
                .iter()
                .find(|entry| entry["Name"] == "swift_model_check.exe")
        })
        .cloned()
        .ok_or_else(|| "Missing DaisyRose checker image".into())
}

fn configured_scale(adapter: &Value) -> crate::Result<f32> {
    let tenths = u16::try_from(integer(adapter, "defaultScaleTenths")?)
        .ok()
        .filter(|scale| (1..=20).contains(scale))
        .ok_or("Invalid configured DaisyRose scale")?;
    Ok(f32::from(tenths) / 10.0)
}

struct Arm {
    stdout_sha256: String,
    graph_identity: String,
    adapter_execution_identity: Option<String>,
    greedy_token: u64,
    logits_sha256: String,
    logits: Vec<u8>,
}

fn read_stdout(root: &Path) -> crate::Result<(Vec<Value>, String)> {
    crate::bounded_input::validate_plain_absolute(root)?;
    directory(root)?;
    let stdout = read(&root.join("stdout.txt"), 65_536)?;
    let records = std::str::from_utf8(&stdout)
        .map_err(|error| error.to_string())?
        .lines()
        .map(|line| decode(line.as_bytes()))
        .collect::<crate::Result<Vec<_>>>()?;
    Ok((records, sha256(&stdout)))
}

fn verify_loaded_weights(weights: &Value, model: &Value) -> crate::Result<()> {
    require(
        weights["event"] == "weights-loaded"
            && weights["model_sha256"] == model["sha256"]
            && weights["model_bytes"] == model["bytes"]
            && weights["weight_representation"] == model["representation"],
        "DaisyRose replay requires the active Bonsai 2.5 PQ2 weight identity",
    )
}

fn verify_loaded_adapter(
    loaded: &Value,
    model: &Value,
    adapter: &Value,
    bits: &str,
) -> crate::Result<()> {
    require(
        loaded["event"] == "multi-rank-adapter-loaded"
            && loaded["model_sha256"] == model["sha256"]
            && loaded["weight_representation"] == model["representation"]
            && loaded["multi_rank_adapter_sha256"] == adapter["sha256"]
            && loaded["multi_rank_target_pairs"] == adapter["targetCount"]
            && loaded["multi_rank_max_rank"] == adapter["maxRank"]
            && loaded["multi_rank_scale_bits"] == bits,
        "DaisyRose attached artifact, target coverage or scale differs",
    )
}

fn read_arm(root: &Path, contract: &Contract<'_>, scale_bits: Option<&str>) -> crate::Result<Arm> {
    let (records, stdout_sha256) = read_stdout(root)?;
    let (weights, adapter, step) = match (records.as_slice(), scale_bits) {
        ([weights, step], None) => (weights, None, step),
        ([weights, adapter, step], Some(bits)) => (weights, Some((adapter, bits)), step),
        _ => return Err("Expected one complete DaisyRose forward-step receipt".into()),
    };
    verify_loaded_weights(weights, contract.model)?;
    let base_identity = format!("{}:{GRAPH_CONTRACT}", text(contract.model, "sha256")?);
    let identity = text(step, "identity")?;
    let adapter_execution_identity = if let Some((adapter, bits)) = adapter {
        verify_loaded_adapter(adapter, contract.model, contract.adapter, bits)?;
        require(
            step["multiRankAdapterSha256"] == contract.adapter["sha256"]
                && step["multiRankAdapterMaxRank"] == contract.adapter["maxRank"]
                && step["multiRankAdapterScaleBits"] == bits,
            "DaisyRose attached artifact, target coverage or scale differs",
        )?;
        let prefix = format!("{base_identity}:multi-rank-lora-v1:");
        let execution = identity
            .strip_prefix(&prefix)
            .and_then(|suffix| suffix.split_once(':'))
            .filter(|(digest, scale)| *scale == bits && is_lower_hex(digest, 64))
            .ok_or("DaisyRose execution identity does not bind the selected scale")?;
        Some(execution.0.to_owned())
    } else {
        require(
            identity == base_identity
                && [
                    "multiRankAdapterSha256",
                    "multiRankAdapterMaxRank",
                    "multiRankAdapterScaleBits",
                ]
                .iter()
                .all(|field| step.get(field).is_none()),
            "DaisyRose no-adapter baseline includes a changed graph or adapter",
        )?;
        None
    };
    let operations = integer(step, "parallel_row_operations")?;
    require(
        step["event"] == "forward-step"
            && step["position"] == 0
            && step["input_token"] == TOKEN
            && step["logit_count"] == VOCABULARY
            && step["backend_requested"] == contract.backend
            && step["row_workers"] == contract.workers
            && (operations == 0) == (contract.workers == 1)
            && (1..=1_073_741_824).contains(&integer(step, "checkpoint_bytes")?),
        "DaisyRose replay forward controls differ",
    )?;
    let logits_hash = text(&step["logits"], "sha256")?;
    require(
        step["logits"]["role"] == "logits-snapshot"
            && step["logits"]["name"] == LOGITS
            && step["logits"]["bytes"] == VOCABULARY * 4
            && is_lower_hex(logits_hash, 64),
        "DaisyRose logits manifest differs",
    )?;
    let logits = read_match(
        &root.join(LOGITS),
        VOCABULARY * 4,
        Some(VOCABULARY * 4),
        Some(logits_hash),
    )?;
    let greedy_token = integer(step, "greedy_token")?;
    native::validate_greedy(&logits, greedy_token)?;
    Ok(Arm {
        stdout_sha256,
        graph_identity: identity.to_owned(),
        adapter_execution_identity,
        greedy_token,
        logits_sha256: logits_hash.to_owned(),
        logits,
    })
}

fn state_layout(prefix: &str) -> Vec<(String, u64)> {
    (0..64)
        .flat_map(|block| {
            let components = if block % 4 == 3 {
                [("key-0", 1_024), ("value-0", 1_024)]
            } else {
                [("convolution", 30_720), ("recurrent", 786_432)]
            };
            components.map(move |(name, elements)| {
                (format!("{prefix}block-{block}-{name}.f32le"), elements)
            })
        })
        .collect()
}

fn state_comparisons(
    baseline: &Path,
    zero: &Path,
    layout: &[(String, u64)],
    mut checkpoint: impl FnMut() -> crate::Result<()>,
) -> crate::Result<Vec<Value>> {
    let expected = std::iter::once(LOGITS.to_owned())
        .chain(layout.iter().map(|(name, _)| name.clone()))
        .collect();
    for root in [baseline, zero] {
        require(
            inventory(root, false)? == expected,
            "DaisyRose replay requires the complete logical state inventory",
        )?;
    }
    layout
        .iter()
        .map(|(name, elements)| {
            checkpoint()?;
            let size = elements * 4;
            let left = read_match(&baseline.join(name), size, Some(size), None)?;
            let right = read_match(&zero.join(name), size, Some(size), None)?;
            require(
                [&left, &right].into_iter().all(|bytes| {
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .all(|bits| f32::from_le_bytes(*bits).is_finite())
                }),
                "DaisyRose replay found nonfinite logical state",
            )?;
            Ok(
                json!({"path":name,"elements":elements,"byteExact":left == right,
                "absentSha256":sha256(&left),"loadedZeroSha256":sha256(&right)}),
            )
        })
        .collect()
}

pub(super) fn compare(request: &Value) -> crate::Result<Value> {
    replay_with_layout(request, &state_layout("state-0/"))
}

pub(super) fn compare_backends(request: &Value) -> crate::Result<Value> {
    backends::compare(request, &state_layout("state-0/"))
}

struct Replay {
    report: Value,
    arms: [Arm; 3],
}

impl Replay {
    fn with_owner(mut self, request: &Value) -> crate::Result<Self> {
        if let Some(execution) = owner::verify(request, &self.report)? {
            self.report["captureExecutionAuthenticated"] = json!(true);
            self.report["ownerExecution"] = execution;
        }
        Ok(self)
    }
}

fn replay_with_layout(request: &Value, layout: &[(String, u64)]) -> crate::Result<Value> {
    Ok(read_comparison(request, layout, || Ok(()))?
        .with_owner(request)?
        .report)
}

#[cfg(any(windows, test))]
fn compare_with_layout(
    request: &Value,
    layout: &[(String, u64)],
    checkpoint: impl FnMut() -> crate::Result<()>,
) -> crate::Result<Value> {
    Ok(read_comparison(request, layout, checkpoint)?.report)
}

fn read_comparison(
    request: &Value,
    layout: &[(String, u64)],
    mut checkpoint: impl FnMut() -> crate::Result<()>,
) -> crate::Result<Replay> {
    checkpoint()?;
    let model_lock = decode(include_bytes!(
        "../../../../config/bonsai-2-5-27b.lock.json"
    ))?;
    let adapter = decode(include_bytes!(
        "../../../../config/daisyrose-lora.lock.json"
    ))?;
    let runtime = decode(include_bytes!(
        "../../../../config/prism-inference.lock.json"
    ))?;
    let contract = Contract {
        model: &model_lock["variants"]["pq2"],
        adapter: &adapter,
        backend: text(request, "backend")?,
        workers: integer(request, "rowWorkers")?,
    };
    let revision = text(request, "captureRunnerRevision")?;
    let tools_sha = text(request, "captureToolsSha256")?;
    let tools_path = path(request, "captureTools")?;
    crate::bounded_input::validate_plain_absolute(&tools_path)?;
    require(
        ["scalar", "neon"].contains(&contract.backend)
            && [1, 4].contains(&contract.workers)
            && is_lower_hex(revision, 40)
            && is_lower_hex(tools_sha, 64)
            && adapter["baseModelSha256"] == contract.model["sha256"],
        "DaisyRose replay requires explicit CPU controls and exact capture-tool and active-base identities",
    )?;
    let tools = decode(&read_match(&tools_path, 65_536, None, Some(tools_sha))?)?;
    let workers = u8::try_from(contract.workers).map_err(|error| error.to_string())?;
    let image = checker(&tools, &runtime, revision, workers)?;
    let scale = configured_scale(&adapter)?;
    let configured_bits = format!("{:08x}", scale.to_bits());
    let baseline_path = path(request, "absent")?;
    let zero_path = path(request, "loadedZero")?;
    let baseline = read_arm(&baseline_path, &contract, None)?;
    let zero = read_arm(&zero_path, &contract, Some("00000000"))?;
    let configured = read_arm(
        &path(request, "configured")?,
        &contract,
        Some(&configured_bits),
    )?;
    require(
        zero.adapter_execution_identity == configured.adapter_execution_identity,
        "DaisyRose loaded-zero and configured graph factor identities differ",
    )?;
    let state = state_comparisons(&baseline_path, &zero_path, layout, &mut checkpoint)?;
    checkpoint()?;
    let zero_exact =
        baseline.logits == zero.logits && state.iter().all(|part| part["byteExact"] == true);
    let configured_changed = numerical_change(&baseline.logits, &configured.logits);
    let arm = |capture: &Arm| {
        json!({"stdoutSha256":capture.stdout_sha256,
        "graphIdentity":capture.graph_identity,"logitsSha256":capture.logits_sha256})
    };
    let report = json!({"schemaVersion":1,"status": if zero_exact && configured_changed {"passed-fixed-step-cpu-replay"} else {"failed-fixed-step-cpu-replay"},
        "modelSha256":contract.model["sha256"],"adapterSha256":adapter["sha256"],"adapterFileBytes":adapter["bytes"],"adapterTargetCount":adapter["targetCount"],"adapterMaxRank":adapter["maxRank"],
        "configuredScale":scale,"configuredScaleBits":configured_bits,"prismSource":tools["RustSource"],"captureRunnerRevision":revision,"captureToolsSha256":tools_sha,"checker":image,
        "backendRequested":contract.backend,"rowWorkers":contract.workers,"suppliedToken":TOKEN,"kvCache":"f16",
        "absent":arm(&baseline),"loadedZero":arm(&zero),"configured":arm(&configured),"stateComparisons":state,
        "loadedZeroBitExact":zero_exact,"configuredFiniteLogitsChanged":configured_changed,
        "captureExecutionAuthenticated":false,"writerBasisQualified":false,"performanceQualified":false,
        "rollbackQualified":false,"tiledQualified":false,"acceleratorQualified":false,"defaultMayChange":false});
    Ok(Replay {
        report,
        arms: [baseline, zero, configured],
    })
}

fn numerical_change(left: &[u8], right: &[u8]) -> bool {
    left.as_chunks::<4>()
        .0
        .iter()
        .zip(right.as_chunks::<4>().0)
        .any(|(a, b)| f32::from_le_bytes(*a) != f32::from_le_bytes(*b))
}

#[cfg(test)]
mod tests;
