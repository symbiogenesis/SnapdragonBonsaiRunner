//! Pins and fixed workload for the independent signed GenieX access control.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::{Value, json};

use super::plain;
use crate::{Result, bounded_input, identity};

const RELEASE: &str = "v0.12.0";
const RELEASE_ASSET: &str = "geniex-bench-windows-arm64-v0.12.0.zip";
const RELEASE_SHA256: &str = "c1326c1d220fa7a04ca95876513146d5bef34477ab04c247dd32ef437dc7ab4c";
const RELEASE_URL: &str = "https://github.com/qualcomm/GenieX/releases/download/v0.12.0/geniex-bench-windows-arm64-v0.12.0.zip";
const ARCHIVE_LIMIT: u64 = 128 * 1024 * 1024;
const MODEL: &str = "Qwen_Qwen3-0.6B-Q4_0.gguf";
const MODEL_REVISION: &str = "adb0e62f492f04514107b5f65e83a6c376ada654";
const MODEL_SHA256: &str = "4b78d8e3c61976cebb78ef5affe19d0eca75b1b47ec66f613a5a3245484758d5";
const MODEL_BYTES: u64 = 469_671_328;
const VERIFY_ALLOWANCE: Duration = Duration::from_secs(20);

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Artifacts {
    archive_path: PathBuf,
    model_path: PathBuf,
}

fn verify_file(
    path: &Path,
    digest: &str,
    bytes: impl FnOnce(u64) -> bool,
    deadline: Instant,
) -> Result<u64> {
    plain(path)?;
    let mut file = bounded_input::open_plain_regular_file(path)?;
    let length = file.metadata().map_err(|error| error.to_string())?.len();
    if !bytes(length) {
        return Err("GenieX control input has the wrong byte length.".into());
    }
    let (count, _) =
        identity::hash_reader_checked(&mut file, Some(length), Some(digest), &mut || {
            if Instant::now() >= deadline {
                return Err("GenieX control byte verification exhausted its allowance.".into());
            }
            Ok(())
        })?;
    Ok(count)
}

pub(super) fn plan(artifacts: Option<&Artifacts>) -> Result<Value> {
    let (verified_archive_bytes, verified_model_bytes) = if let Some(paths) = artifacts {
        let deadline = Instant::now() + VERIFY_ALLOWANCE;
        let archive = verify_file(
            &paths.archive_path,
            RELEASE_SHA256,
            |length| (1..=ARCHIVE_LIMIT).contains(&length),
            deadline,
        )?;
        let model = verify_file(
            &paths.model_path,
            MODEL_SHA256,
            |length| length == MODEL_BYTES,
            deadline,
        )?;
        (Some(archive), Some(model))
    } else {
        (None, None)
    };

    Ok(json!({
        "SchemaVersion": 1,
        "Kind": "runner-geniex-bench-plan",
        "Targets": ["snapdragon-x-elite", "snapdragon-x2-elite-extreme"],
        "Archive": {"Version": RELEASE, "Name": RELEASE_ASSET, "Url": RELEASE_URL,
            "Sha256": RELEASE_SHA256, "VerifiedBytes": verified_archive_bytes},
        "Model": {"Repository": "bartowski/Qwen_Qwen3-0.6B-GGUF", "Revision": MODEL_REVISION,
            "Name": MODEL, "Sha256": MODEL_SHA256, "Bytes": MODEL_BYTES,
            "VerifiedBytes": verified_model_bytes},
        "Workload": {
            "Purpose": "signed-access-and-effective-placement-smoke",
            "ExecutableInArchive": "bin/geniex-bench.exe",
            "DevicesInOrder": ["cpu", "npu", "hybrid"],
            "CommonArguments": ["--plugin", "llama_cpp", "-p", "128", "-n", "16",
                "--seed", "42", "--temperature", "0", "--warmup", "0", "-r", "1",
                "--power-mode", "burst"],
            "PerArmArguments": ["--device", "<device>", "-m", "<verified-local-gguf>",
                "--output-json", "<new-arm-receipt>"],
        },
        "Budget": {
            "OwnerMaximumSeconds": 300,
            "EstimateSeconds": 270,
            "Assumptions": "Pre-staged inputs and installed driver. Allow 45s for intake, power and verification, up to 65s per arm including launch and cleanup, and 30s for final teardown and evidence. This planning estimate requires an independent supervisor and has no measured timing.",
            "DataVerificationCheckpointSeconds": VERIFY_ALLOWANCE.as_secs()
        },
        "Pending": ["native ARM64 executable and dependency verification",
            "installed driver and catalog member trust on each target",
            "compatible isolated runner with one original deadline",
            "effective device placement, per-arm power, and complete cleanup"],
        "AbiCompatibility": {
            "SupportedAbiTracks": [
                "v1-geniex-0.10",
                "v1-geniex-0.12",
                "v2-hexagon-2.0-candidate"
            ],
            "PortedSourcePrimitives": [
                "fastrpc-hybrid-completion-poll",
                "checked-dsp-domain-uris",
                "stack-arena-bounds",
                "sign-quant-vrmpy-and-kleidiai-tbl",
                "adreno-coopmat-and-flash-gqa6-verify",
                "kv-cow-page-reservation"
            ],
            "DeviceQualification": "pending"
        },
        "Execution": "not-attempted",
        "Qualification": "pending",
        "PerformanceComparisonQualified": false,
        "ProfileEligible": false
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geniex_plan_pins_work_and_leaves_device_acceptance_pending() -> Result<()> {
        let value = crate::hexagon_tools::run(json!({"operation": "geniex-bench-plan"}))?;
        assert_eq!(value["Archive"]["Sha256"], RELEASE_SHA256);
        assert_eq!(value["Model"]["Revision"], MODEL_REVISION);
        assert_eq!(
            value["Workload"]["DevicesInOrder"],
            json!(["cpu", "npu", "hybrid"])
        );
        let arguments = value["Workload"]["CommonArguments"]
            .as_array()
            .ok_or("Missing fixed arguments.")?;
        assert_eq!(
            arguments[2..6],
            [json!("-p"), json!("128"), json!("-n"), json!("16")]
        );
        assert_eq!(value["Budget"]["EstimateSeconds"], 45 + 3 * 65 + 30);
        assert_eq!(value["Archive"]["VerifiedBytes"], Value::Null);
        assert_eq!(value["Execution"], "not-attempted");
        assert_eq!(value["ProfileEligible"], false);
        assert_eq!(
            value["AbiCompatibility"]["SupportedAbiTracks"],
            json!([
                "v1-geniex-0.10",
                "v1-geniex-0.12",
                "v2-hexagon-2.0-candidate"
            ])
        );
        assert_eq!(value["AbiCompatibility"]["DeviceQualification"], "pending");
        assert!(
            crate::hexagon_tools::run(json!({
                "operation": "geniex-bench-plan",
                "artifacts": {"archivePath": "missing-model.zip"}
            }))
            .is_err()
        );
        Ok(())
    }
}
