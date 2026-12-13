//! Run one pinned residual capture inside the caller's original workload allowance.
use std::ffi::OsString;
use std::path::PathBuf;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use bonsai_cpu_policy::{Bonsai25Variant, NariqVariant};
use serde::Deserialize;
use serde_json::{Value, json};

use super::capture_evidence::CaptureSite;
use super::{
    BONSAI_25_DIM, BONSAI_25_NUM_LAYERS, SB2CAP01_HEADER_BYTES, parse_sb2cap01,
    read_validated_binary, validate_output_file_path,
};
use crate::{bounded_input, fs_guard, identity, startup_process};

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct CaptureRequest {
    checker_path: PathBuf,
    expected_checker_sha256: String,
    model_path: PathBuf,
    model_profile: String,
    backend: String,
    row_workers: u8,
    layer_selection: String,
    tokens: Vec<u32>,
    adapter_path: Option<PathBuf>,
    adapter_scale: f32,
    sparse_a: bool,
    residual_direction: Option<String>,
    output_path: PathBuf,
    deadline_tick: u64,
    deadline_unix_ms: u64,
}

impl CaptureRequest {
    fn remaining(&self) -> crate::Result<Duration> {
        let (tick, frequency) =
            bonsai_windows_process::monotonic_ticks().map_err(|e| e.to_string())?;
        let millis = self
            .deadline_tick
            .saturating_sub(tick)
            .saturating_mul(1_000)
            .checked_div(frequency)
            .ok_or("Invalid monotonic frequency.")?;
        let utc = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|e| e.to_string())?;
        let utc_ms = u64::try_from(utc.as_millis()).map_err(|e| e.to_string())?;
        let left = millis.min(self.deadline_unix_ms.saturating_sub(utc_ms));
        if !(1..=900_000).contains(&left) {
            return Err(
                "Residual capture deadline is expired or exceeds the owner allowance.".into(),
            );
        }
        Ok(Duration::from_millis(left))
    }
}

fn parse_layers(selection: &str) -> crate::Result<Vec<u32>> {
    let index = |value: &str| {
        value
            .parse::<u32>()
            .ok()
            .filter(|&i| i < BONSAI_25_NUM_LAYERS)
            .ok_or_else(|| "Invalid residual capture layer index.".to_owned())
    };
    if selection == "all" {
        return Ok((0..BONSAI_25_NUM_LAYERS).collect());
    }
    if let Some((lo, hi)) = selection.split_once('-') {
        let (lo, hi) = (index(lo)?, index(hi)?);
        if lo > hi {
            return Err("Invalid residual capture layer range.".into());
        }
        return Ok((lo..=hi).collect());
    }
    let mut layers = Vec::new();
    for part in selection.split(',') {
        let layer = index(part)?;
        if layers.last().is_some_and(|&prev| layer <= prev) {
            return Err("Residual capture layers must be strictly ascending.".into());
        }
        layers.push(layer);
    }
    Ok(layers)
}

fn parse_selection(selection: &str, steered: bool) -> crate::Result<(CaptureSite, Vec<u32>)> {
    let (site, layers) = match selection.split_once('@') {
        None => (CaptureSite::PostBlock, selection),
        Some(("ffn-down", layers)) => (CaptureSite::FfnDown, layers),
        Some(("attention", layers)) => (CaptureSite::Attention, layers),
        Some(_) => return Err("Invalid residual capture site prefix.".into()),
    };
    if steered && site != CaptureSite::PostBlock {
        return Err("Writer capture cannot use residualDirection.".into());
    }
    Ok((site, parse_layers(layers)?))
}

fn validate_event_origin(event: &Value, site: CaptureSite, steered: bool) -> crate::Result<()> {
    let actual = match event.get("captureSite") {
        None => CaptureSite::PostBlock,
        Some(value) => CaptureSite::deserialize(value).map_err(|e| e.to_string())?,
    };
    if site != actual {
        return Err("Residual-capture event disagrees with the requested captureSite.".into());
    }
    let identity = event["identity"]
        .as_str()
        .filter(|value| !value.trim().is_empty())
        .ok_or("Residual-capture event requires a graph identity.")?;
    site.validate_origin(identity, Some(steered))
}

pub(super) fn run(value: Value) -> crate::Result<Value> {
    let req: CaptureRequest = serde_json::from_value(value).map_err(|e| e.to_string())?;
    let checkpoint = || {
        crate::startup_cancel::checkpoint()?;
        req.remaining().map(|_| ())
    };
    checkpoint()?;
    let steered = req.residual_direction.is_some();
    let (site, layers) = parse_selection(&req.layer_selection, steered)?;
    validate_output_file_path(&req.output_path, "outputPath")?;
    let model_pin = bounded_input::open_plain_regular_file(&req.model_path)?;
    let mut checker = bounded_input::open_plain_regular_file(&req.checker_path)?;
    let (_, checker_sha256) = identity::hash_reader_checked(
        &mut checker,
        None,
        Some(&req.expected_checker_sha256),
        &mut || checkpoint(),
    )?;
    if !matches!(req.backend.as_str(), "scalar" | "auto" | "neon")
        || req.row_workers > 18
        || !(1..=8192).contains(&req.tokens.len())
        || !req.adapter_scale.is_finite()
        || !(0.0..=2.0).contains(&req.adapter_scale)
        || (req.adapter_path.is_none() && (req.sparse_a || req.adapter_scale != 0.0))
    {
        return Err(
            "Invalid residual capture backend, rows, prompt, layer selection or adapter settings."
                .into(),
        );
    }
    let (profile, model_sha256) = match req.model_profile.as_str() {
        "bonsai-2-5-pq2" => (["--bonsai-2-5", "pq2"], Bonsai25Variant::Pq2.sha256()),
        "bonsai-2-5-ptq1" => (["--bonsai-2-5", "ptq1"], Bonsai25Variant::Ptq1.sha256()),
        "nariq-2.5bpw" => (["--nariq", "2.5bpw"], NariqVariant::Bpw2_5.sha256()),
        "nariq-3.0bpw" => (["--nariq", "3.0bpw"], NariqVariant::Bpw3_0.sha256()),
        "nariq-2.0bpw" => (["--nariq", "2.0bpw"], NariqVariant::Bpw2_0.sha256()),
        _ => return Err("Unsupported residual capture model profile.".into()),
    };
    let mut args: Vec<OsString> = profile.into_iter().map(OsString::from).collect();
    if req.row_workers > 0 {
        args.push("--row-workers".into());
        args.push(req.row_workers.to_string().into());
    }
    let _adapter_handle = req
        .adapter_path
        .as_deref()
        .map(bounded_input::open_plain_regular_file)
        .transpose()?;
    if let Some(path) = &req.adapter_path {
        let mut spec = path.as_os_str().to_owned();
        spec.push(format!(":{}", req.adapter_scale));
        args.extend(["--multi-rank-adapter".into(), spec]);
        if req.sparse_a {
            args.push("--multi-rank-adapter-sparse-a".into());
        }
    }
    if let Some(spec) = &req.residual_direction {
        args.push("--residual-direction".into());
        args.push(spec.as_str().into());
    }
    let tokens = req
        .tokens
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let temp =
        std::env::temp_dir().join(format!("Bonsai-SteerCapture-{}", startup_process::unique()));
    bounded_input::validate_plain_absolute(&temp)?;
    std::fs::create_dir(&temp).map_err(|e| e.to_string())?;
    let scratch = fs_guard::TempDirGuard::new(temp);
    let staged = scratch.join("residual.sb2cap01");
    args.push("residual-capture".into());
    args.push(req.model_path.as_os_str().into());
    args.push(req.backend.as_str().into());
    args.push(staged.as_os_str().into());
    args.push(req.layer_selection.as_str().into());
    args.push(tokens.as_str().into());
    let result = startup_process::run_strict_with_checkpoint(
        req.checker_path.as_os_str(),
        &args,
        &scratch,
        &Default::default(),
        req.remaining()?,
        &scratch.join("capture.log"),
        checkpoint,
    )?;
    if result.code != 0 {
        return Err(result.failure_summary());
    }
    let mut capture = None;
    for line in result.stdout.lines().filter(|line| !line.trim().is_empty()) {
        let event = crate::strict_json::decode(line.as_bytes()).map_err(|e| e.to_string())?;
        if event["event"] == "residual-capture" && capture.replace(event).is_some() {
            return Err("Checker emitted more than one residual-capture event.".into());
        }
    }
    let mut capture = capture.ok_or("Checker omitted the residual-capture event.")?;
    validate_event_origin(&capture, site, steered)?;
    // The pinned checker requests just the final prompt token, one f32
    // vector per selected layer plus the layer-index table.
    let size = u64::try_from(SB2CAP01_HEADER_BYTES).map_err(|e| e.to_string())?
        + u64::try_from(layers.len()).map_err(|e| e.to_string())?
            * 4
            * (1 + u64::from(BONSAI_25_DIM));
    let bytes = read_validated_binary(&staged, size, "residual capture")?;
    let cap = parse_sb2cap01(&bytes)?;
    let digest = identity::sha256(&bytes);
    if !identity::is_lower_hex(&digest, 64)
        || capture["sha256"] != digest
        || capture["bytes"] != bytes.len()
        || cap.dim != BONSAI_25_DIM
        || cap.num_layers != BONSAI_25_NUM_LAYERS
        || cap.layer_indices != layers
        || cap.per_layer_vectors[0].len() != 1
        || capture["dim"] != cap.dim
        || capture["layers"] != json!(cap.layer_indices)
        || capture["tokenCount"] != cap.per_layer_vectors[0].len()
        || capture["promptTokenCount"] != req.tokens.len()
        || capture["model_sha256"] != model_sha256
    {
        return Err("Residual-capture event disagrees with published bytes or invocation.".into());
    }
    checkpoint()?;
    fs_guard::write_new_atomic_bytes_checked(&req.output_path, &bytes, || {
        checkpoint().map_err(std::io::Error::other)
    })
    .map_err(|e| e.to_string())?;
    drop(model_pin);
    capture["output_path"] = json!(req.output_path);
    Ok(json!({"capture": capture, "captureInvocation": {
        "checkerSha256": checker_sha256, "promptTokensSha256": identity::sha256(tokens.as_bytes()),
        "captureSite": site, "residualDirectionLoaded": steered,
        "backend": req.backend, "rowWorkers": req.row_workers
    }}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writer_prefixes_require_matching_unsteered_events() -> crate::Result<()> {
        let legacy = json!({"identity": "graph"});
        assert_eq!(
            parse_selection("24", true)?,
            (CaptureSite::PostBlock, vec![24])
        );
        validate_event_origin(&legacy, CaptureSite::PostBlock, true)?;
        for (label, site) in [
            ("ffn-down", CaptureSite::FfnDown),
            ("attention", CaptureSite::Attention),
        ] {
            let selection = format!("{label}@24-25");
            assert_eq!(parse_selection(&selection, false)?, (site, vec![24, 25]));
            assert!(parse_selection(&selection, true).is_err());
            assert!(validate_event_origin(&legacy, site, false).is_err());
            let mut event = json!({"identity": "graph", "captureSite": label});
            validate_event_origin(&event, site, false)?;
            assert!(validate_event_origin(&event, CaptureSite::PostBlock, false).is_err());
            event["identity"] = json!("graph:residual-proj-v1:abc");
            assert!(validate_event_origin(&event, site, false).is_err());
        }
        for invalid in [
            "ffn-down@",
            "attention@64",
            "attn@1",
            "post-block@1",
            "attention@ffn-down@1",
        ] {
            assert!(parse_selection(invalid, false).is_err());
        }
        Ok(())
    }

    #[test]
    fn pin_ordered_layer_selection_before_requesting_capture() -> crate::Result<()> {
        assert_eq!(parse_layers("all")?, (0..64).collect::<Vec<_>>());
        assert_eq!(parse_layers("24-26")?, [24, 25, 26]);
        assert_eq!(parse_layers("0,24,63")?, [0, 24, 63]);
        assert_eq!(parse_layers("63")?, [63]);
        for invalid in ["", "64", "0-64", "30-24", "0,,1", "4,4", "7,3", "0-2,5"] {
            assert!(parse_layers(invalid).is_err(), "{invalid}");
        }
        Ok(())
    }
}
