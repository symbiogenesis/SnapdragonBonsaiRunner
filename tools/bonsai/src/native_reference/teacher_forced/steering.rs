//! Replay the checker load event and the projection part of Prism's graph identity.
use std::path::Path;

use bonsai_cpu_policy::residual_projection::{
    MAX_SB2STR02_BYTES, RESIDUAL_HIDDEN_DIM, RESIDUAL_LAYER_COUNT, ResidualArtifactKind,
    detect_residual_artifact_kind, valid_residual_layer_band, valid_residual_threshold,
    validate_sb2str02_bytes,
};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{Capture, is_lower_hex, read_match, require};
use crate::{Result, identity::Hasher};

#[derive(Deserialize)]
struct Projection {
    residual_direction_sha256: String,
    is_v2: bool,
    alpha: f32,
    alpha_bits: String,
    norm_preserving: bool,
    layer_min: Option<u8>,
    layer_max: Option<u8>,
    threshold: Option<f32>,
}

// The graph binds a domain-separated hash of the bytes, not the file's SHA-256.
fn execution_identity(bytes: &[u8], v2: bool) -> Result<String> {
    let domain: &[u8] = if v2 {
        b"prism.residual_steering.v2"
    } else {
        b"prism.residual_projection.v1"
    };
    let mut hash = Hasher::new()?;
    let length = |slice: &[u8]| {
        u64::try_from(slice.len())
            .map(u64::to_le_bytes)
            .map_err(|e| e.to_string())
    };
    hash.update(&length(domain)?)?;
    hash.update(domain)?;
    if !v2 {
        hash.update(&u64::from(RESIDUAL_HIDDEN_DIM).to_le_bytes())?;
    }
    hash.update(&length(bytes)?)?;
    hash.update(bytes)?;
    hash.finalize_hex()
}

impl Projection {
    fn check(&self, path: &Path) -> Result<String> {
        require(
            is_lower_hex(&self.residual_direction_sha256, 64)
                && (0.0..=2.0).contains(&self.alpha)
                && !self.alpha.is_sign_negative()
                && self.alpha_bits == format!("{:08x}", self.alpha.to_bits())
                && self.layer_min.is_some() == self.layer_max.is_some()
                && valid_residual_layer_band(self.layer_min, self.layer_max)
                && self.threshold.is_none_or(|t| {
                    !self.is_v2 && valid_residual_threshold(t) && !t.is_sign_negative()
                }),
            "Invalid checker residual projection controls.",
        )?;
        crate::bounded_input::validate_plain_absolute(path)?;
        let bytes = read_match(
            path,
            MAX_SB2STR02_BYTES,
            None,
            Some(&self.residual_direction_sha256),
        )?;
        let v2 = detect_residual_artifact_kind(&bytes)? == ResidualArtifactKind::V2Bundle;
        require(
            v2 == self.is_v2,
            "Projection artifact format differs from the load event.",
        )?;
        if v2 {
            let summary = validate_sb2str02_bytes(&bytes)?;
            require(
                summary.num_layers == u32::from(RESIDUAL_LAYER_COUNT),
                "Projection bundle does not cover the model geometry.",
            )?;
        } else {
            let norm = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&word| f64::from(f32::from_le_bytes(word)).powi(2))
                .sum::<f64>()
                .sqrt();
            require((norm - 1.0).abs() <= 1e-5, "Invalid v1 unit direction.")?;
        }
        execution_identity(&bytes, v2)
    }

    fn graph_segment(&self, execution: &str) -> String {
        let version = if self.is_v2 { 2 } else { 1 };
        // swift_model_check enables all four writer sites in the outer configuration.
        let flags = if self.norm_preserving { "8f" } else { "0f" };
        let layer = |index: Option<u8>| index.map_or_else(|| "all".to_owned(), |i| i.to_string());
        let mut segment = format!(
            ":residual-proj-v{version}:{execution}:{}:{flags}:{}:{}",
            self.alpha_bits,
            layer(self.layer_min),
            layer(self.layer_max),
        );
        if let Some(tau) = self.threshold {
            segment.push_str(":tau:");
            segment.push_str(&const_hex::encode(tau.to_le_bytes()));
        }
        segment
    }
}

pub(super) fn bind(
    path: Option<&Path>,
    event: Option<&Value>,
    model: &Value,
    graph: &str,
    receipt: &mut Value,
) -> Result<String> {
    let Some((path, event)) = path.zip(event) else {
        require(
            path.is_none() && event.is_none() && !graph.contains(":residual-proj-"),
            "Residual projection requires a matching load event, residualDirectionPath and graph.",
        )?;
        return Ok(graph.to_owned());
    };
    require(
        event["model_sha256"] == model["sha256"]
            && event["weight_representation"] == model["representation"]
            && ["layer_min", "layer_max", "threshold"]
                .iter()
                .all(|key| event.get(key).is_some()),
        "Incomplete residual load event or different model.",
    )?;
    let projection: Projection =
        serde_json::from_value(event.clone()).map_err(|e| e.to_string())?;
    let execution = projection.check(path)?;
    let segment = projection.graph_segment(&execution);
    let (before, after) = graph
        .split_once(&segment)
        .ok_or("Residual projection differs from graph.")?;
    require(
        !before.contains(":residual-proj-")
            && !after.contains(":residual-proj-")
            && (after.is_empty()
                || after.starts_with(":cpu-tiled-ffn-v1:")
                || after.starts_with(":w8-selective-compacted-ffn-v1:")),
        "Unexpected residual graph suffix.",
    )?;
    receipt["residualProjection"] = json!({
        "sha256": projection.residual_direction_sha256,
        "executionIdentity": execution,
        "isV2": projection.is_v2,
        "alphaBits": projection.alpha_bits,
        "normPreserving": projection.norm_preserving,
        "layerMin": projection.layer_min,
        "layerMax": projection.layer_max,
        "threshold": projection.threshold,
    });
    Ok(format!("{before}{after}"))
}

pub(super) fn check_controls(left: &Capture, right: &Capture) -> Result<()> {
    if [&left, &right]
        .iter()
        .any(|arm| arm.receipt.get("residualProjection").is_some())
    {
        require(
            left.unsteered_graph == right.unsteered_graph
                && [
                    "checkerSha256",
                    "prismSourceCommit",
                    "backendRequested",
                    "rowWorkers",
                    "adapter",
                ]
                .iter()
                .all(|key| left.receipt[key] == right.receipt[key]),
            "Steering comparisons require identical underlying graphs, adapters, producers and CPU controls.",
        )?;
    }
    Ok(())
}

pub(super) fn report_parity(report: &mut Value) {
    let left = &report["reference"]["residualProjection"];
    let right = &report["candidate"]["residualProjection"];
    if left.is_null() && right.is_null() {
        return;
    }
    let bypass = (left.is_null() && right["alphaBits"] == "00000000")
        || (right.is_null() && left["alphaBits"] == "00000000");
    let identical = report["positions"].as_array().is_some_and(|rows| {
        !rows.is_empty()
            && rows
                .iter()
                .all(|row| row["referenceLogitsSha256"] == row["candidateLogitsSha256"])
    });
    report["steeringComparison"] = json!({
        "exactLogitParity": identical,
        "zeroScaleBypassPassed": bypass.then_some(identical),
    });
}
