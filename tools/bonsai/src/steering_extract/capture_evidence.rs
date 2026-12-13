//! Match the bytes used for extraction to the producer's residual-capture receipts.
use std::collections::BTreeSet;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{CaptureData, read_validated_binary};
use crate::identity::{is_lower_hex, sha256};

/// SB2CAP01 has no site field. Bind every row to its checker event,
/// invocation and the independently pinned site before fitting.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub(super) enum CaptureSite {
    #[default]
    PostBlock,
    FfnDown,
    Attention,
}

impl CaptureSite {
    pub(super) fn validate_origin(
        self,
        graph_identity: &str,
        residual_direction_loaded: Option<bool>,
    ) -> crate::Result<()> {
        if self != Self::PostBlock
            && (residual_direction_loaded != Some(false)
                || graph_identity.contains(":residual-proj-"))
        {
            return Err("Writer capture requires an unsteered graph and invocation.".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum CaptureRole {
    Positive,
    Negative,
    Preserve,
}

impl CaptureRole {
    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::Positive => "positiveCapturePaths",
            Self::Negative => "negativeCapturePaths",
            Self::Preserve => "preserveCapturePaths",
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ReceiptPin {
    path: PathBuf,
    sha256: String,
    /// Frozen independently of the producer receipt, from the rendered input.
    prompt_tokens_sha256: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct CaptureEvidence {
    pub(super) model_sha256: String,
    #[serde(default)]
    pub(super) capture_site: CaptureSite,
    checker_sha256: String,
    graph_identity: String,
    backend: String,
    row_workers: u8,
    positive: Vec<ReceiptPin>,
    negative: Vec<ReceiptPin>,
    #[serde(default)]
    preserve: Vec<ReceiptPin>,
}

impl CaptureEvidence {
    pub(super) fn validate_mask(&self, mask: u8) -> crate::Result<()> {
        let expected = match self.capture_site {
            CaptureSite::PostBlock => return Ok(()),
            CaptureSite::FfnDown => 8,
            // A layer has either a full-attention or recurrent writer.
            CaptureSite::Attention => 2 | 4,
        };
        if mask != expected {
            return Err(format!("Writer captureSite requires siteMask {expected}."));
        }
        Ok(())
    }

    fn pins(&self, role: CaptureRole) -> &[ReceiptPin] {
        match role {
            CaptureRole::Positive => &self.positive,
            CaptureRole::Negative => &self.negative,
            CaptureRole::Preserve => &self.preserve,
        }
    }
}

// The pipeline summary and checker event carry additional budget, power and diagnostic fields.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Summary {
    schema_version: u32,
    kind: String,
    operation: String,
    print_request_only: bool,
    capture_invocation: Invocation,
    capture: Event,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Invocation {
    #[serde(default)]
    capture_site: CaptureSite,
    residual_direction_loaded: Option<bool>,
    checker_sha256: String,
    prompt_tokens_sha256: String,
    backend: String,
    row_workers: u8,
}

#[derive(Deserialize)]
struct Event {
    event: String,
    #[serde(default, rename = "captureSite")]
    capture_site: CaptureSite,
    model_sha256: String,
    identity: String,
    sha256: String,
    bytes: usize,
    dim: u32,
    layers: Vec<u32>,
    #[serde(rename = "tokenCount")]
    token_count: usize,
    #[serde(rename = "promptTokenCount")]
    prompt_token_count: usize,
}

pub(super) struct CaptureInventory<'a> {
    evidence: Option<&'a CaptureEvidence>,
    captures: BTreeSet<String>,
    prompts: BTreeSet<String>,
    records: Vec<Value>,
}

impl<'a> CaptureInventory<'a> {
    pub(super) fn new(evidence: Option<&'a CaptureEvidence>) -> crate::Result<Self> {
        if let Some(e) = evidence
            && (!is_lower_hex(&e.model_sha256, 64)
                || !is_lower_hex(&e.checker_sha256, 64)
                || e.graph_identity.trim().is_empty()
                || !matches!(e.backend.as_str(), "auto" | "neon" | "scalar")
                || e.row_workers > 18)
        {
            return Err(
                "captureEvidence requires valid model, checker and execution identities.".into(),
            );
        }
        Ok(Self {
            evidence,
            captures: BTreeSet::new(),
            prompts: BTreeSet::new(),
            records: Vec::new(),
        })
    }

    pub(super) fn check_count(&self, role: CaptureRole, count: usize) -> crate::Result<()> {
        if self.evidence.is_some_and(|e| e.pins(role).len() != count) {
            return Err(format!(
                "{} must have one pinned receipt per capture.",
                role.label()
            ));
        }
        Ok(())
    }

    pub(super) fn record(
        &mut self,
        role: CaptureRole,
        index: usize,
        bytes: &[u8],
        cap: &CaptureData,
    ) -> crate::Result<()> {
        let digest = sha256(bytes);
        if !is_lower_hex(&digest, 64) || !self.captures.insert(digest.clone()) {
            return Err("Missing or repeated SB2CAP01 content digest in extraction inputs.".into());
        }
        let mut record = json!({"role": role, "sha256": digest});
        if let Some(e) = self.evidence {
            let pin = &e.pins(role)[index];
            let summary = read_validated_binary(&pin.path, 1_048_576, "capture receipt")?;
            if !is_lower_hex(&pin.sha256, 64) || sha256(&summary) != pin.sha256 {
                return Err("Capture receipt differs from its pinned SHA-256.".into());
            }
            let summary: Summary = crate::bounded_input::read_json_bytes(&summary)?;
            let event = summary.capture;
            let invocation = summary.capture_invocation;
            if event.capture_site != e.capture_site || invocation.capture_site != e.capture_site {
                return Err(
                    "Capture event or invocation differs from the pinned captureSite.".into(),
                );
            }
            e.capture_site
                .validate_origin(&event.identity, invocation.residual_direction_loaded)?;
            if event.token_count != 1 || cap.per_layer_vectors[0].len() != 1 {
                return Err("Pinned residual capture requires only the final prompt token.".into());
            }
            if summary.schema_version != 1
                || summary.kind != "weight-editing-steering-pipeline-receipt"
                || summary.operation != "capture"
                || summary.print_request_only
                || event.event != "residual-capture"
                || event.identity != e.graph_identity
                || event.model_sha256 != e.model_sha256
                || invocation.checker_sha256 != e.checker_sha256
                || invocation.backend != e.backend
                || invocation.row_workers != e.row_workers
                || event.sha256 != digest
                || event.bytes != bytes.len()
                || event.dim != cap.dim
                || event.layers != cap.layer_indices
                || !(1..=8192).contains(&event.prompt_token_count)
            {
                return Err("Capture producer, graph, invocation or SB2CAP01 bytes differ from the declared evidence.".into());
            }
            if !is_lower_hex(&pin.prompt_tokens_sha256, 64)
                || invocation.prompt_tokens_sha256 != pin.prompt_tokens_sha256
                || !self.prompts.insert(invocation.prompt_tokens_sha256.clone())
            {
                return Err("Capture prompt token digest is invalid, repeated or differs from its independent pin.".into());
            }
            record["receiptSha256"] = json!(pin.sha256);
            record["promptTokensSha256"] = json!(invocation.prompt_tokens_sha256);
            record["promptTokenCount"] = json!(event.prompt_token_count);
        }
        self.records.push(record);
        Ok(())
    }

    pub(super) fn receipt(self) -> Value {
        json!({
            "producer": self.evidence.map(|e| json!({
                "checkerSha256": e.checker_sha256, "modelSha256": e.model_sha256,
                "captureSite": e.capture_site,
                "graphIdentity": e.graph_identity, "backend": e.backend, "rowWorkers": e.row_workers
            })),
            "captures": self.records
        })
    }
}
