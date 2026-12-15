//! Offline common-prefix comparison of locked Bonsai 2.5 forward captures.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{decode, integer, native, read_match, require, text};
use crate::identity::{is_lower_hex, sha256};

pub(super) const MODEL_LOCK: &str = include_str!("../../../../config/bonsai-2-5-27b.lock.json");
pub(super) const LOGIT_COUNT: u64 = 248_320;
const LOGIT_BYTES: u64 = LOGIT_COUNT * 4;
const MAX_TOKENS: usize = 16;
const MAX_STDOUT_BYTES: u64 = 65_536;

mod sampled_continuation;
mod steering;
mod trajectory;
pub use sampled_continuation::compare as compare_sampled_continuation;
pub use trajectory::compare as compare_greedy_trajectory;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Request {
    schema_version: u32,
    sample_id: String,
    category: Category,
    rendered_input_sha256: String,
    tokenizer_metadata_sha256: String,
    template_sha256: String,
    token_ids: Vec<u32>,
    greedy_steps: Option<usize>,
    reference: Arm,
    candidate: Arm,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub(super) enum Category {
    Dialogue,
    CreativeProse,
    Instructions,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Arm {
    directory: PathBuf,
    stdout_sha256: String,
    checker_sha256: String,
    prism_source_commit: String,
    variant: Variant,
    residual_direction_path: Option<PathBuf>,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Variant {
    Pq2,
    Ptq1,
}

impl Variant {
    const fn key(&self) -> &'static str {
        match self {
            Self::Pq2 => "pq2",
            Self::Ptq1 => "ptq1",
        }
    }
}

struct Capture {
    receipt: Value,
    steps: Vec<Value>,
    unsteered_graph: String,
}

const FORWARD_ADAPTER_KEYS: [&str; 3] = [
    "multiRankAdapterSha256",
    "multiRankAdapterScaleBits",
    "multiRankAdapterMaxRank",
];
const ADAPTER_KEYS: [&str; 3] = ["sha256", "scaleBits", "maxRank"];

fn bind_adapter(record: &Value, adapter: &Value, keys: [&str; 3]) -> crate::Result<()> {
    require(
        keys.into_iter()
            .zip(ADAPTER_KEYS)
            .all(|(field, key)| record.get(field) == adapter.get(key)),
        "Forward step adapter identity differs from the loaded adapter.",
    )
}

fn adapter_receipt(record: Option<&Value>, model: &Value) -> crate::Result<Value> {
    let Some(record) = record else {
        return Ok(Value::Null);
    };
    let sha256 = text(record, "multi_rank_adapter_sha256")?;
    let scale = text(record, "multi_rank_scale_bits")?;
    let rank = integer(record, "multi_rank_max_rank")?;
    require(
        record["event"] == "multi-rank-adapter-loaded"
            && record["model_sha256"] == model["sha256"]
            && record["weight_representation"] == model["representation"]
            && is_lower_hex(sha256, 64)
            && is_lower_hex(scale, 8)
            && u32::from_str_radix(scale, 16)
                .is_ok_and(|bits| (0.0..=2.0).contains(&f32::from_bits(bits)))
            && rank > 0,
        "Forward capture adapter identity differs from its loaded artifact.",
    )?;
    Ok(json!({"sha256": sha256, "scaleBits": scale, "maxRank": rank}))
}

impl Arm {
    fn records(&self, limit: u64) -> crate::Result<Vec<Value>> {
        require(
            is_lower_hex(&self.stdout_sha256, 64)
                && is_lower_hex(&self.checker_sha256, 64)
                && is_lower_hex(&self.prism_source_commit, 40),
            "Forward capture requires canonical producer and stdout identities.",
        )?;
        crate::bounded_input::validate_plain_absolute(&self.directory)?;
        super::directory(&self.directory)?;
        let stdout = read_match(
            &self.directory.join("stdout.txt"),
            limit,
            None,
            Some(&self.stdout_sha256),
        )?;
        std::str::from_utf8(&stdout)
            .map_err(|_| "Forward capture stdout must be UTF-8.")?
            .lines()
            .map(|line| {
                decode(line.as_bytes()).map_err(|_| "Malformed forward capture record.".into())
            })
            .collect()
    }

    fn bind_capture(
        &self,
        model: &Value,
        records: &[Value],
        steps: Vec<Value>,
        adapter_keys: [&str; 3],
    ) -> crate::Result<Capture> {
        let weights = &records[0];
        let (loads, projection) = match records.split_last() {
            Some((event, rest)) if event["event"] == "residual-projection-loaded" => {
                (rest, Some(event))
            }
            _ => (records, None),
        };
        require(
            matches!(loads.len(), 1 | 2),
            "Unexpected forward capture load events.",
        )?;
        let adapter = adapter_receipt(loads.get(1), model)?;
        require(
            weights["event"] == "weights-loaded"
                && weights["model_sha256"] == model["sha256"]
                && weights["model_bytes"] == model["bytes"]
                && weights["weight_representation"] == model["representation"],
            "Forward capture requires the selected locked Bonsai 2.5 weights.",
        )?;
        let graph = text(&steps[0], "identity")?;
        let backend = text(&steps[0], "backend_requested")?;
        let workers = integer(&steps[0], "row_workers")?;
        let model_sha256 = text(model, "sha256")?;
        require(
            graph.len() <= 1024
                && graph
                    .strip_prefix(model_sha256)
                    .is_some_and(|rest| rest.starts_with(':'))
                && !graph.chars().any(char::is_control)
                && ["auto", "scalar", "neon"].contains(&backend)
                && (1..=18).contains(&workers),
            "Unsupported forward graph identity, CPU backend or row-worker count.",
        )?;
        for step in &steps {
            require(
                step["logit_count"] == LOGIT_COUNT
                    && step["identity"] == graph
                    && step["backend_requested"] == backend
                    && step["row_workers"] == workers,
                "Forward capture vocabulary, graph or CPU controls differ.",
            )?;
            bind_adapter(step, &adapter, adapter_keys)?;
        }
        let graph_sha256 = sha256(graph.as_bytes());
        require(
            !graph_sha256.is_empty(),
            "Could not hash the forward graph identity.",
        )?;
        let mut receipt = json!({
            "stdoutSha256": self.stdout_sha256,
            "checkerSha256": self.checker_sha256,
            "prismSourceCommit": self.prism_source_commit,
            "modelSha256": model_sha256,
            "weightRepresentation": model["representation"],
            "graphIdentitySha256": graph_sha256,
            "backendRequested": backend,
            "rowWorkers": workers,
            "adapter": adapter,
        });
        let unsteered_graph = steering::bind(
            self.residual_direction_path.as_deref(),
            projection,
            model,
            graph,
            &mut receipt,
        )?;
        Ok(Capture {
            receipt,
            steps,
            unsteered_graph,
        })
    }

    fn capture(&self, model: &Value, tokens: &[u32]) -> crate::Result<Capture> {
        let mut records = self.records(MAX_STDOUT_BYTES)?;
        require(
            matches!(records.len().checked_sub(tokens.len()), Some(1..=3)),
            "Forward capture has missing or unexpected records.",
        )?;
        let steps = records.split_off(records.len() - tokens.len());
        for (position, (&token, step)) in tokens.iter().zip(&steps).enumerate() {
            require(
                step["event"] == "forward-step"
                    && step["position"] == position
                    && step["input_token"] == token,
                "Forward capture token order differs.",
            )?;
        }
        self.bind_capture(model, &records, steps, FORWARD_ADAPTER_KEYS)
    }

    fn logits(&self, step: &Value, position: usize) -> crate::Result<Vec<f64>> {
        let file_name = format!("logits-{position}.f32le");
        let artifact = &step["logits"];
        let digest = text(artifact, "sha256")?;
        require(
            artifact["role"] == "logits-snapshot"
                && artifact["name"] == file_name
                && artifact["bytes"] == LOGIT_BYTES
                && is_lower_hex(digest, 64),
            "Invalid forward full-vocabulary logit snapshot identity.",
        )?;
        let bytes = read_match(
            &self.directory.join(file_name),
            LOGIT_BYTES,
            Some(LOGIT_BYTES),
            Some(digest),
        )?;
        native::validate_greedy(&bytes, integer(step, "greedy_token")?)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&bytes| f64::from(f32::from_le_bytes(bytes)))
            .collect())
    }
}

pub(super) fn validate_sample_identities(
    schema_version: u32,
    sample_id: &str,
    rendered_input_sha256: &str,
    tokenizer_metadata_sha256: &str,
    template_sha256: &str,
) -> crate::Result<()> {
    require(
        schema_version == 1
            && (1..=128).contains(&sample_id.len())
            && sample_id
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
            && [
                rendered_input_sha256,
                tokenizer_metadata_sha256,
                template_sha256,
            ]
            .iter()
            .all(|digest| is_lower_hex(digest, 64)),
        "Comparison requires schema 1 and canonical input identities.",
    )
}

impl Request {
    fn parse(value: Value) -> crate::Result<Self> {
        require(
            value.is_object() && value["reference"].is_object() && value["candidate"].is_object(),
            "Comparison request and both capture arms must be JSON objects.",
        )?;
        serde_json::from_value(value).map_err(|_| "Invalid capture comparison request.".into())
    }

    fn validate_identities(&self) -> crate::Result<()> {
        validate_sample_identities(
            self.schema_version,
            &self.sample_id,
            &self.rendered_input_sha256,
            &self.tokenizer_metadata_sha256,
            &self.template_sha256,
        )
    }
}

/// Compares exact retained `swift_model_check forward` rows on one common token sequence.
///
/// # Errors
/// Rejects invalid or oversized inputs, gapped or mismatched captures, and changed logits.
pub fn compare(request: Value) -> crate::Result<Value> {
    require(
        request.get("greedySteps").is_none(),
        "Teacher-forced comparison requires an explicit common token sequence.",
    )?;
    let request = Request::parse(request)?;
    request.validate_identities()?;
    require(
        (2..=MAX_TOKENS).contains(&request.token_ids.len()),
        "Teacher-forced comparison requires 2–16 tokens.",
    )?;
    let tokens_sha256 = crate::calibration_manifest::token_digest(&request.token_ids)?;
    let model_lock: Value = serde_json::from_str(MODEL_LOCK).map_err(|error| error.to_string())?;
    let capture = |arm: &Arm| {
        arm.capture(
            &model_lock["variants"][arm.variant.key()],
            &request.token_ids,
        )
    };
    let reference = capture(&request.reference)?;
    let candidate = capture(&request.candidate)?;
    steering::check_controls(&reference, &candidate)?;
    let mut rows = Vec::with_capacity(request.token_ids.len());
    let mut top1_agreements = 0_usize;
    let mut max_kl = 0.0_f64;
    for (position, (left, right)) in reference.steps.iter().zip(&candidate.steps).enumerate() {
        let reference_logits = request.reference.logits(left, position)?;
        let candidate_logits = request.candidate.logits(right, position)?;
        let kl = crate::calibration_metrics::kl_divergence_from_logits(
            &reference_logits,
            &candidate_logits,
        )?;
        max_kl = max_kl.max(kl);
        let top1_agrees = left["greedy_token"] == right["greedy_token"];
        top1_agreements += usize::from(top1_agrees);
        rows.push(json!({
            "position": position,
            "top1Agrees": top1_agrees,
            "klNats": kl,
            "referenceLogitsSha256": left["logits"]["sha256"],
            "candidateLogitsSha256": right["logits"]["sha256"],
        }));
    }
    let mut report = json!({
        "schemaVersion": 1,
        "kind": "bonsai-25-teacher-forced-comparison",
        "sampleId": request.sample_id,
        "category": request.category,
        "renderedInputSha256": request.rendered_input_sha256,
        "tokenizerMetadataSha256": request.tokenizer_metadata_sha256,
        "templateSha256": request.template_sha256,
        "tokenIdsSha256": tokens_sha256,
        "tokenCount": rows.len(),
        "top1Agreements": top1_agreements,
        "maximumKlNats": max_kl,
        "reference": reference.receipt,
        "candidate": candidate.receipt,
        "positions": rows,
    });
    steering::report_parity(&mut report);
    Ok(report)
}

#[cfg(test)]
mod tests;
