//! Independent, bounded intake of complete full-token FFN attribution receipts.

use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::{Value, json};

use super::{VOCAB_SIZE, current_model_matches, is_lower_hex};
use crate::identity::sha256;

const MAX_ELAPSED_MS: f64 = 240_000.0;
const ROUNDING_TOLERANCE_MS: f64 = 1e-6;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Request {
    schema_version: u32,
    operation: String,
    receipt_path: PathBuf,
    receipt_sha256: String,
    token_ids_path: PathBuf,
    token_ids_file_sha256: String,
    source_commit: String,
    executable_sha256: String,
    model_sha256: String,
    weight_representation: String,
    graph_identity: String,
    backend_requested: String,
    requested_row_workers: usize,
    effective_row_workers: usize,
    original_deadline_unix_milliseconds: u64,
    adapter: Option<Adapter>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Adapter {
    sha256: String,
    scale_bits: String,
    max_rank: usize,
    execution_mode: String,
    storage_bytes: u64,
    execution_identity: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Token {
    entered: bool,
    committed: bool,
    evaluation_milliseconds: f64,
    layers: Vec<Layer>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Layer {
    layer: usize,
    attention: Bracket,
    ffn: Bracket,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Bracket {
    attempted: bool,
    completed: bool,
    milliseconds: f64,
}

fn read_pinned(path: &Path, digest: &str, limit: u64) -> crate::Result<Vec<u8>> {
    bonsai_artifacts::validate_external_path(path).map_err(|error| error.to_string())?;
    let bytes =
        crate::bounded_input::read_regular_file(path, limit, "FFN timing input exceeds byte cap.")?;
    if !is_lower_hex(digest, 64) || sha256(&bytes) != digest {
        return Err("FFN timing input differs from the independently pinned bytes.".into());
    }
    Ok(bytes)
}

fn valid_identity(text: &str) -> bool {
    !text.trim().is_empty() && text.len() <= 1024 && !text.chars().any(char::is_control)
}

fn valid_duration(value: f64) -> bool {
    value.is_finite() && (0.0..=MAX_ELAPSED_MS).contains(&value)
}

impl Bracket {
    fn valid(&self) -> bool {
        self.attempted && self.completed && valid_duration(self.milliseconds)
    }
}

fn adapter_matches(adapter: Option<&Adapter>, receipt: &Value) -> bool {
    match adapter {
        None => [
            "multiRankAdapterSha256",
            "multiRankAdapterMaxRank",
            "multiRankAdapterScaleBits",
            "multiRankAdapterExecutionMode",
            "multiRankAdapterStorageBytes",
            "multiRankAdapterExecutionIdentity",
        ]
        .iter()
        .all(|field| receipt.get(*field) == Some(&Value::Null)),
        Some(adapter) => {
            is_lower_hex(&adapter.sha256, 64)
                && is_lower_hex(&adapter.scale_bits, 8)
                && u32::from_str_radix(&adapter.scale_bits, 16)
                    .is_ok_and(|bits| (0.0..=2.0).contains(&f32::from_bits(bits)))
                && (1..=64).contains(&adapter.max_rank)
                && adapter.storage_bytes > 0
                && matches!(
                    adapter.execution_mode.as_str(),
                    "dense" | "sparse-a" | "auto"
                )
                && valid_identity(&adapter.execution_identity)
                && receipt["multiRankAdapterSha256"] == adapter.sha256
                && receipt["multiRankAdapterMaxRank"] == adapter.max_rank
                && receipt["multiRankAdapterScaleBits"] == adapter.scale_bits
                && receipt["multiRankAdapterExecutionMode"] == adapter.execution_mode
                && receipt["multiRankAdapterStorageBytes"] == adapter.storage_bytes
                && receipt["multiRankAdapterExecutionIdentity"] == adapter.execution_identity
        }
    }
}

fn assess(req: &Request, receipt: &Value, token_count: usize) -> crate::Result<Value> {
    if req.schema_version != 1
        || req.operation != "check-ffn-timing"
        || !(1..=16).contains(&token_count)
        || !is_lower_hex(&req.source_commit, 40)
        || !is_lower_hex(&req.executable_sha256, 64)
        || !current_model_matches(&req.weight_representation, &req.model_sha256)
        || !valid_identity(&req.graph_identity)
        || !matches!(req.backend_requested.as_str(), "auto" | "scalar" | "neon")
        || !(1..=18).contains(&req.requested_row_workers)
        || !(1..=18).contains(&req.effective_row_workers)
        || req.original_deadline_unix_milliseconds == 0
        || receipt["schemaVersion"] != 1
        || receipt["kind"] != "experimental-ffn-layer-timing-v1"
        || receipt["captureStatus"] != "returned"
        || receipt["diagnosticSucceeded"] != true
        || receipt["stage"] != "complete"
        || receipt["sourceAuthenticated"] != false
        || receipt["declaredSourceCommit"] != req.source_commit
        || receipt["executableSha256"] != req.executable_sha256
        || receipt["inputSha256"] != req.token_ids_file_sha256
        || receipt["modelSha256"] != req.model_sha256
        || receipt["weightRepresentation"] != req.weight_representation
        || receipt["graphIdentity"] != req.graph_identity
        || receipt["backendRequested"] != req.backend_requested
        || receipt["requestedRowWorkers"] != req.requested_row_workers
        || receipt["effectiveRowWorkers"] != req.effective_row_workers
        || receipt["originalDeadlineUnixMilliseconds"] != req.original_deadline_unix_milliseconds
        || receipt["requestedTokens"] != token_count
        || receipt["workload"]
            != "fixed supplied IDs; full logits on every token; no sampling, tiling or narrowed ingestion"
        || receipt["attentionScope"]
            != "input normalization and full/recurrent attention, excluding attention residual add"
        || receipt["ffnScope"]
            != "attention residual add, post-attention normalization, actual FFN/fusion/standard adapter and FFN residual add"
        || receipt["counterScope"]
            != "completed layer brackets are provisional; only token committed=true establishes graph-state commit"
        || receipt["compacted_ffn_saved_bytes"] != 0
        || receipt.get("selective_loading_identity") != Some(&Value::Null)
        || !adapter_matches(req.adapter.as_ref(), receipt)
        || receipt["performanceComparisonEligible"] != false
        || receipt["processMemoryQualified"] != false
        || receipt["answerQualityQualified"] != false
        || !receipt["loadMilliseconds"]
            .as_f64()
            .is_some_and(valid_duration)
        || !receipt["elapsedMilliseconds"]
            .as_f64()
            .is_some_and(valid_duration)
    {
        return Err(
            "FFN timing receipt is not a complete matching unmodified-graph observation.".into(),
        );
    }
    // A producer assertion is not independent evidence of the inventory.
    // Require named records before serde can interpret a positional array as
    // a Rust struct, and reject physically incompatible timing scopes.
    if receipt["tokens"].as_array().is_none_or(|tokens| {
        tokens.iter().any(|token| {
            !token.is_object()
                || token["layers"].as_array().is_none_or(|layers| {
                    layers.iter().any(|layer| {
                        !layer.is_object()
                            || !layer["attention"].is_object()
                            || !layer["ffn"].is_object()
                    })
                })
        })
    }) {
        return Err("FFN timing token/layer/bracket records must use named fields.".into());
    }
    let tokens: Vec<Token> = serde_json::from_value(receipt["tokens"].clone())
        .map_err(|_| "Invalid FFN token/layer timing inventory.")?;
    if tokens.len() != token_count {
        return Err("FFN timing receipt must contain every requested token.".into());
    }
    let mut ffn_ms = [[0.0_f64; 64]; 2];
    let mut attention_ms = [[0.0_f64; 64]; 2];
    let mut evaluation_ms = [0.0_f64; 2];
    for (index, token) in tokens.iter().enumerate() {
        let cohort = usize::from(index != 0);
        if !token.entered
            || !token.committed
            || !valid_duration(token.evaluation_milliseconds)
            || token.layers.len() != 64
        {
            return Err(
                "FFN timing requires every committed full-token 64-layer evaluation.".into(),
            );
        }
        let mut total_brackets = 0.0;
        for (layer, entry) in token.layers.iter().enumerate() {
            if entry.layer != layer || !entry.ffn.valid() || !entry.attention.valid() {
                return Err(
                    "FFN timing layer inventory is reordered, incomplete or invalid.".into(),
                );
            }
            ffn_ms[cohort][layer] += entry.ffn.milliseconds;
            attention_ms[cohort][layer] += entry.attention.milliseconds;
            total_brackets += entry.ffn.milliseconds + entry.attention.milliseconds;
        }
        // The brackets are disjoint subintervals of the complete evaluation.
        // Allow only rounding from representing exact durations as f64 ms.
        if total_brackets > token.evaluation_milliseconds + ROUNDING_TOLERANCE_MS {
            return Err("FFN and attention brackets exceed the encompassing token time.".into());
        }
        evaluation_ms[cohort] += token.evaluation_milliseconds;
    }
    // Model loading and full-token evaluations are distinct sequential
    // intervals within the producer's encompassing elapsed time. Recheck the
    // aggregate as well as individual brackets; otherwise an impossible
    // receipt with individually valid layers could nominate a false hotspot.
    let load_ms = receipt["loadMilliseconds"]
        .as_f64()
        .ok_or("Missing FFN timing load duration.")?;
    let elapsed_ms = receipt["elapsedMilliseconds"]
        .as_f64()
        .ok_or("Missing FFN timing elapsed duration.")?;
    let accounted_ms = load_ms + evaluation_ms.iter().sum::<f64>();
    if accounted_ms > elapsed_ms + ROUNDING_TOLERANCE_MS {
        return Err(
            "FFN loading and full-token evaluation exceed the encompassing elapsed time.".into(),
        );
    }
    let summarize = |cohort: usize, count: usize| {
        if count == 0 {
            return Value::Null;
        }
        let mut ranking: Vec<_> = (0..64).collect();
        ranking.sort_by(|&left, &right| {
            ffn_ms[cohort][right]
                .total_cmp(&ffn_ms[cohort][left])
                .then(left.cmp(&right))
        });
        json!({
            "tokenCount":count,
            "evaluationMilliseconds":evaluation_ms[cohort],
            "totalFfnMilliseconds":ffn_ms[cohort].iter().sum::<f64>(),
            "totalAttentionMilliseconds":attention_ms[cohort].iter().sum::<f64>(),
            "sitesByDescendingFfnMilliseconds":ranking.iter().map(|&layer|json!({
                "layer":layer,"ffnMilliseconds":ffn_ms[cohort][layer],
                "attentionMilliseconds":attention_ms[cohort][layer]
            })).collect::<Vec<_>>()
        })
    };
    Ok(json!({
        "schemaVersion":1,"kind":"bonsai-w8-full-token-attribution-admission",
        "status":"matching-complete-diagnostic-only",
        "receiptSha256":req.receipt_sha256,
        "tokenIdsFileSha256":req.token_ids_file_sha256,
        "modelSha256":req.model_sha256,"graphIdentity":req.graph_identity,
        "sourceCommit":req.source_commit,"executableSha256":req.executable_sha256,
        "weightRepresentation":req.weight_representation,"backendRequested":req.backend_requested,
        "requestedRowWorkers":req.requested_row_workers,"effectiveRowWorkers":req.effective_row_workers,
        "originalDeadlineUnixMilliseconds":req.original_deadline_unix_milliseconds,
        "loadMilliseconds":load_ms,"elapsedMilliseconds":elapsed_ms,
        "otherElapsedMilliseconds":(elapsed_ms-accounted_ms).max(0.0),
        "firstToken":summarize(0,1),
        "subsequentTokens":summarize(1,token_count-1),
        "scope":"Full-token CPU attention and FFN brackets, including adjacent residual/normalization work.",
        "ownerPowerAndTeardownRequired":true,
        "siteNominated":false,"sourceAuthenticated":false,
        "performanceQualified":false,"behaviorQualified":false,"processMemoryQualified":false
    }))
}

pub(super) fn run(value: Value) -> crate::Result<Value> {
    let req: Request =
        serde_json::from_value(value).map_err(|_| "Invalid FFN timing admission request.")?;
    let token_bytes = read_pinned(&req.token_ids_path, &req.token_ids_file_sha256, 4096)?;
    let token_ids: Vec<u32> = serde_json::from_slice(&token_bytes)
        .map_err(|_| "FFN timing token input must be a bounded integer array.")?;
    if token_ids.iter().any(|&id| id >= VOCAB_SIZE) {
        return Err("FFN timing token input exceeds the locked vocabulary.".into());
    }
    let bytes = read_pinned(&req.receipt_path, &req.receipt_sha256, 1024 * 1024)?;
    let receipt =
        crate::strict_json::decode(&bytes).map_err(|_| "Invalid FFN timing receipt JSON.")?;
    assess(&req, &receipt, token_ids.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffn_timing_binds_full_ordered_source_and_token_inventory() -> crate::Result<()> {
        let directory = crate::bounded_input::ScratchDir::new("Bonsai-Ffn-Timing-Admission")?;
        let token_ids_path = directory.join("tokens.json");
        let receipt_path = directory.join("receipt.json");
        let inputs = b"[17,42]";
        std::fs::write(&token_ids_path, inputs).map_err(|err| err.to_string())?;
        let lock: Value = serde_json::from_str(super::super::BONSAI_25_MODEL_LOCK)
            .map_err(|err| err.to_string())?;
        let tokens = (0..2)
            .map(|token| {
                json!({"entered":true,"committed":true,"evaluationMilliseconds":256.0,
                    "layers":(0..64).map(|layer| {
                        let ms = if layer == 20 + token { 2.0 } else { 1.0 };
                        json!({"layer":layer,
                            "attention":{"attempted":true,"completed":true,"milliseconds":1.0},
                            "ffn":{"attempted":true,"completed":true,"milliseconds":ms}})
                    }).collect::<Vec<_>>()})
            })
            .collect::<Vec<_>>();
        let receipt = json!({
            "schemaVersion":1,"kind":"experimental-ffn-layer-timing-v1","captureStatus":"returned",
            "diagnosticSucceeded":true,"stage":"complete","sourceAuthenticated":false,
            "declaredSourceCommit":"a".repeat(40),"executableSha256":"b".repeat(64),
            "inputSha256":sha256(inputs),"modelSha256":lock["variants"]["pq2"]["sha256"],
            "weightRepresentation":"Bonsai-2.5-PQ2_0","graphIdentity":"synthetic",
            "backendRequested":"scalar","requestedRowWorkers":1,"effectiveRowWorkers":1,
            "originalDeadlineUnixMilliseconds":1000,"requestedTokens":2,
            "workload":"fixed supplied IDs; full logits on every token; no sampling, tiling or narrowed ingestion",
            "attentionScope":"input normalization and full/recurrent attention, excluding attention residual add",
            "ffnScope":"attention residual add, post-attention normalization, actual FFN/fusion/standard adapter and FFN residual add",
            "counterScope":"completed layer brackets are provisional; only token committed=true establishes graph-state commit",
            "compacted_ffn_saved_bytes":0,"selective_loading_identity":null,
            "multiRankAdapterSha256":null,"multiRankAdapterMaxRank":null,
            "multiRankAdapterScaleBits":null,"multiRankAdapterExecutionMode":null,
            "multiRankAdapterStorageBytes":null,"multiRankAdapterExecutionIdentity":null,
            "performanceComparisonEligible":false,"processMemoryQualified":false,
            "answerQualityQualified":false,"loadMilliseconds":20.0,"elapsedMilliseconds":600.0,
            "tokens":tokens
        });
        let mut req = json!({
            "schemaVersion":1,"operation":"check-ffn-timing","receiptPath":receipt_path,
            "tokenIdsPath":token_ids_path,"tokenIdsFileSha256":sha256(inputs),
            "sourceCommit":"a".repeat(40),"executableSha256":"b".repeat(64),
            "modelSha256":lock["variants"]["pq2"]["sha256"],"weightRepresentation":"Bonsai-2.5-PQ2_0",
            "graphIdentity":"synthetic","backendRequested":"scalar","requestedRowWorkers":1,
            "effectiveRowWorkers":1,"originalDeadlineUnixMilliseconds":1000,"adapter":null
        });
        let write_receipt = |value: &Value| -> crate::Result<String> {
            let bytes = serde_json::to_vec(value).map_err(|err| err.to_string())?;
            std::fs::write(&receipt_path, &bytes).map_err(|err| err.to_string())?;
            Ok(sha256(&bytes))
        };
        req["receiptSha256"] = json!(write_receipt(&receipt)?);
        let output = run(req.clone())?;
        assert_eq!(
            output["firstToken"]["sitesByDescendingFfnMilliseconds"][0]["layer"],
            20
        );
        assert_eq!(
            output["subsequentTokens"]["sitesByDescendingFfnMilliseconds"][0]["layer"],
            21
        );
        assert_eq!(output["performanceQualified"], false);
        assert_eq!(output["otherElapsedMilliseconds"], 68.0);
        assert_eq!(output["originalDeadlineUnixMilliseconds"], 1000);
        let mut altered = receipt.clone();
        altered["tokens"][1]["layers"][0]["layer"] = json!(1);
        req["receiptSha256"] = json!(write_receipt(&altered)?);
        assert!(run(req.clone()).is_err());
        let mut altered = receipt.clone();
        altered["tokens"][1]["committed"] = json!(false);
        req["receiptSha256"] = json!(write_receipt(&altered)?);
        assert!(run(req.clone()).is_err());
        // Individually valid layer timings cannot legitimately sum to more
        // than the entire sequential load/evaluation interval.
        let mut altered = receipt.clone();
        altered["elapsedMilliseconds"] = json!(500.0);
        req["receiptSha256"] = json!(write_receipt(&altered)?);
        assert!(run(req.clone()).is_err());
        let mut altered = receipt.clone();
        altered["workload"] = json!("narrowed ingestion");
        req["receiptSha256"] = json!(write_receipt(&altered)?);
        assert!(run(req.clone()).is_err());
        let mut altered = receipt.clone();
        altered["tokens"][0]["layers"][0]["attention"] = json!([true, true, 1.0]);
        req["receiptSha256"] = json!(write_receipt(&altered)?);
        assert!(run(req.clone()).is_err());
        req["receiptSha256"] = json!(write_receipt(&receipt)?);
        req["effectiveRowWorkers"] = json!(2);
        assert!(run(req.clone()).is_err());
        req["effectiveRowWorkers"] = json!(1);
        std::fs::write(token_ids_path, b"[17,43]").map_err(|err| err.to_string())?;
        assert!(run(req).is_err());
        Ok(())
    }
}
