//! Private canonical input identities and a path-free, bounded W8 capture plan.

#[cfg(feature = "linalg")]
mod handoff;
mod timing;

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::identity::{Hasher, is_lower_hex};

const MODEL_REPRESENTATION: &str = "Bonsai-2.5-PQ2_0";
pub(crate) const BONSAI_25_MODEL_LOCK: &str =
    include_str!("../../../config/bonsai-2-5-27b.lock.json");
const EXECUTION_PROFILE: &str = "experimental-ffn-cpu-scalar-unfused-v1";
const STUDENT_PROFILE: &str = "experimental-ffn-group-omission-cpu-scalar-unfused-v1";
const INPUT_BASIS: &str = "original-ffn-normalized-input";
const TARGET_BASIS: &str = "teacher-minus-retained-ffn-branch";
const VOCAB_SIZE: u32 = 248_320;
const MAX_INPUT_TOKENS: usize = 16_384;
const MAX_RENDER_BYTES: usize = 64 * 1024;
const MAX_CASES: usize = 96;
const MAX_CAPTURE_SEQUENCES: usize = 16;
const MAX_CAPTURE_ROWS: usize = 64;
const MAX_EVALUATED_TOKENS: usize = 256;

#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "kebab-case", deny_unknown_fields)]
enum Request {
    Identify(Identify),
    Plan(Box<Plan>),
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Identify {
    schema_version: u32,
    rendered_input: String,
    token_ids: Vec<u32>,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Plan {
    schema_version: u32,
    source: Source,
    held_out_packet_sha256: String,
    cases: Vec<Case>,
    capture: Capture,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Source {
    model_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    weight_representation: Option<String>,
    runtime_sha256: String,
    runtime_source_commit: String,
    template_sha256: String,
    tokenizer_metadata_sha256: String,
    adapter_sha256: Option<String>,
    adapter_scale_bits: String,
    graph_identity: String,
    execution_profile: String,
}

#[derive(Clone, Copy, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "kebab-case")]
enum Split {
    Fit,
    Development,
    HeldOut,
}

#[derive(Clone, Copy, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "kebab-case")]
enum Category {
    Dialogue,
    CreativeProse,
    Instructions,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
enum ReasoningEffort {
    Low,
    Medium,
    XHigh,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Case {
    sample_id: String,
    group_id: String,
    split: Split,
    category: Category,
    rendered_input_sha256: String,
    token_ids_sha256: String,
    token_count: usize,
    history_turns: u8,
    contains_unicode: bool,
    enable_thinking: bool,
    reasoning_effort: Option<ReasoningEffort>,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Capture {
    layer: u8,
    omitted_groups: Vec<u8>,
    sequences: Vec<Sequence>,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Sequence {
    sample_id: String,
    group_id: String,
    split: Split,
    token_ids: Vec<u32>,
    capture_token_indices: Vec<usize>,
}

#[derive(Default)]
struct Coverage {
    categories: BTreeSet<Category>,
    short: bool,
    history: bool,
    unicode: bool,
}

fn capture_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
}

fn digest(domain: &[u8], bytes: &[u8]) -> crate::Result<String> {
    let mut hasher = Hasher::new()?;
    hasher.update(domain)?;
    hasher.update(bytes)?;
    hasher.finalize_hex()
}

pub(super) fn token_digest(tokens: &[u32]) -> crate::Result<String> {
    if !(1..=MAX_INPUT_TOKENS).contains(&tokens.len())
        || tokens.iter().any(|&token| token >= VOCAB_SIZE)
    {
        return Err(
            "Calibration token IDs exceed the supported sequence or vocabulary bounds.".into(),
        );
    }
    let bytes: Vec<_> = tokens
        .iter()
        .flat_map(|token| token.to_le_bytes())
        .collect();
    digest(b"bonsai-calibration-token-ids-u32-le-v1\0", &bytes)
}

impl Identify {
    fn receipt(&self) -> crate::Result<Value> {
        if self.schema_version != 1 || !(1..=MAX_RENDER_BYTES).contains(&self.rendered_input.len())
        {
            return Err(
                "Calibration input identity requires schema 1 and a bounded UTF-8 render.".into(),
            );
        }
        Ok(json!({
            "schemaVersion": 1,
            "kind": "bonsai-calibration-input-identity",
            "renderedInputSha256": digest(b"bonsai-calibration-rendered-utf8-v1\0", self.rendered_input.as_bytes())?,
            "tokenIdsSha256": token_digest(&self.token_ids)?,
            "tokenCount": self.token_ids.len(),
            "containsUnicode": !self.rendered_input.is_ascii()
        }))
    }
}

pub(crate) fn current_model_matches(representation: &str, sha256: &str) -> bool {
    let variant = match representation {
        "Bonsai-2.5-PQ2_0" => "pq2",
        "Bonsai-2.5-PTQ1_0" => "ptq1",
        _ => return false,
    };
    serde_json::from_str::<Value>(BONSAI_25_MODEL_LOCK)
        .ok()
        .is_some_and(|lock| {
            let entry = &lock["variants"][variant];
            entry["representation"] == representation && entry["sha256"] == sha256
        })
}

impl Plan {
    fn representation(&self) -> crate::Result<&str> {
        match (
            self.schema_version,
            self.source.weight_representation.as_deref(),
        ) {
            (1, None) => Ok(MODEL_REPRESENTATION),
            (2, Some(rep @ ("Bonsai-2.5-PQ2_0" | "Bonsai-2.5-PTQ1_0"))) => Ok(rep),
            _ => Err(
                "Require the legacy PQ2 schema or an explicit schema-2 Bonsai 2.5 representation."
                    .into(),
            ),
        }
    }

    fn validate_source(&self) -> crate::Result<()> {
        let source = &self.source;
        let valid_adapter = match source.adapter_sha256.as_deref() {
            None => source.adapter_scale_bits == "00000000",
            Some(sha) => {
                self.schema_version == 2
                    && is_lower_hex(sha, 64)
                    && is_lower_hex(&source.adapter_scale_bits, 8)
                    && u32::from_str_radix(&source.adapter_scale_bits, 16)
                        .is_ok_and(|bits| (0.0..=2.0).contains(&f32::from_bits(bits)))
            }
        };
        if !current_model_matches(self.representation()?, &source.model_sha256)
            || !valid_adapter
            || source.execution_profile != EXECUTION_PROFILE
            || source.graph_identity.trim().is_empty()
            || source.graph_identity.len() > 1024
            || source.graph_identity.chars().any(char::is_control)
            || !is_lower_hex(&source.runtime_source_commit, 40)
            || [
                &source.model_sha256,
                &source.runtime_sha256,
                &source.template_sha256,
                &source.tokenizer_metadata_sha256,
                &self.held_out_packet_sha256,
            ]
            .iter()
            .any(|hash| !is_lower_hex(hash, 64))
        {
            return Err("Calibration requires the locked teacher representation, adapter binding and canonical source identities.".into());
        }
        Ok(())
    }

    fn validate_cases(&self) -> crate::Result<BTreeMap<&str, &Case>> {
        let mut samples = BTreeMap::new();
        let mut groups = BTreeMap::new();
        let mut renders = BTreeMap::new();
        let mut tokens = BTreeMap::new();
        let mut coverage = BTreeMap::<Split, Coverage>::new();
        if self.cases.len() > MAX_CASES {
            return Err("Calibration case count exceeds its bound.".into());
        }
        for case in &self.cases {
            if !capture_id(&case.sample_id)
                || !capture_id(&case.group_id)
                || !is_lower_hex(&case.rendered_input_sha256, 64)
                || !is_lower_hex(&case.token_ids_sha256, 64)
                || !(1..=MAX_INPUT_TOKENS).contains(&case.token_count)
                || case.history_turns > 16
                || (!case.enable_thinking && case.reasoning_effort.is_some())
                || samples.insert(case.sample_id.as_str(), case).is_some()
            {
                return Err(
                    "Invalid or repeated calibration case identity, history or thinking settings."
                        .into(),
                );
            }
            if groups
                .insert(&case.group_id, (case.split, case.category))
                .is_some_and(|previous| previous != (case.split, case.category))
            {
                return Err(
                    "A calibration content group has multiple split or category owners.".into(),
                );
            }
            for (seen, hash) in [
                (&mut renders, &case.rendered_input_sha256),
                (&mut tokens, &case.token_ids_sha256),
            ] {
                if seen
                    .insert(hash, case.split)
                    .is_some_and(|split| split != case.split)
                {
                    return Err(
                        "An exact canonical render or token sequence crosses calibration splits."
                            .into(),
                    );
                }
            }
            let coverage = coverage.entry(case.split).or_default();
            coverage.categories.insert(case.category);
            coverage.short |= case.history_turns == 0;
            coverage.history |= case.history_turns > 0;
            coverage.unicode |= case.contains_unicode;
        }
        if coverage.len() != 3
            || coverage.values().any(|entry| {
                entry.categories.len() != 3 || !entry.short || !entry.history || !entry.unicode
            })
        {
            return Err("Every calibration split needs dialogue, creative prose, instructions, Unicode, and short and prior-turn cases.".into());
        }
        Ok(samples)
    }

    fn validate_capture(&self, samples: &BTreeMap<&str, &Case>) -> crate::Result<(usize, usize)> {
        let capture = &self.capture;
        if capture.layer >= 64
            || !(1..=MAX_CAPTURE_SEQUENCES).contains(&capture.sequences.len())
            || !(1..17).contains(&capture.omitted_groups.len())
            || capture.omitted_groups.iter().any(|group| *group >= 17)
            || capture
                .omitted_groups
                .windows(2)
                .any(|pair| pair[0] >= pair[1])
        {
            return Err(
                "Select one bounded W8 site and sorted distinct whole Hadamard groups.".into(),
            );
        }
        let mut selected = BTreeSet::new();
        let mut prefixes = BTreeMap::new();
        let mut rows = BTreeMap::<Split, usize>::new();
        let mut evaluated_tokens = 0;
        let mut retained_rows = 0;
        for sequence in &capture.sequences {
            let case = samples
                .get(sequence.sample_id.as_str())
                .filter(|case| case.split != Split::HeldOut)
                .ok_or("Capture can select only manifest fit and development cases.")?;
            let token_count = sequence.token_ids.len();
            let indices = &sequence.capture_token_indices;
            if !selected.insert(&sequence.sample_id)
                || sequence.group_id != case.group_id
                || sequence.split != case.split
                || token_count > MAX_EVALUATED_TOKENS / 2
                || token_count != case.token_count
                || token_digest(&sequence.token_ids)? != case.token_ids_sha256
                || !(1..=MAX_CAPTURE_ROWS).contains(&indices.len())
                || indices.iter().any(|&index| index >= token_count)
                || indices.windows(2).any(|pair| pair[0] >= pair[1])
            {
                return Err("Capture needs unique case bindings, exact manifest tokens and sorted bounded row positions.".into());
            }
            for &index in indices {
                if prefixes
                    .insert(&sequence.token_ids[..=index], case.split)
                    .is_some_and(|previous| previous != case.split)
                {
                    return Err(
                        "A captured token prefix crosses fit and development splits.".into(),
                    );
                }
            }
            evaluated_tokens += 2 * token_count;
            retained_rows += indices.len();
            *rows.entry(case.split).or_default() += indices.len();
        }
        if evaluated_tokens > MAX_EVALUATED_TOKENS
            || retained_rows > MAX_CAPTURE_ROWS
            || rows.get(&Split::Fit).copied().unwrap_or_default() < 2
            || !rows.contains_key(&Split::Development)
        {
            return Err(
                "Capture exceeds the W8 two-pass token/row bounds or lacks fit/development rows."
                    .into(),
            );
        }
        Ok((evaluated_tokens, retained_rows))
    }

    fn receipt(&self) -> crate::Result<Value> {
        self.validate_source()?;
        let samples = self.validate_cases()?;
        let (evaluated_tokens, retained_rows) = self.validate_capture(&samples)?;
        let bytes = serde_json::to_vec(self).map_err(|error| error.to_string())?;
        Ok(json!({
            "schemaVersion": self.schema_version,
            "kind": "bonsai-calibration-manifest-plan",
            "manifestSha256": digest(b"bonsai-calibration-manifest-v1\0", &bytes)?,
            "modelSha256": self.source.model_sha256,
            "weightRepresentation": self.representation()?,
            "heldOutPacketSha256": self.held_out_packet_sha256,
            "caseCount": self.cases.len(),
            "capture": {
                "captureKind": "ffn-group-omission",
                "layer": self.capture.layer,
                "omittedGroups": self.capture.omitted_groups,
                "inputBasis": INPUT_BASIS,
                "targetBasis": TARGET_BASIS,
                "studentExecutionProfile": STUDENT_PROFILE,
                "sequenceCount": self.capture.sequences.len(),
                "evaluatedTokens": evaluated_tokens,
                "retainedRows": retained_rows
            }
        }))
    }
}

/// Hash a canonical input privately or validate a reviewed calibration manifest
/// and its selected, model-free capture plan.
///
/// # Errors
/// Rejects invalid schema, source identity, split overlap, coverage or capture bounds.
pub fn run(request: Value) -> crate::Result<Value> {
    if request["operation"] == "check-ffn-timing" {
        return timing::run(request);
    }
    #[cfg(feature = "linalg")]
    if request["operation"] == "plan-fit" {
        return handoff::plan_fit(request);
    }
    #[cfg(feature = "linalg")]
    if request["operation"] == "compose-recovery" {
        return handoff::compose_recovery(request);
    }
    #[cfg(all(feature = "linalg", windows))]
    if request["operation"] == "activate-recovery" {
        return handoff::activate_recovery(request);
    }
    #[cfg(all(feature = "linalg", windows))]
    if request["operation"] == "activate-omission" {
        return handoff::activate_omission(request);
    }
    #[cfg(feature = "linalg")]
    if request["operation"] == "check-probe" {
        return handoff::check_probe(request);
    }
    #[cfg(all(feature = "linalg", windows))]
    if request["operation"] == "supervise-probe" {
        return handoff::supervise_probe(request);
    }
    #[cfg(feature = "linalg")]
    if matches!(
        request["operation"].as_str(),
        Some("fit-capture" | "check-replay")
    ) {
        return handoff::run(request);
    }
    if request["operation"] == "plan" {
        let capture = &request["capture"];
        let object_array = |value: &Value| {
            value
                .as_array()
                .is_some_and(|items| items.iter().all(Value::is_object))
        };
        if !request["source"].is_object()
            || !object_array(&request["cases"])
            || !capture.is_object()
            || !object_array(&capture["sequences"])
        {
            return Err("Calibration plan records must use named object fields.".into());
        }
    }
    match serde_json::from_value(request)
        .map_err(|_| "Invalid calibration manifest request fields or types.")?
    {
        Request::Identify(request) => request.receipt(),
        Request::Plan(request) => request.receipt(),
    }
}

#[cfg(test)]
mod tests;
