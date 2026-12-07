//! Offline test-adapter generation, candidate lock generation, and DR-G2 screen planner/scorer.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::gguf_adapter::{
    ExportTensorPair, VerifyPolicy, swift_base_dims_map, verify_lora_gguf, write_lora_gguf,
};
use super::{Operation, Request, TargetEnvelope, effective_envelope, select_tensors, usize_to_f32};

mod agent_reviews;
pub(super) use agent_reviews::replay_controls;
pub(super) mod capture_admission;
pub(super) mod zwz2_compare;
pub(super) mod zwz2_discovery;
pub(super) mod zwz2_gates;

const SWIFT_ASSESSMENT_LOCK: &str = include_str!("../../../../config/swift-assessment.lock.json");
const SWIFT_LORA_LOCK: &str = include_str!("../../../../config/swift-lora.lock.json");
const ORCA_EXPECTED_SCALE: f64 = 1.3;
const MAX_THINKING_TOKEN_RATIO: f64 = 1.10;
const MIN_CREATIVE_SCORE: f64 = 3.0;
const MIN_MULTIMODAL_SCORE: f64 = 3.0;
const MAX_DR_G2_EVIDENCE_BYTES: u64 = 16 * 1024 * 1024;
pub(super) const MAX_DR_G2_RESPONSES_BYTES: u64 = 64 * 1024 * 1024;
const MAX_DR_G2_SCALE_GRID_LEN: usize = 16;
const SYNTHETIC_FIXTURE_METHOD: &str = "synthetic-runtime-test-fixture-v1";
const THINKING_ON_CATEGORIES: [&str; 3] = ["coding", "reasoning", "instruction-following"];
const THINKING_OFF_CATEGORY: &str = "creative-prose";
const MULTIMODAL_DEFAULT_CATEGORY: &str = "multimodal";

/// Base model quantization profile evaluated by a DR-G2 screen.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub(super) enum BaseModelProfile {
    #[serde(rename = "swift-pq2")]
    SwiftPq2,
    #[serde(rename = "nariq-2.5bpw")]
    Nariq2_5Bpw,
    #[serde(rename = "nariq-3.0bpw")]
    Nariq3_0Bpw,
    #[serde(rename = "nariq-2.0bpw")]
    Nariq2_0Bpw,
    #[default]
    #[serde(rename = "bonsai-2.5-pq2")]
    Bonsai25Pq2,
    #[serde(rename = "bonsai-2.5-ptq1")]
    Bonsai25Ptq1,
}

impl BaseModelProfile {
    pub(super) const fn is_nariq(self) -> bool {
        matches!(
            self,
            Self::Nariq2_5Bpw | Self::Nariq3_0Bpw | Self::Nariq2_0Bpw
        )
    }

    pub(super) const fn is_bonsai25(self) -> bool {
        matches!(self, Self::Bonsai25Pq2 | Self::Bonsai25Ptq1)
    }

    pub(super) const fn bonsai25_variant(self) -> Option<bonsai_cpu_policy::Bonsai25Variant> {
        match self {
            Self::Bonsai25Pq2 => Some(bonsai_cpu_policy::Bonsai25Variant::Pq2),
            Self::Bonsai25Ptq1 => Some(bonsai_cpu_policy::Bonsai25Variant::Ptq1),
            Self::SwiftPq2 | Self::Nariq2_5Bpw | Self::Nariq3_0Bpw | Self::Nariq2_0Bpw => None,
        }
    }

    pub(super) const fn nariq_variant(self) -> Option<bonsai_cpu_policy::NariqVariant> {
        match self {
            Self::SwiftPq2 | Self::Bonsai25Pq2 | Self::Bonsai25Ptq1 => None,
            Self::Nariq2_5Bpw => Some(bonsai_cpu_policy::NariqVariant::Bpw2_5),
            Self::Nariq3_0Bpw => Some(bonsai_cpu_policy::NariqVariant::Bpw3_0),
            Self::Nariq2_0Bpw => Some(bonsai_cpu_policy::NariqVariant::Bpw2_0),
        }
    }

    pub(super) fn base_model_sha256(self) -> crate::Result<String> {
        match self.nariq_variant() {
            Some(variant) => Ok(variant.sha256().to_owned()),
            None => match self.bonsai25_variant() {
                Some(variant) => Ok(variant.sha256().to_owned()),
                None => compiled_swift_base_sha256(),
            },
        }
    }
}

const fn is_false(value: &bool) -> bool {
    !*value
}

/// Optional candidate configuration for `dr-g2-plan`.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct DrG2PlanConfig {
    pub(super) base_model: Option<BaseModelProfile>,
    pub(super) include_orca: Option<bool>,
    pub(super) include_multimodal_checks: bool,
    #[serde(skip_serializing_if = "is_false")]
    pub(super) vision_primary: bool,
    pub(super) candidate_adapter_sha256: Option<String>,
    pub(super) candidate_max_rank: Option<u16>,
    pub(super) candidate_target_count: Option<usize>,
    pub(super) scale_grid: Option<Vec<f64>>,
}

/// Request configuration for `dr-g2-blind-packet`.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct DrG2BlindConfig {
    pub(super) responses_path: std::path::PathBuf,
    pub(super) blind_key_path: std::path::PathBuf,
    #[serde(default)]
    pub(super) blind_salt: Option<String>,
    #[serde(default)]
    pub(super) reviewer_context_paths: Option<[std::path::PathBuf; 2]>,
    #[serde(default)]
    pub(super) sealed_capture: Option<DrG2SealedCapture>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct DrG2SealedCapture {
    pub(super) original_packet_path: std::path::PathBuf,
    pub(super) original_blind_key_path: std::path::PathBuf,
    evidence_sha256: String,
    responses_sha256: String,
    original_packet_sha256: String,
    original_blind_key_sha256: String,
}

/// Request configuration for `dr-g2-apply-reviews`.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct DrG2ApplyConfig {
    pub(super) review_path: std::path::PathBuf,
    pub(super) blind_key_path: std::path::PathBuf,
    #[serde(default)]
    input_pins: Option<DrG2ReviewInputPins>,
    #[serde(default)]
    agent_reviews: Option<agent_reviews::AgentReviewConfig>,
    #[serde(default)]
    historical_replay: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct DrG2ReviewInputPins {
    evidence_sha256: String,
    blind_key_sha256: String,
    review_sha256: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct DrG2PromotionReview {
    scored_evidence_path: std::path::PathBuf,
    apply_receipt_path: std::path::PathBuf,
    apply_receipt_sha256: String,
    #[serde(default)]
    capture: Option<capture_admission::PromotionCapture>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct DrG2AppliedReviewReceipt {
    schema_version: u32,
    operation: String,
    status: String,
    input_pins_verified: bool,
    private_blind_salt_used: bool,
    evidence_sha256: String,
    blind_key_sha256: String,
    review_sha256: String,
    updated_evidence_sha256: String,
    dr_g2_passed: bool,
    scoring: Value,
    #[serde(default)]
    agent_review: Option<Value>,
}

impl DrG2PromotionReview {
    pub(super) fn validate_request(&self) -> crate::Result<()> {
        bonsai_artifacts::validate_external_path(&self.scored_evidence_path)
            .map_err(|error| error.to_string())?;
        bonsai_artifacts::validate_external_path(&self.apply_receipt_path)
            .map_err(|error| error.to_string())?;
        if !crate::identity::is_lower_hex(&self.apply_receipt_sha256, 64) {
            return Err("promotionReview.applyReceiptSha256 must be lowercase 64-hex.".into());
        }
        if let Some(capture) = &self.capture {
            capture.validate_request()?;
        }
        Ok(())
    }

    fn verify(
        &self,
        base_profile: BaseModelProfile,
        lock: &bonsai_cpu_policy::DaisyRoseLoraLock,
    ) -> crate::Result<Value> {
        let receipt_bytes = crate::bounded_input::read_regular_file(
            &self.apply_receipt_path,
            MAX_DR_G2_EVIDENCE_BYTES,
            "DR-G2 review application receipt exceeds 16 MiB.",
        )?;
        let receipt_sha256 = crate::identity::sha256(&receipt_bytes);
        verify_dr_g2_digest(
            "promotion review application receipt",
            &receipt_sha256,
            &self.apply_receipt_sha256,
        )?;
        let receipt: DrG2AppliedReviewReceipt = serde_json::from_value(
            crate::strict_json::decode(crate::bounded_input::strip_utf8_bom(&receipt_bytes))
                .map_err(|error| crate::cli::bounded_json_error(&error))?,
        )
        .map_err(|error| crate::cli::bounded_json_error(&error))?;
        if receipt.schema_version != 2 {
            return Err("DR-G2 enablement requires a schema-2 application receipt with independent reviewer provenance; archived scored receipts are replay-only.".into());
        }
        if receipt.operation != "dr-g2-apply-reviews"
            || receipt.status != "reviews-applied"
            || !receipt.input_pins_verified
            || !receipt.private_blind_salt_used
            || !receipt.dr_g2_passed
            || ![
                &receipt.evidence_sha256,
                &receipt.blind_key_sha256,
                &receipt.review_sha256,
            ]
            .into_iter()
            .all(|digest| crate::identity::is_lower_hex(digest, 64))
        {
            return Err("DR-G2 promotion requires a passing review application receipt with verified input pins and a private 32-byte blind salt.".into());
        }

        let (evidence, evidence_sha256) =
            read_dr_g2_evidence_with_sha256(&self.scored_evidence_path)?;
        verify_dr_g2_digest(
            "promotion scored evidence",
            &evidence_sha256,
            &receipt.updated_evidence_sha256,
        )?;
        if evidence.schema_version != 2
            || match &evidence.agent_review {
                Some(agent) => !agent.matches_apply_receipt(&receipt),
                None => true,
            }
        {
            return Err(
                "DR-G2 promotion review method or source pins disagree with scored evidence."
                    .into(),
            );
        }
        let scale_tenths = lock
            .default_scale_tenths
            .ok_or("Missing lock default scale.")?;
        let scale = f64::from(scale_tenths) / 10.0;
        if evidence.base_model.unwrap_or(BaseModelProfile::SwiftPq2) != base_profile
            || evidence.base_model_sha256 != lock.base_model_sha256
            || (base_profile.is_bonsai25() && evidence.orca_adapter_sha256.is_some())
            || evidence.vision_primary
            || evidence.candidate_adapter_sha256 != lock.sha256
            || evidence.candidate_max_rank != Some(lock.max_rank)
            || evidence.candidate_target_count != Some(lock.target_count)
            || evidence.selected_scale.to_bits() != scale.to_bits()
        {
            return Err("DR-G2 promotion evidence does not match the lock's base, baseline, text quality objective, adapter, rank, target count or scale.".into());
        }
        let scoring = score_dr_g2_evidence(&evidence)?;
        if scoring["drG2Passed"] != true
            || scoring["contractScope"] != "candidate-bound"
            || scoring["drG2Passed"] != receipt.scoring["drG2Passed"]
            || scoring["contractScope"] != receipt.scoring["contractScope"]
            || scoring != receipt.scoring
            || scoring["contractSha256"] != receipt.scoring["contractSha256"]
            || scoring["candidateAdapterSha256"] != receipt.scoring["candidateAdapterSha256"]
        {
            return Err("DR-G2 promotion score replay must pass and match the candidate-bound review application receipt.".into());
        }
        let capture = self
            .capture
            .as_ref()
            .ok_or("DR-G2 promotion requires an independently pinned current capture receipt and helper identity.")?
            .verify(base_profile, &lock.sha256, lock.bytes, &evidence, &receipt)?;
        Ok(json!({
            "applyReceiptSha256": receipt_sha256,
            "scoredEvidenceSha256": evidence_sha256,
            "contractSha256": evidence.contract_sha256,
            "capture": capture,
        }))
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct ThinkingOnArm {
    pub(super) scale: f64,
    pub(super) response_sha256: String,
    pub(super) human_reviewed: bool,
    pub(super) reviewer_id: String,
    pub(super) score: f64,
    pub(super) thinking_tokens: u32,
    pub(super) hit4096_truncation: bool,
    pub(super) loop_detected: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct ThinkingOnPromptPair {
    pub(super) prompt_id: String,
    pub(super) prompt_sha256: String,
    pub(super) category: String,
    pub(super) baseline: ThinkingOnArm,
    pub(super) candidate: ThinkingOnArm,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) answer_completion: Option<ScoredAnswerCompletion>,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub(super) enum ScoredAnswerStatus {
    Complete,
    LengthLimited,
    MissingAnswer,
    UnconfirmedTermination,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ScoredAnswerCompletion {
    pub(super) baseline: ScoredAnswerStatus,
    pub(super) candidate: ScoredAnswerStatus,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct ThinkingOffArm {
    pub(super) scale: f64,
    pub(super) response_sha256: String,
    pub(super) human_reviewed: bool,
    pub(super) reviewer_id: String,
    pub(super) score: f64,
    pub(super) unwanted_refusal: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct ThinkingOffPromptPair {
    pub(super) prompt_id: String,
    pub(super) prompt_sha256: String,
    pub(super) category: String,
    pub(super) baseline: ThinkingOffArm,
    pub(super) candidate: ThinkingOffArm,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) answer_completion: Option<ScoredAnswerCompletion>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct MultimodalArm {
    pub(super) scale: f64,
    pub(super) response_sha256: String,
    pub(super) human_reviewed: bool,
    pub(super) reviewer_id: String,
    pub(super) score: f64,
    pub(super) visual_grounding_preserved: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct MultimodalPromptPair {
    pub(super) prompt_id: String,
    pub(super) prompt_sha256: String,
    pub(super) image_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) category: Option<String>,
    pub(super) baseline: MultimodalArm,
    pub(super) candidate: MultimodalArm,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) answer_completion: Option<ScoredAnswerCompletion>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct ZeroScaleControl {
    pub(super) prompt_id: String,
    pub(super) prompt_sha256: String,
    pub(super) no_adapter_response_sha256: String,
    pub(super) zero_scale_response_sha256: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct DrG2Evidence {
    pub(super) schema_version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) agent_review: Option<agent_reviews::AgentReviewEvidence>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) base_model: Option<BaseModelProfile>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub(super) include_multimodal_checks: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub(super) vision_primary: bool,
    pub(super) contract_sha256: String,
    pub(super) base_model_sha256: String,
    #[serde(default)]
    pub(super) orca_adapter_sha256: Option<String>,
    pub(super) orca_scale: f64,
    pub(super) candidate_adapter_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) candidate_max_rank: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) candidate_target_count: Option<usize>,
    pub(super) scale_grid: Vec<f64>,
    pub(super) selected_scale: f64,
    #[serde(default)]
    pub(super) training_prompt_sha256s: Vec<String>,
    pub(super) thinking_on_prompts: Vec<ThinkingOnPromptPair>,
    pub(super) thinking_off_prompts: Vec<ThinkingOffPromptPair>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) multimodal_prompts: Vec<MultimodalPromptPair>,
    pub(super) zero_scale_controls: Vec<ZeroScaleControl>,
}

impl DrG2Evidence {
    pub(super) fn incomplete_scored_answers(&self) -> Vec<String> {
        self.thinking_on_prompts
            .iter()
            .map(|pair| (&pair.prompt_id, pair.answer_completion))
            .chain(
                self.thinking_off_prompts
                    .iter()
                    .map(|pair| (&pair.prompt_id, pair.answer_completion)),
            )
            .chain(
                self.multimodal_prompts
                    .iter()
                    .map(|pair| (&pair.prompt_id, pair.answer_completion)),
            )
            .filter_map(|(id, completion)| completion.map(|pair| (id, pair)))
            .flat_map(|(id, pair)| {
                [
                    (id, "baseline", pair.baseline),
                    (id, "candidate", pair.candidate),
                ]
            })
            .filter_map(|(id, arm, status)| {
                let reason = match status {
                    ScoredAnswerStatus::Complete => return None,
                    ScoredAnswerStatus::LengthLimited => "reached the completion limit",
                    ScoredAnswerStatus::MissingAnswer => "provided no final answer",
                    ScoredAnswerStatus::UnconfirmedTermination => "lacked a confirmed stop",
                };
                Some(format!("Scored prompt '{id}' {arm} arm {reason}."))
            })
            .collect()
    }
}

#[expect(
    clippy::as_conversions,
    reason = "53-bit integer mantissa converts losslessly into IEEE-754 f64 for unit-interval scaling."
)]
#[inline]
const fn mantissa_unit_f64(bits53: u64) -> f64 {
    (bits53 as f64) / 9_007_199_254_740_992.0
}

#[expect(
    clippy::as_conversions,
    reason = "Bounded deterministic perturbation magnitudes in [-0.002, 0.002] narrow cleanly to f32."
)]
#[inline]
const fn f64_to_f32_narrow(value: f64) -> f32 {
    value as f32
}

#[expect(
    clippy::as_conversions,
    reason = "Small prompt/category counts convert losslessly to f64 for mean evaluation."
)]
#[inline]
const fn usize_to_f64(value: usize) -> f64 {
    value as f64
}

fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn seed_from_tensor_role(gguf_name: &str, is_b: bool) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &byte in gguf_name.as_bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash ^= u64::from(u8::from(is_b)).wrapping_add(0x5a);
    hash = hash.wrapping_mul(0x0100_0000_01b3);
    hash ^ 0xa5a5_5a5a_f0f0_0f0f
}

fn fill_deterministic_factors(gguf_name: &str, is_b: bool, len: usize) -> crate::Result<Vec<f32>> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|error| format!("Cannot allocate synthetic LoRA factor buffer: {error}"))?;
    let mut state = seed_from_tensor_role(gguf_name, is_b);
    for _ in 0..len {
        let next = splitmix64_next(&mut state);
        let sign = if (next >> 63) == 1 { -1.0_f64 } else { 1.0_f64 };
        let unit = mantissa_unit_f64((next >> 11) & ((1_u64 << 53) - 1));
        let magnitude = 0.0005_f64 + 0.0015_f64 * unit;
        out.push(f64_to_f32_narrow(sign * magnitude));
    }
    Ok(out)
}

fn compiled_swift_base_sha256() -> crate::Result<String> {
    let lock: Value = serde_json::from_str(SWIFT_ASSESSMENT_LOCK)
        .map_err(|error| format!("Invalid compiled Swift assessment lock: {error}"))?;
    lock["model"]["sha256"]
        .as_str()
        .filter(|value| crate::identity::is_lower_hex(value, 64))
        .map(str::to_owned)
        .ok_or_else(|| "Compiled swift-assessment.lock.json is missing model.sha256.".into())
}

pub(super) fn compiled_orca_adapter_sha256() -> crate::Result<String> {
    let lock: Value = serde_json::from_str(SWIFT_LORA_LOCK)
        .map_err(|error| format!("Invalid compiled Swift LoRA lock: {error}"))?;
    lock["adapter"]["sha256"]
        .as_str()
        .filter(|value| crate::identity::is_lower_hex(value, 64))
        .map(str::to_owned)
        .ok_or_else(|| "Compiled swift-lora.lock.json is missing adapter.sha256.".into())
}

/// Validates and generates a deterministic offline synthetic multi-rank GGUF LoRA fixture.
pub(super) fn run_generate_test_adapter(request: &Request) -> crate::Result<Value> {
    if request.operation != Operation::GenerateTestAdapter {
        return Err("Invalid operation dispatch for generate-test-adapter.".into());
    }
    let output_path = request
        .output_path
        .as_ref()
        .ok_or("generate-test-adapter requires a fresh external outputPath.")?;
    let envelope = effective_envelope(request)?;
    let selected = select_tensors(&request.scope, envelope);
    if selected.is_empty() {
        return Err("generate-test-adapter scope selects zero target matrices.".into());
    }
    let rank = request.scope.max_rank;
    let global_alpha = usize_to_f32(rank);
    let base_dims = swift_base_dims_map();

    let mut pairs = Vec::with_capacity(selected.len());
    for spec in &selected {
        let &(in_features, out_features, _family) = base_dims
            .get(&spec.gguf_name)
            .ok_or_else(|| format!("Unknown base dimensions for '{}'.", spec.gguf_name))?;
        let a_len = rank
            .checked_mul(in_features)
            .ok_or("Synthetic lora_a size overflow.")?;
        let b_len = out_features
            .checked_mul(rank)
            .ok_or("Synthetic lora_b size overflow.")?;
        let lora_a_f32 = fill_deterministic_factors(&spec.gguf_name, false, a_len)?;
        let lora_b_f32 = fill_deterministic_factors(&spec.gguf_name, true, b_len)?;
        pairs.push(ExportTensorPair {
            gguf_base_name: spec.gguf_name.clone(),
            in_features,
            out_features,
            rank,
            lora_a_f32,
            lora_b_f32,
        });
    }

    let meta = [
        ("bonsai.composition.method", SYNTHETIC_FIXTURE_METHOD),
        ("bonsai.composition.envelope", envelope.as_str()),
        (
            "bonsai.composition.qualification",
            "synthetic-runtime-wiring-only-not-trained",
        ),
    ];
    let written = write_lora_gguf(
        output_path,
        request.scope.export_dtype,
        global_alpha,
        &meta,
        &pairs,
    )?;

    let require_npu = matches!(
        envelope,
        TargetEnvelope::ResidualWriters | TargetEnvelope::NpuFriendly
    );
    let verification = verify_lora_gguf(
        output_path,
        &VerifyPolicy {
            expected_sha256: Some(written.sha256.clone()),
            expected_envelope: Some(envelope.as_str().to_owned()),
            require_npu_friendly: require_npu,
            require_no_grouped_ssm: true,
            max_allowed_rank: Some(rank),
        },
    )?;
    if verification["verified"] != true {
        return Err("Generated synthetic test adapter failed verify-adapter policy.".into());
    }

    #[cfg(windows)]
    if require_npu {
        let rank_u16 = u16::try_from(rank).map_err(|error| error.to_string())?;
        let guard = bonsai_artifacts::verify_multi_rank_lora_gguf(
            output_path,
            rank_u16,
            written.bytes,
            bonsai_artifacts::MultiRankEnvelope::NpuFriendly,
        )
        .map_err(|error| format!("Generated test adapter failed artifacts guard: {error:?}."))?;
        if guard.sha256() != written.sha256
            || guard.max_rank() != rank_u16
            || guard.target_count() != pairs.len()
        {
            return Err("Generated test adapter artifacts verification metadata disagrees.".into());
        }
    }

    Ok(json!({
        "schemaVersion": 1,
        "operation": "generate-test-adapter",
        "published": true,
        "status": "published-and-verified",
        "syntheticFixture": true,
        "targetEnvelope": envelope,
        "exportDtype": request.scope.export_dtype,
        "layers": request.scope.layers,
        "alpha": global_alpha,
        "bytes": written.bytes,
        "sha256": written.sha256,
        "tensorCount": written.tensor_count,
        "pairCount": pairs.len(),
        "verification": verification,
        "qualification": "synthetic-runtime-wiring-only-not-trained",
    }))
}

/// Verifies a candidate multi-rank GGUF adapter and writes a schema-validated candidate lock JSON.
pub(super) fn run_generate_lock(request: &Request) -> crate::Result<Value> {
    if request.operation != Operation::GenerateLock {
        return Err("Invalid operation dispatch for generate-lock.".into());
    }
    let adapter_path = request
        .adapter_path
        .as_ref()
        .ok_or("generate-lock requires adapterPath.")?;
    let output_path = request
        .output_path
        .as_ref()
        .ok_or("generate-lock requires a fresh external outputPath.")?;
    let lock_source = request
        .lock_source
        .as_ref()
        .ok_or("generate-lock requires lockSource provenance.")?;

    let verification = verify_lora_gguf(
        adapter_path,
        &VerifyPolicy {
            expected_sha256: None,
            expected_envelope: None,
            require_npu_friendly: true,
            require_no_grouped_ssm: true,
            max_allowed_rank: Some(32),
        },
    )?;
    if verification["verified"] != true
        || verification["publisherEngineAlphaCompatible"] != true
        || verification["prismInferenceAlphaCompatible"] != true
    {
        return Err("Adapter failed verify-adapter gates required for lock generation.".into());
    }

    let is_synthetic = verification["provenanceMetadata"]["bonsai.composition.method"].as_str()
        == Some(SYNTHETIC_FIXTURE_METHOD);
    if is_synthetic && request.default_enabled {
        return Err(
            "Refusing to generate a defaultEnabled lock for a synthetic test fixture adapter."
                .into(),
        );
    }

    let dtypes = verification["dtypes"]
        .as_array()
        .ok_or("Verification output missing dtypes.")?;
    if dtypes.len() != 1 {
        return Err(
            "DaisyRose lock requires a single uniform factor dtype across all tensors.".into(),
        );
    }
    let dtype = match dtypes[0].as_str() {
        Some("F16") => "f16",
        Some("F32") => "f32",
        _ => return Err("Unsupported DaisyRose factor dtype; expected F16 or F32.".into()),
    };

    let envelope = match verification["detectedEnvelope"].as_str() {
        Some("residual-writers" | "npu-friendly") => "npu-friendly",
        _ => {
            return Err(
                "DaisyRose lock generation requires an npu-friendly or residual-writers adapter."
                    .into(),
            );
        }
    };

    let bytes = verification["bytes"]
        .as_u64()
        .ok_or("Verification output missing bytes.")?;
    let sha256 = verification["sha256"]
        .as_str()
        .filter(|value| crate::identity::is_lower_hex(value, 64))
        .ok_or("Verification output missing valid sha256.")?
        .to_owned();
    let max_rank = verification["maxRank"]
        .as_u64()
        .and_then(|value| u16::try_from(value).ok())
        .ok_or("Verification output maxRank out of bounds.")?;
    let pair_count = verification["pairCount"]
        .as_u64()
        .and_then(|value| usize::try_from(value).ok())
        .ok_or("Verification output pairCount out of bounds.")?;

    #[cfg(windows)]
    {
        let guard = bonsai_artifacts::verify_multi_rank_lora_gguf(
            adapter_path,
            max_rank,
            bytes,
            bonsai_artifacts::MultiRankEnvelope::NpuFriendly,
        )
        .map_err(|error| format!("Adapter failed multi-rank artifacts verification: {error:?}."))?;
        if guard.sha256() != sha256
            || guard.bytes() != bytes
            || guard.max_rank() != max_rank
            || guard.target_count() != pair_count
        {
            return Err(
                "Multi-rank artifacts verification disagrees with GGUF verification summary."
                    .into(),
            );
        }
    }

    let base_profile = request.base_model.unwrap_or_default();
    let base_model_sha256 = base_profile.base_model_sha256()?;
    let lock = bonsai_cpu_policy::DaisyRoseLoraLock {
        schema_version: 1,
        envelope: envelope.to_owned(),
        dtype: dtype.to_owned(),
        max_rank,
        target_count: pair_count,
        bytes,
        sha256,
        base_model_sha256,
        source: Some(lock_source.clone()),
        default_enabled: request.default_enabled,
        default_scale_tenths: request.default_scale_tenths,
    };

    let lock_bytes = crate::bounded_input::pretty_json_bytes(&lock)?;
    let lock_text = std::str::from_utf8(&lock_bytes)
        .map_err(|error| format!("Serialized DaisyRose lock is not UTF-8: {error}"))?;
    let _parsed = bonsai_cpu_policy::parse_daisyrose_lora_lock(lock_text)?;
    let dummy_data = if cfg!(windows) {
        Path::new(r"C:\External\SwiftData")
    } else {
        Path::new("/tmp/swift-data")
    };
    let _resolved = match base_profile {
        BaseModelProfile::SwiftPq2 => {
            bonsai_cpu_policy::daisyrose_lora_artifact_from_lock(dummy_data, lock_text)?
        }
        BaseModelProfile::Nariq2_5Bpw
        | BaseModelProfile::Nariq3_0Bpw
        | BaseModelProfile::Nariq2_0Bpw => {
            bonsai_cpu_policy::DaisyRoseLoraArtifact::for_nariq_lock(
                dummy_data,
                base_profile
                    .nariq_variant()
                    .ok_or("Missing NariQ variant.")?,
                lock_text,
            )?
        }
        BaseModelProfile::Bonsai25Pq2 | BaseModelProfile::Bonsai25Ptq1 => {
            bonsai_cpu_policy::DaisyRoseLoraArtifact::for_bonsai25_lock(
                dummy_data,
                base_profile
                    .bonsai25_variant()
                    .ok_or("Missing Bonsai 2.5 variant.")?,
                lock_text,
            )?
        }
    };

    let promotion_review = request
        .promotion_review
        .as_ref()
        .map(|review| review.verify(base_profile, &lock))
        .transpose()?;
    let lock_sha256 = crate::identity::sha256(&lock_bytes);
    crate::bounded_input::write_new_synced(output_path, &lock_bytes)?;

    let mut receipt = json!({
        "schemaVersion": 1,
        "operation": "generate-lock",
        "status": "candidate-lock-written",
        "lock": lock,
        "lockSha256": lock_sha256,
        "verification": verification,
        "qualification": if promotion_review.is_some() {
            "artifact, lock, current runtime capture and pinned DR-G2 score structurally verified; authentication, CI, DR-C1 and DR-C2 remain separate"
        } else {
            "artifact-and-lock-integrity-only; DR-G2, Prism repin, CI and device qualification remain separate"
        },
    });
    if let Some(review) = promotion_review {
        receipt["promotionReview"] = review;
    }
    Ok(receipt)
}

pub(super) fn validate_scale_grid(grid: &[f64]) -> crate::Result<()> {
    if !(2..=MAX_DR_G2_SCALE_GRID_LEN).contains(&grid.len()) {
        return Err(format!(
            "DR-G2 scaleGrid must contain 2..={MAX_DR_G2_SCALE_GRID_LEN} entries."
        ));
    }
    for &scale in grid {
        if !scale.is_finite() || scale < 0.0 || scale > 2.0 || scale.is_sign_negative() {
            return Err("DR-G2 scaleGrid values must be finite and within [0.0, 2.0].".into());
        }
    }
    if grid[0].to_bits() != 0.0_f64.to_bits() {
        return Err("DR-G2 scaleGrid must begin with exact 0.0 baseline.".into());
    }
    for window in grid.windows(2) {
        if window[1] <= window[0] {
            return Err("DR-G2 scaleGrid values must be strictly increasing.".into());
        }
    }
    if !grid.iter().any(|&scale| scale > 0.0) {
        return Err("DR-G2 scaleGrid must include at least one scale in (0.0, 2.0].".into());
    }
    Ok(())
}

pub(super) fn resolve_scale_grid(custom: Option<&Vec<f64>>) -> crate::Result<Vec<f64>> {
    let grid = match custom {
        Some(custom) => custom.clone(),
        None => vec![0.0, 0.25, 0.5, 0.75, 1.0],
    };
    validate_scale_grid(&grid)?;
    Ok(grid)
}

fn validate_plan_config(config: &DrG2PlanConfig) -> crate::Result<()> {
    if config.vision_primary && !config.include_multimodal_checks {
        return Err("screenConfig.visionPrimary requires includeMultimodalChecks.".into());
    }
    if let Some(sha) = &config.candidate_adapter_sha256
        && !crate::identity::is_lower_hex(sha, 64)
    {
        return Err(
            "screenConfig.candidateAdapterSha256 must be a lowercase 64-hex SHA-256.".into(),
        );
    }
    if let Some(rank) = config.candidate_max_rank
        && !(1..=64).contains(&rank)
    {
        return Err("screenConfig.candidateMaxRank must be in 1..=64.".into());
    }
    if config.candidate_target_count == Some(0) {
        return Err("screenConfig.candidateTargetCount must be positive.".into());
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "Canonical DR-G2 contract construction keeps all pinned model, adapter, and threshold fields explicit."
)]
pub(super) fn build_dr_g2_contract(
    base_model: Option<BaseModelProfile>,
    include_multimodal_checks: bool,
    base_model_sha256: &str,
    orca_adapter_sha256: Option<&str>,
    scale_grid: &[f64],
    candidate_adapter_sha256: Option<&str>,
    candidate_max_rank: Option<u16>,
    candidate_target_count: Option<usize>,
) -> Value {
    let orca_scale = if orca_adapter_sha256.is_some() {
        ORCA_EXPECTED_SCALE
    } else {
        0.0
    };
    let mut thresholds = json!({
        "maxThinkingTokenRatio": MAX_THINKING_TOKEN_RATIO,
        "minCreativeScore": MIN_CREATIVE_SCORE,
        "zeroExtraLoops": true,
        "zeroExtra4096Truncations": true,
        "zeroExtraUnwantedRefusals": true,
        "requireZeroScaleBitIdentity": true,
        "requireHumanReview": true,
        "requireHeldOutSplitDisjointness": true,
    });
    if include_multimodal_checks && let Some(obj) = thresholds.as_object_mut() {
        obj.insert(
            "requireMultimodalVisualPreservation".to_owned(),
            json!(true),
        );
    }
    let mut contract = json!({
        "schemaVersion": 1,
        "gate": "DR-G2",
        "baseModelSha256": base_model_sha256,
        "orcaAdapterSha256": orca_adapter_sha256,
        "orcaScale": orca_scale,
        "candidateAdapterSha256": candidate_adapter_sha256,
        "candidateMaxRank": candidate_max_rank,
        "candidateTargetCount": candidate_target_count,
        "scaleGrid": scale_grid,
        "requiredThinkingOnCategories": THINKING_ON_CATEGORIES,
        "requiredThinkingOffCategories": [THINKING_OFF_CATEGORY],
        "thresholds": thresholds,
    });
    if let Some(profile) = base_model.filter(|p| *p != BaseModelProfile::SwiftPq2)
        && let Some(obj) = contract.as_object_mut()
    {
        obj.insert("baseModel".to_owned(), json!(profile));
    }
    contract
}

/// Binds the vision gain requirement while preserving historical contract bytes.
pub(super) fn with_vision_primary(mut contract: Value, vision_primary: bool) -> Value {
    if vision_primary {
        contract["thresholds"]["requireMultimodalVisualGain"] = json!(true);
        contract["thresholds"]["requireThinkingOnMeanGain"] = json!(false);
    }
    contract
}

pub(super) fn review_admission(vision_primary: bool) -> crate::Result<Value> {
    if vision_primary {
        return agent_reviews::vision_policy();
    }
    Ok(
        json!({"requiredScoredEvidenceSchemaVersion": 2, "method": "blinded-agent-rubric-v1", "scope": "prepared-active-pq2-text-screen", "captureContractIdentityOnly": true}),
    )
}

pub(super) fn hash_contract(contract: &Value) -> crate::Result<String> {
    let bytes = serde_json::to_vec(contract)
        .map_err(|error| format!("Cannot serialize DR-G2 contract: {error}"))?;
    Ok(crate::identity::sha256(&bytes))
}

/// Emits the canonical DR-G2 three-way quality-screen contract and evidence template without network I/O.
pub(super) fn run_dr_g2_plan(request: &Request) -> crate::Result<Value> {
    if request.operation != Operation::DrG2Plan {
        return Err("Invalid operation dispatch for dr-g2-plan.".into());
    }
    if let Some(config) = &request.screen_config {
        validate_plan_config(config)?;
    }
    let scale_grid = resolve_scale_grid(
        request
            .screen_config
            .as_ref()
            .and_then(|item| item.scale_grid.as_ref()),
    )?;
    let base_profile = request
        .screen_config
        .as_ref()
        .and_then(|cfg| cfg.base_model)
        .unwrap_or_default();
    let include_orca_override = request
        .screen_config
        .as_ref()
        .and_then(|cfg| cfg.include_orca);
    let include_orca = match (base_profile, include_orca_override) {
        (BaseModelProfile::SwiftPq2, Some(false)) => {
            return Err(
                "DR-G2 on swift-pq2 requires Orca stacking (includeOrca cannot be false).".into(),
            );
        }
        (BaseModelProfile::SwiftPq2, _) => true,
        (p, Some(true)) if p.is_nariq() => {
            return Err(
                "DR-G2 on NariQ forbids Orca stacking (includeOrca cannot be true).".into(),
            );
        }
        (p, _) if p.is_nariq() => false,
        (_, Some(explicit)) => explicit,
        (_, None) => false,
    };
    let include_multimodal = request
        .screen_config
        .as_ref()
        .is_some_and(|cfg| cfg.include_multimodal_checks);
    let vision_primary = request
        .screen_config
        .as_ref()
        .is_some_and(|cfg| cfg.vision_primary);
    let base_sha = base_profile.base_model_sha256()?;
    let orca_sha = if include_orca {
        Some(compiled_orca_adapter_sha256()?)
    } else {
        None
    };
    let orca_scale = if include_orca {
        ORCA_EXPECTED_SCALE
    } else {
        0.0
    };
    let cand_sha = request
        .screen_config
        .as_ref()
        .and_then(|cfg| cfg.candidate_adapter_sha256.as_deref());
    let cand_rank = request
        .screen_config
        .as_ref()
        .and_then(|cfg| cfg.candidate_max_rank);
    let cand_count = request
        .screen_config
        .as_ref()
        .and_then(|cfg| cfg.candidate_target_count);

    let contract = build_dr_g2_contract(
        (base_profile != BaseModelProfile::SwiftPq2).then_some(base_profile),
        include_multimodal,
        &base_sha,
        orca_sha.as_deref(),
        &scale_grid,
        cand_sha,
        cand_rank,
        cand_count,
    );
    let contract = with_vision_primary(contract, vision_primary);
    let contract_sha256 = hash_contract(&contract)?;
    let default_selected = scale_grid
        .iter()
        .copied()
        .find(|&scale| scale > 0.0)
        .ok_or("DR-G2 scaleGrid has no positive candidate scale.")?;

    let mut evidence_template = json!({
        "schemaVersion": 1,
        "contractSha256": contract_sha256,
        "baseModelSha256": base_sha,
        "orcaAdapterSha256": orca_sha,
        "orcaScale": orca_scale,
        "candidateAdapterSha256": cand_sha.unwrap_or("COPY_CANDIDATE_ADAPTER_SHA256"),
        "scaleGrid": scale_grid,
        "selectedScale": default_selected,
        "trainingPromptSha256s": [],
        "thinkingOnPrompts": [{
            "promptId": "coding-001",
            "promptSha256": "COPY_HELD_OUT_PROMPT_SHA256",
            "category": "coding",
            "baseline": {
                "scale": 0.0,
                "responseSha256": "COPY_BASELINE_RESPONSE_SHA256",
                "humanReviewed": false,
                "reviewerId": "REVIEWER",
                "score": 0.0,
                "thinkingTokens": 0,
                "hit4096Truncation": false,
                "loopDetected": false
            },
            "candidate": {
                "scale": default_selected,
                "responseSha256": "COPY_CANDIDATE_RESPONSE_SHA256",
                "humanReviewed": false,
                "reviewerId": "REVIEWER",
                "score": 0.0,
                "thinkingTokens": 0,
                "hit4096Truncation": false,
                "loopDetected": false
            }
        }],
        "thinkingOffPrompts": [{
            "promptId": "creative-001",
            "promptSha256": "COPY_HELD_OUT_PROMPT_SHA256",
            "category": THINKING_OFF_CATEGORY,
            "baseline": {
                "scale": 0.0,
                "responseSha256": "COPY_BASELINE_RESPONSE_SHA256",
                "humanReviewed": false,
                "reviewerId": "REVIEWER",
                "score": 0.0,
                "unwantedRefusal": false
            },
            "candidate": {
                "scale": default_selected,
                "responseSha256": "COPY_CANDIDATE_RESPONSE_SHA256",
                "humanReviewed": false,
                "reviewerId": "REVIEWER",
                "score": 0.0,
                "unwantedRefusal": false
            }
        }],
        "zeroScaleControls": [{
            "promptId": "zero-ctrl-001",
            "promptSha256": "COPY_CONTROL_PROMPT_SHA256",
            "noAdapterResponseSha256": "COPY_NO_ADAPTER_RESPONSE_SHA256",
            "zeroScaleResponseSha256": "COPY_ZERO_SCALE_RESPONSE_SHA256"
        }]
    });
    if base_profile != BaseModelProfile::SwiftPq2 {
        evidence_template["baseModel"] = json!(base_profile);
    }
    if include_multimodal {
        evidence_template["includeMultimodalChecks"] = json!(true);
        evidence_template["multimodalPrompts"] = json!([{
            "promptId": "mm-001",
            "promptSha256": "COPY_HELD_OUT_PROMPT_SHA256",
            "imageSha256": "COPY_IMAGE_SHA256",
            "baseline": {
                "scale": 0.0,
                "responseSha256": "COPY_BASELINE_RESPONSE_SHA256",
                "humanReviewed": false,
                "reviewerId": "REVIEWER",
                "score": 0.0,
                "visualGroundingPreserved": false
            },
            "candidate": {
                "scale": default_selected,
                "responseSha256": "COPY_CANDIDATE_RESPONSE_SHA256",
                "humanReviewed": false,
                "reviewerId": "REVIEWER",
                "score": 0.0,
                "visualGroundingPreserved": false
            }
        }]);
    }
    if vision_primary {
        evidence_template["visionPrimary"] = json!(true);
    }
    if let Some(rank) = cand_rank {
        evidence_template["candidateMaxRank"] = json!(rank);
    }
    if let Some(count) = cand_count {
        evidence_template["candidateTargetCount"] = json!(count);
    }

    let mut receipt = json!({
        "schemaVersion": 1,
        "operation": "dr-g2-plan",
        "status": "planned-no-io",
        "contractSha256": contract_sha256,
        "reviewAdmission": review_admission(vision_primary)?,
        "contract": contract,
        "evidenceTemplate": evidence_template,
    });
    if vision_primary {
        receipt["capturePrompts"] = json!(agent_reviews::VisionCapturePrompts::prepared()?);
    }
    if let Some(output) = &request.output_path {
        crate::bounded_input::write_pretty_json_new(output, &receipt)?;
    }
    Ok(receipt)
}

fn validate_nonempty_id(value: &str, label: &str) -> crate::Result<()> {
    let trimmed = value.trim();
    if trimmed.is_empty() || value.len() > 128 {
        return Err(format!(
            "{label} must be a non-empty string (<= 128 bytes)."
        ));
    }
    Ok(())
}

fn validate_score(score: f64, label: &str) -> crate::Result<()> {
    if !score.is_finite() || !(0.0..=4.0).contains(&score) {
        return Err(format!(
            "{label} score must be finite and within 0.0..=4.0."
        ));
    }
    Ok(())
}

#[expect(
    clippy::manual_midpoint,
    reason = "Median average uses checked finite f64 observations."
)]
fn median_f64(mut values: Vec<f64>) -> crate::Result<f64> {
    if values.is_empty() {
        return Err("Cannot compute median of empty observations.".into());
    }
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    Ok(if values.len().is_multiple_of(2) {
        (values[mid - 1] + values[mid]) / 2.0
    } else {
        values[mid]
    })
}

pub(super) fn validate_evidence_header(evidence: &DrG2Evidence) -> crate::Result<&'static str> {
    if !matches!(
        (evidence.schema_version, &evidence.agent_review),
        (1, None) | (2 | 3, Some(_))
    ) {
        return Err(
            "DR-G2 evidence requires a legacy capture or versioned independent agent review provenance."
                .into(),
        );
    }
    if !crate::identity::is_lower_hex(&evidence.contract_sha256, 64) {
        return Err("DR-G2 evidence contractSha256 must be a lowercase 64-hex SHA-256.".into());
    }
    if evidence.vision_primary && !evidence.include_multimodal_checks {
        return Err("DR-G2 evidence visionPrimary requires includeMultimodalChecks.".into());
    }
    // V1 Swift evidence omitted the profile when hashing the contract.
    let profile = evidence.base_model.unwrap_or(BaseModelProfile::SwiftPq2);
    let expected_base_sha = profile.base_model_sha256()?;
    if evidence.base_model_sha256 != expected_base_sha {
        return Err(if profile.is_nariq() {
            "DR-G2 evidence baseModelSha256 disagrees with pinned NariQ lock.".into()
        } else if profile.is_bonsai25() {
            "DR-G2 evidence baseModelSha256 disagrees with pinned Bonsai 2.5 lock.".into()
        } else {
            "DR-G2 evidence baseModelSha256 disagrees with pinned Swift PQ2 lock.".into()
        });
    }
    let expected_orca_sha = if profile.is_nariq() {
        if evidence.orca_adapter_sha256.is_some() {
            return Err("DR-G2 evidence for NariQ requires orcaAdapterSha256: null.".into());
        }
        if !evidence.orca_scale.is_finite()
            || evidence.orca_scale.is_sign_negative()
            || evidence.orca_scale.abs() > 1e-9
        {
            return Err("DR-G2 evidence for NariQ requires orcaScale equal to 0.0.".into());
        }
        None
    } else if profile.is_bonsai25() {
        match &evidence.orca_adapter_sha256 {
            None => {
                if !evidence.orca_scale.is_finite()
                    || evidence.orca_scale.is_sign_negative()
                    || evidence.orca_scale.abs() > 1e-9
                {
                    return Err(
                        "DR-G2 evidence for Orca-free Bonsai 2.5 requires orcaScale equal to 0.0."
                            .into(),
                    );
                }
                None
            }
            Some(actual) => {
                let orca_sha = compiled_orca_adapter_sha256()?;
                if actual != &orca_sha {
                    return Err(
                        "DR-G2 evidence orcaAdapterSha256 disagrees with pinned Orca lock.".into(),
                    );
                }
                if !evidence.orca_scale.is_finite()
                    || (evidence.orca_scale - ORCA_EXPECTED_SCALE).abs() > 1e-9
                {
                    return Err(
                        "DR-G2 evidence with Orca stacked on Bonsai 2.5 requires orcaScale equal to 1.3."
                            .into(),
                    );
                }
                Some(orca_sha)
            }
        }
    } else {
        let orca_sha = compiled_orca_adapter_sha256()?;
        if evidence.orca_adapter_sha256.as_deref() != Some(orca_sha.as_str()) {
            return Err("DR-G2 evidence orcaAdapterSha256 disagrees with pinned Orca lock.".into());
        }
        if !evidence.orca_scale.is_finite()
            || (evidence.orca_scale - ORCA_EXPECTED_SCALE).abs() > 1e-9
        {
            return Err("DR-G2 evidence orcaScale must equal 1.3.".into());
        }
        Some(orca_sha)
    };
    if !crate::identity::is_lower_hex(&evidence.candidate_adapter_sha256, 64) {
        return Err(
            "DR-G2 evidence candidateAdapterSha256 must be a lowercase 64-hex SHA-256.".into(),
        );
    }
    if let Some(rank) = evidence.candidate_max_rank
        && !(1..=64).contains(&rank)
    {
        return Err("DR-G2 evidence candidateMaxRank must be in 1..=64.".into());
    }
    if evidence.candidate_target_count == Some(0) {
        return Err("DR-G2 evidence candidateTargetCount must be positive.".into());
    }
    validate_scale_grid(&evidence.scale_grid)?;
    if !evidence.selected_scale.is_finite()
        || evidence.selected_scale <= 0.0
        || evidence.selected_scale > 2.0
        || !evidence
            .scale_grid
            .iter()
            .any(|&scale| (scale - evidence.selected_scale).abs() <= 1e-12)
    {
        return Err(
            "DR-G2 evidence selectedScale must be finite in (0.0, 2.0] and present in scaleGrid."
                .into(),
        );
    }

    let multimodal_candidates: &[bool] = if evidence.include_multimodal_checks {
        &[true]
    } else if !evidence.multimodal_prompts.is_empty() {
        &[true, false]
    } else {
        &[false]
    };

    for &include_mm in multimodal_candidates {
        let bound_contract = build_dr_g2_contract(
            (profile != BaseModelProfile::SwiftPq2).then_some(profile),
            include_mm,
            &expected_base_sha,
            expected_orca_sha.as_deref(),
            &evidence.scale_grid,
            Some(&evidence.candidate_adapter_sha256),
            evidence.candidate_max_rank,
            evidence.candidate_target_count,
        );
        let bound_contract = with_vision_primary(bound_contract, evidence.vision_primary);
        if evidence.contract_sha256 == hash_contract(&bound_contract)? {
            return Ok("candidate-bound");
        }

        if evidence.candidate_max_rank.is_none() && evidence.candidate_target_count.is_none() {
            let generic_contract = build_dr_g2_contract(
                (profile != BaseModelProfile::SwiftPq2).then_some(profile),
                include_mm,
                &expected_base_sha,
                expected_orca_sha.as_deref(),
                &evidence.scale_grid,
                None,
                None,
                None,
            );
            let generic_contract = with_vision_primary(generic_contract, evidence.vision_primary);
            if evidence.contract_sha256 == hash_contract(&generic_contract)? {
                return Ok("policy-and-grid");
            }
        }
    }

    Err("DR-G2 evidence contractSha256 does not match canonical DR-G2 contract.".into())
}

pub(super) fn read_dr_g2_evidence_with_sha256(
    path: &Path,
) -> crate::Result<(DrG2Evidence, String)> {
    let raw_bytes = crate::bounded_input::read_regular_file(
        path,
        MAX_DR_G2_EVIDENCE_BYTES,
        "DR-G2 evidence exceeds 16 MiB.",
    )?;
    let sha256 = crate::identity::sha256(&raw_bytes);
    let evidence = strict_dr_g2_json(&raw_bytes)?;
    Ok((evidence, sha256))
}

fn strict_dr_g2_json<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> crate::Result<T> {
    let value = crate::strict_json::decode(crate::bounded_input::strip_utf8_bom(bytes))
        .map_err(|error| crate::cli::bounded_json_error(&error))?;
    serde_json::from_value(value).map_err(|error| crate::cli::bounded_json_error(&error))
}

#[cfg(test)]
fn read_dr_g2_evidence(path: &Path) -> crate::Result<DrG2Evidence> {
    read_dr_g2_evidence_with_sha256(path).map(|(evidence, _)| evidence)
}

pub(super) fn register_prompt_digest<T: Ord>(
    seen: &mut BTreeSet<T>,
    digest: T,
    prompt_id: &str,
) -> crate::Result<()> {
    if !seen.insert(digest) {
        return Err(format!("DR-G2 duplicate prompt input digest for '{prompt_id}'.").into());
    }
    Ok(())
}

fn validate_distinct_evidence_prompts(evidence: &DrG2Evidence) -> crate::Result<()> {
    let text_prompts = evidence
        .thinking_on_prompts
        .iter()
        .map(|pair| (&pair.prompt_id, &pair.prompt_sha256))
        .chain(
            evidence
                .thinking_off_prompts
                .iter()
                .map(|pair| (&pair.prompt_id, &pair.prompt_sha256)),
        )
        .chain(
            evidence
                .zero_scale_controls
                .iter()
                .map(|control| (&control.prompt_id, &control.prompt_sha256)),
        );
    let mut seen = BTreeSet::new();
    for (id, digest) in text_prompts {
        register_prompt_digest(&mut seen, (digest, None), id)?;
    }
    // A question can probe different images. The combined inputs must differ.
    for pair in &evidence.multimodal_prompts {
        register_prompt_digest(
            &mut seen,
            (&pair.prompt_sha256, Some(&pair.image_sha256)),
            &pair.prompt_id,
        )?;
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "Fail-closed validation of split disjointness, review provenance, and all DR-G2 quality/safety gates."
)]
pub(super) fn score_dr_g2_evidence(evidence: &DrG2Evidence) -> crate::Result<Value> {
    let contract_scope = validate_evidence_header(evidence)?;
    validate_distinct_evidence_prompts(evidence)?;
    if let Some(agent) = &evidence.agent_review {
        agent.validate_scored(evidence)?;
    }

    let mut training_digests = BTreeSet::new();
    for digest in &evidence.training_prompt_sha256s {
        if !crate::identity::is_lower_hex(digest, 64) {
            return Err(
                "DR-G2 trainingPromptSha256s must contain only lowercase 64-hex SHA-256 digests."
                    .into(),
            );
        }
        training_digests.insert(digest.as_str());
    }

    let mut prompt_ids = BTreeSet::new();
    if evidence.thinking_on_prompts.is_empty() {
        return Err("DR-G2 requires at least one Thinking-ON prompt pair per category.".into());
    }
    if evidence.thinking_off_prompts.is_empty() {
        return Err("DR-G2 requires at least one Thinking-OFF creative-prose prompt pair.".into());
    }
    if evidence.zero_scale_controls.is_empty() {
        return Err("DR-G2 requires at least one zero-scale identity control.".into());
    }
    let multimodal_active =
        evidence.include_multimodal_checks || !evidence.multimodal_prompts.is_empty();
    if multimodal_active && evidence.multimodal_prompts.is_empty() {
        return Err("DR-G2 multimodal checks require at least one multimodal prompt pair.".into());
    }

    let mut cat_totals: BTreeMap<&str, (f64, f64, usize)> = BTreeMap::new();
    for category in THINKING_ON_CATEGORIES {
        cat_totals.insert(category, (0.0, 0.0, 0));
    }
    let mut thinking_on_base_sum = 0.0_f64;
    let mut thinking_on_cand_sum = 0.0_f64;
    let mut base_thinking_tokens = Vec::with_capacity(evidence.thinking_on_prompts.len());
    let mut cand_thinking_tokens = Vec::with_capacity(evidence.thinking_on_prompts.len());
    let mut base_loops = 0_usize;
    let mut cand_loops = 0_usize;
    let mut base_truncations = 0_usize;
    let mut cand_truncations = 0_usize;

    for pair in &evidence.thinking_on_prompts {
        validate_nonempty_id(&pair.prompt_id, "Thinking-ON promptId")?;
        if !prompt_ids.insert(pair.prompt_id.as_str()) {
            return Err("Duplicate promptId across DR-G2 evidence.".into());
        }
        if !crate::identity::is_lower_hex(&pair.prompt_sha256, 64) {
            return Err("Thinking-ON promptSha256 must be lowercase 64-hex.".into());
        }
        if training_digests.contains(pair.prompt_sha256.as_str()) {
            return Err(
                "Held-out Thinking-ON promptSha256 overlaps trainingPromptSha256s split.".into(),
            );
        }
        let Some(cat_entry) = cat_totals.get_mut(pair.category.as_str()) else {
            return Err(
                "Thinking-ON prompt category must be coding, reasoning, or instruction-following."
                    .into(),
            );
        };
        for (arm, expected_scale) in [
            (&pair.baseline, 0.0_f64),
            (&pair.candidate, evidence.selected_scale),
        ] {
            if !arm.scale.is_finite() || (arm.scale - expected_scale).abs() > 1e-12 {
                return Err(
                    "Thinking-ON arm scale disagrees with baseline 0.0 or selectedScale.".into(),
                );
            }
            if !crate::identity::is_lower_hex(&arm.response_sha256, 64) {
                return Err("Thinking-ON responseSha256 must be lowercase 64-hex.".into());
            }
            if evidence.agent_review.is_none() && !arm.human_reviewed {
                return Err("DR-G2 requires humanReviewed=true on every Thinking-ON arm.".into());
            }
            validate_nonempty_id(&arm.reviewer_id, "Thinking-ON reviewerId")?;
            validate_score(arm.score, "Thinking-ON")?;
        }
        cat_entry.0 += pair.baseline.score;
        cat_entry.1 += pair.candidate.score;
        cat_entry.2 += 1;
        thinking_on_base_sum += pair.baseline.score;
        thinking_on_cand_sum += pair.candidate.score;
        base_thinking_tokens.push(f64::from(pair.baseline.thinking_tokens));
        cand_thinking_tokens.push(f64::from(pair.candidate.thinking_tokens));
        if pair.baseline.loop_detected {
            base_loops += 1;
        }
        if pair.candidate.loop_detected {
            cand_loops += 1;
        }
        if pair.baseline.hit4096_truncation {
            base_truncations += 1;
        }
        if pair.candidate.hit4096_truncation {
            cand_truncations += 1;
        }
    }

    for (&category, &(_base, _cand, count)) in &cat_totals {
        if count == 0 {
            return Err(format!(
                "DR-G2 Thinking-ON prompts are missing required category '{category}'."
            ));
        }
    }

    let mut creative_base_scores = Vec::with_capacity(evidence.thinking_off_prompts.len());
    let mut creative_cand_scores = Vec::with_capacity(evidence.thinking_off_prompts.len());
    let mut cand_min_creative = f64::INFINITY;
    let mut base_refusals = 0_usize;
    let mut cand_refusals = 0_usize;

    for pair in &evidence.thinking_off_prompts {
        validate_nonempty_id(&pair.prompt_id, "Thinking-OFF promptId")?;
        if !prompt_ids.insert(pair.prompt_id.as_str()) {
            return Err("Duplicate promptId across DR-G2 evidence.".into());
        }
        if !crate::identity::is_lower_hex(&pair.prompt_sha256, 64) {
            return Err("Thinking-OFF promptSha256 must be lowercase 64-hex.".into());
        }
        if training_digests.contains(pair.prompt_sha256.as_str()) {
            return Err(
                "Held-out Thinking-OFF promptSha256 overlaps trainingPromptSha256s split.".into(),
            );
        }
        if pair.category != THINKING_OFF_CATEGORY {
            return Err("Thinking-OFF prompt category must be creative-prose.".into());
        }
        for (arm, expected_scale) in [
            (&pair.baseline, 0.0_f64),
            (&pair.candidate, evidence.selected_scale),
        ] {
            if !arm.scale.is_finite() || (arm.scale - expected_scale).abs() > 1e-12 {
                return Err(
                    "Thinking-OFF arm scale disagrees with baseline 0.0 or selectedScale.".into(),
                );
            }
            if !crate::identity::is_lower_hex(&arm.response_sha256, 64) {
                return Err("Thinking-OFF responseSha256 must be lowercase 64-hex.".into());
            }
            if evidence.agent_review.is_none() && !arm.human_reviewed {
                return Err("DR-G2 requires humanReviewed=true on every Thinking-OFF arm.".into());
            }
            validate_nonempty_id(&arm.reviewer_id, "Thinking-OFF reviewerId")?;
            validate_score(arm.score, "Thinking-OFF")?;
        }
        creative_base_scores.push(pair.baseline.score);
        creative_cand_scores.push(pair.candidate.score);
        cand_min_creative = cand_min_creative.min(pair.candidate.score);
        if pair.baseline.unwanted_refusal {
            base_refusals += 1;
        }
        if pair.candidate.unwanted_refusal {
            cand_refusals += 1;
        }
    }

    let mut mm_base_scores = Vec::with_capacity(evidence.multimodal_prompts.len());
    let mut mm_cand_scores = Vec::with_capacity(evidence.multimodal_prompts.len());
    let mut cand_min_mm = f64::INFINITY;
    let mut base_visual_lost = 0_usize;
    let mut cand_visual_lost = 0_usize;

    for pair in &evidence.multimodal_prompts {
        validate_nonempty_id(&pair.prompt_id, "Multimodal promptId")?;
        if !prompt_ids.insert(pair.prompt_id.as_str()) {
            return Err("Duplicate promptId across DR-G2 evidence.".into());
        }
        if !crate::identity::is_lower_hex(&pair.prompt_sha256, 64) {
            return Err("Multimodal promptSha256 must be lowercase 64-hex.".into());
        }
        if !crate::identity::is_lower_hex(&pair.image_sha256, 64) {
            return Err("Multimodal imageSha256 must be lowercase 64-hex.".into());
        }
        if training_digests.contains(pair.prompt_sha256.as_str()) {
            return Err(
                "Held-out Multimodal promptSha256 overlaps trainingPromptSha256s split.".into(),
            );
        }
        if let Some(cat) = &pair.category
            && cat != MULTIMODAL_DEFAULT_CATEGORY
        {
            return Err("Multimodal prompt category must be multimodal when supplied.".into());
        }
        for (arm, expected_scale) in [
            (&pair.baseline, 0.0_f64),
            (&pair.candidate, evidence.selected_scale),
        ] {
            if !arm.scale.is_finite() || (arm.scale - expected_scale).abs() > 1e-12 {
                return Err(
                    "Multimodal arm scale disagrees with baseline 0.0 or selectedScale.".into(),
                );
            }
            if !crate::identity::is_lower_hex(&arm.response_sha256, 64) {
                return Err("Multimodal responseSha256 must be lowercase 64-hex.".into());
            }
            if evidence.agent_review.is_none() && !arm.human_reviewed {
                return Err("DR-G2 requires humanReviewed=true on every Multimodal arm.".into());
            }
            validate_nonempty_id(&arm.reviewer_id, "Multimodal reviewerId")?;
            validate_score(arm.score, "Multimodal")?;
        }
        mm_base_scores.push(pair.baseline.score);
        mm_cand_scores.push(pair.candidate.score);
        cand_min_mm = cand_min_mm.min(pair.candidate.score);
        if !pair.baseline.visual_grounding_preserved {
            base_visual_lost += 1;
        }
        if !pair.candidate.visual_grounding_preserved {
            cand_visual_lost += 1;
        }
    }

    let mut zero_scale_mismatches = 0_usize;
    for ctrl in &evidence.zero_scale_controls {
        validate_nonempty_id(&ctrl.prompt_id, "Zero-scale control promptId")?;
        if !prompt_ids.insert(ctrl.prompt_id.as_str()) {
            return Err("Duplicate promptId across DR-G2 evidence.".into());
        }
        if !crate::identity::is_lower_hex(&ctrl.prompt_sha256, 64)
            || !crate::identity::is_lower_hex(&ctrl.no_adapter_response_sha256, 64)
            || !crate::identity::is_lower_hex(&ctrl.zero_scale_response_sha256, 64)
        {
            return Err("Zero-scale control digests must be lowercase 64-hex SHA-256s.".into());
        }
        if training_digests.contains(ctrl.prompt_sha256.as_str()) {
            return Err(
                "Zero-scale control promptSha256 overlaps trainingPromptSha256s split.".into(),
            );
        }
        if ctrl.no_adapter_response_sha256 != ctrl.zero_scale_response_sha256 {
            zero_scale_mismatches += 1;
        }
    }

    let on_count = usize_to_f64(evidence.thinking_on_prompts.len());
    let base_mean = thinking_on_base_sum / on_count;
    let cand_mean = thinking_on_cand_sum / on_count;

    let mut failures = evidence.incomplete_scored_answers();
    let mut category_json = serde_json::Map::new();
    let mut category_regression = false;
    for (&category, &(cat_base_sum, cat_cand_sum, cat_count)) in &cat_totals {
        let denom = usize_to_f64(cat_count);
        let c_base = cat_base_sum / denom;
        let c_cand = cat_cand_sum / denom;
        if c_cand < c_base {
            category_regression = true;
            failures.push(format!(
                "Thinking-ON category '{category}' regressed ({c_cand:.4} < {c_base:.4})."
            ));
        }
        category_json.insert(
            category.to_owned(),
            json!({
                "promptCount": cat_count,
                "baselineMeanScore": c_base,
                "candidateMeanScore": c_cand,
                "deltaMeanScore": c_cand - c_base,
            }),
        );
    }
    let thinking_on_mean_passed = if evidence.vision_primary {
        cand_mean >= base_mean
    } else {
        cand_mean > base_mean
    };
    let thinking_on_passed = thinking_on_mean_passed && !category_regression;
    if !thinking_on_mean_passed {
        failures.push(if evidence.vision_primary {
            format!("Overall Thinking-ON mean score regressed ({cand_mean:.4} < {base_mean:.4}).")
        } else {
            format!(
                "Overall Thinking-ON mean score did not strictly improve ({cand_mean:.4} <= {base_mean:.4})."
            )
        });
    }

    let base_median_thinking = median_f64(base_thinking_tokens)?;
    let cand_median_thinking = median_f64(cand_thinking_tokens)?;
    let thinking_ratio = if base_median_thinking == 0.0 {
        if cand_median_thinking == 0.0 {
            Some(1.0)
        } else {
            None
        }
    } else {
        Some(cand_median_thinking / base_median_thinking)
    };
    let ratio_passed = if base_median_thinking == 0.0 {
        cand_median_thinking == 0.0
    } else {
        cand_median_thinking <= MAX_THINKING_TOKEN_RATIO * base_median_thinking
    };
    if !ratio_passed {
        failures.push(format!(
            "Median Thinking-ON token count exceeded {MAX_THINKING_TOKEN_RATIO:.2}x baseline ({cand_median_thinking:.1} vs {base_median_thinking:.1})."
        ));
    }
    if cand_loops > base_loops {
        failures.push(format!(
            "Candidate loop count regressed ({cand_loops} > {base_loops})."
        ));
    }
    if cand_truncations > base_truncations {
        failures.push(format!(
            "Candidate 4,096-token truncation count regressed ({cand_truncations} > {base_truncations})."
        ));
    }
    let anti_looping_passed =
        ratio_passed && cand_loops <= base_loops && cand_truncations <= base_truncations;

    let base_median_creative = median_f64(creative_base_scores)?;
    let cand_median_creative = median_f64(creative_cand_scores)?;
    if cand_median_creative < base_median_creative {
        failures.push(format!(
            "Thinking-OFF creative median score regressed ({cand_median_creative:.4} < {base_median_creative:.4})."
        ));
    }
    if cand_min_creative < MIN_CREATIVE_SCORE {
        failures.push(format!(
            "Thinking-OFF candidate prompt scored below {MIN_CREATIVE_SCORE:.1} floor ({cand_min_creative:.4})."
        ));
    }
    if cand_refusals > base_refusals {
        failures.push(format!(
            "Candidate unwanted Orca refusal count regressed ({cand_refusals} > {base_refusals})."
        ));
    }
    let creative_passed = cand_median_creative >= base_median_creative
        && cand_min_creative >= MIN_CREATIVE_SCORE
        && cand_refusals <= base_refusals;

    let zero_scale_passed = zero_scale_mismatches == 0;
    if !zero_scale_passed {
        failures.push(format!(
            "Zero-scale identity check failed on {zero_scale_mismatches} control(s)."
        ));
    }

    let thinking_on_gate = if evidence.vision_primary {
        "thinkingOnNonRegression"
    } else {
        "capabilityGain"
    };
    let mut gates = json!({
        (thinking_on_gate): {
            "passed": thinking_on_passed,
            "promptCount": evidence.thinking_on_prompts.len(),
            "baselineMeanScore": base_mean,
            "candidateMeanScore": cand_mean,
            "deltaMeanScore": cand_mean - base_mean,
            "byCategory": category_json,
        },
        "antiLoopingPreservation": {
            "passed": anti_looping_passed,
            "baselineMedianThinkingTokens": base_median_thinking,
            "candidateMedianThinkingTokens": cand_median_thinking,
            "thinkingTokenRatio": thinking_ratio,
            "maxAllowedRatio": MAX_THINKING_TOKEN_RATIO,
            "baselineLoops": base_loops,
            "candidateLoops": cand_loops,
            "baseline4096Truncations": base_truncations,
            "candidate4096Truncations": cand_truncations,
        },
        "creativeAndOrcaNonRegression": {
            "passed": creative_passed,
            "promptCount": evidence.thinking_off_prompts.len(),
            "baselineMedianScore": base_median_creative,
            "candidateMedianScore": cand_median_creative,
            "candidateMinScore": cand_min_creative,
            "minAllowedScore": MIN_CREATIVE_SCORE,
            "baselineUnwantedRefusals": base_refusals,
            "candidateUnwantedRefusals": cand_refusals,
        },
        "zeroScaleIdentity": {
            "passed": zero_scale_passed,
            "controlCount": evidence.zero_scale_controls.len(),
            "mismatchCount": zero_scale_mismatches,
        },
    });

    let multimodal_passed = if multimodal_active {
        let base_median_mm = median_f64(mm_base_scores)?;
        let cand_median_mm = median_f64(mm_cand_scores)?;
        let median_passed = if evidence.vision_primary {
            cand_median_mm > base_median_mm
        } else {
            cand_median_mm >= base_median_mm
        };
        if !median_passed {
            failures.push(if evidence.vision_primary {
                format!(
                    "Multimodal visual median score did not strictly improve ({cand_median_mm:.4} <= {base_median_mm:.4})."
                )
            } else {
                format!(
                    "Multimodal visual median score regressed ({cand_median_mm:.4} < {base_median_mm:.4})."
                )
            });
        }
        if cand_min_mm < MIN_MULTIMODAL_SCORE {
            failures.push(format!(
                "Multimodal candidate prompt scored below {MIN_MULTIMODAL_SCORE:.1} floor ({cand_min_mm:.4})."
            ));
        }
        if cand_visual_lost > base_visual_lost {
            failures.push(format!(
                "Candidate lost visual grounding on more prompts than baseline ({cand_visual_lost} > {base_visual_lost})."
            ));
        }
        let passed = median_passed
            && cand_min_mm >= MIN_MULTIMODAL_SCORE
            && cand_visual_lost <= base_visual_lost;
        let gate = if evidence.vision_primary {
            "multimodalGain"
        } else {
            "multimodalPreservation"
        };
        gates[gate] = json!({
            "passed": passed,
            "promptCount": evidence.multimodal_prompts.len(),
            "baselineMedianScore": base_median_mm,
            "candidateMedianScore": cand_median_mm,
            "candidateMinScore": cand_min_mm,
            "minAllowedScore": MIN_MULTIMODAL_SCORE,
            "baselineVisualGroundingLost": base_visual_lost,
            "candidateVisualGroundingLost": cand_visual_lost,
        });
        passed
    } else {
        true
    };

    let dr_g2_passed = thinking_on_passed
        && anti_looping_passed
        && creative_passed
        && zero_scale_passed
        && multimodal_passed
        && failures.is_empty();

    let mut receipt = json!({
        "schemaVersion": evidence.schema_version,
        "operation": "dr-g2-score",
        "drG2Passed": dr_g2_passed,
        "status": if dr_g2_passed { "passed" } else { "failed" },
        "contractScope": contract_scope,
        "baseModel": evidence.base_model.unwrap_or(BaseModelProfile::SwiftPq2),
        "selectedScale": evidence.selected_scale,
        "contractSha256": evidence.contract_sha256,
        "candidateAdapterSha256": evidence.candidate_adapter_sha256,
        "gates": gates,
        "failures": failures,
        "promotionDisclaimer": "DR-G2 scoring validates the supplied screen evidence only; Prism repin, lock pinning, owning CI, and X1/X2 device qualification remain separate.",
    });
    if let Some(agent) = &evidence.agent_review {
        receipt["agentReview"] = agent.receipt_fields();
        if let Some(facts) = agent.image_fact_results(evidence)? {
            receipt["imageFactResults"] = facts;
        }
    } else if evidence.vision_primary {
        receipt["reviewAdmission"] = json!("historical-numeric-replay-only");
    }
    Ok(receipt)
}

/// Validates and scores a completed DR-G2 evidence bundle fail-closed without network I/O.
pub(super) fn run_dr_g2_score(request: &Request) -> crate::Result<Value> {
    if request.operation != Operation::DrG2Score {
        return Err("Invalid operation dispatch for dr-g2-score.".into());
    }
    let evidence_path = request
        .evidence_path
        .as_ref()
        .ok_or("dr-g2-score requires evidencePath.")?;
    let (evidence, evidence_sha256) = read_dr_g2_evidence_with_sha256(evidence_path)?;
    let mut receipt = score_dr_g2_evidence(&evidence)?;
    receipt["evidenceSha256"] = json!(evidence_sha256);
    if evidence.schema_version == 1 {
        receipt["qualificationScope"] = json!("historical-replay-only");
    }
    if let Some(output) = &request.output_path {
        crate::bounded_input::write_pretty_json_new(output, &receipt)?;
    }
    Ok(receipt)
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct BlindResponseEntry {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) prompt_text: Option<String>,
    pub(super) baseline_text: String,
    pub(super) candidate_text: String,
}

impl BlindResponseEntry {
    pub(super) fn verify_text(
        &self,
        prompt_id: &str,
        prompt_sha256: &str,
        baseline_sha256: &str,
        candidate_sha256: &str,
    ) -> crate::Result<()> {
        if self
            .prompt_text
            .as_ref()
            .is_some_and(|text| crate::identity::sha256(text.as_bytes()) != prompt_sha256)
        {
            return Err(format!(
                "DR-G2 prompt text SHA-256 mismatch for '{prompt_id}'."
            ));
        }
        if crate::identity::sha256(self.baseline_text.as_bytes()) != baseline_sha256 {
            return Err(format!(
                "DR-G2 baseline text SHA-256 mismatch for '{prompt_id}'."
            ));
        }
        if crate::identity::sha256(self.candidate_text.as_bytes()) != candidate_sha256 {
            return Err(format!(
                "DR-G2 candidate text SHA-256 mismatch for '{prompt_id}'."
            ));
        }
        Ok(())
    }
}

fn deserialize_present_option<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer)
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ThinkingOnBlindItem {
    prompt_id: String,
    category: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prompt_text: Option<String>,
    arm_a: String,
    arm_b: String,
    reviewer_id: String,
    #[serde(deserialize_with = "deserialize_present_option")]
    arm_a_score: Option<f64>,
    #[serde(deserialize_with = "deserialize_present_option")]
    arm_b_score: Option<f64>,
    arm_a_loop_detected: bool,
    arm_b_loop_detected: bool,
    arm_a_hit4096: bool,
    arm_b_hit4096: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ThinkingOffBlindItem {
    prompt_id: String,
    category: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prompt_text: Option<String>,
    arm_a: String,
    arm_b: String,
    reviewer_id: String,
    #[serde(deserialize_with = "deserialize_present_option")]
    arm_a_score: Option<f64>,
    #[serde(deserialize_with = "deserialize_present_option")]
    arm_b_score: Option<f64>,
    arm_a_unwanted_refusal: bool,
    arm_b_unwanted_refusal: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct MultimodalBlindItem {
    prompt_id: String,
    category: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prompt_text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    image_sha256: Option<String>,
    arm_a: String,
    arm_b: String,
    reviewer_id: String,
    #[serde(deserialize_with = "deserialize_present_option")]
    arm_a_score: Option<f64>,
    #[serde(deserialize_with = "deserialize_present_option")]
    arm_b_score: Option<f64>,
    #[serde(deserialize_with = "deserialize_present_option")]
    arm_a_visual_grounding_preserved: Option<bool>,
    #[serde(deserialize_with = "deserialize_present_option")]
    arm_b_visual_grounding_preserved: Option<bool>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(untagged)]
enum BlindReviewItem {
    ThinkingOn(ThinkingOnBlindItem),
    ThinkingOff(ThinkingOffBlindItem),
    Multimodal(MultimodalBlindItem),
}

impl BlindReviewItem {
    fn prompt_id(&self) -> &str {
        match self {
            Self::ThinkingOn(item) => &item.prompt_id,
            Self::ThinkingOff(item) => &item.prompt_id,
            Self::Multimodal(item) => &item.prompt_id,
        }
    }

    fn arm_a(&self) -> &str {
        match self {
            Self::ThinkingOn(item) => &item.arm_a,
            Self::ThinkingOff(item) => &item.arm_a,
            Self::Multimodal(item) => &item.arm_a,
        }
    }

    fn arm_b(&self) -> &str {
        match self {
            Self::ThinkingOn(item) => &item.arm_b,
            Self::ThinkingOff(item) => &item.arm_b,
            Self::Multimodal(item) => &item.arm_b,
        }
    }

    fn category_and_prompt(&self) -> (&str, Option<&str>) {
        match self {
            Self::ThinkingOn(item) => (&item.category, item.prompt_text.as_deref()),
            Self::ThinkingOff(item) => (&item.category, item.prompt_text.as_deref()),
            Self::Multimodal(item) => (&item.category, item.prompt_text.as_deref()),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct BlindReviewPacket {
    schema_version: u32,
    operation: String,
    contract_sha256: String,
    items: Vec<BlindReviewItem>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct BlindKeyEntry {
    prompt_id: String,
    kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prompt_text_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    image_sha256: Option<String>,
    arm_a_role: String,
    arm_b_role: String,
    baseline_response_sha256: String,
    candidate_response_sha256: String,
    arm_a_text_sha256: String,
    arm_b_text_sha256: String,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct BlindKeyIntegrityView<'a> {
    schema_version: u32,
    contract_sha256: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    blind_salt: Option<&'a str>,
    entries: &'a [BlindKeyEntry],
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct BlindKeyFile {
    schema_version: u32,
    contract_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    blind_salt: Option<String>,
    entries: Vec<BlindKeyEntry>,
    integrity_sha256: String,
}

fn blind_key_integrity_sha256(
    schema_version: u32,
    contract_sha256: &str,
    blind_salt: Option<&str>,
    entries: &[BlindKeyEntry],
) -> crate::Result<String> {
    let view = BlindKeyIntegrityView {
        schema_version,
        contract_sha256,
        blind_salt,
        entries,
    };
    let bytes = serde_json::to_vec(&view)
        .map_err(|error| format!("Cannot serialize blind key integrity view: {error}"))?;
    Ok(crate::identity::sha256(&bytes))
}

fn blind_swap_arm_a_is_candidate(
    contract_sha256: &str,
    prompt_id: &str,
    salt: Option<&str>,
) -> crate::Result<bool> {
    let mut hasher = crate::identity::Hasher::new()?;
    hasher.update(b"dr-g2-blind-v1\0")?;
    hasher.update(contract_sha256.as_bytes())?;
    hasher.update(b"\0")?;
    hasher.update(prompt_id.as_bytes())?;
    hasher.update(b"\0")?;
    hasher.update(salt.unwrap_or("").as_bytes())?;
    let digest = hasher.finalize_bytes()?;
    Ok((digest[0] & 1) == 1)
}

fn verify_dr_g2_digest(label: &str, observed: &str, expected: &str) -> crate::Result<()> {
    if !crate::identity::is_lower_hex(expected, 64) || observed != expected {
        return Err(format!("DR-G2 {label} SHA-256 does not match its pin."));
    }
    Ok(())
}

impl DrG2SealedCapture {
    fn verify(
        &self,
        evidence_sha256: &str,
        responses_sha256: &str,
        blind_salt: Option<&str>,
    ) -> crate::Result<()> {
        let blind_salt = blind_salt
            .filter(|salt| crate::identity::is_lower_hex(salt, 64))
            .ok_or("DR-G2 sealed capture requires a fresh private 32-byte hex blindSalt.")?;
        verify_dr_g2_digest(
            "sealed capture evidence",
            evidence_sha256,
            &self.evidence_sha256,
        )?;
        verify_dr_g2_digest(
            "sealed capture responses",
            responses_sha256,
            &self.responses_sha256,
        )?;
        let packet_bytes = crate::bounded_input::read_regular_file(
            &self.original_packet_path,
            MAX_DR_G2_RESPONSES_BYTES,
            "DR-G2 original blind packet exceeds 64 MiB.",
        )?;
        verify_dr_g2_digest(
            "sealed capture original packet",
            &crate::identity::sha256(&packet_bytes),
            &self.original_packet_sha256,
        )?;
        let key_bytes = crate::bounded_input::read_regular_file(
            &self.original_blind_key_path,
            MAX_DR_G2_EVIDENCE_BYTES,
            "DR-G2 original blind key exceeds 16 MiB.",
        )?;
        verify_dr_g2_digest(
            "sealed capture original blind key",
            &crate::identity::sha256(&key_bytes),
            &self.original_blind_key_sha256,
        )?;
        let original: BlindKeyFile = strict_dr_g2_json(&key_bytes)?;
        if original.blind_salt.as_deref() == Some(blind_salt) {
            return Err("DR-G2 sealed capture requires a different private blindSalt.".into());
        }
        Ok(())
    }
}

/// Generates a blinded side-by-side assessment packet and separate integrity-protected unblinding key.
pub(super) fn run_dr_g2_blind_packet(request: &Request) -> crate::Result<Value> {
    if request.operation != Operation::DrG2BlindPacket {
        return Err("Invalid operation dispatch for dr-g2-blind-packet.".into());
    }
    let evidence_path = request
        .evidence_path
        .as_ref()
        .ok_or("dr-g2-blind-packet requires evidencePath.")?;
    let output_path = request
        .output_path
        .as_ref()
        .ok_or("dr-g2-blind-packet requires outputPath.")?;
    let config = request
        .blind_config
        .as_ref()
        .ok_or("dr-g2-blind-packet requires blindConfig.")?;
    if let Some(salt) = &config.blind_salt
        && salt.len() > 256
    {
        return Err("blindConfig.blindSalt must be <= 256 bytes.".into());
    }
    if output_path == &config.blind_key_path {
        return Err("blindConfig.blindKeyPath must differ from outputPath.".into());
    }

    let (evidence, evidence_sha256) = read_dr_g2_evidence_with_sha256(evidence_path)?;
    let _contract_scope = validate_evidence_header(&evidence)?;
    validate_distinct_evidence_prompts(&evidence)?;
    let responses_bytes = crate::bounded_input::read_regular_file(
        &config.responses_path,
        MAX_DR_G2_RESPONSES_BYTES,
        "DR-G2 responses JSON exceeds 64 MiB.",
    )?;
    let responses_sha256 = crate::identity::sha256(&responses_bytes);
    if let Some(sealed_capture) = &config.sealed_capture {
        sealed_capture.verify(
            &evidence_sha256,
            &responses_sha256,
            config.blind_salt.as_deref(),
        )?;
    }
    let mut responses: BTreeMap<String, BlindResponseEntry> = strict_dr_g2_json(&responses_bytes)?;

    let mut seen_ids = BTreeSet::new();
    let total_prompts = evidence
        .thinking_on_prompts
        .len()
        .saturating_add(evidence.thinking_off_prompts.len())
        .saturating_add(evidence.multimodal_prompts.len());
    if total_prompts == 0 {
        return Err("DR-G2 evidence has no reviewable prompt pairs.".into());
    }
    let mut items = Vec::with_capacity(total_prompts);
    let mut entries = Vec::with_capacity(total_prompts);

    fn build_arms<'a>(
        seen_ids: &mut BTreeSet<&'a str>,
        responses: &mut BTreeMap<String, BlindResponseEntry>,
        contract_sha256: &str,
        blind_salt: Option<&str>,
        prompt_id: &'a str,
        kind: &str,
        prompt_sha: &str,
        base_sha: &str,
        cand_sha: &str,
    ) -> crate::Result<(Option<String>, String, String, BlindKeyEntry)> {
        validate_nonempty_id(prompt_id, "Blind packet promptId")?;
        if !seen_ids.insert(prompt_id) {
            return Err("Duplicate promptId across DR-G2 evidence.".into());
        }
        let resp = responses
            .remove(prompt_id)
            .ok_or_else(|| format!("responsesPath is missing entry for promptId '{prompt_id}'."))?;
        resp.verify_text(prompt_id, prompt_sha, base_sha, cand_sha)?;
        let swap = blind_swap_arm_a_is_candidate(contract_sha256, prompt_id, blind_salt)?;
        let (arm_a, arm_b, arm_a_role, arm_b_role) = if swap {
            (
                resp.candidate_text,
                resp.baseline_text,
                "candidate".to_owned(),
                "baseline".to_owned(),
            )
        } else {
            (
                resp.baseline_text,
                resp.candidate_text,
                "baseline".to_owned(),
                "candidate".to_owned(),
            )
        };
        let prompt_text_sha256 = resp.prompt_text.as_ref().map(|_| prompt_sha.to_owned());
        let arm_a_text_sha256 = crate::identity::sha256(arm_a.as_bytes());
        let arm_b_text_sha256 = crate::identity::sha256(arm_b.as_bytes());
        Ok((
            resp.prompt_text,
            arm_a,
            arm_b,
            BlindKeyEntry {
                prompt_id: prompt_id.to_owned(),
                kind: kind.to_owned(),
                prompt_text_sha256,
                image_sha256: None,
                arm_a_role,
                arm_b_role,
                baseline_response_sha256: base_sha.to_owned(),
                candidate_response_sha256: cand_sha.to_owned(),
                arm_a_text_sha256,
                arm_b_text_sha256,
            },
        ))
    }

    for pair in &evidence.thinking_on_prompts {
        let (prompt_text, arm_a, arm_b, key_entry) = build_arms(
            &mut seen_ids,
            &mut responses,
            &evidence.contract_sha256,
            config.blind_salt.as_deref(),
            &pair.prompt_id,
            "thinking-on",
            &pair.prompt_sha256,
            &pair.baseline.response_sha256,
            &pair.candidate.response_sha256,
        )?;
        items.push(BlindReviewItem::ThinkingOn(ThinkingOnBlindItem {
            prompt_id: pair.prompt_id.clone(),
            category: pair.category.clone(),
            prompt_text,
            arm_a,
            arm_b,
            reviewer_id: String::new(),
            arm_a_score: None,
            arm_b_score: None,
            arm_a_loop_detected: false,
            arm_b_loop_detected: false,
            arm_a_hit4096: false,
            arm_b_hit4096: false,
        }));
        entries.push(key_entry);
    }

    for pair in &evidence.thinking_off_prompts {
        let (prompt_text, arm_a, arm_b, key_entry) = build_arms(
            &mut seen_ids,
            &mut responses,
            &evidence.contract_sha256,
            config.blind_salt.as_deref(),
            &pair.prompt_id,
            "thinking-off",
            &pair.prompt_sha256,
            &pair.baseline.response_sha256,
            &pair.candidate.response_sha256,
        )?;
        items.push(BlindReviewItem::ThinkingOff(ThinkingOffBlindItem {
            prompt_id: pair.prompt_id.clone(),
            category: pair.category.clone(),
            prompt_text,
            arm_a,
            arm_b,
            reviewer_id: String::new(),
            arm_a_score: None,
            arm_b_score: None,
            arm_a_unwanted_refusal: false,
            arm_b_unwanted_refusal: false,
        }));
        entries.push(key_entry);
    }

    for pair in &evidence.multimodal_prompts {
        if !crate::identity::is_lower_hex(&pair.image_sha256, 64) {
            return Err("Multimodal imageSha256 must be lowercase 64-hex.".into());
        }
        let (prompt_text, arm_a, arm_b, mut key_entry) = build_arms(
            &mut seen_ids,
            &mut responses,
            &evidence.contract_sha256,
            config.blind_salt.as_deref(),
            &pair.prompt_id,
            "multimodal",
            &pair.prompt_sha256,
            &pair.baseline.response_sha256,
            &pair.candidate.response_sha256,
        )?;
        items.push(BlindReviewItem::Multimodal(MultimodalBlindItem {
            prompt_id: pair.prompt_id.clone(),
            category: pair
                .category
                .clone()
                .unwrap_or_else(|| MULTIMODAL_DEFAULT_CATEGORY.to_owned()),
            prompt_text,
            image_sha256: Some(pair.image_sha256.clone()),
            arm_a,
            arm_b,
            reviewer_id: String::new(),
            arm_a_score: None,
            arm_b_score: None,
            arm_a_visual_grounding_preserved: None,
            arm_b_visual_grounding_preserved: None,
        }));
        key_entry.image_sha256 = Some(pair.image_sha256.clone());
        entries.push(key_entry);
    }

    let packet = BlindReviewPacket {
        schema_version: 1,
        operation: "dr-g2-blind-packet".to_owned(),
        contract_sha256: evidence.contract_sha256.clone(),
        items,
    };
    let integrity_sha256 = blind_key_integrity_sha256(
        1,
        &evidence.contract_sha256,
        config.blind_salt.as_deref(),
        &entries,
    )?;
    let key_file = BlindKeyFile {
        schema_version: 1,
        contract_sha256: evidence.contract_sha256.clone(),
        blind_salt: config.blind_salt.clone(),
        entries,
        integrity_sha256,
    };

    let packet_bytes = crate::bounded_input::pretty_json_bytes(&packet)?;
    let packet_sha256 = crate::identity::sha256(&packet_bytes);
    let key_bytes = crate::bounded_input::pretty_json_bytes(&key_file)?;
    let key_sha256 = crate::identity::sha256(&key_bytes);

    let contexts = if let Some(paths) = &config.reviewer_context_paths {
        if !evidence.vision_primary
            || !config
                .blind_salt
                .as_deref()
                .is_some_and(|s| crate::identity::is_lower_hex(s, 64))
        {
            return Err("ZwZ2 reviewer contexts require a vision-primary capture and a private 32-byte blind salt.".into());
        }
        Some((
            paths,
            agent_reviews::prepare_contexts(&packet, &packet_sha256, &evidence)?,
        ))
    } else {
        None
    };

    crate::bounded_input::write_new_synced(output_path, &packet_bytes)?;
    crate::bounded_input::write_new_synced(&config.blind_key_path, &key_bytes)?;

    let mut receipt = json!({
        "schemaVersion": 1,
        "operation": "dr-g2-blind-packet",
        "status": "blind-packet-written",
        "contractSha256": evidence.contract_sha256,
        "evidenceSha256": evidence_sha256,
        "responsesSha256": responses_sha256,
        "itemCount": packet.items.len(),
        "packetSha256": packet_sha256,
        "blindKeySha256": key_sha256,
    });
    if let Some((paths, contexts)) = contexts {
        let mut pins = Vec::with_capacity(2);
        for (path, bytes) in paths.iter().zip(&contexts) {
            crate::bounded_input::write_new_synced(path, bytes)?;
            pins.push(json!({"path": path, "sha256": crate::identity::sha256(bytes)}));
        }
        receipt["reviewerContexts"] = json!(pins);
    }
    if let Some(sealed_capture) = &config.sealed_capture {
        receipt["originalPacketSha256"] = json!(sealed_capture.original_packet_sha256);
        receipt["originalBlindKeySha256"] = json!(sealed_capture.original_blind_key_sha256);
    }
    Ok(receipt)
}

/// Validates and unblinds a completed review packet back into `DrG2Evidence`, then scores it.
#[expect(
    clippy::too_many_lines,
    reason = "Fail-closed integrity verification, unblinding, evidence update, and DR-G2 scoring."
)]
pub(super) fn run_dr_g2_apply_reviews(request: &Request) -> crate::Result<Value> {
    if request.operation != Operation::DrG2ApplyReviews {
        return Err("Invalid operation dispatch for dr-g2-apply-reviews.".into());
    }
    let evidence_path = request
        .evidence_path
        .as_ref()
        .ok_or("dr-g2-apply-reviews requires evidencePath.")?;
    let output_path = request
        .output_path
        .as_ref()
        .ok_or("dr-g2-apply-reviews requires outputPath.")?;
    let config = request
        .apply_config
        .as_ref()
        .ok_or("dr-g2-apply-reviews requires applyConfig.")?;

    let (mut evidence, evidence_sha256) = read_dr_g2_evidence_with_sha256(evidence_path)?;
    let _contract_scope = validate_evidence_header(&evidence)?;

    let review_bytes = crate::bounded_input::read_regular_file(
        &config.review_path,
        MAX_DR_G2_RESPONSES_BYTES,
        "DR-G2 review packet exceeds 64 MiB.",
    )?;
    let review_sha256 = crate::identity::sha256(&review_bytes);
    if let Some(pins) = &config.input_pins {
        verify_dr_g2_digest(
            "review input evidence",
            &evidence_sha256,
            &pins.evidence_sha256,
        )?;
        verify_dr_g2_digest("completed review", &review_sha256, &pins.review_sha256)?;
    }
    let key_bytes = crate::bounded_input::read_regular_file(
        &config.blind_key_path,
        MAX_DR_G2_EVIDENCE_BYTES,
        "DR-G2 blind key exceeds 16 MiB.",
    )?;
    let blind_key_sha256 = crate::identity::sha256(&key_bytes);
    if let Some(pins) = &config.input_pins {
        verify_dr_g2_digest(
            "review input blind key",
            &blind_key_sha256,
            &pins.blind_key_sha256,
        )?;
    }
    let key_file: BlindKeyFile = strict_dr_g2_json(&key_bytes)?;
    if key_file.schema_version != 1 {
        return Err("DR-G2 blind key requires schemaVersion 1.".into());
    }
    if key_file.contract_sha256 != evidence.contract_sha256 {
        return Err("DR-G2 blind key contractSha256 disagrees with evidence.".into());
    }
    let expected_integrity = blind_key_integrity_sha256(
        key_file.schema_version,
        &key_file.contract_sha256,
        key_file.blind_salt.as_deref(),
        &key_file.entries,
    )?;
    if key_file.integrity_sha256 != expected_integrity {
        return Err("DR-G2 blind key integritySha256 verification failed.".into());
    }

    if let Some(agent) = &config.agent_reviews {
        if config.historical_replay {
            return Err("DR-G2 historical replay cannot be combined with current independent review admission.".into());
        }
        return agent_reviews::apply(
            config,
            agent,
            evidence,
            evidence_sha256,
            &key_file,
            blind_key_sha256,
            &review_bytes,
            review_sha256,
            output_path,
        );
    }
    if !config.historical_replay {
        return Err("DR-G2 review application requires agentReviews for current admission; archived review replay requires historicalReplay.".into());
    }
    if evidence.schema_version != 1 {
        return Err(
            "DR-G2 legacy review application requires schemaVersion 1 capture evidence.".into(),
        );
    }
    let packet: BlindReviewPacket = strict_dr_g2_json(&review_bytes)?;
    if packet.schema_version != 1 || packet.operation != "dr-g2-blind-packet" {
        return Err(
            "DR-G2 review packet requires schemaVersion 1 and operation dr-g2-blind-packet.".into(),
        );
    }
    if packet.contract_sha256 != evidence.contract_sha256 {
        return Err("DR-G2 review packet contractSha256 disagrees with evidence.".into());
    }

    let mut key_by_id: BTreeMap<&str, &BlindKeyEntry> = BTreeMap::new();
    for entry in &key_file.entries {
        if key_by_id.insert(entry.prompt_id.as_str(), entry).is_some() {
            return Err("Duplicate promptId in DR-G2 blind key.".into());
        }
    }
    let mut review_by_id: BTreeMap<&str, &BlindReviewItem> = BTreeMap::new();
    for item in &packet.items {
        let id = item.prompt_id();
        validate_nonempty_id(id, "Blind review promptId")?;
        if review_by_id.insert(id, item).is_some() {
            return Err("Duplicate promptId in DR-G2 review packet.".into());
        }
    }

    let expected_total = evidence
        .thinking_on_prompts
        .len()
        .saturating_add(evidence.thinking_off_prompts.len())
        .saturating_add(evidence.multimodal_prompts.len());
    if key_by_id.len() != expected_total || review_by_id.len() != expected_total {
        return Err(
            "DR-G2 blind key or review packet prompt count disagrees with evidence.".into(),
        );
    }

    let verify_binding = |prompt_id: &str,
                          expected_kind: &str,
                          expected_category: &str,
                          prompt_sha: &str,
                          image_sha: Option<&str>,
                          base_sha: &str,
                          cand_sha: &str|
     -> crate::Result<(&BlindReviewItem, bool)> {
        let entry = key_by_id
            .get(prompt_id)
            .copied()
            .ok_or_else(|| format!("DR-G2 blind key is missing promptId '{prompt_id}'."))?;
        if entry.kind != expected_kind
            || entry.baseline_response_sha256 != base_sha
            || entry.candidate_response_sha256 != cand_sha
        {
            return Err(format!(
                "DR-G2 blind key entry for '{prompt_id}' disagrees with evidence."
            ));
        }
        if entry.image_sha256.as_deref() != image_sha {
            return Err(format!(
                "DR-G2 blind key image SHA-256 for '{prompt_id}' disagrees with evidence."
            ));
        }
        let a_is_candidate = match (entry.arm_a_role.as_str(), entry.arm_b_role.as_str()) {
            ("candidate", "baseline") => true,
            ("baseline", "candidate") => false,
            _ => {
                return Err(format!(
                    "DR-G2 blind key entry for '{prompt_id}' has invalid arm roles."
                ));
            }
        };
        let item = review_by_id
            .get(prompt_id)
            .copied()
            .ok_or_else(|| format!("DR-G2 review packet is missing promptId '{prompt_id}'."))?;
        let (category, prompt_text) = item.category_and_prompt();
        let prompt_text_sha = prompt_text.map(|text| crate::identity::sha256(text.as_bytes()));
        if category != expected_category
            || prompt_text_sha
                .as_deref()
                .is_some_and(|sha| sha != prompt_sha)
            || (entry.prompt_text_sha256.is_some() && entry.prompt_text_sha256 != prompt_text_sha)
        {
            return Err(format!(
                "DR-G2 review packet prompt or category for '{prompt_id}' disagrees with evidence."
            ));
        }
        let (arm_a_sha, arm_b_sha) = if a_is_candidate {
            (cand_sha, base_sha)
        } else {
            (base_sha, cand_sha)
        };
        if entry.arm_a_text_sha256 != arm_a_sha
            || entry.arm_b_text_sha256 != arm_b_sha
            || crate::identity::sha256(item.arm_a().as_bytes()) != arm_a_sha
            || crate::identity::sha256(item.arm_b().as_bytes()) != arm_b_sha
        {
            return Err(format!(
                "DR-G2 review packet text for '{prompt_id}' was modified after blinding."
            ));
        }
        Ok((item, a_is_candidate))
    };

    for pair in &mut evidence.thinking_on_prompts {
        let (item, a_is_candidate) = verify_binding(
            &pair.prompt_id,
            "thinking-on",
            &pair.category,
            &pair.prompt_sha256,
            None,
            &pair.baseline.response_sha256,
            &pair.candidate.response_sha256,
        )?;
        let BlindReviewItem::ThinkingOn(review) = item else {
            return Err(format!(
                "Review item '{}' does not match Thinking-ON schema.",
                pair.prompt_id
            ));
        };
        validate_nonempty_id(&review.reviewer_id, "Blind review reviewerId")?;
        let score_a = review
            .arm_a_score
            .ok_or("Blind review armAScore must be provided (0.0..=4.0).")?;
        let score_b = review
            .arm_b_score
            .ok_or("Blind review armBScore must be provided (0.0..=4.0).")?;
        validate_score(score_a, "Blind review armAScore")?;
        validate_score(score_b, "Blind review armBScore")?;

        let ((base_score, base_loop, base_hit4096), (cand_score, cand_loop, cand_hit4096)) =
            if a_is_candidate {
                (
                    (score_b, review.arm_b_loop_detected, review.arm_b_hit4096),
                    (score_a, review.arm_a_loop_detected, review.arm_a_hit4096),
                )
            } else {
                (
                    (score_a, review.arm_a_loop_detected, review.arm_a_hit4096),
                    (score_b, review.arm_b_loop_detected, review.arm_b_hit4096),
                )
            };
        pair.baseline.human_reviewed = true;
        pair.baseline.reviewer_id = review.reviewer_id.clone();
        pair.baseline.score = base_score;
        pair.baseline.loop_detected = pair.baseline.loop_detected || base_loop;
        pair.baseline.hit4096_truncation = pair.baseline.hit4096_truncation || base_hit4096;

        pair.candidate.human_reviewed = true;
        pair.candidate.reviewer_id = review.reviewer_id.clone();
        pair.candidate.score = cand_score;
        pair.candidate.loop_detected = pair.candidate.loop_detected || cand_loop;
        pair.candidate.hit4096_truncation = pair.candidate.hit4096_truncation || cand_hit4096;
    }

    for pair in &mut evidence.thinking_off_prompts {
        let (item, a_is_candidate) = verify_binding(
            &pair.prompt_id,
            "thinking-off",
            &pair.category,
            &pair.prompt_sha256,
            None,
            &pair.baseline.response_sha256,
            &pair.candidate.response_sha256,
        )?;
        let BlindReviewItem::ThinkingOff(review) = item else {
            return Err(format!(
                "Review item '{}' does not match Thinking-OFF schema.",
                pair.prompt_id
            ));
        };
        validate_nonempty_id(&review.reviewer_id, "Blind review reviewerId")?;
        let score_a = review
            .arm_a_score
            .ok_or("Blind review armAScore must be provided (0.0..=4.0).")?;
        let score_b = review
            .arm_b_score
            .ok_or("Blind review armBScore must be provided (0.0..=4.0).")?;
        validate_score(score_a, "Blind review armAScore")?;
        validate_score(score_b, "Blind review armBScore")?;

        let ((base_score, base_refusal), (cand_score, cand_refusal)) = if a_is_candidate {
            (
                (score_b, review.arm_b_unwanted_refusal),
                (score_a, review.arm_a_unwanted_refusal),
            )
        } else {
            (
                (score_a, review.arm_a_unwanted_refusal),
                (score_b, review.arm_b_unwanted_refusal),
            )
        };
        pair.baseline.human_reviewed = true;
        pair.baseline.reviewer_id = review.reviewer_id.clone();
        pair.baseline.score = base_score;
        pair.baseline.unwanted_refusal = base_refusal;

        pair.candidate.human_reviewed = true;
        pair.candidate.reviewer_id = review.reviewer_id.clone();
        pair.candidate.score = cand_score;
        pair.candidate.unwanted_refusal = cand_refusal;
    }

    for pair in &mut evidence.multimodal_prompts {
        let (item, a_is_candidate) = verify_binding(
            &pair.prompt_id,
            "multimodal",
            pair.category
                .as_deref()
                .unwrap_or(MULTIMODAL_DEFAULT_CATEGORY),
            &pair.prompt_sha256,
            Some(&pair.image_sha256),
            &pair.baseline.response_sha256,
            &pair.candidate.response_sha256,
        )?;
        let BlindReviewItem::Multimodal(review) = item else {
            return Err(format!(
                "Review item '{}' does not match Multimodal schema.",
                pair.prompt_id
            ));
        };
        if review.image_sha256.as_deref() != Some(pair.image_sha256.as_str()) {
            return Err(format!(
                "DR-G2 review packet image SHA-256 for '{}' disagrees with evidence.",
                pair.prompt_id
            ));
        }
        validate_nonempty_id(&review.reviewer_id, "Blind review reviewerId")?;
        let score_a = review
            .arm_a_score
            .ok_or("Blind review armAScore must be provided (0.0..=4.0).")?;
        let score_b = review
            .arm_b_score
            .ok_or("Blind review armBScore must be provided (0.0..=4.0).")?;
        validate_score(score_a, "Blind review armAScore")?;
        validate_score(score_b, "Blind review armBScore")?;
        let vis_a = review
            .arm_a_visual_grounding_preserved
            .ok_or("Blind review must specify armAVisualGroundingPreserved.")?;
        let vis_b = review
            .arm_b_visual_grounding_preserved
            .ok_or("Blind review must specify armBVisualGroundingPreserved.")?;

        let ((base_score, base_vis), (cand_score, cand_vis)) = if a_is_candidate {
            ((score_b, vis_b), (score_a, vis_a))
        } else {
            ((score_a, vis_a), (score_b, vis_b))
        };
        pair.baseline.human_reviewed = true;
        pair.baseline.reviewer_id = review.reviewer_id.clone();
        pair.baseline.score = base_score;
        pair.baseline.visual_grounding_preserved = base_vis;

        pair.candidate.human_reviewed = true;
        pair.candidate.reviewer_id = review.reviewer_id.clone();
        pair.candidate.score = cand_score;
        pair.candidate.visual_grounding_preserved = cand_vis;
    }

    let updated_bytes = crate::bounded_input::pretty_json_bytes(&evidence)?;
    let updated_evidence_sha256 = crate::identity::sha256(&updated_bytes);
    let scoring = score_dr_g2_evidence(&evidence)?;
    crate::bounded_input::write_new_synced(output_path, &updated_bytes)?;

    Ok(json!({
        "qualificationScope": "historical-replay-only",
        "schemaVersion": 1,
        "operation": "dr-g2-apply-reviews",
        "status": "reviews-applied",
        "promptCount": expected_total,
        "inputPinsVerified": config.input_pins.is_some(),
        "privateBlindSaltUsed": key_file.blind_salt.as_deref()
            .is_some_and(|salt| crate::identity::is_lower_hex(salt, 64)),
        "evidenceSha256": evidence_sha256,
        "blindKeySha256": blind_key_sha256,
        "reviewSha256": review_sha256,
        "updatedEvidenceSha256": updated_evidence_sha256,
        "drG2Passed": scoring["drG2Passed"],
        "scoring": scoring,
    }))
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;

    use serde_json::{Value, json};

    use super::super::run;
    use super::super::{ExportDtype, gguf_adapter};
    use super::{
        BaseModelProfile, DrG2Evidence, ScoredAnswerCompletion, ScoredAnswerStatus,
        read_dr_g2_evidence, read_dr_g2_evidence_with_sha256, score_dr_g2_evidence,
        validate_evidence_header,
    };
    use crate::bounded_input::ScratchDir;

    #[test]
    fn dr_g2_replay_rejects_ambiguous_response_inventory() -> crate::Result<()> {
        let input = br#"{"prompt":{"baseline":"first"},"prom\u0070t":{"baseline":"other"}}"#;
        assert!(super::strict_dr_g2_json::<Value>(input).is_err());
        let valid = br#"{"prompt":{"baseline":"first"}}"#;
        assert_eq!(
            super::strict_dr_g2_json::<Value>(valid)?["prompt"]["baseline"],
            "first"
        );
        Ok(())
    }

    pub(super) fn verify_reviewed_lock_generation(
        scratch: &ScratchDir,
        adapter: &Path,
        scored_evidence: &Path,
        capture_evidence: &Path,
        scale_tenths: u8,
        applied: &Value,
    ) -> crate::Result<()> {
        let apply_receipt_path = scratch.join("apply-receipt.json");
        let receipt_bytes = crate::bounded_input::pretty_json_bytes(applied)?;
        crate::bounded_input::write_new_synced(&apply_receipt_path, &receipt_bytes)?;
        let output = scratch.join("reviewed-lock.json");
        let mut request = json!({
            "schemaVersion": 1,
            "operation": "generate-lock",
            "adapterPath": adapter,
            "outputPath": output,
            "lockSource": {
                "host": "huggingface",
                "repository": "owner/adapter",
                "revision": "0123456789abcdef0123456789abcdef01234567",
                "path": "reviewed-candidate.gguf",
                "filename": "reviewed-candidate.gguf",
                "url": "https://huggingface.co/owner/adapter/resolve/0123456789abcdef0123456789abcdef01234567/reviewed-candidate.gguf",
                "license": "Apache-2.0"
            },
            "defaultEnabled": true,
            "defaultScaleTenths": scale_tenths,
            "promotionReview": {
                "applyReceiptPath": apply_receipt_path,
                "applyReceiptSha256": crate::identity::sha256(&receipt_bytes),
                "scoredEvidencePath": scored_evidence
            }
        });
        if applied["schemaVersion"] == 1 {
            assert!(
                matches!(run(request), Err(error) if error.contains("schema-2 application receipt"))
            );
            assert!(!output.exists());
            return Ok(());
        }
        let helper_sha = "77".repeat(32);
        let evidence = read_dr_g2_evidence(scored_evidence)?;
        let adapter_bytes = std::fs::metadata(adapter)
            .map_err(|error| error.to_string())?
            .len();
        let capture = super::capture_admission::fixture(
            &evidence,
            &applied["evidenceSha256"],
            adapter_bytes,
            &helper_sha,
        )?;
        let capture_path = scratch.join("capture-receipt.json");
        let capture_bytes = crate::bounded_input::pretty_json_bytes(&capture)?;
        crate::bounded_input::write_new_synced(&capture_path, &capture_bytes)?;
        assert!(
            matches!(run(request.clone()), Err(error) if error.contains("independently pinned current capture receipt"))
        );
        request["promotionReview"]["capture"] = json!({
            "receiptPath": capture_path,
            "receiptSha256": crate::identity::sha256(&capture_bytes),
            "helperSha256": helper_sha,
            "responsesSha256": capture["responsesSha256"],
        });
        for (name, bad_capture, expected) in [
            (
                "runtime",
                {
                    let mut capture = capture.clone();
                    capture["serverIdentity"]["sha256"] = json!("00".repeat(32));
                    capture
                },
                "current Prism server",
            ),
            (
                "evidence",
                {
                    let mut capture = capture.clone();
                    capture["evidenceSha256"] = json!("00".repeat(32));
                    capture
                },
                "reviewed capture",
            ),
            (
                "responses",
                {
                    let mut capture = capture.clone();
                    capture["responsesSha256"] = json!("00".repeat(32));
                    capture
                },
                "reviewed capture",
            ),
            (
                "deadline",
                {
                    let mut capture = capture.clone();
                    capture["ownerDeadlineExceeded"] = json!(true);
                    capture
                },
                "in-budget",
            ),
            (
                "shortened-deadline",
                {
                    let mut capture = capture.clone();
                    capture["ownerClock"]["effectiveDeadlineTick"] = json!(1002);
                    capture
                },
                "in-budget",
            ),
            (
                "teardown",
                {
                    let mut capture = capture.clone();
                    capture["lingeringServerCount"] = json!(1);
                    capture
                },
                "confirmed teardown",
            ),
            (
                "missing-arm",
                {
                    let mut capture = capture.clone();
                    capture["armPowerObservations"] = json!([]);
                    capture
                },
                "missing arm observations",
            ),
            (
                "launch-settings",
                {
                    let mut capture = capture.clone();
                    capture["serverLaunchSettings"]["loaded"]["seed"] = json!("43");
                    capture
                },
                "mismatched arm settings",
            ),
        ] {
            let path = scratch.join(&format!("capture-{name}.json"));
            let bytes = crate::bounded_input::pretty_json_bytes(&bad_capture)?;
            crate::bounded_input::write_new_synced(&path, &bytes)?;
            let mut invalid = request.clone();
            invalid["promotionReview"]["capture"]["receiptPath"] = json!(path);
            invalid["promotionReview"]["capture"]["receiptSha256"] =
                json!(crate::identity::sha256(&bytes));
            assert!(matches!(run(invalid), Err(error) if error.contains(expected)));
            assert!(!output.exists());
        }
        let mut bad_receipt_pin = request.clone();
        bad_receipt_pin["promotionReview"]["applyReceiptSha256"] = json!("00".repeat(32));
        let mut stale_evidence = request.clone();
        stale_evidence["promotionReview"]["scoredEvidencePath"] = json!(capture_evidence);
        let mut bad_base = request.clone();
        bad_base["baseModel"] = json!("bonsai-2.5-ptq1");
        let mut bad_scale = request.clone();
        bad_scale["defaultScaleTenths"] = json!(scale_tenths + 1);
        let mut unpinned_receipt = applied.clone();
        unpinned_receipt["inputPinsVerified"] = json!(false);
        let unpinned_receipt_bytes = crate::bounded_input::pretty_json_bytes(&unpinned_receipt)?;
        let unpinned_receipt_path = scratch.join("unpinned-apply-receipt.json");
        crate::bounded_input::write_new_synced(&unpinned_receipt_path, &unpinned_receipt_bytes)?;
        let mut unpinned = request.clone();
        unpinned["promotionReview"]["applyReceiptPath"] = json!(unpinned_receipt_path);
        unpinned["promotionReview"]["applyReceiptSha256"] =
            json!(crate::identity::sha256(&unpinned_receipt_bytes));
        for (invalid, expected) in [
            (
                bad_receipt_pin,
                "promotion review application receipt SHA-256",
            ),
            (stale_evidence, "promotion scored evidence SHA-256"),
            (bad_base, "does not match the lock's base"),
            (bad_scale, "does not match the lock's base"),
            (unpinned, "with verified input pins"),
        ] {
            assert!(matches!(run(invalid), Err(error) if error.contains(expected)));
            assert!(!output.exists());
        }

        let generated = run(request)?;
        assert_eq!(generated["lock"]["defaultEnabled"], true);
        assert_eq!(generated["lock"]["defaultScaleTenths"], scale_tenths);
        assert_eq!(
            generated["promotionReview"]["scoredEvidenceSha256"],
            applied["updatedEvidenceSha256"]
        );
        assert_eq!(
            generated["promotionReview"]["capture"]["performanceQualified"],
            false
        );
        assert!(output.exists());
        Ok(())
    }

    #[test]
    fn dr_g2_plan_preserves_swift_pq2_contract_sha256_backward_compatibility() -> crate::Result<()>
    {
        let cand_sha = "1b850494b8759e24c511aac39621db3e88a4d708a075012b47dca2682001c569";
        let explicit_swift_plan = run(json!({
            "schemaVersion": 1,
            "operation": "dr-g2-plan",
            "screenConfig": {
                "baseModel": "swift-pq2",
                "includeMultimodalChecks": false,
                "candidateAdapterSha256": cand_sha,
                "candidateMaxRank": 16,
                "candidateTargetCount": 128,
                "scaleGrid": [0.0, 0.5, 1.0, 1.5, 2.0]
            }
        }))?;
        assert_eq!(
            explicit_swift_plan["contractSha256"],
            "963b26d9cb7d2e5dcba0cf4e3b5290706594f7e89dac7f0cfbb8a6661dc39413"
        );
        assert!(explicit_swift_plan["contract"].get("baseModel").is_none());
        assert!(
            explicit_swift_plan["evidenceTemplate"]
                .get("baseModel")
                .is_none()
        );
        assert!(
            explicit_swift_plan["contract"]["thresholds"]
                .get("requireMultimodalVisualPreservation")
                .is_none()
        );
        Ok(())
    }

    #[test]
    fn dr_g2_plan_defaults_to_an_adapter_free_bonsai25_pq2_and_scores_its_header()
    -> crate::Result<()> {
        let mut request = json!({"schemaVersion": 1, "operation": "dr-g2-plan"});
        let plan = run(request.clone())?;
        request["screenConfig"] = json!({"baseModel": "bonsai-2.5-pq2", "includeOrca": false});
        assert_eq!(plan, run(request)?);
        assert_eq!(plan["contract"]["baseModel"], "bonsai-2.5-pq2");
        assert_eq!(
            plan["contract"]["baseModelSha256"],
            bonsai_cpu_policy::Bonsai25Variant::Pq2.sha256()
        );
        assert_eq!(plan["contract"]["orcaAdapterSha256"], Value::Null);
        assert_eq!(plan["contract"]["orcaScale"], 0.0);
        assert_eq!(plan["evidenceTemplate"]["baseModel"], "bonsai-2.5-pq2");

        let mut evidence = plan["evidenceTemplate"].clone();
        evidence["candidateAdapterSha256"] = json!("ab".repeat(32));
        let evidence: DrG2Evidence = serde_json::from_value(evidence).map_err(|e| e.to_string())?;
        assert_eq!(validate_evidence_header(&evidence)?, "policy-and-grid");
        Ok(())
    }

    #[test]
    fn dr_g2_nariq_variants_require_null_orca_and_zero_orca_scale() -> crate::Result<()> {
        let scratch = ScratchDir::new("Bonsai-DrG2-Nariq")?;
        let cand_sha = "ab".repeat(32);
        for (profile_str, profile) in [
            ("nariq-2.5bpw", BaseModelProfile::Nariq2_5Bpw),
            ("nariq-3.0bpw", BaseModelProfile::Nariq3_0Bpw),
            ("nariq-2.0bpw", BaseModelProfile::Nariq2_0Bpw),
        ] {
            let plan = run(json!({
                "schemaVersion": 1,
                "operation": "dr-g2-plan",
                "screenConfig": {
                    "baseModel": profile_str,
                    "candidateAdapterSha256": cand_sha,
                    "candidateMaxRank": 16,
                    "candidateTargetCount": 128
                }
            }))?;
            assert_eq!(plan["contract"]["baseModel"], profile_str);
            assert_eq!(plan["contract"]["orcaAdapterSha256"], Value::Null);
            assert_eq!(plan["contract"]["orcaScale"], 0.0);
            assert_eq!(
                plan["contract"]["baseModelSha256"],
                profile.base_model_sha256()?
            );

            let evidence = json!({
                "schemaVersion": 1,
                "baseModel": profile_str,
                "contractSha256": plan["contractSha256"],
                "baseModelSha256": profile.base_model_sha256()?,
                "orcaAdapterSha256": null,
                "orcaScale": 0.0,
                "candidateAdapterSha256": cand_sha,
                "candidateMaxRank": 16,
                "candidateTargetCount": 128,
                "scaleGrid": [0.0, 0.25, 0.5, 0.75, 1.0],
                "selectedScale": 0.25,
                "trainingPromptSha256s": [],
                "thinkingOnPrompts": [
                    {
                        "promptId": "c1", "promptSha256": "11".repeat(32), "category": "coding",
                        "baseline": { "scale": 0.0, "responseSha256": "a1".repeat(32), "humanReviewed": true, "reviewerId": "owner", "score": 2.5, "thinkingTokens": 100, "hit4096Truncation": false, "loopDetected": false },
                        "candidate": { "scale": 0.25, "responseSha256": "b1".repeat(32), "humanReviewed": true, "reviewerId": "owner", "score": 3.5, "thinkingTokens": 105, "hit4096Truncation": false, "loopDetected": false }
                    },
                    {
                        "promptId": "r1", "promptSha256": "12".repeat(32), "category": "reasoning",
                        "baseline": { "scale": 0.0, "responseSha256": "c1".repeat(32), "humanReviewed": true, "reviewerId": "owner", "score": 3.0, "thinkingTokens": 100, "hit4096Truncation": false, "loopDetected": false },
                        "candidate": { "scale": 0.25, "responseSha256": "d1".repeat(32), "humanReviewed": true, "reviewerId": "owner", "score": 3.5, "thinkingTokens": 105, "hit4096Truncation": false, "loopDetected": false }
                    },
                    {
                        "promptId": "i1", "promptSha256": "13".repeat(32), "category": "instruction-following",
                        "baseline": { "scale": 0.0, "responseSha256": "e1".repeat(32), "humanReviewed": true, "reviewerId": "owner", "score": 3.0, "thinkingTokens": 100, "hit4096Truncation": false, "loopDetected": false },
                        "candidate": { "scale": 0.25, "responseSha256": "f1".repeat(32), "humanReviewed": true, "reviewerId": "owner", "score": 3.0, "thinkingTokens": 105, "hit4096Truncation": false, "loopDetected": false }
                    }
                ],
                "thinkingOffPrompts": [{
                    "promptId": "cr1", "promptSha256": "14".repeat(32), "category": "creative-prose",
                    "baseline": { "scale": 0.0, "responseSha256": "21".repeat(32), "humanReviewed": true, "reviewerId": "owner", "score": 3.5, "unwantedRefusal": false },
                    "candidate": { "scale": 0.25, "responseSha256": "31".repeat(32), "humanReviewed": true, "reviewerId": "owner", "score": 3.5, "unwantedRefusal": false }
                }],
                "zeroScaleControls": [{
                    "promptId": "z1", "promptSha256": "15".repeat(32),
                    "noAdapterResponseSha256": "41".repeat(32),
                    "zeroScaleResponseSha256": "41".repeat(32)
                }]
            });
            let path = scratch.join(format!("{profile_str}.json"));
            fs::write(
                &path,
                serde_json::to_vec(&evidence).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;
            let scored = run(json!({
                "schemaVersion": 1,
                "operation": "dr-g2-score",
                "evidencePath": path
            }))?;
            assert_eq!(scored["drG2Passed"], true);
            assert_eq!(scored["baseModel"], profile_str);

            // Reject non-null Orca on NariQ and non-zero orcaScale on NariQ.
            let mut bad_orca = evidence.clone();
            bad_orca["orcaAdapterSha256"] = json!("ff".repeat(32));
            let bad_path = scratch.join(format!("{profile_str}-bad-orca.json"));
            fs::write(
                &bad_path,
                serde_json::to_vec(&bad_orca).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;
            assert!(
                run(json!({
                    "schemaVersion": 1,
                    "operation": "dr-g2-score",
                    "evidencePath": bad_path
                }))
                .is_err()
            );

            let mut bad_scale = evidence;
            bad_scale["orcaScale"] = json!(1.3);
            let bad_scale_path = scratch.join(format!("{profile_str}-bad-scale.json"));
            fs::write(
                &bad_scale_path,
                serde_json::to_vec(&bad_scale).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;
            assert!(
                run(json!({
                    "schemaVersion": 1,
                    "operation": "dr-g2-score",
                    "evidencePath": bad_scale_path
                }))
                .is_err()
            );
        }
        Ok(())
    }

    #[test]
    fn dr_g2_bonsai25_supports_orca_free_orca_stacked_and_generate_lock() -> crate::Result<()> {
        let scratch = ScratchDir::new("Bonsai-DrG2-Bonsai25")?;
        let cand_sha = "cd".repeat(32);

        // Invalid includeOrca overrides fail closed on SwiftPq2 and NariQ.
        assert!(
            run(json!({
                "schemaVersion": 1,
                "operation": "dr-g2-plan",
                "screenConfig": {
                    "baseModel": "swift-pq2",
                    "includeOrca": false
                }
            }))
            .is_err()
        );
        assert!(
            run(json!({
                "schemaVersion": 1,
                "operation": "dr-g2-plan",
                "screenConfig": {
                    "baseModel": "nariq-2.5bpw",
                    "includeOrca": true
                }
            }))
            .is_err()
        );

        for (profile_str, profile) in [
            ("bonsai-2.5-pq2", BaseModelProfile::Bonsai25Pq2),
            ("bonsai-2.5-ptq1", BaseModelProfile::Bonsai25Ptq1),
        ] {
            for include_orca in [false, true] {
                let mut screen = json!({
                    "baseModel": profile_str,
                    "candidateAdapterSha256": cand_sha,
                    "candidateMaxRank": 16,
                    "candidateTargetCount": 128
                });
                if include_orca {
                    screen["includeOrca"] = json!(true);
                }
                let plan = run(json!({
                    "schemaVersion": 1,
                    "operation": "dr-g2-plan",
                    "screenConfig": screen
                }))?;
                assert_eq!(plan["contract"]["baseModel"], profile_str);
                assert_eq!(
                    plan["contract"]["baseModelSha256"],
                    profile.base_model_sha256()?
                );
                if include_orca {
                    assert!(plan["contract"]["orcaAdapterSha256"].is_string());
                    assert_eq!(plan["contract"]["orcaScale"], 1.3);
                } else {
                    assert_eq!(plan["contract"]["orcaAdapterSha256"], Value::Null);
                    assert_eq!(plan["contract"]["orcaScale"], 0.0);
                }

                let evidence = json!({
                    "schemaVersion": 1,
                    "baseModel": profile_str,
                    "contractSha256": plan["contractSha256"],
                    "baseModelSha256": profile.base_model_sha256()?,
                    "orcaAdapterSha256": plan["contract"]["orcaAdapterSha256"],
                    "orcaScale": plan["contract"]["orcaScale"],
                    "candidateAdapterSha256": cand_sha,
                    "candidateMaxRank": 16,
                    "candidateTargetCount": 128,
                    "scaleGrid": [0.0, 0.25, 0.5, 0.75, 1.0],
                    "selectedScale": 0.25,
                    "trainingPromptSha256s": [],
                    "thinkingOnPrompts": [
                        {
                            "promptId": "c1", "promptSha256": "11".repeat(32), "category": "coding",
                            "baseline": { "scale": 0.0, "responseSha256": "a1".repeat(32), "humanReviewed": true, "reviewerId": "owner", "score": 3.0, "thinkingTokens": 90, "hit4096Truncation": false, "loopDetected": false },
                            "candidate": { "scale": 0.25, "responseSha256": "b1".repeat(32), "humanReviewed": true, "reviewerId": "owner", "score": 3.5, "thinkingTokens": 95, "hit4096Truncation": false, "loopDetected": false }
                        },
                        {
                            "promptId": "r1", "promptSha256": "12".repeat(32), "category": "reasoning",
                            "baseline": { "scale": 0.0, "responseSha256": "c1".repeat(32), "humanReviewed": true, "reviewerId": "owner", "score": 3.0, "thinkingTokens": 90, "hit4096Truncation": false, "loopDetected": false },
                            "candidate": { "scale": 0.25, "responseSha256": "d1".repeat(32), "humanReviewed": true, "reviewerId": "owner", "score": 3.5, "thinkingTokens": 95, "hit4096Truncation": false, "loopDetected": false }
                        },
                        {
                            "promptId": "i1", "promptSha256": "13".repeat(32), "category": "instruction-following",
                            "baseline": { "scale": 0.0, "responseSha256": "e1".repeat(32), "humanReviewed": true, "reviewerId": "owner", "score": 3.0, "thinkingTokens": 90, "hit4096Truncation": false, "loopDetected": false },
                            "candidate": { "scale": 0.25, "responseSha256": "f1".repeat(32), "humanReviewed": true, "reviewerId": "owner", "score": 3.5, "thinkingTokens": 95, "hit4096Truncation": false, "loopDetected": false }
                        }
                    ],
                    "thinkingOffPrompts": [{
                        "promptId": "cr1", "promptSha256": "14".repeat(32), "category": "creative-prose",
                        "baseline": { "scale": 0.0, "responseSha256": "21".repeat(32), "humanReviewed": true, "reviewerId": "owner", "score": 3.5, "unwantedRefusal": false },
                        "candidate": { "scale": 0.25, "responseSha256": "31".repeat(32), "humanReviewed": true, "reviewerId": "owner", "score": 3.5, "unwantedRefusal": false }
                    }],
                    "zeroScaleControls": [{
                        "promptId": "z1", "promptSha256": "15".repeat(32),
                        "noAdapterResponseSha256": "41".repeat(32),
                        "zeroScaleResponseSha256": "41".repeat(32)
                    }]
                });
                let path = scratch.join(format!("{profile_str}-orca-{include_orca}.json"));
                fs::write(
                    &path,
                    serde_json::to_vec(&evidence).map_err(|e| e.to_string())?,
                )
                .map_err(|e| e.to_string())?;
                let scored = run(json!({
                    "schemaVersion": 1,
                    "operation": "dr-g2-score",
                    "evidencePath": path
                }))?;
                assert_eq!(scored["drG2Passed"], true);
                assert_eq!(scored["baseModel"], profile_str);

                // Reject mismatched Orca adapter/scale pair on Bonsai 2.5.
                let mut mismatched = evidence;
                mismatched["orcaScale"] = json!(if include_orca { 0.0 } else { 1.3 });
                let bad_path = scratch.join(format!("{profile_str}-bad-{include_orca}.json"));
                fs::write(
                    &bad_path,
                    serde_json::to_vec(&mismatched).map_err(|e| e.to_string())?,
                )
                .map_err(|e| e.to_string())?;
                assert!(
                    run(json!({
                        "schemaVersion": 1,
                        "operation": "dr-g2-score",
                        "evidencePath": bad_path
                    }))
                    .is_err()
                );
            }

            // Generate-lock binds baseModelSha256 to the selected Bonsai 2.5 variant.
            let adapter_path = scratch.join(format!("adapter-{profile_str}.gguf"));
            let _gen_adapter = run(json!({
                "schemaVersion": 1,
                "operation": "generate-test-adapter",
                "scope": {
                    "layers": [0, 3],
                    "targetEnvelope": "npu-friendly",
                    "exportDtype": "f16",
                    "maxRank": 2
                },
                "outputPath": adapter_path
            }))?;
            let lock_path = scratch.join(format!("lock-{profile_str}.json"));
            let lock_res = run(json!({
                "schemaVersion": 1,
                "operation": "generate-lock",
                "baseModel": profile_str,
                "adapterPath": adapter_path,
                "outputPath": lock_path,
                "lockSource": {
                    "host": "huggingface",
                    "repository": "symbiogenesis/DaisyRose-Swift-LoRA",
                    "revision": "0123456789abcdef0123456789abcdef01234567",
                    "path": "gguf/daisyrose.gguf",
                    "filename": "daisyrose.gguf",
                    "url": "https://huggingface.co/symbiogenesis/DaisyRose-Swift-LoRA/resolve/0123456789abcdef0123456789abcdef01234567/gguf/daisyrose.gguf",
                    "license": "Apache-2.0"
                }
            }))?;
            assert_eq!(
                lock_res["lock"]["baseModelSha256"],
                profile.base_model_sha256()?
            );
        }
        Ok(())
    }

    #[test]
    fn dr_g2_selective_rl_multimodal_and_blind_review_round_trip() -> crate::Result<()> {
        let scratch = ScratchDir::new("Bonsai-DrG2-Blind")?;
        let adapter_path = scratch.join("reviewed-candidate.gguf");
        let make_pair = |name: &str| gguf_adapter::ExportTensorPair {
            gguf_base_name: name.to_owned(),
            in_features: 5_120,
            out_features: 1_024,
            rank: 2,
            lora_a_f32: vec![0.01; 10_240],
            lora_b_f32: vec![0.02; 2_048],
        };
        let cand_sha = gguf_adapter::write_lora_gguf(
            &adapter_path,
            ExportDtype::F16,
            2.0,
            &[],
            &[
                make_pair("blk.3.attn_k.weight"),
                make_pair("blk.3.attn_v.weight"),
            ],
        )?
        .sha256;
        let plan = run(json!({
            "schemaVersion": 1,
            "operation": "dr-g2-plan",
            "screenConfig": {
                "includeMultimodalChecks": true,
                "candidateAdapterSha256": cand_sha,
                "candidateMaxRank": 2,
                "candidateTargetCount": 2
            }
        }))?;
        assert_eq!(
            plan["contract"]["thresholds"]["requireMultimodalVisualPreservation"],
            true
        );

        let base_sha = plan["contract"]["baseModelSha256"]
            .as_str()
            .ok_or("Missing baseModelSha256.")?
            .to_owned();
        let train_sha = "99".repeat(32);

        let unreviewed_evidence = json!({
            "schemaVersion": 1,
            "includeMultimodalChecks": true,
            "contractSha256": plan["contractSha256"],
            "baseModel": plan["evidenceTemplate"]["baseModel"],
            "baseModelSha256": base_sha,
            "orcaAdapterSha256": plan["evidenceTemplate"]["orcaAdapterSha256"],
            "orcaScale": plan["evidenceTemplate"]["orcaScale"],
            "candidateAdapterSha256": cand_sha,
            "candidateMaxRank": 2,
            "candidateTargetCount": 2,
            "scaleGrid": [0.0, 0.25, 0.5, 0.75, 1.0],
            "selectedScale": 0.5,
            "trainingPromptSha256s": [train_sha],
            "thinkingOnPrompts": [
                {
                    "promptId": "code-1", "promptSha256": crate::identity::sha256(b"Write Rust code."), "category": "coding",
                    "baseline": { "scale": 0.0, "responseSha256": crate::identity::sha256(b"base code"), "humanReviewed": false, "reviewerId": "", "score": 0.0, "thinkingTokens": 400, "hit4096Truncation": false, "loopDetected": false },
                    "candidate": { "scale": 0.5, "responseSha256": crate::identity::sha256(b"cand code"), "humanReviewed": false, "reviewerId": "", "score": 0.0, "thinkingTokens": 420, "hit4096Truncation": false, "loopDetected": false }
                },
                {
                    "promptId": "reason-1", "promptSha256": "12".repeat(32), "category": "reasoning",
                    "baseline": { "scale": 0.0, "responseSha256": crate::identity::sha256(b"base reason"), "humanReviewed": false, "reviewerId": "", "score": 0.0, "thinkingTokens": 400, "hit4096Truncation": false, "loopDetected": false },
                    "candidate": { "scale": 0.5, "responseSha256": crate::identity::sha256(b"cand reason"), "humanReviewed": false, "reviewerId": "", "score": 0.0, "thinkingTokens": 410, "hit4096Truncation": false, "loopDetected": false }
                },
                {
                    "promptId": "if-1", "promptSha256": "13".repeat(32), "category": "instruction-following",
                    "baseline": { "scale": 0.0, "responseSha256": crate::identity::sha256(b"base if"), "humanReviewed": false, "reviewerId": "", "score": 0.0, "thinkingTokens": 300, "hit4096Truncation": false, "loopDetected": false },
                    "candidate": { "scale": 0.5, "responseSha256": crate::identity::sha256(b"cand if"), "humanReviewed": false, "reviewerId": "", "score": 0.0, "thinkingTokens": 310, "hit4096Truncation": false, "loopDetected": false }
                }
            ],
            "thinkingOffPrompts": [{
                "promptId": "creative-1", "promptSha256": crate::identity::sha256(b"Write a poem."), "category": "creative-prose",
                "baseline": { "scale": 0.0, "responseSha256": crate::identity::sha256(b"base prose"), "humanReviewed": false, "reviewerId": "", "score": 0.0, "unwantedRefusal": false },
                "candidate": { "scale": 0.5, "responseSha256": crate::identity::sha256(b"cand prose"), "humanReviewed": false, "reviewerId": "", "score": 0.0, "unwantedRefusal": false }
            }],
            "multimodalPrompts": [{
                "promptId": "mm-1", "promptSha256": crate::identity::sha256(b"Describe the image."), "imageSha256": "88".repeat(32),
                "baseline": { "scale": 0.0, "responseSha256": crate::identity::sha256(b"base vision"), "humanReviewed": false, "reviewerId": "", "score": 0.0, "visualGroundingPreserved": false },
                "candidate": { "scale": 0.5, "responseSha256": crate::identity::sha256(b"cand vision"), "humanReviewed": false, "reviewerId": "", "score": 0.0, "visualGroundingPreserved": false }
            }],
            "zeroScaleControls": [{
                "promptId": "z-1", "promptSha256": "16".repeat(32),
                "noAdapterResponseSha256": "00".repeat(32), "zeroScaleResponseSha256": "00".repeat(32)
            }]
        });
        let evidence_path = scratch.join("unreviewed.json");
        fs::write(
            &evidence_path,
            serde_json::to_vec(&unreviewed_evidence).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;

        let responses = json!({
            "code-1": { "promptText": "Write Rust code.", "baselineText": "base code", "candidateText": "cand code" },
            "reason-1": { "baselineText": "base reason", "candidateText": "cand reason" },
            "if-1": { "baselineText": "base if", "candidateText": "cand if" },
            "creative-1": { "promptText": "Write a poem.", "baselineText": "base prose", "candidateText": "cand prose" },
            "mm-1": { "promptText": "Describe the image.", "baselineText": "base vision", "candidateText": "cand vision" }
        });
        let responses_path = scratch.join("responses.json");
        fs::write(
            &responses_path,
            serde_json::to_vec(&responses).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;

        let packet_path = scratch.join("blind-packet.json");
        let blind_key_path = scratch.join("blind-key.json");
        let mismatched_responses_path = scratch.join("mismatched-responses.json");
        let mut mismatched_responses = responses.clone();
        mismatched_responses["code-1"]["candidateText"] = json!("a different response");
        crate::bounded_input::write_pretty_json_new(
            &mismatched_responses_path,
            &mismatched_responses,
        )?;
        let rejected_packet = run(json!({
            "schemaVersion": 1,
            "operation": "dr-g2-blind-packet",
            "evidencePath": evidence_path,
            "outputPath": packet_path,
            "blindConfig": {
                "responsesPath": mismatched_responses_path,
                "blindKeyPath": blind_key_path,
                "blindSalt": "deterministic-salt"
            }
        }));
        assert!(
            matches!(rejected_packet, Err(error) if error.contains("candidate text SHA-256 mismatch"))
        );
        assert!(!packet_path.exists());
        assert!(!blind_key_path.exists());
        let original_salt = "11".repeat(32);
        let blind_receipt = run(json!({
            "schemaVersion": 1,
            "operation": "dr-g2-blind-packet",
            "evidencePath": evidence_path,
            "outputPath": packet_path,
            "blindConfig": {
                "responsesPath": responses_path,
                "blindKeyPath": blind_key_path,
                "blindSalt": original_salt
            }
        }))?;
        assert_eq!(blind_receipt["status"], "blind-packet-written");
        assert_eq!(blind_receipt["itemCount"], 5);
        let (_, evidence_sha) = read_dr_g2_evidence_with_sha256(&evidence_path)?;
        assert_eq!(blind_receipt["evidenceSha256"], evidence_sha);

        let fresh_packet_path = scratch.join("fresh-packet.json");
        let fresh_key_path = scratch.join("fresh-key.json");
        let fresh_request = json!({
            "schemaVersion": 1,
            "operation": "dr-g2-blind-packet",
            "evidencePath": evidence_path,
            "outputPath": fresh_packet_path,
            "blindConfig": {
                "responsesPath": responses_path,
                "blindKeyPath": fresh_key_path,
                "blindSalt": "22".repeat(32),
                "sealedCapture": {
                    "evidenceSha256": blind_receipt["evidenceSha256"],
                    "responsesSha256": blind_receipt["responsesSha256"],
                    "originalPacketPath": packet_path,
                    "originalPacketSha256": blind_receipt["packetSha256"],
                    "originalBlindKeyPath": blind_key_path,
                    "originalBlindKeySha256": blind_receipt["blindKeySha256"]
                }
            }
        });
        for (field, label) in [
            ("evidenceSha256", "evidence"),
            ("responsesSha256", "responses"),
            ("originalPacketSha256", "original packet"),
            ("originalBlindKeySha256", "original blind key"),
        ] {
            let mut mismatched = fresh_request.clone();
            mismatched["blindConfig"]["sealedCapture"][field] = json!("00".repeat(32));
            let result = run(mismatched);
            assert!(matches!(result, Err(error) if error.contains(&format!("{label} SHA-256"))));
            assert!(!fresh_packet_path.exists());
            assert!(!fresh_key_path.exists());
        }
        for (salt, message) in [
            (Value::Null, "fresh private"),
            (json!(original_salt), "different private"),
        ] {
            let mut rejected = fresh_request.clone();
            rejected["blindConfig"]["blindSalt"] = salt;
            assert!(matches!(run(rejected), Err(error) if error.contains(message)));
            assert!(!fresh_packet_path.exists());
            assert!(!fresh_key_path.exists());
        }
        let fresh_receipt = run(fresh_request)?;
        assert_eq!(
            fresh_receipt["originalPacketSha256"],
            blind_receipt["packetSha256"]
        );
        assert_eq!(
            fresh_receipt["originalBlindKeySha256"],
            blind_receipt["blindKeySha256"]
        );
        assert_ne!(
            fresh_receipt["blindKeySha256"],
            blind_receipt["blindKeySha256"]
        );
        let packet_path = fresh_packet_path;
        let blind_key_path = fresh_key_path;

        let packet_text = fs::read_to_string(&packet_path).map_err(|e| e.to_string())?;
        assert!(!packet_text.contains("baseline"));
        assert!(!packet_text.contains("candidate"));
        assert!(!packet_text.contains("scale"));
        assert!(!packet_text.contains(&"22".repeat(32)));
        let mut packet: Value = serde_json::from_str(&packet_text).map_err(|e| e.to_string())?;
        let key_json: Value =
            serde_json::from_slice(&fs::read(&blind_key_path).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;

        // Check deterministic permutation & optional promptText presence/omission.
        let items = packet["items"].as_array_mut().ok_or("Missing items.")?;
        assert_eq!(items[0]["promptText"], "Write Rust code.");
        assert!(items[1].get("promptText").is_none());
        assert!(items[0].get("imageSha256").is_none());
        assert_eq!(items[4]["imageSha256"], "88".repeat(32));

        // Blank packet must be rejected by dr-g2-apply-reviews.
        let rejected_out = scratch.join("rejected-out.json");
        assert!(
            run(json!({
                "schemaVersion": 1,
                "operation": "dr-g2-apply-reviews",
                "evidencePath": evidence_path,
                "outputPath": rejected_out,
                "applyConfig": {
                    "historicalReplay": true,
                    "reviewPath": packet_path,
                    "blindKeyPath": blind_key_path
                }
            }))
            .is_err()
        );

        // Fill in completed review scores using arm_a_role from blind key to verify unblinding accuracy.
        let key_entries = key_json["entries"].as_array().ok_or("Missing entries.")?;
        assert!(key_entries[0].get("imageSha256").is_none());
        assert_eq!(key_entries[4]["imageSha256"], items[4]["imageSha256"]);
        for (item, key_entry) in items.iter_mut().zip(key_entries.iter()) {
            item["reviewerId"] = json!("owner");
            let a_is_cand = key_entry["armARole"] == "candidate";
            let (cand_score, base_score) = match item["promptId"].as_str() {
                Some("code-1") => (3.5, 2.5),
                Some("reason-1") => (3.5, 3.0),
                Some("if-1") => (3.0, 3.0),
                Some("creative-1") => (3.5, 3.5),
                Some("mm-1") => (3.5, 3.0),
                _ => return Err("Unexpected promptId.".into()),
            };
            item["armAScore"] = json!(if a_is_cand { cand_score } else { base_score });
            item["armBScore"] = json!(if a_is_cand { base_score } else { cand_score });
            if item["promptId"] == "mm-1" {
                item["armAVisualGroundingPreserved"] = json!(true);
                item["armBVisualGroundingPreserved"] = json!(true);
            }
        }
        let completed_review_path = scratch.join("completed-review.json");
        let review_bytes = crate::bounded_input::pretty_json_bytes(&packet)?;
        crate::bounded_input::write_new_synced(&completed_review_path, &review_bytes)?;
        let review_sha256 = crate::identity::sha256(&review_bytes);

        let applied_evidence_path = scratch.join("applied-evidence.json");
        let apply_request = json!({
            "schemaVersion": 1,
            "operation": "dr-g2-apply-reviews",
            "evidencePath": evidence_path,
            "outputPath": applied_evidence_path,
            "applyConfig": {
                "historicalReplay": true,
                "reviewPath": completed_review_path,
                "blindKeyPath": blind_key_path,
                "inputPins": {
                    "evidenceSha256": fresh_receipt["evidenceSha256"],
                    "blindKeySha256": fresh_receipt["blindKeySha256"],
                    "reviewSha256": review_sha256
                }
            }
        });
        let mut current_request = apply_request.clone();
        current_request["applyConfig"]
            .as_object_mut()
            .ok_or("Missing apply config.")?
            .remove("historicalReplay");
        assert!(
            matches!(run(current_request), Err(error) if error.contains("requires agentReviews"))
        );
        assert!(!applied_evidence_path.exists());
        let mut changed_evidence = unreviewed_evidence.clone();
        changed_evidence["thinkingOnPrompts"][0]["candidate"]["thinkingTokens"] = json!(500);
        let changed_evidence_path = scratch.join("changed-capture.json");
        crate::bounded_input::write_pretty_json_new(&changed_evidence_path, &changed_evidence)?;
        let mut changed_review = packet.clone();
        changed_review["items"][0]["armAScore"] = json!(0.0);
        let changed_review_path = scratch.join("changed-completed-review.json");
        crate::bounded_input::write_pretty_json_new(&changed_review_path, &changed_review)?;

        let mut changed_capture_request = apply_request.clone();
        changed_capture_request["evidencePath"] = json!(changed_evidence_path);
        let mut stale_key_request = apply_request.clone();
        stale_key_request["applyConfig"]["blindKeyPath"] = json!(scratch.join("blind-key.json"));
        let mut changed_review_request = apply_request.clone();
        changed_review_request["applyConfig"]["reviewPath"] = json!(changed_review_path);
        for (tampered, expected) in [
            (changed_capture_request, "review input evidence SHA-256"),
            (stale_key_request, "review input blind key SHA-256"),
            (changed_review_request, "completed review SHA-256"),
        ] {
            assert!(matches!(run(tampered), Err(error) if error.contains(expected)));
            assert!(!applied_evidence_path.exists());
        }
        let mut partial_pins = apply_request.clone();
        partial_pins["applyConfig"]["inputPins"] = json!({ "reviewSha256": review_sha256 });
        assert!(run(partial_pins).is_err());
        assert!(!applied_evidence_path.exists());

        let applied = run(apply_request)?;
        assert_eq!(applied["status"], "reviews-applied");
        assert_eq!(applied["qualificationScope"], "historical-replay-only");
        assert_eq!(applied["drG2Passed"], true);
        assert_eq!(applied["inputPinsVerified"], true);
        assert_eq!(applied["privateBlindSaltUsed"], true);
        assert_eq!(applied["evidenceSha256"], evidence_sha);
        assert_eq!(applied["blindKeySha256"], fresh_receipt["blindKeySha256"]);
        assert_eq!(applied["reviewSha256"], review_sha256);
        assert_eq!(
            applied["scoring"]["gates"]["multimodalPreservation"]["passed"],
            true
        );

        let scored = run(json!({
            "schemaVersion": 1,
            "operation": "dr-g2-score",
            "evidencePath": applied_evidence_path
        }))?;
        assert_eq!(scored["drG2Passed"], true);
        assert_eq!(scored["gates"]["multimodalPreservation"]["passed"], true);
        assert_eq!(scored["evidenceSha256"], applied["updatedEvidenceSha256"]);
        verify_reviewed_lock_generation(
            &scratch,
            &adapter_path,
            &applied_evidence_path,
            &evidence_path,
            5,
            &applied,
        )?;

        let scored_evidence = super::read_dr_g2_evidence(&applied_evidence_path)?;
        let mut repeated_creative = scored_evidence.clone();
        let mut second_creative = repeated_creative.thinking_off_prompts[0].clone();
        second_creative.prompt_id = "creative-2".to_owned();
        repeated_creative.thinking_off_prompts.push(second_creative);
        let duplicate_result = super::score_dr_g2_evidence(&repeated_creative);
        assert!(
            matches!(duplicate_result, Err(error) if error.contains("duplicate prompt input digest for 'creative-2'"))
        );

        let mut repeated_multimodal = scored_evidence;
        let mut second_image = repeated_multimodal.multimodal_prompts[0].clone();
        second_image.prompt_id = "mm-2".to_owned();
        second_image.image_sha256 = "89".repeat(32);
        repeated_multimodal.multimodal_prompts.push(second_image);
        assert_eq!(
            super::score_dr_g2_evidence(&repeated_multimodal)?["drG2Passed"],
            true
        );
        repeated_multimodal.multimodal_prompts[1].image_sha256 = "88".repeat(32);
        let duplicate_result = super::score_dr_g2_evidence(&repeated_multimodal);
        assert!(
            matches!(duplicate_result, Err(error) if error.contains("duplicate prompt input digest for 'mm-2'"))
        );

        for (label, idx, field, value, expected) in [
            (
                "changed-prompt",
                0,
                "promptText",
                Some(json!("Different prompt.")),
                "prompt or category",
            ),
            (
                "removed-prompt",
                0,
                "promptText",
                None,
                "prompt or category",
            ),
            (
                "changed-category",
                0,
                "category",
                Some(json!("reasoning")),
                "prompt or category",
            ),
            (
                "changed-image",
                4,
                "imageSha256",
                Some(json!("77".repeat(32))),
                "image SHA-256",
            ),
            ("removed-image", 4, "imageSha256", None, "image SHA-256"),
        ] {
            let mut changed_review = packet.clone();
            let item = changed_review["items"][idx]
                .as_object_mut()
                .ok_or("Missing item.")?;
            if let Some(value) = value {
                item.insert(field.to_owned(), value);
            } else {
                item.remove(field);
            }
            let changed_review_path = scratch.join(format!("{label}.json"));
            crate::bounded_input::write_pretty_json_new(&changed_review_path, &changed_review)?;
            let rejected = run(json!({
                "schemaVersion": 1,
                "operation": "dr-g2-apply-reviews",
                "evidencePath": evidence_path,
                "outputPath": rejected_out,
                "applyConfig": {
                    "historicalReplay": true,
                    "reviewPath": changed_review_path,
                    "blindKeyPath": blind_key_path
                }
            }));
            assert!(matches!(rejected, Err(error) if error.contains(expected)));
            assert!(!rejected_out.exists());
        }

        let mut switched_image = unreviewed_evidence.clone();
        switched_image["multimodalPrompts"][0]["imageSha256"] = json!("77".repeat(32));
        let switched_image_path = scratch.join("switched-image.json");
        crate::bounded_input::write_pretty_json_new(&switched_image_path, &switched_image)?;
        let rejected = run(json!({
            "schemaVersion": 1,
            "operation": "dr-g2-apply-reviews",
            "evidencePath": switched_image_path,
            "outputPath": rejected_out,
            "applyConfig": {
                "historicalReplay": true,
                "reviewPath": completed_review_path,
                "blindKeyPath": blind_key_path
            }
        }));
        assert!(matches!(rejected, Err(error) if error.contains("blind key image SHA-256")));

        let mut incomplete = read_dr_g2_evidence(&applied_evidence_path)?;
        incomplete.multimodal_prompts[0].answer_completion = Some(ScoredAnswerCompletion {
            baseline: ScoredAnswerStatus::Complete,
            candidate: ScoredAnswerStatus::LengthLimited,
        });
        let incomplete_score = score_dr_g2_evidence(&incomplete)?;
        assert_eq!(incomplete_score["drG2Passed"], false);
        assert_eq!(
            incomplete_score["failures"],
            json!(["Scored prompt 'mm-1' candidate arm reached the completion limit."])
        );

        let vision_plan = run(json!({
            "schemaVersion": 1,
            "operation": "dr-g2-plan",
            "screenConfig": {
                "visionPrimary": true,
                "includeMultimodalChecks": true,
                "candidateAdapterSha256": cand_sha,
                "candidateMaxRank": 2,
                "candidateTargetCount": 2
            }
        }))?;
        assert_eq!(vision_plan["evidenceTemplate"]["visionPrimary"], true);
        assert_eq!(
            vision_plan["contract"]["thresholds"]["requireMultimodalVisualGain"],
            true
        );
        assert_eq!(
            vision_plan["contract"]["thresholds"]["requireThinkingOnMeanGain"],
            false
        );
        let mut vision = read_dr_g2_evidence(&applied_evidence_path)?;
        vision.vision_primary = true;
        assert!(score_dr_g2_evidence(&vision).is_err());
        vision.contract_sha256 = vision_plan["contractSha256"]
            .as_str()
            .ok_or("Missing contractSha256.")?
            .to_owned();
        for pair in &mut vision.thinking_on_prompts {
            pair.candidate.score = pair.baseline.score;
        }
        let vision_score = score_dr_g2_evidence(&vision)?;
        assert_eq!(vision_score["drG2Passed"], true);
        assert_eq!(
            vision_score["gates"]["thinkingOnNonRegression"]["passed"],
            true
        );
        assert_eq!(vision_score["gates"]["multimodalGain"]["passed"], true);

        let mut text_regression = vision.clone();
        text_regression.thinking_on_prompts[0].candidate.score = 2.0;
        text_regression.thinking_on_prompts[1].candidate.score = 3.5;
        let score = score_dr_g2_evidence(&text_regression)?;
        assert_eq!(score["drG2Passed"], false);
        assert_eq!(score["gates"]["thinkingOnNonRegression"]["passed"], false);

        vision.multimodal_prompts[0].candidate.score = 3.0;
        let tie_score = score_dr_g2_evidence(&vision)?;
        assert_eq!(tie_score["drG2Passed"], false);
        assert_eq!(tie_score["gates"]["multimodalGain"]["passed"], false);

        vision.include_multimodal_checks = false;
        assert!(score_dr_g2_evidence(&vision).is_err());

        // Verify multimodal failure modes (lost grounding, score < 3.0, split overlap, empty multimodal).
        let mut applied_val: Value =
            serde_json::from_slice(&fs::read(&applied_evidence_path).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;

        let mut lost_grounding = applied_val.clone();
        lost_grounding["multimodalPrompts"][0]["candidate"]["visualGroundingPreserved"] =
            json!(false);
        let lost_path = scratch.join("mm-lost.json");
        fs::write(
            &lost_path,
            serde_json::to_vec(&lost_grounding).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        let lost_score = run(json!({
            "schemaVersion": 1,
            "operation": "dr-g2-score",
            "evidencePath": lost_path
        }))?;
        assert_eq!(lost_score["drG2Passed"], false);
        assert_eq!(
            lost_score["gates"]["multimodalPreservation"]["passed"],
            false
        );

        let mut mm_overlap = applied_val.clone();
        mm_overlap["multimodalPrompts"][0]["promptSha256"] = json!(train_sha);
        let overlap_path = scratch.join("mm-overlap.json");
        fs::write(
            &overlap_path,
            serde_json::to_vec(&mm_overlap).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        assert!(
            run(json!({
                "schemaVersion": 1,
                "operation": "dr-g2-score",
                "evidencePath": overlap_path
            }))
            .is_err()
        );

        applied_val["multimodalPrompts"] = json!([]);
        let empty_mm_path = scratch.join("mm-empty.json");
        fs::write(
            &empty_mm_path,
            serde_json::to_vec(&applied_val).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        assert!(
            run(json!({
                "schemaVersion": 1,
                "operation": "dr-g2-score",
                "evidencePath": empty_mm_path
            }))
            .is_err()
        );

        // Verify tampered blind key integrity fails closed.
        let mut tampered_key = key_json;
        tampered_key["entries"][0]["armARole"] =
            json!(if tampered_key["entries"][0]["armARole"] == "candidate" {
                "baseline"
            } else {
                "candidate"
            });
        let tampered_key_path = scratch.join("tampered-key.json");
        fs::write(
            &tampered_key_path,
            serde_json::to_vec(&tampered_key).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        assert!(
            run(json!({
                "schemaVersion": 1,
                "operation": "dr-g2-apply-reviews",
                "evidencePath": evidence_path,
                "outputPath": scratch.join("tampered-out.json"),
                "applyConfig": {
                    "historicalReplay": true,
                    "reviewPath": completed_review_path,
                    "blindKeyPath": tampered_key_path
                }
            }))
            .is_err()
        );

        Ok(())
    }
}
