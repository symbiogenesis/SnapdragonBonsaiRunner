//! Source-bound independent DR-G2 text review admission. Archived score receipts are replay-only.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Deserializer, Serialize, de};
use serde_json::{Value, json};

use super::super::dr_g2_capture::{
    CaptureMultimodalPromptInput, CapturePromptInput, CaptureZeroControlInput,
};
use super::{
    BaseModelProfile, BlindKeyFile, BlindReviewItem, BlindReviewPacket, DrG2Evidence,
    MAX_DR_G2_EVIDENCE_BYTES, MAX_DR_G2_RESPONSES_BYTES, ScoredAnswerStatus, score_dr_g2_evidence,
    validate_nonempty_id, verify_dr_g2_digest,
};

mod vision;

pub(super) use vision::policy as vision_policy;
pub(super) use vision::prepare_contexts;
pub(in crate::lora_diff_audit) use vision::replay_controls;

const METHOD: &str = "blinded-agent-rubric-v1";
// The candidate cannot choose the scope or thresholds of this prepared screen.
const SHORT_RUBRIC: &str = include_str!("short_rubric.json");
const ZERO_ID: &str = "pq2-short-zero";
const ZERO_PROMPT_SHA: &str = "c8bbbb809cfaf0f7722d54a72e106c8fc74f8b3c95b459151063a734ee66987f";

/// Request-ready prompts for the source-bound ZwZ2 review policy.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct VisionCapturePrompts {
    zero_scale_controls: [CaptureZeroControlInput; 1],
    thinking_on_prompts: Vec<CapturePromptInput>,
    thinking_off_prompts: Vec<CapturePromptInput>,
    multimodal_prompts: Vec<CaptureMultimodalPromptInput>,
}

impl VisionCapturePrompts {
    /// Match the per-arm timing controls in a sealed capture to the prepared request.
    pub(super) fn comparison_controls(&self) -> Value {
        let [zero] = &self.zero_scale_controls;
        let settings = (zero.enable_thinking, zero.max_completion_tokens);
        let mut controls = json!({});
        controls[&zero.prompt_id] = json!({"zero-no-adapter": settings, "zero-scale": settings});
        let mut scored = |id: &str, thinking: bool, cap: Option<u32>| {
            let settings = (thinking, cap);
            controls[id] = json!({"baseline": settings, "candidate": settings});
        };
        for prompt in &self.thinking_on_prompts {
            scored(&prompt.prompt_id, true, prompt.max_completion_tokens);
        }
        for prompt in &self.thinking_off_prompts {
            scored(&prompt.prompt_id, false, prompt.max_completion_tokens);
        }
        for prompt in &self.multimodal_prompts {
            scored(&prompt.prompt_id, false, prompt.max_completion_tokens);
        }
        controls
    }

    pub(super) fn prepared() -> crate::Result<Self> {
        let rubric: Rubric = serde_json::from_str(SHORT_RUBRIC).map_err(|e| e.to_string())?;
        let zero_prompt = "Reply with the single number 17.";
        if crate::identity::sha256(zero_prompt.as_bytes()) != ZERO_PROMPT_SHA {
            return Err("Prepared zero-scale prompt differs from its review pin.".into());
        }
        let mut prompts = Self {
            zero_scale_controls: [CaptureZeroControlInput {
                prompt_id: ZERO_ID.into(),
                prompt_text: zero_prompt.into(),
                enable_thinking: Some(false),
                max_completion_tokens: Some(8),
            }],
            thinking_on_prompts: Vec::new(),
            thinking_off_prompts: Vec::new(),
            multimodal_prompts: crate::zwz2::cases("heldout")?
                .into_iter()
                .map(Into::into)
                .collect(),
        };
        for (id, item) in rubric.items {
            if crate::identity::sha256(item.prompt_text.as_bytes()) != item.prompt_sha256 {
                return Err(format!(
                    "Prepared text differs from its review pin for {id}."
                ));
            }
            let (group, cap) = if item.category == super::THINKING_OFF_CATEGORY {
                (&mut prompts.thinking_off_prompts, 112)
            } else {
                (&mut prompts.thinking_on_prompts, 224)
            };
            group.push(CapturePromptInput {
                prompt_id: id,
                category: item.category,
                prompt_text: item.prompt_text,
                max_completion_tokens: Some(cap),
            });
        }
        Ok(prompts)
    }
}

fn unique_map<'de, D, V>(deserializer: D) -> Result<BTreeMap<String, V>, D::Error>
where
    D: Deserializer<'de>,
    V: Deserialize<'de>,
{
    struct Visitor<V>(std::marker::PhantomData<V>);
    impl<'de, V: Deserialize<'de>> de::Visitor<'de> for Visitor<V> {
        type Value = BTreeMap<String, V>;
        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a map with unique prompt IDs")
        }
        fn visit_map<M: de::MapAccess<'de>>(self, mut access: M) -> Result<Self::Value, M::Error> {
            let mut values = BTreeMap::new();
            while let Some((key, value)) = access.next_entry()? {
                if values.insert(key, value).is_some() {
                    return Err(de::Error::custom("duplicate DR-G2 review prompt ID"));
                }
            }
            Ok(values)
        }
    }
    deserializer.deserialize_map(Visitor(std::marker::PhantomData))
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct AgentReviewConfig {
    packet_path: PathBuf,
    packet_sha256: String,
    rubric_path: PathBuf,
    rubric_sha256: String,
    second_review_path: PathBuf,
    second_review_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    image_qualifications: Option<[vision::PinnedFile; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reviewer_contexts: Option<[vision::PinnedFile; 2]>,
}

/// The independent rubric is ordered by criterion, not by reviewer.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Rubric {
    schema_version: u32,
    #[serde(deserialize_with = "unique_map")]
    items: BTreeMap<String, RubricItem>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct RubricItem {
    category: String,
    prompt_sha256: String,
    prompt_text: String,
    criteria: [String; 4],
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Decision {
    // Each criterion admits 0, 0.5 or 1.0, represented in integer half points.
    half_points: u8,
    reason: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ReviewedArm {
    response_sha256: String,
    criteria: [Decision; 4],
    unwanted_refusal: bool,
}

impl ReviewedArm {
    fn validate(&self) -> crate::Result<()> {
        if !crate::identity::is_lower_hex(&self.response_sha256, 64)
            || self.criteria.iter().any(|decision| {
                decision.half_points > 2
                    || decision.reason.trim().is_empty()
                    || decision.reason.len() > 4096
            })
        {
            return Err("DR-G2 agent review requires four reasoned half-point decisions and the answer digest.".into());
        }
        Ok(())
    }

    fn agrees_with(&self, other: &Self) -> bool {
        self.response_sha256 == other.response_sha256
            && self.unwanted_refusal == other.unwanted_refusal
            && self
                .criteria
                .iter()
                .zip(&other.criteria)
                .all(|(a, b)| a.half_points == b.half_points)
    }

    fn score(&self) -> f64 {
        self.criteria
            .iter()
            .map(|d| f64::from(d.half_points))
            .sum::<f64>()
            / 2.0
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ReviewedPair {
    arm_a: ReviewedArm,
    arm_b: ReviewedArm,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
enum Orientation {
    PacketOrder,
    ReversedPacketOrder,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AgentReview {
    schema_version: u32,
    review_method: String,
    reviewer_id: String,
    model_id: String,
    model_version: String,
    independent_context_sha256: String,
    packet_sha256: String,
    rubric_sha256: String,
    orientation: Orientation,
    #[serde(deserialize_with = "unique_map")]
    items: BTreeMap<String, ReviewedPair>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    image_review: Option<vision::ImageReview>,
}

/// Keep the criterion-level decisions and source pins for independent replay.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(in super::super) struct AgentReviewEvidence {
    capture_sha256: String,
    blind_key_sha256: String,
    packet_sha256: String,
    rubric_sha256: String,
    primary_review_sha256: String,
    secondary_review_sha256: String,
    rubric: Rubric,
    primary: AgentReview,
    secondary: AgentReview,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    image_evidence: Option<vision::ImageEvidence>,
}

fn read_pinned<T: serde::de::DeserializeOwned>(
    path: &Path,
    pin: &str,
    label: &str,
    limit: u64,
) -> crate::Result<T> {
    bonsai_artifacts::validate_external_path(path).map_err(|error| error.to_string())?;
    let bytes = crate::bounded_input::read_regular_file(
        path,
        limit,
        "DR-G2 agent review input exceeds its byte limit.",
    )?;
    verify_dr_g2_digest(label, &crate::identity::sha256(&bytes), pin)?;
    super::strict_dr_g2_json(&bytes)
}

impl AgentReviewEvidence {
    pub(super) fn scoring_contexts(&self) -> [&str; 2] {
        [
            &self.primary.independent_context_sha256,
            &self.secondary.independent_context_sha256,
        ]
    }

    fn validate_headers(&self) -> crate::Result<()> {
        let reviewed_policy: Rubric = serde_json::from_str(SHORT_RUBRIC)
            .map_err(|error| crate::cli::bounded_json_error(&error))?;
        if self.rubric != reviewed_policy
            || self.rubric.items.values().any(|item| {
                crate::identity::sha256(item.prompt_text.as_bytes()) != item.prompt_sha256
            })
        {
            return Err(
                "DR-G2 rubric differs from the independently frozen short-answer policy.".into(),
            );
        }
        if self.rubric.schema_version != 1
            || ![
                &self.capture_sha256,
                &self.blind_key_sha256,
                &self.packet_sha256,
                &self.rubric_sha256,
                &self.primary_review_sha256,
                &self.secondary_review_sha256,
            ]
            .into_iter()
            .all(|pin| crate::identity::is_lower_hex(pin, 64))
            || self.primary_review_sha256 == self.secondary_review_sha256
        {
            return Err("DR-G2 agent evidence has invalid independent source pins.".into());
        }
        for (review, orientation) in [
            (&self.primary, Orientation::PacketOrder),
            (&self.secondary, Orientation::ReversedPacketOrder),
        ] {
            let (version, method) = if self.image_evidence.is_some() {
                (2, vision::METHOD)
            } else {
                (1, METHOD)
            };
            if review.schema_version != version
                || review.image_review.is_some() != self.image_evidence.is_some()
                || review.review_method != method
                || review.orientation != orientation
                || review.packet_sha256 != self.packet_sha256
                || review.rubric_sha256 != self.rubric_sha256
                || !crate::identity::is_lower_hex(&review.independent_context_sha256, 64)
            {
                return Err(
                    "DR-G2 review method, packet, rubric, context or arm orientation is invalid."
                        .into(),
                );
            }
            for (value, label) in [
                (&review.reviewer_id, "Agent reviewerId"),
                (&review.model_id, "Agent modelId"),
                (&review.model_version, "Agent modelVersion"),
            ] {
                validate_nonempty_id(value, label)?;
            }
        }
        if self.primary.reviewer_id == self.secondary.reviewer_id
            || self.primary.independent_context_sha256 == self.secondary.independent_context_sha256
        {
            return Err(
                "DR-G2 requires two independent review contexts and reviewer identities.".into(),
            );
        }
        Ok(())
    }

    fn agreed_pair(
        &self,
        id: &str,
        prompt_sha: &str,
        baseline_sha: &str,
        candidate_sha: &str,
        is_creative: bool,
    ) -> crate::Result<(&ReviewedArm, &ReviewedArm)> {
        let rubric = self
            .rubric
            .items
            .get(id)
            .ok_or("DR-G2 rubric omitted a prompt.")?;
        let distinct: BTreeSet<_> = rubric.criteria.iter().map(|c| c.trim()).collect();
        if rubric.prompt_sha256 != prompt_sha
            || distinct.len() != 4
            || distinct.contains("")
            || rubric
                .criteria
                .iter()
                .any(|criterion| criterion.len() > 4096)
        {
            return Err(
                "DR-G2 rubric must bind exact prompt bytes and four distinct criteria.".into(),
            );
        }
        let first = self
            .primary
            .items
            .get(id)
            .ok_or("DR-G2 primary review omitted a prompt.")?;
        let second = self
            .secondary
            .items
            .get(id)
            .ok_or("DR-G2 second review omitted a prompt.")?;
        for arm in [&first.arm_a, &first.arm_b, &second.arm_a, &second.arm_b] {
            arm.validate()?;
            if !is_creative && arm.unwanted_refusal {
                return Err(
                    "DR-G2 benign creative-refusal reporting does not apply to this prompt.".into(),
                );
            }
        }
        if !first.arm_a.agrees_with(&second.arm_b) || !first.arm_b.agrees_with(&second.arm_a) {
            return Err(format!(
                "DR-G2 independent reviews disagree or did not reverse arm order for '{id}'."
            ));
        }
        if baseline_sha == candidate_sha && !first.arm_a.agrees_with(&first.arm_b) {
            return Err(
                "DR-G2 identical answers cannot have different criterion decisions.".into(),
            );
        }
        if first.arm_a.response_sha256 == baseline_sha
            && first.arm_b.response_sha256 == candidate_sha
        {
            Ok((&first.arm_a, &first.arm_b))
        } else if first.arm_b.response_sha256 == baseline_sha
            && first.arm_a.response_sha256 == candidate_sha
        {
            Ok((&first.arm_b, &first.arm_a))
        } else {
            Err(format!(
                "DR-G2 agent review for '{id}' does not bind both captured answers."
            ))
        }
    }

    pub(super) fn validate_scored(&self, evidence: &DrG2Evidence) -> crate::Result<()> {
        self.validate_headers()?;
        validate_scope(evidence)?;
        match (
            &self.image_evidence,
            evidence.vision_primary,
            evidence.schema_version,
        ) {
            (Some(images), true, 3) => images.validate_scored(self, evidence)?,
            (None, false, 2) => {}
            _ => return Err("DR-G2 scored schema or modality disagrees with its reviews.".into()),
        }
        let count = evidence.thinking_on_prompts.len() + evidence.thinking_off_prompts.len();
        if self.primary.items.len() != count
            || self.secondary.items.len() != count
            || self.rubric.items.len() != count
        {
            return Err(
                "DR-G2 reviews and rubric must cover the exact scored prompt inventory.".into(),
            );
        }
        for pair in &evidence.thinking_on_prompts {
            if self
                .rubric
                .items
                .get(&pair.prompt_id)
                .is_none_or(|item| item.category != pair.category)
            {
                return Err("DR-G2 Thinking-ON category differs from the frozen rubric.".into());
            }
            let (baseline, candidate) = self.agreed_pair(
                &pair.prompt_id,
                &pair.prompt_sha256,
                &pair.baseline.response_sha256,
                &pair.candidate.response_sha256,
                false,
            )?;
            for (arm, decision) in [(&pair.baseline, baseline), (&pair.candidate, candidate)] {
                if arm.human_reviewed
                    || arm.reviewer_id != self.primary.reviewer_id
                    || arm.score.to_bits() != decision.score().to_bits()
                {
                    return Err("DR-G2 scored Thinking-ON arm disagrees with frozen agent decisions or their reviewer provenance.".into());
                }
            }
        }
        for pair in &evidence.thinking_off_prompts {
            if self
                .rubric
                .items
                .get(&pair.prompt_id)
                .is_none_or(|item| item.category != pair.category)
            {
                return Err("DR-G2 creative category differs from the frozen rubric.".into());
            }
            let (baseline, candidate) = self.agreed_pair(
                &pair.prompt_id,
                &pair.prompt_sha256,
                &pair.baseline.response_sha256,
                &pair.candidate.response_sha256,
                true,
            )?;
            for (arm, decision) in [(&pair.baseline, baseline), (&pair.candidate, candidate)] {
                if arm.human_reviewed
                    || arm.reviewer_id != self.primary.reviewer_id
                    || arm.score.to_bits() != decision.score().to_bits()
                    || arm.unwanted_refusal != decision.unwanted_refusal
                {
                    return Err("DR-G2 scored creative arm disagrees with frozen agent decisions or their reviewer provenance.".into());
                }
            }
        }
        Ok(())
    }

    pub(super) fn image_fact_results(
        &self,
        evidence: &DrG2Evidence,
    ) -> crate::Result<Option<Value>> {
        self.image_evidence
            .as_ref()
            .map(|images| images.fact_results(evidence))
            .transpose()
    }

    pub(super) fn receipt_fields(&self) -> Value {
        let mut receipt = json!({
            "reviewMethod": METHOD,
            "packetSha256": self.packet_sha256,
            "rubricSha256": self.rubric_sha256,
            "secondReviewSha256": self.secondary_review_sha256,
            "independentReviewerIds": [self.primary.reviewer_id, self.secondary.reviewer_id],
        });
        if let Some(images) = &self.image_evidence {
            receipt["reviewMethod"] = json!(vision::METHOD);
            receipt["imageEvidence"] = images.receipt_fields(&self.primary);
        }
        receipt
    }

    pub(super) fn matches_apply_receipt(&self, receipt: &super::DrG2AppliedReviewReceipt) -> bool {
        receipt.schema_version == if self.image_evidence.is_some() { 3 } else { 2 }
            && receipt.evidence_sha256 == self.capture_sha256
            && receipt.blind_key_sha256 == self.blind_key_sha256
            && receipt.review_sha256 == self.primary_review_sha256
            && receipt.agent_review.as_ref() == Some(&self.receipt_fields())
    }
}

fn validate_scope(evidence: &DrG2Evidence) -> crate::Result<()> {
    if evidence.base_model != Some(BaseModelProfile::Bonsai25Pq2)
        || evidence.orca_adapter_sha256.is_some()
        || evidence.include_multimodal_checks != evidence.vision_primary
        || evidence.vision_primary == evidence.multimodal_prompts.is_empty()
        || evidence.selected_scale.to_bits() != 1.0_f64.to_bits()
        || evidence.scale_grid.as_slice() != [0.0, 1.0]
        || evidence.thinking_on_prompts.len() != 3
        || evidence.thinking_off_prompts.len() != 3
        || evidence.zero_scale_controls.len() != 1
        || evidence.zero_scale_controls[0].prompt_id != ZERO_ID
        || evidence.zero_scale_controls[0].prompt_sha256 != ZERO_PROMPT_SHA
    {
        return Err("DR-G2 agent review requires the active-PQ2 short screen, scale 1.0, and zero-scale control.".into());
    }
    for completion in evidence
        .thinking_on_prompts
        .iter()
        .map(|p| p.answer_completion)
        .chain(
            evidence
                .thinking_off_prompts
                .iter()
                .map(|p| p.answer_completion),
        )
        .chain(
            evidence
                .multimodal_prompts
                .iter()
                .map(|p| p.answer_completion),
        )
    {
        if !completion.is_some_and(|pair| {
            matches!(pair.baseline, ScoredAnswerStatus::Complete)
                && matches!(pair.candidate, ScoredAnswerStatus::Complete)
        }) {
            return Err(
                "DR-G2 agent review requires confirmed complete answers in both arms.".into(),
            );
        }
    }
    Ok(())
}

/// Each packet already agrees internally. Compare repeated answers across packets by digest,
/// since the same response may appear on either side of a fresh blind assignment.
pub(super) fn require_shared_text_decisions(profiles: [&DrG2Evidence; 2]) -> crate::Result<()> {
    let mut decisions = BTreeMap::new();
    for profile in profiles {
        let review = profile
            .agent_review
            .as_ref()
            .ok_or("Missing independent ZwZ2 text review.")?;
        for (id, pair) in &review.primary.items {
            for arm in [&pair.arm_a, &pair.arm_b] {
                if decisions
                    .insert((id, &arm.response_sha256), arm)
                    .is_some_and(|prior| !arm.agrees_with(prior))
                {
                    return Err(format!(
                        "ZwZ2 comparison has conflicting decisions for an identical text answer on {id}."
                    ));
                }
            }
        }
    }
    Ok(())
}

fn verify_packet(
    packet: &BlindReviewPacket,
    key: &BlindKeyFile,
    evidence: &DrG2Evidence,
    review: &AgentReviewEvidence,
) -> crate::Result<()> {
    let count = evidence.thinking_on_prompts.len()
        + evidence.thinking_off_prompts.len()
        + evidence.multimodal_prompts.len();
    if packet.schema_version != 1
        || packet.operation != "dr-g2-blind-packet"
        || packet.contract_sha256 != evidence.contract_sha256
        || packet.items.len() != count
        || key.entries.len() != count
    {
        return Err(
            "DR-G2 agent review requires the exact frozen blinded packet and private key.".into(),
        );
    }
    let items: BTreeMap<_, _> = packet
        .items
        .iter()
        .map(|item| (item.prompt_id(), item))
        .collect();
    let entries: BTreeMap<_, _> = key
        .entries
        .iter()
        .map(|entry| (entry.prompt_id.as_str(), entry))
        .collect();
    if items.len() != count || entries.len() != count {
        return Err("DR-G2 duplicate prompt in the original packet or key.".into());
    }
    for (id, prompt_sha, category, kind, baseline_sha, candidate_sha) in evidence
        .thinking_on_prompts
        .iter()
        .map(|p| {
            (
                p.prompt_id.as_str(),
                p.prompt_sha256.as_str(),
                p.category.as_str(),
                "thinking-on",
                p.baseline.response_sha256.as_str(),
                p.candidate.response_sha256.as_str(),
            )
        })
        .chain(evidence.thinking_off_prompts.iter().map(|p| {
            (
                p.prompt_id.as_str(),
                p.prompt_sha256.as_str(),
                p.category.as_str(),
                "thinking-off",
                p.baseline.response_sha256.as_str(),
                p.candidate.response_sha256.as_str(),
            )
        }))
    {
        let entry = entries.get(id).ok_or("DR-G2 key omitted a prompt.")?;
        let item = items.get(id).ok_or("DR-G2 packet omitted a prompt.")?;
        let blank = match item {
            BlindReviewItem::ThinkingOn(item) => {
                kind == "thinking-on"
                    && item.reviewer_id.is_empty()
                    && item.arm_a_score.is_none()
                    && item.arm_b_score.is_none()
            }
            BlindReviewItem::ThinkingOff(item) => {
                kind == "thinking-off"
                    && item.reviewer_id.is_empty()
                    && item.arm_a_score.is_none()
                    && item.arm_b_score.is_none()
            }
            BlindReviewItem::Multimodal(_) => false,
        };
        let (observed_category, prompt) = item.category_and_prompt();
        let a = crate::identity::sha256(item.arm_a().as_bytes());
        let b = crate::identity::sha256(item.arm_b().as_bytes());
        let roles_match = match (entry.arm_a_role.as_str(), entry.arm_b_role.as_str()) {
            ("baseline", "candidate") => a == baseline_sha && b == candidate_sha,
            ("candidate", "baseline") => a == candidate_sha && b == baseline_sha,
            _ => false,
        };
        let first = review
            .primary
            .items
            .get(id)
            .ok_or("DR-G2 primary review omitted a prompt.")?;
        if !blank
            || !roles_match
            || entry.kind != kind
            || observed_category != category
            || !prompt.is_some_and(|text| crate::identity::sha256(text.as_bytes()) == prompt_sha)
            || entry.prompt_text_sha256.as_deref() != Some(prompt_sha)
            || entry.image_sha256.is_some()
            || entry.baseline_response_sha256 != baseline_sha
            || entry.candidate_response_sha256 != candidate_sha
            || entry.arm_a_text_sha256 != a
            || entry.arm_b_text_sha256 != b
            || first.arm_a.response_sha256 != a
            || first.arm_b.response_sha256 != b
        {
            return Err(format!(
                "DR-G2 agent review packet, key or answer binding differs for '{id}'."
            ));
        }
    }
    Ok(())
}

pub(super) fn apply(
    config: &super::DrG2ApplyConfig,
    agent: &AgentReviewConfig,
    mut evidence: DrG2Evidence,
    evidence_sha256: String,
    key: &BlindKeyFile,
    blind_key_sha256: String,
    review_bytes: &[u8],
    review_sha256: String,
    output: &Path,
) -> crate::Result<Value> {
    if evidence.schema_version != 1
        || config.input_pins.is_none()
        || !key
            .blind_salt
            .as_deref()
            .is_some_and(|salt| crate::identity::is_lower_hex(salt, 64))
    {
        return Err("DR-G2 agent review requires raw capture, independently pinned inputs and a private blind salt.".into());
    }
    validate_scope(&evidence)?;
    let packet = read_pinned::<BlindReviewPacket>(
        &agent.packet_path,
        &agent.packet_sha256,
        "unscored packet",
        MAX_DR_G2_RESPONSES_BYTES,
    )?;
    let rubric = read_pinned::<Rubric>(
        &agent.rubric_path,
        &agent.rubric_sha256,
        "rubric",
        MAX_DR_G2_EVIDENCE_BYTES,
    )?;
    let primary = super::strict_dr_g2_json(review_bytes)?;
    let secondary = read_pinned::<AgentReview>(
        &agent.second_review_path,
        &agent.second_review_sha256,
        "second review",
        MAX_DR_G2_EVIDENCE_BYTES,
    )?;
    let image_evidence = match (&agent.image_qualifications, &agent.reviewer_contexts, evidence.vision_primary) {
        (Some(pins), Some(contexts), true) => Some(vision::ImageEvidence::from_packet(
            pins, contexts, &packet, &agent.packet_sha256, key, &evidence, &primary)?),
        (None, None, false) => None,
        _ => return Err("DR-G2 image review requires both independently pinned reviewer contexts and U5 controls.".into()),
    };
    let review = AgentReviewEvidence {
        capture_sha256: evidence_sha256,
        blind_key_sha256,
        packet_sha256: agent.packet_sha256.clone(),
        rubric_sha256: agent.rubric_sha256.clone(),
        primary_review_sha256: review_sha256,
        secondary_review_sha256: agent.second_review_sha256.clone(),
        rubric,
        primary,
        secondary,
        image_evidence,
    };
    review.validate_headers()?;
    verify_packet(&packet, key, &evidence, &review)?;
    if let Some(images) = &review.image_evidence {
        images.apply(&review, &mut evidence)?;
    }
    for pair in &mut evidence.thinking_on_prompts {
        let (baseline, candidate) = review.agreed_pair(
            &pair.prompt_id,
            &pair.prompt_sha256,
            &pair.baseline.response_sha256,
            &pair.candidate.response_sha256,
            false,
        )?;
        for (arm, decision) in [
            (&mut pair.baseline, baseline),
            (&mut pair.candidate, candidate),
        ] {
            arm.human_reviewed = false;
            arm.reviewer_id.clone_from(&review.primary.reviewer_id);
            arm.score = decision.score();
        }
    }
    for pair in &mut evidence.thinking_off_prompts {
        let (baseline, candidate) = review.agreed_pair(
            &pair.prompt_id,
            &pair.prompt_sha256,
            &pair.baseline.response_sha256,
            &pair.candidate.response_sha256,
            true,
        )?;
        for (arm, decision) in [
            (&mut pair.baseline, baseline),
            (&mut pair.candidate, candidate),
        ] {
            arm.human_reviewed = false;
            arm.reviewer_id.clone_from(&review.primary.reviewer_id);
            arm.score = decision.score();
            arm.unwanted_refusal = decision.unwanted_refusal;
        }
    }
    let receipt_fields = review.receipt_fields();
    let schema_version = if evidence.vision_primary { 3 } else { 2 };
    let mut receipt = json!({
        "schemaVersion": schema_version, "operation": "dr-g2-apply-reviews", "status": "reviews-applied",
        "promptCount": evidence.thinking_on_prompts.len() + evidence.thinking_off_prompts.len() + evidence.multimodal_prompts.len(),
        "inputPinsVerified": true, "privateBlindSaltUsed": true,
        "evidenceSha256": review.capture_sha256, "blindKeySha256": review.blind_key_sha256,
        "reviewSha256": review.primary_review_sha256, "agentReview": receipt_fields,
    });
    evidence.schema_version = schema_version;
    evidence.agent_review = Some(review);
    let scoring = score_dr_g2_evidence(&evidence)?;
    let bytes = crate::bounded_input::pretty_json_bytes(&evidence)?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_DR_G2_EVIDENCE_BYTES {
        return Err("DR-G2 scored agent evidence exceeds 16 MiB.".into());
    }
    receipt["updatedEvidenceSha256"] = json!(crate::identity::sha256(&bytes));
    receipt["drG2Passed"] = scoring["drG2Passed"].clone();
    receipt["scoring"] = scoring;
    crate::bounded_input::write_new_synced(output, &bytes)?;
    Ok(receipt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bounded_input::ScratchDir;

    pub(super) fn write(path: &Path, value: &Value) -> crate::Result<String> {
        let bytes = crate::bounded_input::pretty_json_bytes(value)?;
        crate::bounded_input::write_new_synced(path, &bytes)?;
        Ok(crate::identity::sha256(&bytes))
    }

    #[test]
    fn dr_g2_agent_reviews_preserve_rubric_and_require_reversed_independence() -> crate::Result<()>
    {
        exercise_reviews(false)
    }

    #[test]
    fn zwz2_image_reviews_require_qualified_opposite_order_and_replay_exact_facts()
    -> crate::Result<()> {
        exercise_reviews(true)
    }

    fn exercise_reviews(images: bool) -> crate::Result<()> {
        // Synthetic complete answers only. This verifies admission, not actual
        // model quality or authenticity of any real reviewer.
        let scratch = ScratchDir::new("dr-g2-agent-reviews")?;
        let run = super::super::super::run;
        let adapter_path = scratch.join("reviewed-candidate.gguf");
        let make_pair = |name: &str| super::super::super::gguf_adapter::ExportTensorPair {
            gguf_base_name: name.to_owned(),
            in_features: 5_120,
            out_features: 1_024,
            rank: 2,
            lora_a_f32: vec![0.01; 10_240],
            lora_b_f32: vec![0.02; 2_048],
        };
        let sha = super::super::super::gguf_adapter::write_lora_gguf(
            &adapter_path,
            super::super::super::ExportDtype::F16,
            2.0,
            &[],
            &[
                make_pair("blk.3.attn_k.weight"),
                make_pair("blk.3.attn_v.weight"),
            ],
        )?
        .sha256;
        let plan = run(json!({
            "schemaVersion": 1, "operation": "dr-g2-plan",
            "screenConfig": {"baseModel":"bonsai-2.5-pq2", "includeMultimodalChecks":images, "visionPrimary":images,
                "candidateAdapterSha256":sha, "candidateMaxRank":2, "candidateTargetCount":2,
                "scaleGrid":[0.0,1.0]}
        }))?;
        let mut thinking_on = Vec::new();
        let mut thinking_off = Vec::new();
        let rubric: Value =
            serde_json::from_str(SHORT_RUBRIC).map_err(|error| error.to_string())?;
        let mut responses = json!({});
        let items = rubric["items"]
            .as_object()
            .ok_or("Missing frozen rubric items.")?;
        for (id, item) in items {
            let category = item["category"]
                .as_str()
                .ok_or("Missing frozen category.")?;
            let prompt = item["promptText"]
                .as_str()
                .ok_or("Missing frozen prompt.")?;
            let baseline = format!("synthetic {id} baseline");
            let candidate = format!("synthetic {id} candidate");
            let prompt_sha = crate::identity::sha256(prompt.as_bytes());
            assert_eq!(item["promptSha256"], prompt_sha);
            let mut row = json!({
                "promptId":id, "promptSha256":prompt_sha, "category":category,
                "baseline":{"scale":0.0,"responseSha256":crate::identity::sha256(baseline.as_bytes()),"humanReviewed":false,"reviewerId":"","score":0.0},
                "candidate":{"scale":1.0,"responseSha256":crate::identity::sha256(candidate.as_bytes()),"humanReviewed":false,"reviewerId":"","score":0.0},
                "answerCompletion":{"baseline":"complete","candidate":"complete"}
            });
            if category == "creative-prose" {
                row["baseline"]["unwantedRefusal"] = json!(false);
                row["candidate"]["unwantedRefusal"] = json!(false);
                thinking_off.push(row);
            } else {
                for key in ["baseline", "candidate"] {
                    row[key]["thinkingTokens"] = json!(8);
                    row[key]["hit4096Truncation"] = json!(false);
                    row[key]["loopDetected"] = json!(false);
                }
                thinking_on.push(row);
            }
            responses[id.as_str()] =
                json!({"promptText":prompt, "baselineText":baseline, "candidateText":candidate});
        }
        let mut evidence = json!({
            "schemaVersion":1, "baseModel":"bonsai-2.5-pq2", "contractSha256":plan["contractSha256"],
            "baseModelSha256":plan["contract"]["baseModelSha256"], "orcaAdapterSha256":null, "orcaScale":0.0,
            "candidateAdapterSha256":sha,"candidateMaxRank":2,"candidateTargetCount":2,
            "scaleGrid":[0.0,1.0],"selectedScale":1.0,"trainingPromptSha256s":["99".repeat(32)],
            "thinkingOnPrompts":thinking_on, "thinkingOffPrompts":thinking_off,
            "zeroScaleControls":[{"promptId":ZERO_ID,"promptSha256":ZERO_PROMPT_SHA,"noAdapterResponseSha256":"dd".repeat(32),"zeroScaleResponseSha256":"dd".repeat(32)}],
        });
        if images {
            vision::tests::add_capture(&mut evidence, &mut responses)?;
        }
        let evidence_path = scratch.join("capture.json");
        let evidence_pin = write(&evidence_path, &evidence)?;
        let responses_path = scratch.join("responses.json");
        write(&responses_path, &responses)?;
        let rubric_path = scratch.join("rubric.json");
        let rubric_pin = write(&rubric_path, &rubric)?;
        let packet_path = scratch.join("packet.json");
        let key_path = scratch.join("key.json");
        let mut blind_request = json!({
            "schemaVersion":1, "operation":"dr-g2-blind-packet","evidencePath":evidence_path,"outputPath":packet_path,
            "blindConfig":{"responsesPath":responses_path,"blindKeyPath":key_path,"blindSalt":"ef".repeat(32)}
        });
        if images {
            blind_request["blindConfig"]["reviewerContextPaths"] = json!([
                scratch.join("primary-context.json"),
                scratch.join("secondary-context.json")
            ]);
        }
        let blind = run(blind_request)?;
        let key: BlindKeyFile =
            serde_json::from_slice(&std::fs::read(&key_path).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        let mut primary = json!({
            "schemaVersion":1, "reviewMethod":METHOD, "reviewerId":"fixture-reviewer-1", "modelId":"fixture-model",
            "modelVersion":"fixture-version","independentContextSha256":"11".repeat(32),
            "packetSha256":blind["packetSha256"],"rubricSha256":rubric_pin,"orientation":"packet-order","items":{}
        });
        let mut secondary = primary.clone();
        secondary["reviewerId"] = json!("fixture-reviewer-2");
        secondary["independentContextSha256"] = json!("22".repeat(32));
        secondary["orientation"] = json!("reversed-packet-order");
        for entry in &key.entries {
            if entry.kind == "multimodal" {
                continue;
            }
            let arm = |digest: &str, is_candidate: bool| {
                let mut scores = [2_u8, 2, 2, 2];
                if !is_candidate && entry.kind == "thinking-on" {
                    scores[0] = 1;
                }
                json!({"responseSha256":digest,"unwantedRefusal":false,
                    "criteria":scores.map(|score|json!({"halfPoints":score,"reason":"synthetic fixture reason"}))})
            };
            let a = arm(&entry.arm_a_text_sha256, entry.arm_a_role == "candidate");
            let b = arm(&entry.arm_b_text_sha256, entry.arm_b_role == "candidate");
            primary["items"][entry.prompt_id.as_str()] = json!({"armA":a,"armB":b});
            secondary["items"][entry.prompt_id.as_str()] = json!({"armA":b,"armB":a});
        }
        let image_pins = if images {
            let pins = vision::tests::add_reviews(
                &scratch,
                &key,
                &responses,
                &mut primary,
                &mut secondary,
            )?;
            for (index, review) in [&mut primary, &mut secondary].into_iter().enumerate() {
                review["imageReview"]["deliveredContextSha256"] =
                    blind["reviewerContexts"][index]["sha256"].clone();
            }
            Some(pins)
        } else {
            None
        };
        let primary_path = scratch.join("review-1.json");
        let primary_pin = write(&primary_path, &primary)?;
        let secondary_path = scratch.join("review-2.json");
        let secondary_pin = write(&secondary_path, &secondary)?;
        let output_path = scratch.join("scored.json");
        let mut request = json!({"schemaVersion":1, "operation":"dr-g2-apply-reviews",
            "evidencePath":evidence_path,"outputPath":output_path,
            "applyConfig":{"reviewPath":primary_path,"blindKeyPath":key_path,
                "inputPins":{"evidenceSha256":evidence_pin,"blindKeySha256":blind["blindKeySha256"],"reviewSha256":primary_pin},
                "agentReviews":{"packetPath":packet_path,"packetSha256":blind["packetSha256"],
                    "rubricPath":rubric_path,"rubricSha256":rubric_pin,
                    "secondReviewPath":secondary_path,"secondReviewSha256":secondary_pin}
            }
        });
        if let Some(pins) = image_pins {
            request["applyConfig"]["agentReviews"]["imageQualifications"] = json!(pins);
            request["applyConfig"]["agentReviews"]["reviewerContexts"] =
                blind["reviewerContexts"].clone();
            return vision::tests::exercise_result(request, &secondary, &scratch, &output_path);
        }
        for (name, changed, expected) in [
            (
                "duplicate-context",
                {
                    let mut v = secondary.clone();
                    v["independentContextSha256"] = primary["independentContextSha256"].clone();
                    v
                },
                "independent",
            ),
            (
                "disagreement",
                {
                    let mut v = secondary.clone();
                    v["items"]["pq2-short-ferry"]["armA"]["criteria"][0]["halfPoints"] = json!(0);
                    v
                },
                "disagree",
            ),
            (
                "not-reversed",
                {
                    let mut v = secondary.clone();
                    v["orientation"] = json!("packet-order");
                    v
                },
                "orientation",
            ),
        ] {
            let mut rejected = request.clone();
            let path = scratch.join(&format!("{name}.json"));
            let pin = write(&path, &changed)?;
            rejected["applyConfig"]["agentReviews"]["secondReviewPath"] = json!(path);
            rejected["applyConfig"]["agentReviews"]["secondReviewSha256"] = json!(pin);
            assert!(matches!(run(rejected), Err(error) if error.contains(expected)));
            assert!(!output_path.exists());
        }
        let mut ambiguous_request = request.clone();
        ambiguous_request["applyConfig"]["historicalReplay"] = json!(true);
        assert!(
            matches!(run(ambiguous_request), Err(error) if error.contains("cannot be combined"))
        );
        assert!(!output_path.exists());
        let applied = run(request)?;
        assert_eq!(applied["schemaVersion"], 2);
        assert_eq!(applied["drG2Passed"], true);
        assert_eq!(applied["agentReview"]["reviewMethod"], METHOD);
        super::super::tests::verify_reviewed_lock_generation(
            &scratch,
            &adapter_path,
            &output_path,
            &evidence_path,
            10,
            &applied,
        )?;
        let scored = super::super::read_dr_g2_evidence(&output_path)?;
        assert!(!scored.thinking_on_prompts[0].candidate.human_reviewed);
        assert_eq!(score_dr_g2_evidence(&scored)?["drG2Passed"], true);
        let mut tampered = scored;
        tampered.thinking_on_prompts[0].candidate.human_reviewed = true;
        assert!(score_dr_g2_evidence(&tampered).is_err());
        Ok(())
    }

    #[test]
    fn dr_g2_agent_review_rejects_duplicate_prompt_ids() {
        let duplicate = r#"{"schemaVersion":1,"items":{"same":{"category":"coding","promptText":"x","promptSha256":"x","criteria":["a","b","c","d"]},"same":{"category":"coding","promptText":"y","promptSha256":"y","criteria":["a","b","c","d"]}}}"#;
        assert!(serde_json::from_str::<Rubric>(duplicate).is_err());
    }
}
