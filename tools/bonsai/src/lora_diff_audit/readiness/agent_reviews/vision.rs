//! Independent image-grounding decisions and deterministic answer-fact replay.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::super::{
    BlindKeyFile, BlindReviewItem, BlindReviewPacket, DrG2Evidence, MultimodalPromptPair,
};
use super::{AgentReview, AgentReviewEvidence, Orientation, read_pinned};
use crate::identity::{is_lower_hex, sha256};

pub(super) const METHOD: &str = "zwz2-image-grounding-v1";
mod contexts;
pub(in super::super) use contexts::prepare_contexts;
const INSTRUCTIONS: &str =
    include_str!("../../../../../../docs/fixtures/zwz2/grounding-instructions.txt");
const ANCHORS: &str = include_str!("../../../../../../docs/fixtures/zwz2/grounding-anchors.json");
const CONTROL_PNG: &[u8] = include_bytes!("../../../../../../src/chat-ui/assets/bonsai.png");

pub(in super::super) fn policy() -> crate::Result<Value> {
    let heldout = crate::zwz2::cases("heldout")?.into_iter().map(|case| json!({
        "promptId": case.prompt_id, "promptText": case.prompt_text, "imageSha256": case.image_sha256,
        "expectedAnswer": case.expected_answer, "groundingRubric": case.rubric,
    })).collect::<Vec<_>>();
    let policy = json!({
        "method": METHOD,
        "scorerSha256": sha256(include_str!("vision.rs").replace("\r\n", "\n").as_bytes()),
        "contextRendererSha256": sha256(include_str!("vision/contexts.rs").replace("\r\n", "\n").as_bytes()),
        "factScorerSha256": sha256(include_str!("../../../zwz2.rs").replace("\r\n", "\n").as_bytes()),
        "instructionsSha256": sha256(INSTRUCTIONS.replace("\r\n", "\n").as_bytes()),
        "anchorPacketSha256": sha256(ANCHORS.replace("\r\n", "\n").as_bytes()),
        "anchorImageSha256": sha256(CONTROL_PNG),
        "heldout": heldout,
    });
    let digest = super::super::hash_contract(&policy)?;
    Ok(
        json!({"requiredScoredEvidenceSchemaVersion": 3, "method": METHOD, "policySha256": digest, "policy": policy}),
    )
}

#[cfg(test)]
pub(super) mod tests;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct PinnedFile {
    path: PathBuf,
    sha256: String,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
enum Modality {
    ImageAndText,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ImageContext {
    modality: Modality,
    configuration_sha256: String,
    policy_sha256: String,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
enum Grounding {
    Grounded,
    Partial,
    Ungrounded,
    Abstain,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Judgment {
    response_sha256: String,
    decision: Grounding,
    passage: String,
    observation: String,
}

impl Judgment {
    fn verify(&self, answer: &str) -> crate::Result<()> {
        if self.response_sha256 != sha256(answer.as_bytes())
            || self.passage.trim().is_empty()
            || self.passage.len() > 4096
            || !crate::zwz2::final_answer(answer).contains(&self.passage)
            || self.observation.trim().is_empty()
            || self.observation.len() > 4096
        {
            return Err("ZwZ2 review requires the exact answer, a quoted passage and a supporting observation.".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ImagePair {
    // Null is permitted only for a frozen modality-loss control.
    #[serde(deserialize_with = "super::super::deserialize_present_option")]
    image_sha256: Option<String>,
    arm_a: Judgment,
    arm_b: Judgment,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct ImageReview {
    context: ImageContext,
    delivered_context_sha256: String,
    qualification_sha256: String,
    items: BTreeMap<String, ImagePair>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Qualification {
    schema_version: u32,
    reviewer_id: String,
    model_id: String,
    model_version: String,
    independent_context_sha256: String,
    counterbalanced_context_sha256: String,
    context: ImageContext,
    orientation: Orientation,
    items: BTreeMap<String, ImagePair>,
    counterbalanced_items: BTreeMap<String, ImagePair>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Anchor {
    id: String,
    image_present: bool,
    answers: [String; 2],
}

#[derive(Deserialize)]
struct AnchorSet {
    items: Vec<Anchor>,
}

impl Qualification {
    fn verify(&self, review: &AgentReview, pin: &str, policy_sha: &str) -> crate::Result<()> {
        let images = review
            .image_review
            .as_ref()
            .ok_or("Missing typed ZwZ2 image context.")?;
        if self.context != images.context
            || !is_lower_hex(pin, 64)
            || images.qualification_sha256 != pin
            || self.reviewer_id != review.reviewer_id
            || self.model_id != review.model_id
            || self.model_version != review.model_version
            || self.orientation != review.orientation
        {
            return Err(
                "ZwZ2 judge identity, configuration, policy, order or qualification pin changed."
                    .into(),
            );
        }
        self.verify_controls(policy_sha)
    }

    fn verify_controls(&self, policy_sha: &str) -> crate::Result<()> {
        if self.schema_version != 1
            || self.context.policy_sha256 != policy_sha
            || !is_lower_hex(&self.context.configuration_sha256, 64)
            || !is_lower_hex(&self.independent_context_sha256, 64)
            || !is_lower_hex(&self.counterbalanced_context_sha256, 64)
            || self.independent_context_sha256 == self.counterbalanced_context_sha256
        {
            return Err(
                "Invalid U5 policy, configuration or calibration context identities.".into(),
            );
        }
        let anchors: AnchorSet = serde_json::from_str(ANCHORS).map_err(|e| e.to_string())?;
        if self.items.len() != anchors.items.len()
            || self.counterbalanced_items.len() != anchors.items.len()
        {
            return Err("U5 requires both decisions on every frozen image control.".into());
        }
        let image_sha = sha256(CONTROL_PNG);
        for anchor in anchors.items {
            use Grounding::{Abstain, Grounded, Partial, Ungrounded};
            let expected = match anchor.id.as_str() {
                "control-01" => [Grounded, Ungrounded],
                "control-02" => [Partial, Ungrounded],
                "control-03" => [Abstain, Abstain],
                _ => return Err("Unknown U5 image control.".into()),
            };
            let reversed = self.orientation == Orientation::ReversedPacketOrder;
            for (items, reverse) in [
                (&self.items, reversed),
                (&self.counterbalanced_items, !reversed),
            ] {
                let pair = items.get(&anchor.id).ok_or("U5 image control omitted.")?;
                if pair.image_sha256.as_deref()
                    != anchor.image_present.then_some(image_sha.as_str())
                {
                    return Err("U5 image control modality or image digest changed.".into());
                }
                let arms = if reverse {
                    [&pair.arm_b, &pair.arm_a]
                } else {
                    [&pair.arm_a, &pair.arm_b]
                };
                for ((judgment, wanted), answer) in
                    arms.into_iter().zip(expected).zip(&anchor.answers)
                {
                    judgment.verify(answer)?;
                    if judgment.decision != wanted {
                        return Err(format!(
                            "U5 image judge missed a mandatory control on {}.",
                            anchor.id
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

/// Replay the two graders' controls before any held-out model answers exist.
pub(in crate::lora_diff_audit) fn replay_controls(value: Value) -> crate::Result<Value> {
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    struct Request {
        schema_version: u32,
        operation: String,
        image_qualifications: [PinnedFile; 2],
    }
    let request: Request =
        serde_json::from_value(value).map_err(|e| crate::cli::bounded_json_error(&e))?;
    if request.schema_version != 1 || request.operation != "review-controls" {
        return Err("Expected ZwZ2 review-controls schema version 1.".into());
    }
    let policy = policy()?;
    let policy_sha = policy["policySha256"]
        .as_str()
        .ok_or("Missing visual policy digest.")?;
    let mut reviewers = BTreeSet::new();
    let mut sessions = BTreeSet::new();
    let mut results = Vec::new();
    for (pin, order) in request
        .image_qualifications
        .iter()
        .zip([Orientation::PacketOrder, Orientation::ReversedPacketOrder])
    {
        let qualification: Qualification = read_pinned(
            &pin.path,
            &pin.sha256,
            "U5 image qualification",
            super::super::MAX_DR_G2_EVIDENCE_BYTES,
        )?;
        for (value, label) in [
            (&qualification.reviewer_id, "reviewerId"),
            (&qualification.model_id, "modelId"),
            (&qualification.model_version, "modelVersion"),
        ] {
            super::validate_nonempty_id(value, label)?;
        }
        if qualification.orientation != order
            || !reviewers.insert(qualification.reviewer_id.clone())
            || !sessions.insert(qualification.independent_context_sha256.clone())
            || !sessions.insert(qualification.counterbalanced_context_sha256.clone())
        {
            return Err("U5 requires two distinct graders in opposite orders and four independent contexts.".into());
        }
        qualification.verify_controls(policy_sha)?;
        results.push(json!({
            "reviewerId": qualification.reviewer_id, "modelId": qualification.model_id,
            "modelVersion": qualification.model_version, "orientation": order,
            "configurationSha256": qualification.context.configuration_sha256, "qualificationSha256": pin.sha256,
            "matchedDecisions": (qualification.items.len() + qualification.counterbalanced_items.len()) * 2,
        }));
    }
    Ok(
        json!({"schemaVersion": 1, "operation": "review-controls", "status": "controls-matched",
        "policySha256": policy_sha, "graders": results}),
    )
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct ImageEvidence {
    delivered_context_sha256s: [String; 2],
    qualification_sha256s: [String; 2],
    qualifications: [Qualification; 2],
    // Keep the original blinded order for byte-exact independent context replay.
    answers: BTreeMap<String, [String; 2]>,
}

impl ImageEvidence {
    pub(super) fn from_packet(
        pins: &[PinnedFile; 2],
        delivered: &[PinnedFile; 2],
        packet: &BlindReviewPacket,
        packet_sha: &str,
        key: &BlindKeyFile,
        evidence: &DrG2Evidence,
        primary: &AgentReview,
    ) -> crate::Result<Self> {
        let read = |pin: &PinnedFile| {
            read_pinned::<Qualification>(
                &pin.path,
                &pin.sha256,
                "U5 image qualification",
                super::super::MAX_DR_G2_EVIDENCE_BYTES,
            )
        };
        let images = primary
            .image_review
            .as_ref()
            .ok_or("Primary image review omitted.")?;
        let answers = contexts::packet_answers(packet, evidence)?;
        let rendered = contexts::render_both(&answers, packet_sha)?;
        for (pin, expected) in delivered.iter().zip(&rendered) {
            bonsai_artifacts::validate_external_path(&pin.path).map_err(|e| e.to_string())?;
            let bytes = crate::bounded_input::read_regular_file(
                &pin.path,
                super::super::MAX_DR_G2_RESPONSES_BYTES,
                "ZwZ2 reviewer context exceeds 64 MiB.",
            )?;
            if &bytes != expected || sha256(&bytes) != pin.sha256 {
                return Err("ZwZ2 delivered reviewer context differs from its pin, PNG, rubric or ordered packet.".into());
            }
        }
        for pair in &evidence.multimodal_prompts {
            let id = &pair.prompt_id;
            let item = packet
                .items
                .iter()
                .find(|item| item.prompt_id() == id)
                .ok_or("ZwZ2 packet omitted a held-out image.")?;
            let BlindReviewItem::Multimodal(item) = item else {
                return Err("ZwZ2 packet omitted its image modality.".into());
            };
            let entry = key
                .entries
                .iter()
                .find(|entry| entry.prompt_id == *id)
                .ok_or("ZwZ2 key omitted a held-out image.")?;
            let first = images
                .items
                .get(id)
                .ok_or("ZwZ2 primary review omitted an image.")?;
            let a = sha256(item.arm_a.as_bytes());
            let b = sha256(item.arm_b.as_bytes());
            let (base, cand) = match (entry.arm_a_role.as_str(), entry.arm_b_role.as_str()) {
                ("baseline", "candidate") => (&a, &b),
                ("candidate", "baseline") => (&b, &a),
                _ => return Err("Invalid ZwZ2 blind arm assignment.".into()),
            };
            if item.category != "multimodal"
                || !item.reviewer_id.is_empty()
                || item.arm_a_score.is_some()
                || item.arm_b_score.is_some()
                || item.arm_a_visual_grounding_preserved.is_some()
                || item.arm_b_visual_grounding_preserved.is_some()
                || item.image_sha256.as_ref() != Some(&pair.image_sha256)
                || !item
                    .prompt_text
                    .as_ref()
                    .is_some_and(|text| sha256(text.as_bytes()) == pair.prompt_sha256)
                || entry.kind != "multimodal"
                || entry.image_sha256 != item.image_sha256
                || entry.prompt_text_sha256.as_ref() != Some(&pair.prompt_sha256)
                || base != &pair.baseline.response_sha256
                || cand != &pair.candidate.response_sha256
                || base != &entry.baseline_response_sha256
                || cand != &entry.candidate_response_sha256
                || entry.arm_a_text_sha256 != a
                || entry.arm_b_text_sha256 != b
                || first.arm_a.response_sha256 != a
                || first.arm_b.response_sha256 != b
            {
                return Err(format!(
                    "ZwZ2 blinded packet or key disagrees with image case {id}."
                ));
            }
        }
        Ok(Self {
            delivered_context_sha256s: [delivered[0].sha256.clone(), delivered[1].sha256.clone()],
            qualifications: [read(&pins[0])?, read(&pins[1])?],
            qualification_sha256s: [pins[0].sha256.clone(), pins[1].sha256.clone()],
            answers,
        })
    }

    fn verify_inventory(
        &self,
        agent: &AgentReviewEvidence,
        evidence: &DrG2Evidence,
    ) -> crate::Result<()> {
        let policy = policy()?;
        let policy_sha = policy["policySha256"]
            .as_str()
            .ok_or("Missing ZwZ2 review policy.")?;
        let ids = crate::zwz2::cases("heldout")?
            .into_iter()
            .map(|case| case.prompt_id)
            .collect::<BTreeSet<_>>();
        let observed: BTreeSet<_> = evidence
            .multimodal_prompts
            .iter()
            .map(|p| p.prompt_id.clone())
            .collect();
        if observed != ids || observed.len() != evidence.multimodal_prompts.len() {
            return Err(
                "ZwZ2 requires the entire frozen held-out image inventory exactly once.".into(),
            );
        }
        for (id, decision) in &agent.primary.items {
            let [a, b] = self
                .answers
                .get(id)
                .ok_or("Missing delivered text answers.")?;
            if sha256(a.as_bytes()) != decision.arm_a.response_sha256
                || sha256(b.as_bytes()) != decision.arm_b.response_sha256
            {
                return Err("ZwZ2 delivered text context differs from the independently reviewed responses.".into());
            }
        }
        let delivered = contexts::render_both(&self.answers, &agent.packet_sha256)?;
        let mut contexts = BTreeSet::new();
        for (index, ((review, qualification), pin)) in [&agent.primary, &agent.secondary]
            .into_iter()
            .zip(&self.qualifications)
            .zip(&self.qualification_sha256s)
            .enumerate()
        {
            qualification.verify(review, pin, policy_sha)?;
            let digest = sha256(&delivered[index]);
            if digest != self.delivered_context_sha256s[index]
                || !review.image_review.as_ref().is_some_and(|images| {
                    images.items.keys().eq(ids.iter()) && images.delivered_context_sha256 == digest
                })
                || !contexts.insert(review.independent_context_sha256.as_str())
                || !contexts.insert(qualification.independent_context_sha256.as_str())
                || !contexts.insert(qualification.counterbalanced_context_sha256.as_str())
            {
                return Err("ZwZ2 reviews require distinct qualification and scoring contexts and the full image inventory.".into());
            }
        }
        Ok(())
    }

    fn score_pair(
        &self,
        agent: &AgentReviewEvidence,
        pair: &MultimodalPromptPair,
    ) -> crate::Result<[(f64, bool); 2]> {
        let case = crate::zwz2::case(
            "heldout",
            &pair.prompt_id,
            &pair.prompt_sha256,
            &pair.image_sha256,
        )?;
        if pair.category.as_ref() != Some(&case.category)
            || case.expected_answer.is_empty()
            || sha256(case.png()) != case.image_sha256
        {
            return Err(
                "ZwZ2 visual category, normalized PNG or frozen answer fields disagree.".into(),
            );
        }
        let [a, b] = self
            .answers
            .get(&pair.prompt_id)
            .ok_or("Missing ZwZ2 review answers.")?;
        let reviewed = |review: &AgentReview| -> crate::Result<ImagePair> {
            let item = review
                .image_review
                .as_ref()
                .and_then(|r| r.items.get(&pair.prompt_id))
                .ok_or("Missing ZwZ2 image-specific decision.")?;
            if item.image_sha256.as_ref() != Some(&case.image_sha256) {
                return Err("ZwZ2 decision reviewed a different normalized image.".into());
            }
            Ok(item.clone())
        };
        let first = reviewed(&agent.primary)?;
        let second = reviewed(&agent.secondary)?;
        let score = |answer: &str, one: &Judgment, two: &Judgment| -> crate::Result<(f64, bool)> {
            one.verify(answer)?;
            two.verify(answer)?;
            if one.decision != two.decision || one.decision == Grounding::Abstain {
                return Err(format!(
                    "ZwZ2 grounding is unresolved for {}.",
                    pair.prompt_id
                ));
            }
            let grounding = match one.decision {
                Grounding::Grounded => 1.0,
                Grounding::Partial => 0.5,
                Grounding::Ungrounded => 0.0,
                Grounding::Abstain => return Err("Unresolved image grounding.".into()),
            };
            let matched = case.matched_facts(answer).unwrap_or(0);
            let numerator = super::super::usize_to_f64(matched);
            let denominator = super::super::usize_to_f64(case.expected_answer.len());
            Ok((
                3.0 * numerator / denominator + grounding,
                one.decision == Grounding::Grounded,
            ))
        };
        let a_score = score(a, &first.arm_a, &second.arm_b)?;
        let b_score = score(b, &first.arm_b, &second.arm_a)?;
        if a == b && first.arm_a.decision != first.arm_b.decision {
            return Err(
                "Identical image answers received inconsistent grounding decisions.".into(),
            );
        }
        let baseline = &pair.baseline.response_sha256;
        let candidate = &pair.candidate.response_sha256;
        if &first.arm_a.response_sha256 == baseline && &first.arm_b.response_sha256 == candidate {
            Ok([a_score, b_score])
        } else if &first.arm_b.response_sha256 == baseline
            && &first.arm_a.response_sha256 == candidate
        {
            Ok([b_score, a_score])
        } else {
            Err("ZwZ2 image decisions disagree with captured response hashes.".into())
        }
    }

    pub(super) fn apply(
        &self,
        agent: &AgentReviewEvidence,
        evidence: &mut DrG2Evidence,
    ) -> crate::Result<()> {
        self.verify_inventory(agent, evidence)?;
        for pair in &mut evidence.multimodal_prompts {
            let scores = self.score_pair(agent, pair)?;
            for (arm, (score, grounded)) in [&mut pair.baseline, &mut pair.candidate]
                .into_iter()
                .zip(scores)
            {
                arm.reviewer_id.clone_from(&agent.primary.reviewer_id);
                arm.human_reviewed = false;
                arm.score = score;
                arm.visual_grounding_preserved = grounded;
            }
        }
        Ok(())
    }

    pub(super) fn validate_scored(
        &self,
        agent: &AgentReviewEvidence,
        evidence: &DrG2Evidence,
    ) -> crate::Result<()> {
        self.verify_inventory(agent, evidence)?;
        for pair in &evidence.multimodal_prompts {
            for (arm, (score, grounded)) in [&pair.baseline, &pair.candidate]
                .into_iter()
                .zip(self.score_pair(agent, pair)?)
            {
                if arm.human_reviewed
                    || arm.reviewer_id != agent.primary.reviewer_id
                    || arm.score.to_bits() != score.to_bits()
                    || arm.visual_grounding_preserved != grounded
                {
                    return Err(
                        "ZwZ2 scored visual arm differs from its replayed decisions.".into(),
                    );
                }
            }
        }
        Ok(())
    }

    pub(super) fn receipt_fields(&self, review: &AgentReview) -> Value {
        json!({
            "policySha256": self.qualifications[0].context.policy_sha256,
            "deliveredContextSha256s": self.delivered_context_sha256s,
            "qualificationSha256s": self.qualification_sha256s,
            "heldoutImagesScored": review.image_review.as_ref().map(|images| images.items.len()),
            "anchorArmsRequiredPerReviewer": 12,
        })
    }

    pub(super) fn fact_results(&self, evidence: &DrG2Evidence) -> crate::Result<Value> {
        let mut rows = Vec::new();
        for pair in &evidence.multimodal_prompts {
            let case = crate::zwz2::case(
                "heldout",
                &pair.prompt_id,
                &pair.prompt_sha256,
                &pair.image_sha256,
            )?;
            let answers = self
                .answers
                .get(&pair.prompt_id)
                .ok_or("Missing ZwZ2 answer bytes.")?;
            let result = |pin: &str| -> crate::Result<Value> {
                let answer = answers
                    .iter()
                    .find(|s| sha256(s.as_bytes()) == pin)
                    .ok_or("Missing ZwZ2 fact-score response.")?;
                let missed = case.missed_facts(answer);
                Ok(
                    json!({"responseSha256":pin,"validAnswerSchema":missed.is_some(),
                    "matchedFacts":missed.as_ref().map_or(0, |fields| case.expected_answer.len() - fields.len()),
                    "missedFields":missed}),
                )
            };
            rows.push(json!({"promptId":case.prompt_id,"promptSha256":pair.prompt_sha256,"imageSha256":case.image_sha256,
                "requiredFacts":case.expected_answer.len(),"baseline":result(&pair.baseline.response_sha256)?,
                "candidate":result(&pair.candidate.response_sha256)?}));
        }
        Ok(json!(rows))
    }
}
