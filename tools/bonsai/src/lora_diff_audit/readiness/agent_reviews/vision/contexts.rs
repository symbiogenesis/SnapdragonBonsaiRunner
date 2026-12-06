//! Standalone reviewer inputs. The same renderer serves packet export and scored-evidence replay.

use std::collections::BTreeMap;

use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde_json::{Value, json};

use super::super::{Rubric, SHORT_RUBRIC, validate_scope};
use super::{
    BlindReviewItem, BlindReviewPacket, DrG2Evidence, INSTRUCTIONS, METHOD, Orientation, policy,
    sha256,
};

type Answers = BTreeMap<String, [String; 2]>;

fn text_rubric() -> crate::Result<Rubric> {
    serde_json::from_str(SHORT_RUBRIC).map_err(|error| error.to_string())
}

pub(super) fn packet_answers(
    packet: &BlindReviewPacket,
    evidence: &DrG2Evidence,
) -> crate::Result<Answers> {
    validate_scope(evidence)?;
    let rubric = text_rubric()?;
    let mut answers = BTreeMap::new();
    for item in &packet.items {
        let id = item.prompt_id();
        let (category, prompt) = item.category_and_prompt();
        let prompt = prompt.ok_or("ZwZ2 reviewer context requires the complete prompt.")?;
        match item {
            BlindReviewItem::Multimodal(image) => {
                let digest = image
                    .image_sha256
                    .as_deref()
                    .ok_or("Missing reviewer image identity.")?;
                let case = crate::zwz2::case("heldout", id, &sha256(prompt.as_bytes()), digest)?;
                if category != case.category || prompt != case.prompt_text {
                    return Err(
                        "ZwZ2 reviewer prompt or category differs from the frozen image case."
                            .into(),
                    );
                }
            }
            _ => {
                let frozen = rubric
                    .items
                    .get(id)
                    .ok_or("Unknown ZwZ2 text context item.")?;
                if frozen.category != category || frozen.prompt_text != prompt {
                    return Err(
                        "ZwZ2 reviewer prompt or category differs from the frozen text rubric."
                            .into(),
                    );
                }
            }
        }
        if answers
            .insert(
                id.to_owned(),
                [item.arm_a().to_owned(), item.arm_b().to_owned()],
            )
            .is_some()
        {
            return Err("Duplicate item in ZwZ2 reviewer context.".into());
        }
    }
    Ok(answers)
}

pub(in super::super::super) fn prepare_contexts(
    packet: &BlindReviewPacket,
    packet_sha: &str,
    evidence: &DrG2Evidence,
) -> crate::Result<[Vec<u8>; 2]> {
    render_both(&packet_answers(packet, evidence)?, packet_sha)
}

fn ordered(answers: &Answers, id: &str, orientation: Orientation) -> crate::Result<Value> {
    let [first, second] = answers
        .get(id)
        .ok_or("Missing ordered ZwZ2 review answers.")?;
    let (a, b) = match orientation {
        Orientation::PacketOrder => (first, second),
        Orientation::ReversedPacketOrder => (second, first),
    };
    Ok(json!({
        "armA":{"text":a,"responseSha256":sha256(a.as_bytes())},
        "armB":{"text":b,"responseSha256":sha256(b.as_bytes())},
    }))
}

pub(super) fn render_both(answers: &Answers, packet_sha: &str) -> crate::Result<[Vec<u8>; 2]> {
    let rubric = text_rubric()?;
    let images = crate::zwz2::cases("heldout")?;
    if answers.len() != rubric.items.len() + images.len() {
        return Err("ZwZ2 context requires the full frozen text and image inventory.".into());
    }
    let policy = policy()?;
    let render = |orientation| -> crate::Result<Vec<u8>> {
        let mut cases = Vec::with_capacity(answers.len());
        for (id, item) in &rubric.items {
            cases.push(json!({
                "promptId":id, "category":item.category,"promptSha256":item.prompt_sha256,
                "content":[{"type":"text","text":item.prompt_text}],
                "criteria":item.criteria,"answers":ordered(answers,id,orientation)?,
            }));
        }
        for case in &images {
            let png = case.png();
            if sha256(png) != case.image_sha256 {
                return Err("ZwZ2 delivered PNG differs from the frozen image pin.".into());
            }
            cases.push(json!({
                "promptId":case.prompt_id, "category":case.category,"promptSha256":case.prompt_sha256(),
                "imageSha256":case.image_sha256,
                "content":[{"type":"text","text":case.prompt_text},
                    {"type":"image_url","image_url":{"url":format!("data:image/png;base64,{}",STANDARD.encode(png))}}],
                "expectedAnswer":case.expected_answer,"groundingRubric":case.rubric,
                "answers":ordered(answers,&case.prompt_id,orientation)?,
            }));
        }
        let context = json!({
            "schemaVersion":1,"reviewMethod":METHOD,"modality":"image-and-text","orientation":orientation,
            "packetSha256":packet_sha,"policySha256":policy["policySha256"],
            "groundingInstructions":INSTRUCTIONS.replace("\r\n","\n"),"cases":cases,
        });
        let bytes = crate::bounded_input::pretty_json_bytes(&context)?;
        if u64::try_from(bytes.len()).unwrap_or(u64::MAX)
            > super::super::super::MAX_DR_G2_RESPONSES_BYTES
        {
            return Err("ZwZ2 reviewer context exceeds 64 MiB.".into());
        }
        Ok(bytes)
    };
    Ok([
        render(Orientation::PacketOrder)?,
        render(Orientation::ReversedPacketOrder)?,
    ])
}
