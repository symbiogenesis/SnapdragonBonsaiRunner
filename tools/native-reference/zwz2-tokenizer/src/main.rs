//! Compare two immutable publisher tokenizers on the same rendered Runner turns.
#![forbid(unsafe_code)]

use std::{
    ffi::OsString,
    fs::File,
    io::{self, Read, Write},
    path::Path,
};

use bonsai_prism_runtime::{
    Result,
    chat::ChatTemplate,
    model::swift::Representation,
    swift_chat::{
        ContentPart, ImageChunkPlan, MultimodalContent, MultimodalMessage, SwiftChatSession,
    },
    vision::plan_image_grid,
};
use serde_json::{Value, json};
use tokenizers::{EncodeOptions, Tokenizer};

mod w1;

const TEMPLATE_SHA: &str = "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041";
const DONOR_SHA: &str = "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523";
const COMPARISON_SHA: &str = "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3";
const IMAGE_SHA: &str = "4b645a446cd907067980d72b9a1fb964b84aced49a5e47082fa6d4ccadcf0320";
const IMAGE_MARKERS: &str = "<|vision_start|><|image_pad|><|vision_end|>";
const CASES: &str = include_str!("../../../../docs/fixtures/zwz2/cases.json");
const IMAGE: &[u8] = include_bytes!("../../../../docs/fixtures/zwz2/normalized/queue-cards.png");

fn digest(bytes: &[u8]) -> Result<String> {
    Ok(const_hex::encode(bonsai_native_hash::hash_bytes(bytes)?))
}

fn pinned_bytes(path: &Path, limit: u64, expected: &str) -> Result<Vec<u8>> {
    let file = File::open(path)?;
    if !file.metadata()?.is_file() {
        return Err("Expected a regular reference input file".into());
    }
    let mut bytes = Vec::new();
    file.take(limit + 1).read_to_end(&mut bytes)?;
    if u64::try_from(bytes.len())? > limit || digest(&bytes)? != expected {
        return Err(format!(
            "Reference input {} differs from SHA-256 {expected}",
            path.display()
        )
        .into());
    }
    Ok(bytes)
}

struct Case {
    name: &'static str,
    rendered: String,
    image_tokens: usize,
}

struct Turn {
    name: &'static str,
    prompt: String,
    grid: Option<ImageChunkPlan>,
}

fn turns() -> Result<[Turn; 3]> {
    let manifest: Value = serde_json::from_str(CASES)?;
    let prompt = manifest["cases"]
        .as_array()
        .ok_or("Missing cases")?
        .iter()
        .find(|c| c["split"] == "discovery" && c["promptId"] == "queue-cards")
        .and_then(|c| c["promptText"].as_str())
        .ok_or("Missing queue-cards prompt")?;
    if digest(IMAGE)? != IMAGE_SHA {
        return Err("The normalized queue-cards image differs from the reviewed bytes".into());
    }
    // These dimensions come from the pinned 1280x640 normalized PNG. The
    // locked Qwen3-VL projector uses 32-pixel merged patches, capped at 1024.
    let (w, h) = plan_image_grid(1280, 640, 4, 1024)?;
    Ok([
        Turn {
            name: "composed-and-decomposed",
            prompt: "Compare café with cafe\u{301}.".into(),
            grid: None,
        },
        Turn {
            name: "combining-marks",
            prompt: "Read q\u{301}\u{323}, क्षि, हिन्दी, ภาษาไทย and شُكْرًا.".into(),
            grid: None,
        },
        Turn {
            name: "queue-cards",
            prompt: prompt.into(),
            grid: Some(ImageChunkPlan {
                grid_width: w / 32,
                grid_height: h / 32,
            }),
        },
    ])
}

fn cases(template: &ChatTemplate) -> Result<Vec<Case>> {
    let mut cases = Vec::new();
    for Turn { name, prompt, grid } in turns()? {
        let (content, image_tokens) = match grid {
            Some(grid) => (
                json!([{"type":"text","text":prompt},{"type":"image"}]),
                grid.patch_count()?,
            ),
            None => (json!(prompt), 0),
        };
        let rendered = template.render_json(
            json!([{"role":"user","content":content}]),
            true,
            &json!({"enable_thinking":false,"reasoning_effort":"xhigh","preserve_thinking":true}),
        )?;
        if rendered.matches(IMAGE_MARKERS).count() != usize::from(image_tokens > 0) {
            return Err("Rendered image marker count differs from the frozen case".into());
        }
        cases.push(Case {
            name,
            rendered,
            image_tokens,
        });
    }
    Ok(cases)
}

fn encode_segment(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    let mut options = EncodeOptions::default();
    options.add_special_tokens = false;
    let encodings = tokenizer.encode(text, &options).wait()?;
    let encoding = encodings
        .first()
        .ok_or("Tokenizer returned no encoding for input segment")?;
    Ok(encoding.ids().to_vec())
}

fn encode(tokenizer: &Tokenizer, case: &Case) -> Result<Vec<u32>> {
    let Some((before, after)) = case.rendered.split_once(IMAGE_MARKERS) else {
        return encode_segment(tokenizer, case.rendered.as_str());
    };
    // SwiftChatSession tokenizes the text segments independently and inserts
    // the spatial span between them. No BOS/EOS postprocessor runs.
    let special = |marker: &str| -> Result<u32> {
        let id = tokenizer
            .token_to_id(marker)
            .ok_or("Missing vision token")?;
        if encode_segment(tokenizer, marker)? != [id] {
            return Err(format!("{marker} does not encode as its declared single ID").into());
        }
        Ok(id)
    };
    let mut ids = encode_segment(tokenizer, before)?;
    ids.push(special("<|vision_start|>")?);
    ids.extend(std::iter::repeat_n(
        special("<|image_pad|>")?,
        case.image_tokens,
    ));
    ids.push(special("<|vision_end|>")?);
    ids.extend(encode_segment(tokenizer, after)?);
    Ok(ids)
}

fn power() -> Value {
    #[cfg(windows)]
    if let Ok(p) = bonsai_windows_process::power_status() {
        return json!({"acOnline":p.ac_online,"batterySaver":p.battery_saver,"batteryPercent":p.battery_percent});
    }
    json!({"acOnline":null,"batterySaver":null,"batteryPercent":null})
}

fn arm(
    path: &Path,
    bytes: u64,
    pin: &str,
    cases: &[Case],
    receipt: &mut Value,
) -> Result<Vec<Vec<u32>>> {
    let start = power();
    let result = (|| {
        let tokenizer = tokenizers::from_bytes(&pinned_bytes(path, bytes, pin)?)?;
        cases
            .iter()
            .map(|case| encode(&tokenizer, case))
            .collect::<Result<_>>()
    })();
    *receipt = json!({"expectedTokenizerSha256":pin,"powerBefore":start,"powerAfter":power(),"completed":result.is_ok()});
    result
}

#[derive(Clone, Copy)]
struct TurnReference {
    name: &'static str,
    comparison_token_count: usize,
    comparison_ids_sha256: &'static str,
    donor_token_count: usize,
    donor_ids_sha256: &'static str,
}

// Pinned from docs/evidence/zwz2-tokenizer-reference.json.
const TURN_REFERENCES: [TurnReference; 3] = [
    TurnReference {
        name: "composed-and-decomposed",
        comparison_token_count: 17,
        comparison_ids_sha256: "6431552c3ba13d9c28f4a09e023c14b678cc3a6beb48ef88844634811bcb28b5",
        donor_token_count: 17,
        donor_ids_sha256: "6431552c3ba13d9c28f4a09e023c14b678cc3a6beb48ef88844634811bcb28b5",
    },
    TurnReference {
        name: "combining-marks",
        comparison_token_count: 34,
        comparison_ids_sha256: "a05cfa5837d0a4672fd439d9fabbc28abe9d2262bac4f451f969bd55a9b37a45",
        donor_token_count: 37,
        donor_ids_sha256: "cf1ec554f089444e18100e97f5796af8e8ab650aaa81b45c5807376113130911",
    },
    TurnReference {
        name: "queue-cards",
        comparison_token_count: 864,
        comparison_ids_sha256: "16dcca17d040b93f2d496df3501cca790fa9d932c499ae787062025a75157d6a",
        donor_token_count: 864,
        donor_ids_sha256: "16dcca17d040b93f2d496df3501cca790fa9d932c499ae787062025a75157d6a",
    },
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReferenceMatch {
    matches_comparison: bool,
    matches_donor: bool,
}

fn turn_reference(case_name: &str) -> Result<&'static TurnReference> {
    TURN_REFERENCES
        .iter()
        .find(|reference| reference.name == case_name)
        .ok_or_else(|| format!("Missing pinned reference digests for case {case_name}").into())
}

fn match_reference(
    case_name: &str,
    token_count: usize,
    ids_sha256: &str,
) -> Result<ReferenceMatch> {
    let reference = turn_reference(case_name)?;
    Ok(ReferenceMatch {
        matches_comparison: token_count == reference.comparison_token_count
            && ids_sha256 == reference.comparison_ids_sha256,
        matches_donor: token_count == reference.donor_token_count
            && ids_sha256 == reference.donor_ids_sha256,
    })
}

fn pq2_parity_summary(matches: &[ReferenceMatch]) -> (bool, bool, bool) {
    let all_comparison = !matches.is_empty() && matches.iter().all(|m| m.matches_comparison);
    let all_donor = !matches.is_empty() && matches.iter().all(|m| m.matches_donor);
    (all_comparison, all_donor, all_comparison && !all_donor)
}

fn ids_digest(ids: &[u32]) -> Result<String> {
    let bytes: Vec<_> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
    digest(&bytes)
}

fn native_pq2(path: &Path, result: &mut Value) -> Result<()> {
    let pq2 = Representation::Bonsai25Pq2;
    let session = SwiftChatSession::load(path, 128 * 1024 * 1024)?;
    result["modelSha256"] = json!(pq2.model_sha256());
    result["modelBytes"] = json!(pq2.model_bytes());
    let mut rows = Vec::new();
    let mut matches = Vec::with_capacity(TURN_REFERENCES.len());
    for Turn { name, prompt, grid } in turns()? {
        let parts;
        let content = match grid {
            Some(grid) => {
                parts = [ContentPart::Text(&prompt), ContentPart::Image(grid)];
                MultimodalContent::Parts(&parts)
            }
            None => MultimodalContent::Text(&prompt),
        };
        let message = MultimodalMessage {
            role: "user",
            content,
            reasoning_content: None,
        };
        let prepared = session.prepare_multimodal_with_thinking(&[message], 128, false)?;
        let tokens = prepared.tokenization.token_ids;
        let pq2_token_count = tokens.len();
        let pq2_ids_sha256 = ids_digest(&tokens)?;
        let parity = match_reference(name, pq2_token_count, &pq2_ids_sha256)?;
        matches.push(parity);
        rows.push(json!({
            "case": name, "renderedSha256": digest(prepared.rendered.as_bytes())?,
            "imageSha256": grid.map(|_| IMAGE_SHA),
            "imageTokenCount": prepared.image_spans.iter().map(|s| s.token_count).sum::<usize>(),
            "pq2TokenCount": pq2_token_count, "pq2IdsSha256": pq2_ids_sha256,
            "matchesComparisonReference": parity.matches_comparison,
            "matchesDonorReference": parity.matches_donor,
        }));
    }
    let (all_comparison, all_donor, pq2_matches_qwen_not_donor) = pq2_parity_summary(&matches);
    result["cases"] = json!(rows);
    result["allCasesMatchComparisonReference"] = json!(all_comparison);
    result["allCasesMatchDonorReference"] = json!(all_donor);
    result["pq2MatchesQwenNotDonor"] = json!(pq2_matches_qwen_not_donor);
    Ok(())
}

fn compare(args: &[OsString], result: &mut Value) -> Result<()> {
    let [template, donor, comparison] = args else {
        return Err(
            "Usage: zwz2-tokenizer SWIFT_TEMPLATE_JINJA ZWZ2_TOKENIZER_JSON QWEN_TOKENIZER_JSON or zwz2-tokenizer --pq2 PQ2_GGUF"
                .into(),
        );
    };
    let source = pinned_bytes(Path::new(template), 64 * 1024, TEMPLATE_SHA)?;
    let template = ChatTemplate::new(std::str::from_utf8(&source)?, "<|endoftext|>", "<|im_end|>")?;
    let cases = cases(&template)?;
    let donor_ids = arm(
        Path::new(donor),
        19_989_325,
        DONOR_SHA,
        &cases,
        &mut result["donor"],
    )?;
    let comparison_ids = arm(
        Path::new(comparison),
        12_809_320,
        COMPARISON_SHA,
        &cases,
        &mut result["comparison"],
    )?;
    let mut rows = Vec::new();
    for ((case, left), right) in cases.iter().zip(&donor_ids).zip(&comparison_ids) {
        let mismatch = (0..left.len().max(right.len())).find(|&i| left.get(i) != right.get(i));
        rows.push(json!({
            "case":case.name,"renderedSha256":digest(case.rendered.as_bytes())?,
            "imageSha256":(case.image_tokens > 0).then_some(IMAGE_SHA),"imageTokenCount":case.image_tokens,
            "donorTokenCount":left.len(),"comparisonTokenCount":right.len(),
            "donorIdsSha256":ids_digest(left)?,"comparisonIdsSha256":ids_digest(right)?,
            "firstDifference":mismatch.map(|i|json!({"index":i,"donor":left.get(i),"comparison":right.get(i)}))
        }));
    }
    result["cases"] = json!(rows);
    result["allCaseIdsMatch"] = json!(donor_ids == comparison_ids);
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let mut result = json!({"schemaVersion":1,"templateSha256":TEMPLATE_SHA,"powerBefore":power()});
    let outcome = match args.as_slice() {
        [mode, path, directory] if mode == "--w1-pq2" => {
            result["operation"] = json!("w1-pq2-tokenizer");
            w1::prepare(Path::new(path), Path::new(directory), &mut result)
                .map_err(|_| "W1 input verification or native rendering failed.".into())
        }
        [mode, path] if mode == "--pq2" => {
            result["operation"] = json!("zwz2-pq2-tokenizer");
            native_pq2(Path::new(path), &mut result)
        }
        _ => {
            result["operation"] = json!("zwz2-tokenizer-reference");
            result["allCaseIdsMatch"] = Value::Null;
            compare(&args, &mut result)
        }
    };
    result["powerAfter"] = power();
    if let Err(error) = &outcome {
        result["error"] = json!(error.to_string());
    }
    let mut out = io::stdout().lock();
    serde_json::to_writer_pretty(&mut out, &result)?;
    writeln!(out)?;
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;

    const REFERENCE_RECEIPT: &str =
        include_str!("../../../../docs/evidence/zwz2-tokenizer-reference.json");

    #[test]
    fn frozen_turns_keep_expected_order_and_image_grid() -> Result<()> {
        let frozen = turns()?;
        let names: Vec<_> = frozen.iter().map(|turn| turn.name).collect();
        assert_eq!(
            names,
            ["composed-and-decomposed", "combining-marks", "queue-cards"]
        );
        assert_eq!(frozen[0].prompt, "Compare café with cafe\u{301}.");
        assert!(frozen[0].grid.is_none());
        assert_eq!(
            frozen[1].prompt,
            "Read q\u{301}\u{323}, क्षि, हिन्दी, ภาษาไทย and شُكْرًا."
        );
        assert!(frozen[1].grid.is_none());
        assert!(!frozen[2].prompt.is_empty());
        let grid = frozen[2].grid.ok_or("Missing queue-cards image grid")?;
        assert_eq!(grid.grid_width, 40);
        assert_eq!(grid.grid_height, 20);
        assert_eq!(grid.patch_count()?, 800);
        Ok(())
    }

    #[test]
    fn ids_digest_hashes_little_endian_u32_bytes() -> Result<()> {
        assert_eq!(
            ids_digest(&[])?,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        let sample = [1_u32, 0x0203_0405_u32];
        assert_eq!(ids_digest(&sample)?, digest(&[1, 0, 0, 0, 5, 4, 3, 2])?);
        assert_ne!(ids_digest(&sample)?, ids_digest(&[1_u32, 0x0203_0406_u32])?);
        Ok(())
    }

    #[test]
    fn reference_matching_distinguishes_qwen_donor_and_mismatches() -> Result<()> {
        let composed = match_reference(
            "composed-and-decomposed",
            17,
            "6431552c3ba13d9c28f4a09e023c14b678cc3a6beb48ef88844634811bcb28b5",
        )?;
        assert_eq!(
            composed,
            ReferenceMatch {
                matches_comparison: true,
                matches_donor: true,
            }
        );

        let qwen_combining = match_reference(
            "combining-marks",
            34,
            "a05cfa5837d0a4672fd439d9fabbc28abe9d2262bac4f451f969bd55a9b37a45",
        )?;
        assert_eq!(
            qwen_combining,
            ReferenceMatch {
                matches_comparison: true,
                matches_donor: false,
            }
        );

        let donor_combining = match_reference(
            "combining-marks",
            37,
            "cf1ec554f089444e18100e97f5796af8e8ab650aaa81b45c5807376113130911",
        )?;
        assert_eq!(
            donor_combining,
            ReferenceMatch {
                matches_comparison: false,
                matches_donor: true,
            }
        );

        let wrong_count = match_reference(
            "combining-marks",
            35,
            "a05cfa5837d0a4672fd439d9fabbc28abe9d2262bac4f451f969bd55a9b37a45",
        )?;
        assert_eq!(
            wrong_count,
            ReferenceMatch {
                matches_comparison: false,
                matches_donor: false,
            }
        );

        let wrong_digest = match_reference(
            "queue-cards",
            864,
            "0000000000000000000000000000000000000000000000000000000000000000",
        )?;
        assert_eq!(
            wrong_digest,
            ReferenceMatch {
                matches_comparison: false,
                matches_donor: false,
            }
        );

        assert!(match_reference("unknown-case", 17, "00").is_err());

        let queue_cards = match_reference(
            "queue-cards",
            864,
            "16dcca17d040b93f2d496df3501cca790fa9d932c499ae787062025a75157d6a",
        )?;
        assert_eq!(
            pq2_parity_summary(&[composed, qwen_combining, queue_cards]),
            (true, false, true)
        );
        assert_eq!(
            pq2_parity_summary(&[composed, donor_combining, queue_cards]),
            (false, true, false)
        );
        assert_eq!(
            pq2_parity_summary(&[composed, wrong_count, queue_cards]),
            (false, false, false)
        );
        assert_eq!(pq2_parity_summary(&[]), (false, false, false));
        Ok(())
    }

    #[test]
    fn pq2_reference_table_matches_turns_and_pinned_receipt() -> Result<()> {
        let frozen = turns()?;
        assert_eq!(TURN_REFERENCES.len(), frozen.len());
        for (turn, reference) in frozen.iter().zip(TURN_REFERENCES.iter()) {
            assert_eq!(turn.name, reference.name);
        }

        let receipt: Value = serde_json::from_str(REFERENCE_RECEIPT)?;
        let cases = receipt["reference"]["cases"]
            .as_array()
            .ok_or("Missing reference cases in receipt")?;
        assert_eq!(cases.len(), TURN_REFERENCES.len());

        for (row, reference) in cases.iter().zip(TURN_REFERENCES.iter()) {
            assert_eq!(row["case"].as_str(), Some(reference.name));
            let comparison_count = usize::try_from(
                row["comparisonTokenCount"]
                    .as_u64()
                    .ok_or("Missing comparisonTokenCount")?,
            )?;
            let donor_count = usize::try_from(
                row["donorTokenCount"]
                    .as_u64()
                    .ok_or("Missing donorTokenCount")?,
            )?;
            let comparison_sha = row["comparisonIdsSha256"]
                .as_str()
                .ok_or("Missing comparisonIdsSha256")?;
            let donor_sha = row["donorIdsSha256"]
                .as_str()
                .ok_or("Missing donorIdsSha256")?;
            assert!(comparison_count > 0);
            assert!(donor_count > 0);
            assert_eq!(comparison_sha.len(), 64);
            assert_eq!(donor_sha.len(), 64);
            assert_eq!(reference.comparison_token_count, comparison_count);
            assert_eq!(reference.comparison_ids_sha256, comparison_sha);
            assert_eq!(reference.donor_token_count, donor_count);
            assert_eq!(reference.donor_ids_sha256, donor_sha);
        }
        Ok(())
    }
}
