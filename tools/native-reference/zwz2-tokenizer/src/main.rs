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
use tokenizers::Tokenizer;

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

fn encode(tokenizer: &Tokenizer, case: &Case) -> Result<Vec<u32>> {
    let Some((before, after)) = case.rendered.split_once(IMAGE_MARKERS) else {
        return Ok(tokenizer
            .encode(case.rendered.as_str(), false)?
            .get_ids()
            .to_vec());
    };
    // SwiftChatSession tokenizes the text segments independently and inserts
    // the spatial span between them. No BOS/EOS postprocessor runs.
    let special = |marker: &str| -> Result<u32> {
        let id = tokenizer
            .token_to_id(marker)
            .ok_or("Missing vision token")?;
        if tokenizer.encode(marker, false)?.get_ids() != [id] {
            return Err(format!("{marker} does not encode as its declared single ID").into());
        }
        Ok(id)
    };
    let mut ids = tokenizer.encode(before, false)?.get_ids().to_vec();
    ids.push(special("<|vision_start|>")?);
    ids.extend(std::iter::repeat_n(
        special("<|image_pad|>")?,
        case.image_tokens,
    ));
    ids.push(special("<|vision_end|>")?);
    ids.extend_from_slice(tokenizer.encode(after, false)?.get_ids());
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
        let tokenizer = Tokenizer::from_bytes(pinned_bytes(path, bytes, pin)?)?;
        cases
            .iter()
            .map(|case| encode(&tokenizer, case))
            .collect::<Result<_>>()
    })();
    *receipt = json!({"expectedTokenizerSha256":pin,"powerBefore":start,"powerAfter":power(),"completed":result.is_ok()});
    result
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
        rows.push(json!({
            "case": name, "renderedSha256": digest(prepared.rendered.as_bytes())?,
            "imageSha256": grid.map(|_| IMAGE_SHA),
            "imageTokenCount": prepared.image_spans.iter().map(|s| s.token_count).sum::<usize>(),
            "pq2TokenCount": tokens.len(), "pq2IdsSha256": ids_digest(&tokens)?,
        }));
    }
    result["cases"] = json!(rows);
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
