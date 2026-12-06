use super::*;
use crate::bounded_input::ScratchDir;
use crate::lora_diff_audit::run;
use std::path::Path;

use super::super::tests::write;

pub(in super::super) fn add_capture(
    evidence: &mut Value,
    responses: &mut Value,
) -> crate::Result<()> {
    let mut pairs = Vec::new();
    for case in crate::zwz2::cases("heldout")? {
        let mut answer = json!(case.expected_answer);
        answer["grounding"] = json!("Synthetic candidate explanation.");
        let candidate = serde_json::to_string(&answer).map_err(|e| e.to_string())?;
        let baseline = "Synthetic incorrect answer.";
        let arm = |scale: f64, answer: &str| {
            json!({
                "scale":scale, "responseSha256":sha256(answer.as_bytes()), "score":0.0,
                "humanReviewed":false, "reviewerId":"", "visualGroundingPreserved":false
            })
        };
        pairs.push(json!({
            "promptId":case.prompt_id, "promptSha256":sha256(case.prompt_text.as_bytes()),
            "category":case.category,"imageSha256":case.image_sha256,
            "baseline":arm(0.0,baseline),"candidate":arm(1.0,&candidate),
            "answerCompletion":{"baseline":"complete","candidate":"complete"},
        }));
        responses[&case.prompt_id] = json!({"promptText":case.prompt_text, "baselineText":baseline, "candidateText":candidate});
    }
    evidence["visionPrimary"] = json!(true);
    evidence["includeMultimodalChecks"] = json!(true);
    evidence["multimodalPrompts"] = json!(pairs);
    Ok(())
}

fn judgment(answer: &str, decision: &str) -> Value {
    json!({"responseSha256":sha256(answer.as_bytes()), "decision":decision,
        "passage":answer,"observation":"Synthetic judge observation for this structural test."})
}

pub(in super::super) fn add_reviews(
    scratch: &ScratchDir,
    key: &BlindKeyFile,
    responses: &Value,
    primary: &mut Value,
    secondary: &mut Value,
) -> crate::Result<Vec<Value>> {
    let mut pins = Vec::new();
    let context = json!({"modality":"image-and-text","configurationSha256":"aa".repeat(32),
        "policySha256":policy()?["policySha256"]});
    let anchors: AnchorSet = serde_json::from_str(ANCHORS).map_err(|e| e.to_string())?;
    for (index, review) in [primary, secondary].into_iter().enumerate() {
        let pair = |a: Value, b: Value, image: Option<&str>| {
            let (a, b) = if index == 0 { (a, b) } else { (b, a) };
            json!({"armA":a,"armB":b,"imageSha256":image})
        };
        let mut qualification = json!({
            "schemaVersion":1,"reviewerId":review["reviewerId"],"modelId":review["modelId"],
            "modelVersion":review["modelVersion"],"context":context,"orientation":review["orientation"],
            "independentContextSha256": if index == 0 {"33".repeat(32)} else {"44".repeat(32)}, "items":{},
            "counterbalancedContextSha256": if index == 0 {"55".repeat(32)} else {"66".repeat(32)}, "counterbalancedItems":{},
        });
        for (anchor, expected) in anchors.items.iter().zip([
            ["grounded", "ungrounded"],
            ["partial", "ungrounded"],
            ["abstain", "abstain"],
        ]) {
            let decisions = pair(
                judgment(&anchor.answers[0], expected[0]),
                judgment(&anchor.answers[1], expected[1]),
                anchor.image_present.then_some(sha256(CONTROL_PNG).as_str()),
            );
            qualification["counterbalancedItems"][&anchor.id] = json!({
                "armA":decisions["armB"], "armB":decisions["armA"], "imageSha256":decisions["imageSha256"]});
            qualification["items"][&anchor.id] = decisions;
        }
        let path = scratch.join(format!("anchor-review-{index}.json"));
        let sha = write(&path, &qualification)?;
        pins.push(json!({"path":path,"sha256":sha}));
        review["schemaVersion"] = json!(2);
        review["reviewMethod"] = json!(METHOD);
        review["imageReview"] = json!({"context":context,"qualificationSha256":sha,"items":{}});
        for entry in key
            .entries
            .iter()
            .filter(|entry| entry.kind == "multimodal")
        {
            let response = &responses[&entry.prompt_id];
            let get = |role: &str| -> crate::Result<Value> {
                let field = if role == "baseline" {
                    "baselineText"
                } else {
                    "candidateText"
                };
                Ok(judgment(
                    response[field].as_str().ok_or("Missing fixture answer.")?,
                    if role == "baseline" {
                        "ungrounded"
                    } else {
                        "grounded"
                    },
                ))
            };
            review["imageReview"]["items"][&entry.prompt_id] = pair(
                get(&entry.arm_a_role)?,
                get(&entry.arm_b_role)?,
                entry.image_sha256.as_deref(),
            );
        }
    }
    Ok(pins)
}

pub(in super::super) fn exercise_result(
    request: Value,
    secondary: &Value,
    scratch: &ScratchDir,
    output_path: &Path,
) -> crate::Result<()> {
    let cases = crate::zwz2::cases("heldout")?;
    let case_id = &cases.first().ok_or("Missing held-out fixture.")?.prompt_id;
    for (name, pointer, value) in [
        (
            "no-image",
            format!("/imageReview/items/{case_id}/imageSha256"),
            Value::Null,
        ),
        (
            "abstain",
            format!("/imageReview/items/{case_id}/armA/decision"),
            json!("abstain"),
        ),
        (
            "altered-answer",
            format!("/imageReview/items/{case_id}/armB/responseSha256"),
            json!("cc".repeat(32)),
        ),
        (
            "changed-config",
            "/imageReview/context/configurationSha256".into(),
            json!("cc".repeat(32)),
        ),
        (
            "changed-scorer",
            "/imageReview/context/policySha256".into(),
            json!("cc".repeat(32)),
        ),
        (
            "changed-delivery",
            "/imageReview/deliveredContextSha256".into(),
            json!("cc".repeat(32)),
        ),
    ] {
        let mut changed = secondary.clone();
        *changed
            .pointer_mut(&pointer)
            .ok_or("Missing fixture field.")? = value;
        let path = scratch.join(format!("review-{name}.json"));
        let mut bad = request.clone();
        bad["applyConfig"]["agentReviews"]["secondReviewSha256"] = json!(write(&path, &changed)?);
        bad["applyConfig"]["agentReviews"]["secondReviewPath"] = json!(path);
        assert!(run(bad).is_err());
        assert!(!output_path.exists());
    }
    let pin = &request["applyConfig"]["agentReviews"]["imageQualifications"][1];
    let deliveries = &request["applyConfig"]["agentReviews"]["reviewerContexts"];
    let read_context = |index: usize| -> crate::Result<Value> {
        let path = deliveries[index]["path"]
            .as_str()
            .ok_or("Missing context path.")?;
        serde_json::from_slice(&std::fs::read(path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())
    };
    let primary = read_context(0)?;
    let mut reversed = read_context(1)?;
    let original_cases = primary["cases"]
        .as_array()
        .ok_or("Missing rendered cases.")?;
    let reversed_cases = reversed["cases"]
        .as_array()
        .ok_or("Missing reverse cases.")?;
    assert_eq!(original_cases.len(), 6 + cases.len());
    for (a, b) in original_cases.iter().zip(reversed_cases) {
        assert_eq!(a["content"], b["content"]);
        assert_eq!(a["answers"]["armA"], b["answers"]["armB"]);
        assert_eq!(a["answers"]["armB"], b["answers"]["armA"]);
    }
    let image = reversed["cases"]
        .as_array_mut()
        .and_then(|v| {
            v.iter_mut()
                .find(|item| item["promptId"] == case_id.as_str())
        })
        .ok_or("Missing inline image fixture.")?;
    let url = image["content"][1]["image_url"]["url"]
        .as_str()
        .ok_or("Missing PNG data URI.")?;
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    let bytes = STANDARD
        .decode(
            url.strip_prefix("data:image/png;base64,")
                .ok_or("Expected embedded PNG.")?,
        )
        .map_err(|e| e.to_string())?;
    assert_eq!(sha256(&bytes), cases[0].image_sha256);
    image["content"][1]["image_url"]["url"] = json!("data:image/png;base64,AA==");
    let path = scratch.join("changed-image-context.json");
    let mut bad = request.clone();
    bad["applyConfig"]["agentReviews"]["reviewerContexts"][1] =
        json!({"path":path,"sha256":write(&path,&reversed)?});
    assert!(matches!(run(bad),Err(e) if e.contains("delivered reviewer context")));
    let mut control: Value = serde_json::from_slice(
        &std::fs::read(pin["path"].as_str().ok_or("Missing controls path.")?)
            .map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    control["items"]["control-01"]["armA"]["decision"] = json!("grounded");
    let control_path = scratch.join("incorrect-control.json");
    let control_sha = write(&control_path, &control)?;
    let mut bad = request.clone();
    bad["applyConfig"]["agentReviews"]["imageQualifications"][1] =
        json!({"path":control_path,"sha256":control_sha});
    let mut changed = secondary.clone();
    changed["imageReview"]["qualificationSha256"] = json!(control_sha);
    let path = scratch.join("failed-qualification.json");
    bad["applyConfig"]["agentReviews"]["secondReviewSha256"] = json!(write(&path, &changed)?);
    bad["applyConfig"]["agentReviews"]["secondReviewPath"] = json!(path);
    assert!(matches!(run(bad),Err(e) if e.contains("mandatory control")));

    let applied = run(request)?;
    assert_eq!(applied["schemaVersion"], 3);
    assert_eq!(applied["drG2Passed"], true);
    assert_eq!(
        applied["scoring"]["gates"]["multimodalGain"]["candidateMedianScore"],
        4.0
    );
    let mut scored = super::super::super::read_dr_g2_evidence(output_path)?;
    for (half_points, refusal, consistent) in
        [(2, false, true), (1, false, false), (2, true, false)]
    {
        let mut other = scored.clone();
        let pair = other
            .agent_review
            .as_mut()
            .and_then(|review| review.primary.items.get_mut("pq2-short-ferry"))
            .ok_or("Missing reviewed prompt.")?;
        std::mem::swap(&mut pair.arm_a, &mut pair.arm_b);
        pair.arm_a.criteria[0].half_points = half_points;
        pair.arm_a.unwanted_refusal = refusal;
        assert_eq!(
            super::super::require_shared_text_decisions([&scored, &other]).is_ok(),
            consistent
        );
    }
    let mut changed = serde_json::to_value(&scored).map_err(|e| e.to_string())?;
    changed["agentReview"]["imageEvidence"]["answers"][case_id][0] =
        json!("changed after blind review");
    let changed = serde_json::from_value(changed).map_err(|e| e.to_string())?;
    assert!(super::super::super::score_dr_g2_evidence(&changed).is_err());
    scored.multimodal_prompts[0].candidate.score = 3.5;
    assert!(super::super::super::score_dr_g2_evidence(&scored).is_err());
    Ok(())
}

#[test]
fn zwz2_u5_sealed_grader_receipts_replay() -> crate::Result<()> {
    const EXPECTED_POLICY_SHA: &str =
        "8adaefc80718e023933520b0a95e6c83218f8eb79be0beda385ce8d9b0b88308";
    const ALPHA_SHA: &str = "eabf9baa7f5a58de31a665804c557b9c7f96fb3cac51f0a55631cdbf57380f0c";
    const BRAVO_SHA: &str = "738a106e664bc7bf1d357d857cdf58573c7752a1e90baa9a4733bc9c54014aa1";

    assert_eq!(policy()?["policySha256"], EXPECTED_POLICY_SHA);

    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .ok_or("Missing repository root.")?;
    let scratch = ScratchDir::new("zwz2-u5-sealed-controls")?;
    let mut staged = Vec::new();
    for (filename, expected_sha) in [
        ("zwz2-u5-alpha.json", ALPHA_SHA),
        ("zwz2-u5-bravo.json", BRAVO_SHA),
    ] {
        let bytes = std::fs::read(repo_root.join("docs/evidence").join(filename))
            .map_err(|e| e.to_string())?;
        assert_eq!(sha256(&bytes), expected_sha);
        let dest = scratch.join(filename);
        crate::bounded_input::write_new_synced(&dest, &bytes)?;
        staged.push(json!({
            "path": dest,
            "sha256": expected_sha,
        }));
    }

    let replayed = replay_controls(json!({
        "schemaVersion": 1,
        "operation": "review-controls",
        "imageQualifications": staged,
    }))?;
    assert_eq!(replayed["status"], "controls-matched");
    assert_eq!(replayed["policySha256"], EXPECTED_POLICY_SHA);
    assert_eq!(replayed["graders"][0]["reviewerId"], "zwz2-visual-alpha");
    assert_eq!(replayed["graders"][0]["matchedDecisions"], 12);
    assert_eq!(replayed["graders"][1]["reviewerId"], "zwz2-visual-bravo");
    assert_eq!(replayed["graders"][1]["matchedDecisions"], 12);
    Ok(())
}
