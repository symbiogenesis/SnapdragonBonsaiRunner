//! Offline, three-profile comparison of two independently sealed vision-primary captures.

use std::collections::BTreeMap;

use bonsai_cpu_policy::DaisyRoseLoraLock;
use bonsai_cpu_policy::hardware::SnapdragonFamily;
use serde::Deserialize;
use serde_json::{Value, json};

use super::{
    BaseModelProfile, DrG2AppliedReviewReceipt, DrG2Evidence, DrG2PromotionReview,
    MAX_DR_G2_EVIDENCE_BYTES, agent_reviews::VisionCapturePrompts, read_dr_g2_evidence_with_sha256,
    score_dr_g2_evidence, strict_dr_g2_json, verify_dr_g2_digest,
};

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Request {
    schema_version: u32,
    operation: String,
    candidate_adapter_sha256: String,
    candidate_adapter_bytes: u64,
    discovery: Option<super::zwz2_discovery::DiscoveryPin>,
    candidate: DrG2PromotionReview,
    daisy_rose: DrG2PromotionReview,
}

fn require_discovery(discovery: &Value, capture: &Value) -> crate::Result<()> {
    let family = capture["visionComparisonSettings"]["host"]["processor_name"]
        .as_str()
        .and_then(SnapdragonFamily::from_processor_name)
        .ok_or("Missing supported device family in the vision capture.")?;
    if discovery["repeatableGap"] != true || discovery["deviceModel"] != family.device_model() {
        return Err(
            "ZwZ2 donor comparison requires a replayed discovery miss on the same device family."
                .into(),
        );
    }
    Ok(())
}

fn require_prepared_controls(settings: &Value) -> crate::Result<()> {
    if settings["promptControls"] != VisionCapturePrompts::prepared()?.comparison_controls() {
        return Err("ZwZ2 donor comparison requires the prepared thinking mode and completion cap for every held-out arm.".into());
    }
    Ok(())
}

struct ReviewedProfile {
    evidence: DrG2Evidence,
    scoring: Value,
    capture: Value,
    scoring_contexts: [String; 2],
    scored_sha256: String,
    apply_sha256: String,
}

fn read_profile(
    input: &DrG2PromotionReview,
    adapter_sha256: &str,
    adapter_bytes: u64,
) -> crate::Result<ReviewedProfile> {
    input.validate_request()?;
    let bytes = crate::bounded_input::read_regular_file(
        &input.apply_receipt_path,
        MAX_DR_G2_EVIDENCE_BYTES,
        "ZwZ2 application receipt exceeds 16 MiB.",
    )?;
    verify_dr_g2_digest(
        "vision application receipt",
        &crate::identity::sha256(&bytes),
        &input.apply_receipt_sha256,
    )?;
    let receipt: DrG2AppliedReviewReceipt = strict_dr_g2_json(&bytes)?;
    let (evidence, scored_sha256) = read_dr_g2_evidence_with_sha256(&input.scored_evidence_path)?;
    verify_dr_g2_digest(
        "vision scored evidence",
        &scored_sha256,
        &receipt.updated_evidence_sha256,
    )?;
    let review = evidence
        .agent_review
        .as_ref()
        .ok_or("Missing independent ZwZ2 review.")?;
    if !evidence.vision_primary
        || evidence.schema_version != 3
        || receipt.schema_version != 3
        || receipt.operation != "dr-g2-apply-reviews"
        || receipt.status != "reviews-applied"
        || !receipt.input_pins_verified
        || !receipt.private_blind_salt_used
        || evidence.base_model != Some(BaseModelProfile::Bonsai25Pq2)
        || evidence.orca_adapter_sha256.is_some()
        || evidence.candidate_adapter_sha256 != adapter_sha256
        || !review.matches_apply_receipt(&receipt)
    {
        return Err("ZwZ2 comparison requires candidate-bound schema-3 independent image decisions, verified review pins, and a private blind key.".into());
    }
    let scoring = score_dr_g2_evidence(&evidence)?;
    if scoring["contractScope"] != "candidate-bound"
        || receipt.scoring != scoring
        || scoring["drG2Passed"] != receipt.dr_g2_passed
    {
        return Err("ZwZ2 replay differs from the frozen vision application.".into());
    }
    let capture = input
        .capture
        .as_ref()
        .ok_or("Missing pinned ZwZ2 capture receipt.")?
        .verify(
            BaseModelProfile::Bonsai25Pq2,
            adapter_sha256,
            adapter_bytes,
            &evidence,
            &receipt,
        )?;
    Ok(ReviewedProfile {
        scoring_contexts: review.scoring_contexts().map(str::to_owned),
        evidence,
        scoring,
        capture,
        scored_sha256,
        apply_sha256: input.apply_receipt_sha256.clone(),
    })
}

fn require_matched_reviews(
    candidate: &ReviewedProfile,
    daisy: &ReviewedProfile,
) -> crate::Result<()> {
    if candidate.scoring["agentReview"]["imageEvidence"]["qualificationSha256s"]
        != daisy.scoring["agentReview"]["imageEvidence"]["qualificationSha256s"]
        || candidate
            .scoring_contexts
            .iter()
            .any(|context| daisy.scoring_contexts.contains(context))
    {
        return Err("ZwZ2 comparison requires the same qualified graders in fresh scoring sessions for each blinded packet.".into());
    }
    let mut scores = BTreeMap::new();
    for pair in candidate
        .evidence
        .multimodal_prompts
        .iter()
        .chain(&daisy.evidence.multimodal_prompts)
    {
        for arm in [&pair.baseline, &pair.candidate] {
            let key = (&pair.prompt_id, &arm.response_sha256);
            let score = (arm.score.to_bits(), arm.visual_grounding_preserved);
            if scores
                .insert(key, score)
                .is_some_and(|prior| prior != score)
            {
                return Err(format!(
                    "ZwZ2 comparison has inconsistent scores for an identical image answer on {}.",
                    pair.prompt_id
                ));
            }
        }
    }
    Ok(())
}

fn image_inventory(evidence: &DrG2Evidence) -> BTreeMap<&str, (&str, &str)> {
    evidence
        .multimodal_prompts
        .iter()
        .map(|pair| {
            (
                pair.prompt_id.as_str(),
                (pair.prompt_sha256.as_str(), pair.image_sha256.as_str()),
            )
        })
        .collect()
}

fn compare(
    candidate: &ReviewedProfile,
    daisy: &ReviewedProfile,
    schema_version: u32,
) -> crate::Result<Value> {
    if candidate.capture["visionComparisonSettings"] != daisy.capture["visionComparisonSettings"]
        || candidate.capture["helperSha256"] != daisy.capture["helperSha256"]
        || image_inventory(&candidate.evidence) != image_inventory(&daisy.evidence)
    {
        return Err("ZwZ2 comparisons require the same owner clock, capture helper, host, projector, launch settings, prompt controls and held-out prompt/image identities.".into());
    }
    let visual = |profile: &ReviewedProfile| -> crate::Result<(f64, u64)> {
        let gate = &profile.scoring["gates"]["multimodalGain"];
        Ok((
            gate["candidateMedianScore"]
                .as_f64()
                .ok_or("Missing frozen visual median.")?,
            gate["candidateVisualGroundingLost"]
                .as_u64()
                .ok_or("Missing frozen grounding count.")?,
        ))
    };
    let (candidate_median, candidate_lost) = visual(candidate)?;
    let (daisy_median, daisy_lost) = visual(daisy)?;
    let beats_daisy = candidate_median > daisy_median && candidate_lost <= daisy_lost;
    let mut passed = candidate.scoring["drG2Passed"] == true && beats_daisy;
    // Both captures measured plain PQ2. Earlier receipts used only the donor capture's PQ2 gate.
    let mut repeated_pq2 = None;
    if schema_version == 3 {
        let gate = &daisy.scoring["gates"]["multimodalGain"];
        let pq2_median = gate["baselineMedianScore"]
            .as_f64()
            .ok_or("Missing repeated plain-PQ2 visual median.")?;
        let pq2_lost = gate["baselineVisualGroundingLost"]
            .as_u64()
            .ok_or("Missing repeated plain-PQ2 grounding count.")?;
        let beats_pq2 = candidate_median > pq2_median && candidate_lost <= pq2_lost;
        passed &= beats_pq2;
        repeated_pq2 = Some(json!({
            "baselineMedianScore": pq2_median,
            "baselineVisualGroundingLost": pq2_lost,
            "visualMedianMargin": candidate_median - pq2_median,
            "passed": beats_pq2,
        }));
    }
    let record = |profile: &ReviewedProfile| {
        json!({
            "adapterSha256": profile.evidence.candidate_adapter_sha256,
            "applyReceiptSha256": profile.apply_sha256, "scoredEvidenceSha256": profile.scored_sha256,
            "captureReceiptSha256": profile.capture["receiptSha256"],
            "rawResponsesSha256": profile.capture["responsesSha256"], "drG2Passed": profile.scoring["drG2Passed"],
            "visual": profile.scoring["gates"]["multimodalGain"],
        })
    };
    let mut result = json!({
        "schemaVersion": schema_version, "operation": "compare",
        "status": if passed { "visual-screen-passed" } else { "visual-screen-failed" },
        "passed": passed, "candidate": record(candidate), "daisyRose": record(daisy),
        "candidateTextAndPq2VisualGates": candidate.scoring["gates"],
        "visualMedianMarginOverDaisyRose": candidate_median - daisy_median,
        "groundingLosses": { "candidate": candidate_lost, "daisyRose": daisy_lost },
        "visualGainOverDaisyRose": beats_daisy, "performanceQualified": false,
        "scope": "Held-out response quality only. Derivation, DR-C1 logits and rollback, composition and device promotion require separate evidence.",
    });
    if let Some(control) = repeated_pq2 {
        result["daisyRoseCapturePq2Control"] = control;
    }
    Ok(result)
}

pub(in super::super) fn run(request: Value) -> crate::Result<Value> {
    let request: Request =
        serde_json::from_value(request).map_err(|e| crate::cli::bounded_json_error(&e))?;
    let lock = DaisyRoseLoraLock::compiled()?;
    if !(1..=3).contains(&request.schema_version)
        || (request.schema_version >= 2) != request.discovery.is_some()
        || request.operation != "compare"
        || !crate::identity::is_lower_hex(&request.candidate_adapter_sha256, 64)
        || request.candidate_adapter_sha256 == lock.sha256
        || request.candidate_adapter_bytes == 0
    {
        return Err("ZwZ2 compare requires schema 1, 2 or 3, a distinct candidate identity and a discovery pin for schemas 2 and 3.".into());
    }
    let daisy = read_profile(&request.daisy_rose, &lock.sha256, lock.bytes)?;
    let scale = f64::from(
        lock.default_scale_tenths
            .ok_or("Locked DaisyRose scale is missing.")?,
    ) / 10.0;
    if daisy.evidence.selected_scale.to_bits() != scale.to_bits()
        || daisy.evidence.candidate_max_rank != Some(lock.max_rank)
        || daisy.evidence.candidate_target_count != Some(lock.target_count)
    {
        return Err("DaisyRose comparator differs from the locked rank, targets or scale.".into());
    }
    let candidate = read_profile(
        &request.candidate,
        &request.candidate_adapter_sha256,
        request.candidate_adapter_bytes,
    )?;
    for (profile, envelope) in [
        (&candidate, "residual-writers"),
        (&daisy, lock.envelope.as_str()),
    ] {
        let factors = &profile.capture["candidateFactorProfile"];
        if factors["envelope"] != envelope
            || factors["dtypes"] != json!(["F16"])
            || factors["preservesHexagonFfnChains"] != true
        {
            return Err("ZwZ2 comparison requires the verified F16 residual-writer donor and locked DaisyRose factor envelopes.".into());
        }
    }
    let mut result = compare(&candidate, &daisy, request.schema_version)?;
    if let Some(discovery) = request.discovery {
        let discovery = discovery.verify()?;
        require_discovery(&discovery, &candidate.capture)?;
        require_prepared_controls(&candidate.capture["visionComparisonSettings"])?;
        require_matched_reviews(&candidate, &daisy)?;
        super::agent_reviews::require_shared_text_decisions([
            &candidate.evidence,
            &daisy.evidence,
        ])?;
        result["discovery"] = discovery;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zwz2_requires_positive_discovery_on_the_comparison_family() {
        let capture = json!({"visionComparisonSettings": {"host": {"processor_name":
            "Snapdragon(R) X2 Elite Extreme - X2E94100 - Qualcomm Oryon(TM) CPU"}}});
        let mut discovery =
            json!({"deviceModel":"Snapdragon X2 Elite Extreme","repeatableGap":true});
        assert!(require_discovery(&discovery, &capture).is_ok());
        for gap in [Value::Null, json!(false)] {
            discovery["repeatableGap"] = gap;
            assert!(require_discovery(&discovery, &capture).is_err());
        }
        discovery["repeatableGap"] = json!(true);
        discovery["deviceModel"] = json!("Snapdragon X Elite");
        assert!(require_discovery(&discovery, &capture).is_err());
    }

    #[test]
    fn zwz2_matched_controls_must_follow_the_prepared_workload() -> crate::Result<()> {
        let prepared = VisionCapturePrompts::prepared()?.comparison_controls();
        let mut settings = json!({"promptControls": prepared});
        require_prepared_controls(&settings)?;
        settings["promptControls"]["pq2-short-zero"] =
            json!({"zero-no-adapter":[true,8],"zero-scale":[true,8]});
        assert!(require_prepared_controls(&settings).is_err());
        settings["promptControls"] = prepared;
        let image_id = crate::zwz2::cases("heldout")?.remove(0).prompt_id;
        settings["promptControls"][&image_id] =
            json!({"baseline":[false,512],"candidate":[false,512]});
        assert!(require_prepared_controls(&settings).is_err());
        Ok(())
    }

    fn profile(median: f64, lost: u64, passed: bool) -> crate::Result<ReviewedProfile> {
        let plan = super::super::super::run(json!({
            "schemaVersion": 1, "operation": "dr-g2-plan",
            "screenConfig": {"includeMultimodalChecks": true, "visionPrimary": true}
        }))?;
        let mut template = plan["evidenceTemplate"].clone();
        template["candidateAdapterSha256"] = json!("ab".repeat(32));
        Ok(ReviewedProfile {
            evidence: serde_json::from_value(template).map_err(|e| e.to_string())?,
            capture: json!({"visionComparisonSettings": {"seed":"42"}, "helperSha256":"a".repeat(64)}),
            scoring_contexts: ["1".repeat(64), "2".repeat(64)],
            scored_sha256: "b".repeat(64),
            apply_sha256: "c".repeat(64),
            scoring: json!({"drG2Passed": passed, "gates": {"multimodalGain": {
                "candidateMedianScore": median, "candidateVisualGroundingLost": lost}}}),
        })
    }

    #[test]
    fn zwz2_donor_requires_fresh_paired_reviews_and_consistent_shared_answers() -> crate::Result<()>
    {
        let mut candidate = profile(4.0, 0, true)?;
        let mut daisy = profile(3.0, 0, true)?;
        let pins = json!(["3".repeat(64), "4".repeat(64)]);
        for profile in [&mut candidate, &mut daisy] {
            profile.scoring["agentReview"]["imageEvidence"]["qualificationSha256s"] = pins.clone();
        }
        daisy.scoring_contexts = ["5".repeat(64), "6".repeat(64)];
        require_matched_reviews(&candidate, &daisy)?;
        daisy.scoring_contexts[1] = candidate.scoring_contexts[0].clone();
        assert!(require_matched_reviews(&candidate, &daisy).is_err());
        daisy.scoring_contexts[1] = "6".repeat(64);
        daisy.scoring["agentReview"]["imageEvidence"]["qualificationSha256s"][0] =
            json!("7".repeat(64));
        assert!(require_matched_reviews(&candidate, &daisy).is_err());
        daisy.scoring["agentReview"]["imageEvidence"]["qualificationSha256s"] = pins;
        daisy.evidence.multimodal_prompts[0].baseline.score = 1.0;
        assert!(require_matched_reviews(&candidate, &daisy).is_err());
        daisy.evidence.multimodal_prompts[0]
            .baseline
            .response_sha256 = "8".repeat(64);
        require_matched_reviews(&candidate, &daisy)
    }

    #[test]
    fn zwz2_comparison_keeps_losing_comparator_and_rejects_mismatched_inputs() -> crate::Result<()>
    {
        let mut candidate = profile(4.0, 0, true)?;
        let mut daisy = profile(3.0, 1, false)?;
        assert_eq!(compare(&candidate, &daisy, 1)?["passed"], true);
        daisy.scoring["gates"]["multimodalGain"]["candidateMedianScore"] = json!(4.0);
        assert_eq!(compare(&candidate, &daisy, 1)?["passed"], false);
        daisy.scoring["gates"]["multimodalGain"]["candidateMedianScore"] = json!(3.0);
        candidate.scoring["gates"]["multimodalGain"]["candidateVisualGroundingLost"] = json!(2);
        assert_eq!(compare(&candidate, &daisy, 1)?["passed"], false);
        candidate.scoring["gates"]["multimodalGain"]["candidateVisualGroundingLost"] = json!(0);
        candidate.scoring["drG2Passed"] = json!(false);
        assert_eq!(compare(&candidate, &daisy, 1)?["passed"], false);
        daisy.capture["visionComparisonSettings"]["seed"] = json!("17");
        assert!(compare(&candidate, &daisy, 1).is_err());
        Ok(())
    }

    #[test]
    fn zwz2_current_comparison_requires_a_win_against_repeated_plain_pq2() -> crate::Result<()> {
        let candidate = profile(3.5, 1, true)?;
        let mut daisy = profile(3.0, 1, false)?;
        for (pq2_score, pq2_lost, expected) in [
            (3.0, 1, true),
            (3.5, 1, false),
            (4.0, 1, false),
            (3.0, 0, false),
        ] {
            let gate = &mut daisy.scoring["gates"]["multimodalGain"];
            gate["baselineMedianScore"] = json!(pq2_score);
            gate["baselineVisualGroundingLost"] = json!(pq2_lost);
            let result = compare(&candidate, &daisy, 3)?;
            assert_eq!(result["visualGainOverDaisyRose"], true);
            assert_eq!(result["passed"], expected);
            let repeat = &result["daisyRoseCapturePq2Control"];
            assert_eq!(repeat["visualMedianMargin"], 3.5 - pq2_score);
            assert_eq!(repeat["passed"], expected);
            for version in [1, 2] {
                let historical = compare(&candidate, &daisy, version)?;
                assert_eq!(historical["passed"], true);
                assert!(historical.get("daisyRoseCapturePq2Control").is_none());
            }
        }
        Ok(())
    }
}
