//! Fail-closed ZwZ2 tokenizer, projector, composition, and master readiness gates.

use std::collections::{BTreeMap, BTreeSet, hash_map::RandomState};
use std::hash::BuildHasher as _;
use std::path::{Path, PathBuf};

use base64::{Engine as _, engine::general_purpose::STANDARD};
use bonsai_cpu_policy::{
    Bonsai25Variant, VisionProjector, ZWZ2_MMPROJ_LOCK, hardware::SnapdragonFamily,
};
use serde::{Deserialize, Deserializer, Serialize, de};
use serde_json::{Value, json};

mod projector_replay;

use super::{
    BaseModelProfile, BlindKeyEntry, BlindKeyFile, BlindResponseEntry, BlindReviewItem,
    BlindReviewPacket, DrG2AppliedReviewReceipt, DrG2Evidence, DrG2PromotionReview,
    MAX_DR_G2_EVIDENCE_BYTES, MAX_DR_G2_RESPONSES_BYTES, MultimodalBlindItem, MultimodalPromptPair,
    ScoredAnswerCompletion, ScoredAnswerStatus, blind_key_integrity_sha256,
    blind_swap_arm_a_is_candidate, deserialize_present_option, read_dr_g2_evidence_with_sha256,
    score_dr_g2_evidence, strict_dr_g2_json, usize_to_f64, validate_distinct_evidence_prompts,
    validate_evidence_header, validate_nonempty_id, verify_dr_g2_digest,
    zwz2_discovery::DiscoveryPin,
};

const PRISM_LOCK: &str = include_str!("../../../../../config/prism-inference.lock.json");
const GROUNDING_INSTRUCTIONS: &str =
    include_str!("../../../../../docs/fixtures/zwz2/grounding-instructions.txt");
const GROUNDING_ANCHORS: &str =
    include_str!("../../../../../docs/fixtures/zwz2/grounding-anchors.json");
const CONTROL_PNG: &[u8] = include_bytes!("../../../../../src/chat-ui/assets/bonsai.png");
const U5_VISION_METHOD: &str = "zwz2-image-grounding-v1";

struct TokenizerTurnRef {
    case: &'static str,
    qwen_tokens: u64,
    qwen_ids_sha256: &'static str,
    donor_tokens: u64,
    donor_ids_sha256: &'static str,
    rendered_sha256: &'static str,
    image_tokens: u64,
    image_sha256: Option<&'static str>,
}

// Pinned immutable reference measurements from docs/evidence/zwz2-tokenizer-reference.json.
const TOKENIZER_TURN_REFS: [TokenizerTurnRef; 3] = [
    TokenizerTurnRef {
        case: "composed-and-decomposed",
        qwen_tokens: 17,
        qwen_ids_sha256: "6431552c3ba13d9c28f4a09e023c14b678cc3a6beb48ef88844634811bcb28b5",
        donor_tokens: 17,
        donor_ids_sha256: "6431552c3ba13d9c28f4a09e023c14b678cc3a6beb48ef88844634811bcb28b5",
        rendered_sha256: "c65c3c763bf04c033d09def759ac3a4a4c7f5461b9180395632183166b5af13a",
        image_tokens: 0,
        image_sha256: None,
    },
    TokenizerTurnRef {
        case: "combining-marks",
        qwen_tokens: 34,
        qwen_ids_sha256: "a05cfa5837d0a4672fd439d9fabbc28abe9d2262bac4f451f969bd55a9b37a45",
        donor_tokens: 37,
        donor_ids_sha256: "cf1ec554f089444e18100e97f5796af8e8ab650aaa81b45c5807376113130911",
        rendered_sha256: "93bb988eb38162c41297bf7f9cfe842f728904d157dd9976005e2b42625262de",
        image_tokens: 0,
        image_sha256: None,
    },
    TokenizerTurnRef {
        case: "queue-cards",
        qwen_tokens: 864,
        qwen_ids_sha256: "16dcca17d040b93f2d496df3501cca790fa9d932c499ae787062025a75157d6a",
        donor_tokens: 864,
        donor_ids_sha256: "16dcca17d040b93f2d496df3501cca790fa9d932c499ae787062025a75157d6a",
        rendered_sha256: "fedf17e823734dc251262a696cc76292717309e5fc89711a52d50eaea83fdfc0",
        image_tokens: 800,
        image_sha256: Some("4b645a446cd907067980d72b9a1fb964b84aced49a5e47082fa6d4ccadcf0320"),
    },
];

fn evaluate_projector_promotion(
    zwz2_dr_g2_passed: bool,
    bonsai_visual: (f64, u64),
    zwz2_visual: (f64, u64),
    bonsai_text: (f64, f64),
    zwz2_text: (f64, f64),
) -> (bool, bool, bool) {
    let visual_win = zwz2_visual.0 > bonsai_visual.0 && zwz2_visual.1 <= bonsai_visual.1;
    let text_nonregression = zwz2_text.0 >= bonsai_text.0 && zwz2_text.1 >= bonsai_text.1;
    (
        zwz2_dr_g2_passed && visual_win && text_nonregression,
        visual_win,
        text_nonregression,
    )
}

fn evaluate_composition_gates(
    composed_dr_g2_passed: bool,
    composed_text: (f64, f64),
    daisy_text: (f64, f64),
    composed_visual: (f64, u64),
    daisy_visual: (f64, u64),
    standalone_visual: (f64, u64),
    pq2_visual: (f64, u64),
) -> (bool, bool, bool) {
    let text_preserved =
        composed_dr_g2_passed && composed_text.0 >= daisy_text.0 && composed_text.1 >= daisy_text.1;
    let visual_preserved = composed_visual.0 > pq2_visual.0
        && composed_visual.0 > daisy_visual.0
        && composed_visual.0 >= standalone_visual.0
        && composed_visual.1 <= pq2_visual.1.min(daisy_visual.1).min(standalone_visual.1);
    (
        text_preserved && visual_preserved,
        text_preserved,
        visual_preserved,
    )
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct TokenizerReceiptRequest {
    schema_version: u32,
    operation: String,
    receipt_path: PathBuf,
    receipt_sha256: String,
    #[serde(default)]
    helper_sha256: Option<String>,
    #[serde(default)]
    mode: Option<String>,
}

fn verify_power_pair(before: &Value, after: &Value) -> crate::Result<()> {
    let comparison = bonsai_cpu_policy::power::compare_endpoints(before, after);
    if comparison["status"] != "matched-known-endpoints" {
        return Err("Receipt requires matched known AC and battery-saver power endpoints.".into());
    }
    Ok(())
}

fn read_verified_json(path: &Path, expected_sha256: &str, label: &str) -> crate::Result<Value> {
    bonsai_artifacts::validate_external_path(path).map_err(|e| e.to_string())?;
    let bytes = crate::bounded_input::read_regular_file(
        path,
        MAX_DR_G2_EVIDENCE_BYTES,
        &format!("{label} exceeds 16 MiB."),
    )?;
    verify_dr_g2_digest(label, &crate::identity::sha256(&bytes), expected_sha256)?;
    strict_dr_g2_json(&bytes)
}

fn unwrap_tokenizer_payload<'a>(
    document: &'a Value,
    expected_helper_sha: Option<&str>,
) -> crate::Result<(&'a Value, bool)> {
    if let Some(helper) = expected_helper_sha
        && !crate::identity::is_lower_hex(helper, 64)
    {
        return Err("helperSha256 must be lowercase 64-hex.".into());
    }
    if let Some(inner) = document
        .get("reference")
        .or_else(|| document.get("result"))
        .or_else(|| document.get("tokenizer"))
    {
        if document.get("helperExitCode").and_then(Value::as_i64) != Some(0) {
            return Err("Wrapped tokenizer receipt did not exit cleanly with code 0.".into());
        }
        if document.get("scratchRemoved") != Some(&json!(true)) {
            return Err("Wrapped tokenizer receipt did not confirm scratch removal.".into());
        }
        if let Some(expected) = expected_helper_sha {
            let observed = document
                .get("helperSha256")
                .or_else(|| document.get("prebuiltHelperSha256"))
                .and_then(Value::as_str)
                .unwrap_or("");
            verify_dr_g2_digest("tokenizer helper", observed, expected)?;
        }
        if let (Some(before), Some(after)) = (
            document.get("operatorPowerBefore"),
            document.get("operatorPowerAfter"),
        ) && before.is_object()
            && after.is_object()
        {
            verify_power_pair(before, after)?;
        }
        return Ok((inner, true));
    }
    Ok((document, false))
}

/// Replay a pinned `zwz2-tokenizer` reference or `--pq2` receipt.
pub(in super::super) fn replay_tokenizer(request: Value) -> crate::Result<Value> {
    let req: TokenizerReceiptRequest =
        serde_json::from_value(request).map_err(|e| crate::cli::bounded_json_error(&e))?;
    if req.schema_version != 1 || req.operation != "replay-tokenizer" {
        return Err("Expected schema-1 zwz2-screen replay-tokenizer request.".into());
    }
    let document = read_verified_json(
        &req.receipt_path,
        &req.receipt_sha256,
        "ZwZ2 tokenizer receipt",
    )?;
    let (payload, wrapped) = unwrap_tokenizer_payload(&document, req.helper_sha256.as_deref())?;
    let op = payload["operation"]
        .as_str()
        .ok_or("Missing tokenizer receipt operation.")?;
    if let Some(mode) = req.mode.as_deref() {
        let valid = match mode {
            "reference" => op == "zwz2-tokenizer-reference",
            "pq2" => op == "zwz2-pq2-tokenizer",
            _ => {
                return Err(
                    "Unsupported replay-tokenizer mode; expected 'reference' or 'pq2'.".into(),
                );
            }
        };
        if !valid {
            return Err(format!(
                "Tokenizer receipt operation '{op}' disagrees with requested mode '{mode}'."
            ));
        }
    }
    if let Some(err) = payload.get("error").filter(|v| !v.is_null()) {
        return Err(format!("Tokenizer receipt failed: {err}"));
    }
    let cases = payload["cases"]
        .as_array()
        .filter(|items| items.len() == TOKENIZER_TURN_REFS.len())
        .ok_or("Tokenizer receipt must contain all three frozen turns.")?;

    match op {
        "zwz2-tokenizer-reference" => {
            if payload["donor"]["completed"] != true || payload["comparison"]["completed"] != true {
                return Err("Tokenizer reference receipt did not complete both arms.".into());
            }
            let mut donor_matches_qwen = true;
            for (row, expected) in cases.iter().zip(&TOKENIZER_TURN_REFS) {
                if row["case"] != expected.case
                    || row["renderedSha256"] != expected.rendered_sha256
                    || row["imageTokenCount"] != expected.image_tokens
                    || row["imageSha256"] != json!(expected.image_sha256)
                    || row["comparisonTokenCount"] != expected.qwen_tokens
                    || row["comparisonIdsSha256"] != expected.qwen_ids_sha256
                    || row["donorTokenCount"] != expected.donor_tokens
                    || row["donorIdsSha256"] != expected.donor_ids_sha256
                {
                    return Err(format!(
                        "Tokenizer reference case '{}' disagrees with pinned turns.",
                        expected.case
                    ));
                }
                donor_matches_qwen &= expected.donor_tokens == expected.qwen_tokens
                    && expected.donor_ids_sha256 == expected.qwen_ids_sha256;
            }
            if payload["allCaseIdsMatch"] != donor_matches_qwen {
                return Err(
                    "Tokenizer reference allCaseIdsMatch disagrees with case digests.".into(),
                );
            }
            Ok(json!({
                "schemaVersion": 1,
                "operation": "replay-tokenizer",
                "mode": "reference",
                "receiptSha256": req.receipt_sha256,
                "wrapped": wrapped,
                "nativeMatchesQwen": null,
                "nativeMatchesDonor": null,
                "donorMatchesQwen": donor_matches_qwen,
                "tokenizerParityPassed": donor_matches_qwen,
            }))
        }
        "zwz2-pq2-tokenizer" => {
            let pq2 = Bonsai25Variant::Pq2;
            if payload["modelSha256"] != pq2.sha256() || payload["modelBytes"] != pq2.weight_bytes()
            {
                return Err(
                    "PQ2 tokenizer receipt model identity differs from locked Bonsai 2.5 PQ2."
                        .into(),
                );
            }
            let mut native_matches_qwen = true;
            let mut native_matches_donor = true;
            let mut case_summaries = Vec::with_capacity(TOKENIZER_TURN_REFS.len());
            for (row, expected) in cases.iter().zip(&TOKENIZER_TURN_REFS) {
                if row["case"] != expected.case
                    || row["imageTokenCount"] != expected.image_tokens
                    || row["imageSha256"] != json!(expected.image_sha256)
                {
                    return Err(format!(
                        "PQ2 tokenizer case '{}' disagrees with frozen image/case identity.",
                        expected.case
                    ));
                }
                let count = row["pq2TokenCount"]
                    .as_u64()
                    .ok_or("Missing pq2TokenCount.")?;
                let sha = row["pq2IdsSha256"]
                    .as_str()
                    .filter(|s| crate::identity::is_lower_hex(s, 64))
                    .ok_or("Invalid pq2IdsSha256.")?;
                let matches_qwen = count == expected.qwen_tokens && sha == expected.qwen_ids_sha256;
                let matches_donor =
                    count == expected.donor_tokens && sha == expected.donor_ids_sha256;
                native_matches_qwen &= matches_qwen;
                native_matches_donor &= matches_donor;
                case_summaries.push(json!({
                    "case": expected.case,
                    "pq2TokenCount": count,
                    "pq2IdsSha256": sha,
                    "matchesQwenReference": matches_qwen,
                    "matchesDonorReference": matches_donor,
                }));
            }
            let parity_passed = native_matches_qwen && native_matches_donor;
            Ok(json!({
                "schemaVersion": 1,
                "operation": "replay-tokenizer",
                "mode": "pq2",
                "receiptSha256": req.receipt_sha256,
                "wrapped": wrapped,
                "cases": case_summaries,
                "nativeMatchesQwen": native_matches_qwen,
                "nativeMatchesDonor": native_matches_donor,
                "donorMatchesQwen": false,
                "tokenizerParityPassed": parity_passed,
            }))
        }
        other => Err(format!(
            "Unsupported tokenizer receipt operation '{other}'."
        )),
    }
}

fn discovery_metrics(
    receipt: &Value,
) -> crate::Result<(usize, usize, u64, Option<u64>, Vec<Value>)> {
    let cases = crate::zwz2::cases("discovery")?;
    let rows = receipt["cases"]
        .as_array()
        .ok_or("Missing discovery cases.")?;
    if rows.len() != cases.len() {
        return Err("Discovery case count mismatch.".into());
    }
    let mut total_facts = 0usize;
    let mut matched_facts = 0usize;
    let mut total_wall_ms = 0u64;
    let mut per_case = Vec::with_capacity(cases.len());
    for (row, case) in rows.iter().zip(&cases) {
        let attempts = row["attempts"]
            .as_array()
            .ok_or("Missing discovery attempts.")?;
        let mut case_matched = 0usize;
        let case_total = case.expected_answer.len() * attempts.len();
        let mut case_wall = 0u64;
        for attempt in attempts {
            let missed = attempt["missedFacts"]
                .as_array()
                .ok_or("Missing missedFacts.")?
                .len();
            let hit = case
                .expected_answer
                .len()
                .checked_sub(missed)
                .ok_or("Invalid missedFacts count.")?;
            case_matched += hit;
            let wall = attempt["wallMilliseconds"]
                .as_u64()
                .ok_or("Missing discovery request time.")?;
            case_wall = case_wall.saturating_add(wall);
        }
        total_facts += case_total;
        matched_facts += case_matched;
        total_wall_ms = total_wall_ms.saturating_add(case_wall);
        per_case.push(json!({
            "promptId": case.prompt_id,
            "matchedFacts": case_matched,
            "totalFacts": case_total,
            "wallMilliseconds": case_wall,
            "repeatedMissedFacts": row["repeatedMissedFacts"],
        }));
    }
    let peak_ws = receipt["serverMemory"]["lifetimePeakWorkingSetBytes"]
        .as_u64()
        .filter(|&bytes| bytes > 0);
    Ok((matched_facts, total_facts, total_wall_ms, peak_ws, per_case))
}

struct VerifiedHeldoutVision {
    evidence: DrG2Evidence,
    scoring: Value,
    vision_settings: Value,
    helper_sha256: String,
    apply_sha256: String,
    scored_sha256: String,
    capture_sha256: String,
    responses_sha256: String,
    scoring_contexts: [String; 2],
    factor_profile: Option<Value>,
}

fn verify_heldout_vision_review(
    review: &DrG2PromotionReview,
    expected_projector: VisionProjector,
    expected_adapter_sha256: Option<&str>,
    expected_adapter_bytes: Option<u64>,
) -> crate::Result<VerifiedHeldoutVision> {
    review.validate_request()?;
    let receipt_doc = read_verified_json(
        &review.apply_receipt_path,
        &review.apply_receipt_sha256,
        "vision application receipt",
    )?;
    let receipt: DrG2AppliedReviewReceipt =
        serde_json::from_value(receipt_doc).map_err(|e| crate::cli::bounded_json_error(&e))?;
    let (evidence, scored_sha256) = read_dr_g2_evidence_with_sha256(&review.scored_evidence_path)?;
    verify_dr_g2_digest(
        "vision scored evidence",
        &scored_sha256,
        &receipt.updated_evidence_sha256,
    )?;
    let agent_review = evidence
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
        || !agent_review.matches_apply_receipt(&receipt)
    {
        return Err("Held-out vision review requires schema-3 independent image decisions, verified pins, and private blind salt.".into());
    }
    if let Some(expected_sha) = expected_adapter_sha256
        && evidence.candidate_adapter_sha256 != expected_sha
    {
        return Err("Candidate adapter SHA-256 disagrees with pinned review.".into());
    }
    let scoring = score_dr_g2_evidence(&evidence)?;
    if receipt.scoring != scoring || scoring["drG2Passed"] != receipt.dr_g2_passed {
        return Err("Held-out vision scoring disagrees with frozen application receipt.".into());
    }
    let capture_pin = review
        .capture
        .as_ref()
        .ok_or("Held-out vision review requires a pinned capture receipt.")?;
    let capture_json = read_verified_json(
        &capture_pin.receipt_path,
        &capture_pin.receipt_sha256,
        "vision capture receipt",
    )?;
    let (_, _, _) = super::capture_admission::locked_server()?;
    if capture_json["operation"] != "dr-g2-capture"
        || capture_json["status"] != "capture-completed"
        || capture_json["completed"] != true
        || capture_json["budgetExceeded"] != false
        || capture_json["ownerDeadlineExceeded"] != false
        || capture_json["lingeringServerCount"] != 0
        || capture_json["credDirExistsAfter"] != false
        || capture_json["contractSha256"] != evidence.contract_sha256
        || capture_json["evidenceSha256"] != receipt.evidence_sha256
        || capture_json["responsesSha256"] != capture_pin.responses_sha256
        || capture_json["helperIdentity"]["sha256"] != capture_pin.helper_sha256
        || capture_json["baseModelSha256"] != Bonsai25Variant::Pq2.sha256()
    {
        return Err(
            "Held-out vision capture receipt failed completeness, teardown, or pin checks.".into(),
        );
    }
    if let (Some(sha), Some(bytes)) = (expected_adapter_sha256, expected_adapter_bytes)
        && (capture_json["candidateAdapterSha256"] != sha
            || capture_json["candidateAdapterBytes"] != bytes)
    {
        return Err("Capture adapter digest/bytes differ from expected candidate.".into());
    }
    verify_power_pair(
        &capture_json["ownerPowerBefore"],
        &capture_json["ownerPowerAfter"],
    )?;
    let receipt_dir = capture_pin
        .receipt_path
        .parent()
        .ok_or("Missing capture directory.")?;
    let expected_proj =
        bonsai_cpu_policy::vision_projector_artifact(receipt_dir, expected_projector)?;
    let proj_id = &capture_json["projectorIdentity"];
    if proj_id["sha256"] != expected_proj.sha256
        || proj_id["bytes"] != expected_proj.bytes
        || proj_id["matchedExpectedSha256"] != true
    {
        return Err("Capture projector identity differs from expected pinned projector.".into());
    }
    let host = &capture_json["hostIdentity"];
    let family = host["processor_name"]
        .as_str()
        .and_then(SnapdragonFamily::from_processor_name)
        .ok_or("Capture host identity missing supported Snapdragon family.")?;
    if host["status"] != "observed" {
        return Err("Capture host identity was not observed.".into());
    }
    let settings = &capture_json["serverLaunchSettings"]["absent"];
    if !settings.is_object() || settings != &capture_json["serverLaunchSettings"]["loaded"] {
        return Err("Capture arm launch settings disagree.".into());
    }
    let vision_settings = json!({
        "deviceModel": family.device_model(),
        "host": host,
        "launchSettings": settings,
    });
    Ok(VerifiedHeldoutVision {
        scoring_contexts: agent_review.scoring_contexts().map(str::to_owned),
        evidence,
        scoring,
        vision_settings,
        helper_sha256: capture_pin.helper_sha256.clone(),
        apply_sha256: review.apply_receipt_sha256.clone(),
        scored_sha256,
        capture_sha256: capture_pin.receipt_sha256.clone(),
        responses_sha256: capture_pin.responses_sha256.clone(),
        factor_profile: capture_json.get("candidateFactorProfile").cloned(),
    })
}

fn require_fresh_matched_graders(profiles: [&VerifiedHeldoutVision; 2]) -> crate::Result<()> {
    let [a, b] = profiles;
    if a.scoring["agentReview"]["imageEvidence"]["qualificationSha256s"]
        != b.scoring["agentReview"]["imageEvidence"]["qualificationSha256s"]
        || a.scoring_contexts
            .iter()
            .any(|ctx| b.scoring_contexts.contains(ctx))
    {
        return Err(
            "Comparison requires the same qualified U5 graders in distinct fresh scoring sessions."
                .into(),
        );
    }
    Ok(())
}

fn image_inventory(evidence: &DrG2Evidence) -> BTreeMap<&str, (&str, &str)> {
    evidence
        .multimodal_prompts
        .iter()
        .map(|p| {
            (
                p.prompt_id.as_str(),
                (p.prompt_sha256.as_str(), p.image_sha256.as_str()),
            )
        })
        .collect()
}

fn visual_metrics(scoring: &Value) -> crate::Result<(f64, u64)> {
    let gate = &scoring["gates"]["multimodalGain"];
    Ok((
        gate["candidateMedianScore"]
            .as_f64()
            .ok_or("Missing candidateMedianScore.")?,
        gate["candidateVisualGroundingLost"]
            .as_u64()
            .ok_or("Missing candidateVisualGroundingLost.")?,
    ))
}

fn text_metrics(scoring: &Value) -> crate::Result<(f64, f64)> {
    let on_mean = scoring["gates"]["capabilityGain"]["candidateMeanScore"]
        .as_f64()
        .ok_or("Missing Thinking-ON candidateMeanScore.")?;
    let off_median = scoring["gates"]["creativeNonregression"]["candidateMedianScore"]
        .as_f64()
        .ok_or("Missing Thinking-OFF candidateMedianScore.")?;
    Ok((on_mean, off_median))
}

/// Compare Bonsai vs ZwZ2 Q8_0 vision projectors in discovery-screen, held-out pair, or held-out promotion mode.
pub(in super::super) fn compare_projector(request: Value) -> crate::Result<Value> {
    compare_projector_with_lock(request, PRISM_LOCK)
}

fn compare_projector_with_lock(request: Value, prism_lock_json: &str) -> crate::Result<Value> {
    let schema = request["schemaVersion"].as_u64();
    let op = request["operation"].as_str();
    let mode = request["mode"].as_str();
    if schema != Some(1) || op != Some("compare-projector") {
        return Err("Expected schema-1 zwz2-screen compare-projector request.".into());
    }
    match mode {
        Some("discovery-screen") => compare_projector_discovery_screen(request),
        Some("heldout-promotion") => compare_projector_heldout_promotion(request),
        Some("heldout-pair") => compare_projector_heldout_pair(request, prism_lock_json),
        _ => Err(
            "Unsupported compare-projector mode; expected 'discovery-screen', 'heldout-promotion', or 'heldout-pair'."
                .into(),
        ),
    }
}

fn compare_projector_discovery_screen(request: Value) -> crate::Result<Value> {
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    struct Req {
        schema_version: u32,
        operation: String,
        mode: String,
        bonsai: DiscoveryPin,
        zwz2: DiscoveryPin,
    }
    let req: Req =
        serde_json::from_value(request).map_err(|e| crate::cli::bounded_json_error(&e))?;
    let _ = (req.schema_version, &req.operation, &req.mode);
    let bonsai = verified_projector_discovery(&req.bonsai)?;
    let zwz2 = verified_projector_discovery(&req.zwz2)?;
    verify_discovery_pair(&bonsai, &zwz2)?;
    let bonsai_summary = &bonsai.summary;
    let zwz2_summary = &zwz2.summary;
    let (b_hits, b_total, b_wall, b_mem, b_cases) = discovery_metrics(&bonsai.receipt)?;
    let (z_hits, z_total, z_wall, z_mem, z_cases) = discovery_metrics(&zwz2.receipt)?;
    let mut per_case_deltas = Vec::with_capacity(b_cases.len());
    for (bc, zc) in b_cases.iter().zip(&z_cases) {
        let bh = bc["matchedFacts"].as_i64().unwrap_or(0);
        let zh = zc["matchedFacts"].as_i64().unwrap_or(0);
        per_case_deltas.push(json!({
            "promptId": bc["promptId"],
            "bonsaiMatchedFacts": bh,
            "zwz2MatchedFacts": zh,
            "factDelta": zh - bh,
            "bonsaiWallMilliseconds": bc["wallMilliseconds"],
            "zwz2WallMilliseconds": zc["wallMilliseconds"],
        }));
    }
    let wall_ratio = match (u32::try_from(z_wall), u32::try_from(b_wall)) {
        (Ok(z), Ok(b)) if b > 0 => Some(f64::from(z) / f64::from(b)),
        _ => None,
    };
    let fact_delta = i64::try_from(z_hits).unwrap_or(0) - i64::try_from(b_hits).unwrap_or(0);
    let mem_delta = z_mem
        .zip(b_mem)
        .and_then(|(z, b)| i64::try_from(i128::from(z) - i128::from(b)).ok());
    Ok(json!({
        "schemaVersion": 1,
        "operation": "compare-projector",
        "mode": "discovery-screen",
        "deviceModel": bonsai_summary["deviceModel"],
        "promotionEligible": false,
        "bonsai": {
            "receiptSha256": bonsai_summary["receiptSha256"],
            "matchedFacts": b_hits,
            "totalFacts": b_total,
            "totalWallMilliseconds": b_wall,
            "peakWorkingSetBytes": b_mem,
            "repeatableGap": bonsai_summary["repeatableGap"],
        },
        "zwz2": {
            "receiptSha256": zwz2_summary["receiptSha256"],
            "matchedFacts": z_hits,
            "totalFacts": z_total,
            "totalWallMilliseconds": z_wall,
            "peakWorkingSetBytes": z_mem,
            "repeatableGap": zwz2_summary["repeatableGap"],
            "serverPinScope": zwz2_summary["serverPinScope"],
        },
        "factDelta": fact_delta,
        "wallTimeRatio": wall_ratio,
        "peakMemoryDeltaBytes": mem_delta,
        "perCase": per_case_deltas,
        "scope": "Discovery-split screen only; cannot authorize promotion without held-out U5 visual comparison.",
    }))
}

fn compare_projector_heldout_promotion(request: Value) -> crate::Result<Value> {
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    struct Req {
        schema_version: u32,
        operation: String,
        mode: String,
        bonsai: DrG2PromotionReview,
        zwz2: DrG2PromotionReview,
    }
    let req: Req =
        serde_json::from_value(request).map_err(|e| crate::cli::bounded_json_error(&e))?;
    let _ = (req.schema_version, &req.operation, &req.mode);
    let bonsai = verify_heldout_vision_review(&req.bonsai, VisionProjector::Bonsai, None, None)?;
    let zwz2 = verify_heldout_vision_review(&req.zwz2, VisionProjector::Zwz2, None, None)?;
    if bonsai.vision_settings != zwz2.vision_settings
        || bonsai.helper_sha256 != zwz2.helper_sha256
        || image_inventory(&bonsai.evidence) != image_inventory(&zwz2.evidence)
    {
        return Err("Held-out projector comparison requires matching host, settings, helper, and held-out image inventory.".into());
    }
    require_fresh_matched_graders([&bonsai, &zwz2])?;
    super::agent_reviews::require_shared_text_decisions([&bonsai.evidence, &zwz2.evidence])?;
    let (b_vis, b_lost) = visual_metrics(&bonsai.scoring)?;
    let (z_vis, z_lost) = visual_metrics(&zwz2.scoring)?;
    let (b_on, b_off) = text_metrics(&bonsai.scoring)?;
    let (z_on, z_off) = text_metrics(&zwz2.scoring)?;
    let (passed, visual_win, text_nonregression) = evaluate_projector_promotion(
        zwz2.scoring["drG2Passed"] == true,
        (b_vis, b_lost),
        (z_vis, z_lost),
        (b_on, b_off),
        (z_on, z_off),
    );
    Ok(json!({
        "schemaVersion": 1,
        "operation": "compare-projector",
        "mode": "heldout-promotion",
        "passed": passed,
        "visualWin": visual_win,
        "visualMargin": z_vis - b_vis,
        "groundingLosses": { "bonsai": b_lost, "zwz2": z_lost },
        "textNonregression": text_nonregression,
        "thinkingOnMargin": z_on - b_on,
        "thinkingOffMargin": z_off - b_off,
        "bonsai": {
            "applyReceiptSha256": bonsai.apply_sha256,
            "scoredEvidenceSha256": bonsai.scored_sha256,
            "captureReceiptSha256": bonsai.capture_sha256,
            "responsesSha256": bonsai.responses_sha256,
        },
        "zwz2": {
            "applyReceiptSha256": zwz2.apply_sha256,
            "scoredEvidenceSha256": zwz2.scored_sha256,
            "captureReceiptSha256": zwz2.capture_sha256,
            "responsesSha256": zwz2.responses_sha256,
        },
    }))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct HeldoutPairRequest {
    schema_version: u32,
    operation: String,
    mode: String,
    expected_adapter_mode: String,
    capture_receipt_path: PathBuf,
    capture_receipt_sha256: String,
    helper_sha256: String,
    #[serde(default)]
    source_build_server_sha256: Option<String>,
    scored_evidence_path: PathBuf,
    apply_receipt_path: PathBuf,
    apply_receipt_sha256: String,
}

#[expect(
    clippy::manual_midpoint,
    reason = "Median average uses checked finite f64 observations."
)]
fn median_f64(mut values: Vec<f64>) -> crate::Result<f64> {
    if values.is_empty() {
        return Err("Cannot compute median of empty visual observations.".into());
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err("Visual observations must be finite.".into());
    }
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    Ok(if values.len().is_multiple_of(2) {
        (values[mid - 1] + values[mid]) / 2.0
    } else {
        values[mid]
    })
}

fn parse_prism_lock_server(lock_json: &str) -> crate::Result<(String, u64, String, String)> {
    let lock: Value =
        serde_json::from_str(lock_json).map_err(|e| crate::cli::bounded_json_error(&e))?;
    let mut servers = lock["files"]
        .as_array()
        .ok_or("Compiled Prism lock lacks a file inventory.")?
        .iter()
        .filter(|file| file["name"] == "prism-inference-server.exe");
    let server = servers
        .next()
        .ok_or("Compiled Prism lock lacks its server.")?;
    if servers.next().is_some() {
        return Err("Compiled Prism lock has duplicate server entries.".into());
    }
    let sha256 = server["sha256"]
        .as_str()
        .filter(|digest| crate::identity::is_lower_hex(digest, 64))
        .ok_or("Invalid compiled Prism server digest.")?;
    let bytes = server["bytes"]
        .as_u64()
        .filter(|bytes| *bytes > 0)
        .ok_or("Invalid compiled Prism server byte length.")?;
    let commit = lock["commit"]
        .as_str()
        .filter(|commit| crate::identity::is_lower_hex(commit, 40))
        .ok_or("Invalid compiled Prism source revision.")?;
    let version = lock["version"]
        .as_str()
        .ok_or("Invalid compiled Prism version.")?;
    Ok((
        sha256.to_owned(),
        bytes,
        commit.to_owned(),
        version.to_owned(),
    ))
}

fn is_prism_version_supported(prism_ver: &str, min_ver: &str) -> bool {
    matches!(
        (parse_semver_triple(prism_ver), parse_semver_triple(min_ver)),
        (Some(cur), Some(min)) if cur >= min
    )
}

fn verify_projector_pair_capture(
    req: &HeldoutPairRequest,
    cap: &Value,
    prism_lock_json: &str,
) -> crate::Result<(SnapdragonFamily, &'static str, bool, bool)> {
    if cap["schemaVersion"] != 1
        || cap["operation"] != "capture-projector"
        || cap["status"] != "capture-completed"
        || cap["completed"] != true
        || cap["budgetExceeded"] != false
        || cap["ownerDeadlineExceeded"] != false
        || cap["lingeringServerCount"] != 0
        || cap["scratchRemoved"] != true
    {
        return Err(
            "Projector capture receipt failed completeness, budget, or teardown checks.".into(),
        );
    }
    let host = &cap["hostIdentity"];
    let family = host["processor_name"]
        .as_str()
        .and_then(SnapdragonFamily::from_processor_name)
        .ok_or("Capture host identity missing supported Snapdragon family.")?;
    if host["status"] != "observed" || cap["deviceModel"] != family.device_model() {
        return Err("Projector capture requires an observed host matching deviceModel.".into());
    }
    verify_dr_g2_digest(
        "capture helper",
        cap["helperIdentity"]["sha256"].as_str().unwrap_or(""),
        &req.helper_sha256,
    )?;
    let pq2 = Bonsai25Variant::Pq2;
    if cap["modelIdentity"]["sha256"] != pq2.sha256()
        || cap["modelIdentity"]["bytes"] != pq2.weight_bytes()
        || cap["modelIdentity"]["matchedExpectedSha256"] != true
    {
        return Err("Projector capture model identity differs from locked Bonsai 2.5 PQ2.".into());
    }
    let receipt_dir = req
        .capture_receipt_path
        .parent()
        .ok_or("Missing projector capture directory.")?;
    let expected_bonsai =
        bonsai_cpu_policy::vision_projector_artifact(receipt_dir, VisionProjector::Bonsai)?;
    let expected_zwz2 =
        bonsai_cpu_policy::vision_projector_artifact(receipt_dir, VisionProjector::Zwz2)?;
    let pair_id = &cap["projectorPairIdentity"];
    if pair_id["baseline"]["sha256"] != expected_bonsai.sha256
        || pair_id["baseline"]["bytes"] != expected_bonsai.bytes
        || pair_id["candidate"]["sha256"] != expected_zwz2.sha256
        || pair_id["candidate"]["bytes"] != expected_zwz2.bytes
        || pair_id["baseline"]["variant"] != VisionProjector::Bonsai.as_str()
        || pair_id["candidate"]["variant"] != VisionProjector::Zwz2.as_str()
        || pair_id["baseline"]["matchedExpectedSha256"] != true
        || pair_id["candidate"]["matchedExpectedSha256"] != true
    {
        return Err(
            "Projector capture pair identity differs from Bonsai baseline and ZwZ2 candidate."
                .into(),
        );
    }
    projector_replay::verify_launch(cap, family)?;
    if cap["adapterMode"] != req.expected_adapter_mode {
        return Err("Projector capture adapterMode disagrees with expectedAdapterMode.".into());
    }
    if req.expected_adapter_mode == "none" && !cap["adapterIdentity"].is_null() {
        return Err("Adapter-free projector capture cannot carry a loaded adapter.".into());
    }
    if req.expected_adapter_mode == "daisyrose" {
        let lock = bonsai_cpu_policy::DaisyRoseLoraLock::compiled()?;
        let adapter_id = &cap["adapterIdentity"];
        if adapter_id["sha256"] != lock.sha256
            || adapter_id["bytes"] != lock.bytes
            || adapter_id["matchedExpectedSha256"] != true
            || adapter_id["mode"] != "daisyrose"
        {
            return Err(
                "Projector capture DaisyRose adapter identity differs from compiled lock.".into(),
            );
        }
        if adapter_id["scale"].as_f64() != Some(1.0)
            || ["scale", "adapterScale"].iter().any(|key| {
                cap.get(*key)
                    .is_some_and(|scale| scale.as_f64() != Some(1.0))
            })
        {
            return Err("Projector capture DaisyRose adapter scale must be 1.0.".into());
        }
    }
    let text_parity_matched = cap["textParityMatched"]
        .as_bool()
        .ok_or("Projector capture missing boolean textParityMatched.")?;
    let zwz2_lock: Value = serde_json::from_str(ZWZ2_MMPROJ_LOCK).map_err(|e| e.to_string())?;
    let min_ver = zwz2_lock["minPrismVersion"].as_str().unwrap_or("0.1.55");
    let (server_sha, server_bytes, revision, prism_ver) = parse_prism_lock_server(prism_lock_json)?;
    let runtime_ok = is_prism_version_supported(&prism_ver, min_ver);
    let server_pin_scope = cap
        .get("serverPinScope")
        .and_then(Value::as_str)
        .ok_or("Missing capture-projector serverPinScope.")?;
    let (pin_scope_label, promotion_eligible) = match server_pin_scope {
        "compiled-prism-lock" => {
            if req.source_build_server_sha256.is_some() {
                return Err(
                    "sourceBuildServerSha256 only applies to source-built-trial captures.".into(),
                );
            }
            if cap["serverIdentity"]["sha256"] != server_sha
                || cap["serverIdentity"]["bytes"] != server_bytes
                || cap["serverIdentity"]["matchedExpectedSha256"] != true
                || cap["serverIdentity"]["sourceBuildTrial"] != false
                || !cap["baselineServerIdentity"].is_null()
            {
                return Err(
                    "Projector capture serverIdentity differs from compiled Prism lock.".into(),
                );
            }
            if cap["expectedPrismRevision"] != revision {
                return Err(
                    "Projector capture expectedPrismRevision differs from compiled Prism lock."
                        .into(),
                );
            }
            let cap_promo = cap["promotionEligible"]
                .as_bool()
                .ok_or("Missing boolean promotionEligible in compiled-prism-lock capture.")?;
            if cap_promo != (runtime_ok && text_parity_matched) {
                return Err(format!(
                    "Projector capture promotionEligible ({cap_promo}) disagrees with runtime support ({runtime_ok}) or text parity ({text_parity_matched})."
                ));
            }
            ("compiled-prism-lock", cap_promo)
        }
        "source-built-trial" => {
            let expected_server = req
                .source_build_server_sha256
                .as_deref()
                .filter(|sha| crate::identity::is_lower_hex(sha, 64))
                .ok_or(
                    "source-built-trial projector comparison requires a 64-hex sourceBuildServerSha256 pin.",
                )?;
            if cap["serverIdentity"]["sha256"] != expected_server
                || cap["serverIdentity"]["bytes"].as_u64().unwrap_or(0) == 0
            {
                return Err(
                    "Projector capture source-built server identity differs from sourceBuildServerSha256."
                        .into(),
                );
            }
            if cap.get("promotionEligible").is_some_and(|v| v != false) {
                return Err(
                    "source-built-trial projector capture cannot claim promotionEligible: true."
                        .into(),
                );
            }
            ("source-built-trial", false)
        }
        _ => return Err("Unsupported capture-projector serverPinScope.".into()),
    };
    Ok((
        family,
        pin_scope_label,
        promotion_eligible,
        text_parity_matched,
    ))
}

struct HeldoutPairMetrics {
    b_scores: Vec<f64>,
    z_scores: Vec<f64>,
    z_min: f64,
    b_lost: u64,
    z_lost: u64,
    scored_sha256: String,
    qualification_sha256s: [String; 2],
    scoring_contexts: [String; 2],
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct PinnedFileSpec {
    path: PathBuf,
    sha256: String,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
enum ProjectorReviewOrientation {
    PacketOrder,
    ReversedPacketOrder,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
enum ProjectorModality {
    ImageAndText,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ProjectorImageContext {
    modality: ProjectorModality,
    configuration_sha256: String,
    policy_sha256: String,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
enum ProjectorGrounding {
    Grounded,
    Partial,
    Ungrounded,
    Abstain,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ProjectorJudgment {
    response_sha256: String,
    decision: ProjectorGrounding,
    passage: String,
    observation: String,
}

impl ProjectorJudgment {
    fn verify(&self, answer: &str) -> crate::Result<()> {
        if self.response_sha256 != crate::identity::sha256(answer.as_bytes())
            || self.passage.trim().is_empty()
            || self.passage.len() > 4096
            || !crate::zwz2::final_answer(answer).contains(&self.passage)
            || self.observation.trim().is_empty()
            || self.observation.len() > 4096
        {
            return Err(
                "ZwZ2 review requires the exact answer, a quoted passage and a supporting observation."
                    .into(),
            );
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ProjectorImagePair {
    #[serde(deserialize_with = "deserialize_present_option")]
    image_sha256: Option<String>,
    arm_a: ProjectorJudgment,
    arm_b: ProjectorJudgment,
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
                    return Err(de::Error::custom("duplicate ZwZ2 prompt ID"));
                }
            }
            Ok(values)
        }
    }
    deserializer.deserialize_map(Visitor(std::marker::PhantomData))
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ProjectorImageReview {
    schema_version: u32,
    review_method: String,
    reviewer_id: String,
    model_id: String,
    model_version: String,
    orientation: ProjectorReviewOrientation,
    independent_context_sha256: String,
    packet_sha256: String,
    delivered_context_sha256: String,
    qualification_sha256: String,
    context: ProjectorImageContext,
    #[serde(deserialize_with = "unique_map")]
    items: BTreeMap<String, ProjectorImagePair>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ProjectorQualification {
    schema_version: u32,
    reviewer_id: String,
    model_id: String,
    model_version: String,
    independent_context_sha256: String,
    counterbalanced_context_sha256: String,
    context: ProjectorImageContext,
    orientation: ProjectorReviewOrientation,
    items: BTreeMap<String, ProjectorImagePair>,
    counterbalanced_items: BTreeMap<String, ProjectorImagePair>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ProjectorAnchor {
    id: String,
    image_present: bool,
    answers: [String; 2],
}

#[derive(Deserialize)]
struct ProjectorAnchorSet {
    items: Vec<ProjectorAnchor>,
}

impl ProjectorQualification {
    fn verify_controls(
        &self,
        policy_sha: &str,
        control_png_sha: &str,
        anchors: &ProjectorAnchorSet,
    ) -> crate::Result<()> {
        if self.schema_version != 1
            || self.context.modality != ProjectorModality::ImageAndText
            || self.context.policy_sha256 != policy_sha
            || !crate::identity::is_lower_hex(&self.context.configuration_sha256, 64)
            || !crate::identity::is_lower_hex(&self.independent_context_sha256, 64)
            || !crate::identity::is_lower_hex(&self.counterbalanced_context_sha256, 64)
            || self.independent_context_sha256 == self.counterbalanced_context_sha256
        {
            return Err(
                "Invalid U5 policy, configuration or calibration context identities.".into(),
            );
        }
        if self.items.len() != anchors.items.len()
            || self.counterbalanced_items.len() != anchors.items.len()
        {
            return Err("U5 requires both decisions on every frozen image control.".into());
        }
        for anchor in &anchors.items {
            use ProjectorGrounding::{Abstain, Grounded, Partial, Ungrounded};
            let expected = match anchor.id.as_str() {
                "control-01" => [Grounded, Ungrounded],
                "control-02" => [Partial, Ungrounded],
                "control-03" => [Abstain, Abstain],
                _ => return Err("Unknown U5 image control.".into()),
            };
            let reversed = self.orientation == ProjectorReviewOrientation::ReversedPacketOrder;
            for (items, reverse) in [
                (&self.items, reversed),
                (&self.counterbalanced_items, !reversed),
            ] {
                let pair = items.get(&anchor.id).ok_or("U5 image control omitted.")?;
                if pair.image_sha256.as_deref() != anchor.image_present.then_some(control_png_sha) {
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

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ProjectorGroundingLosses {
    bonsai: u64,
    zwz2: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ProjectorPairScoredEvidence {
    schema_version: u32,
    operation: String,
    capture_receipt_sha256: String,
    contract_sha256: String,
    evidence_sha256: String,
    blind_key_sha256: String,
    packet_sha256: String,
    policy_sha256: String,
    adapter_mode: String,
    multimodal_prompts: Vec<MultimodalPromptPair>,
    answers: BTreeMap<String, [String; 2]>,
    primary_review_sha256: String,
    secondary_review_sha256: String,
    primary_review: ProjectorImageReview,
    secondary_review: ProjectorImageReview,
    qualifications: [ProjectorQualification; 2],
    delivered_context_sha256s: [String; 2],
    qualification_sha256s: [String; 2],
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ProjectorApplyReviewReceipt {
    schema_version: u32,
    operation: String,
    status: String,
    capture_receipt_sha256: String,
    evidence_sha256: String,
    contract_sha256: String,
    updated_evidence_sha256: String,
    policy_sha256: String,
    qualification_sha256s: [String; 2],
    scoring_contexts: [String; 2],
    visual_median_margin: f64,
    grounding_losses: ProjectorGroundingLosses,
    min_candidate_score: f64,
    fact_results: Value,
}

struct ProjectorScoringSummary {
    per_pair_scores: Vec<((f64, bool), (f64, bool))>,
    b_scores: Vec<f64>,
    z_scores: Vec<f64>,
    visual_median_margin: f64,
    b_lost: u64,
    z_lost: u64,
    z_min: f64,
}

fn validate_new_external_output(path: &Path) -> crate::Result<()> {
    bonsai_artifacts::validate_external_path(path).map_err(|e| e.to_string())?;
    if std::fs::exists(path).map_err(|e| e.to_string())? {
        return Err(format!(
            "Output path '{}' must name a new external file that does not already exist.",
            path.display()
        ));
    }
    if path.parent().is_none_or(|parent| !parent.is_dir()) {
        return Err(format!(
            "Output parent directory for '{}' must already exist.",
            path.display()
        ));
    }
    Ok(())
}

fn read_verified_bytes(
    path: &Path,
    expected_sha256: &str,
    label: &str,
    limit: u64,
) -> crate::Result<Vec<u8>> {
    bonsai_artifacts::validate_external_path(path).map_err(|e| e.to_string())?;
    let bytes = crate::bounded_input::read_regular_file(
        path,
        limit,
        &format!("{label} exceeds its byte limit."),
    )?;
    verify_dr_g2_digest(label, &crate::identity::sha256(&bytes), expected_sha256)?;
    Ok(bytes)
}

fn read_verified_typed<T: serde::de::DeserializeOwned>(
    path: &Path,
    expected_sha256: &str,
    label: &str,
    limit: u64,
) -> crate::Result<T> {
    let bytes = read_verified_bytes(path, expected_sha256, label, limit)?;
    strict_dr_g2_json(&bytes)
}

fn generate_random_hex_salt() -> crate::Result<String> {
    let mut hasher = crate::identity::Hasher::new()?;
    hasher.update(b"zwz2-projector-blind-salt-v1\0")?;
    hasher.update(crate::startup_process::unique().as_bytes())?;
    for idx in 0_u64..8 {
        let mixed = RandomState::new().hash_one(idx);
        hasher.update(&mixed.to_le_bytes())?;
    }
    hasher.finalize_hex()
}

fn validate_projector_capture_for_review(cap: &Value) -> crate::Result<&str> {
    if cap["operation"] != "capture-projector"
        || cap["completed"] != true
        || cap["textParityMatched"] != true
        || cap.get("status").is_some_and(|s| s != "capture-completed")
        || cap
            .get("textParityControl")
            .and_then(|v| v.get("matched"))
            .and_then(Value::as_bool)
            == Some(false)
    {
        return Err(
            "Projector capture receipt must be a completed capture-projector run with textParityMatched: true."
                .into(),
        );
    }
    let adapter_mode = cap["adapterMode"]
        .as_str()
        .ok_or("Missing capture-projector adapterMode.")?;
    if !matches!(adapter_mode, "none" | "daisyrose") {
        return Err(format!(
            "Unsupported capture-projector adapterMode '{adapter_mode}'."
        ));
    }
    Ok(adapter_mode)
}

fn validate_raw_projector_evidence(
    evidence: &DrG2Evidence,
) -> crate::Result<Vec<crate::zwz2::Case>> {
    validate_evidence_header(evidence)?;
    validate_distinct_evidence_prompts(evidence)?;
    if evidence.schema_version != 1
        || evidence.agent_review.is_some()
        || !evidence.vision_primary
        || !evidence.include_multimodal_checks
        || evidence.base_model != Some(BaseModelProfile::Bonsai25Pq2)
        || evidence.orca_adapter_sha256.is_some()
        || evidence.selected_scale.to_bits() != 1.0_f64.to_bits()
        || evidence.scale_grid.as_slice() != [0.0, 1.0]
        || !evidence.thinking_on_prompts.is_empty()
        || !evidence.thinking_off_prompts.is_empty()
        || !evidence.zero_scale_controls.is_empty()
    {
        return Err(
            "Projector review requires raw schema-1 Bonsai 2.5 PQ2 vision-primary capture evidence."
                .into(),
        );
    }
    let heldout_cases = crate::zwz2::cases("heldout")?;
    if evidence.multimodal_prompts.len() != heldout_cases.len() {
        return Err(
            "Projector review requires the entire frozen held-out image inventory exactly once."
                .into(),
        );
    }
    let mut seen_ids = BTreeSet::new();
    for pair in &evidence.multimodal_prompts {
        if !seen_ids.insert(pair.prompt_id.as_str()) {
            return Err(format!(
                "Duplicate held-out prompt '{}' in projector evidence.",
                pair.prompt_id
            ));
        }
        let case = crate::zwz2::case(
            "heldout",
            &pair.prompt_id,
            &pair.prompt_sha256,
            &pair.image_sha256,
        )?;
        if pair.category.as_deref() != Some(case.category.as_str())
            || !pair.baseline.scale.is_finite()
            || pair.baseline.scale.to_bits() != 0.0_f64.to_bits()
            || !pair.candidate.scale.is_finite()
            || pair.candidate.scale.to_bits() != 1.0_f64.to_bits()
            || !crate::identity::is_lower_hex(&pair.baseline.response_sha256, 64)
            || !crate::identity::is_lower_hex(&pair.candidate.response_sha256, 64)
            || !matches!(
                pair.answer_completion,
                Some(ScoredAnswerCompletion {
                    baseline: ScoredAnswerStatus::Complete,
                    candidate: ScoredAnswerStatus::Complete,
                })
            )
        {
            return Err(format!(
                "Projector evidence case '{}' has invalid category, scale, digest, or completion status.",
                pair.prompt_id
            ));
        }
    }
    if seen_ids.len() != heldout_cases.len() {
        return Err(
            "Projector review requires the entire frozen held-out image inventory exactly once."
                .into(),
        );
    }
    Ok(heldout_cases)
}

fn render_projector_reviewer_contexts(
    answers: &BTreeMap<String, [String; 2]>,
    packet_sha: &str,
    policy_sha: &str,
) -> crate::Result<[Vec<u8>; 2]> {
    let images = crate::zwz2::cases("heldout")?;
    if answers.len() != images.len() {
        return Err("Projector reviewer context requires all frozen held-out image cases.".into());
    }
    let render = |orientation: ProjectorReviewOrientation| -> crate::Result<Vec<u8>> {
        let mut cases = Vec::with_capacity(images.len());
        for case in &images {
            let png = case.png();
            if crate::identity::sha256(png) != case.image_sha256 {
                return Err("ZwZ2 delivered PNG differs from the frozen image pin.".into());
            }
            let [first, second] = answers
                .get(&case.prompt_id)
                .ok_or("Missing ordered ZwZ2 review answers.")?;
            let (a, b) = match orientation {
                ProjectorReviewOrientation::PacketOrder => (first, second),
                ProjectorReviewOrientation::ReversedPacketOrder => (second, first),
            };
            cases.push(json!({
                "promptId": case.prompt_id,
                "category": case.category,
                "promptSha256": case.prompt_sha256(),
                "imageSha256": case.image_sha256,
                "content": [
                    { "type": "text", "text": case.prompt_text },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": format!("data:image/png;base64,{}", STANDARD.encode(png))
                        }
                    }
                ],
                "expectedAnswer": case.expected_answer,
                "groundingRubric": case.rubric,
                "answers": {
                    "armA": {
                        "text": a,
                        "responseSha256": crate::identity::sha256(a.as_bytes()),
                    },
                    "armB": {
                        "text": b,
                        "responseSha256": crate::identity::sha256(b.as_bytes()),
                    },
                },
            }));
        }
        let context = json!({
            "schemaVersion": 1,
            "reviewMethod": U5_VISION_METHOD,
            "modality": "image-and-text",
            "orientation": orientation,
            "packetSha256": packet_sha,
            "policySha256": policy_sha,
            "groundingInstructions": GROUNDING_INSTRUCTIONS.replace("\r\n", "\n"),
            "cases": cases,
        });
        let bytes = crate::bounded_input::pretty_json_bytes(&context)?;
        if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_DR_G2_RESPONSES_BYTES {
            return Err("ZwZ2 reviewer context exceeds 64 MiB.".into());
        }
        Ok(bytes)
    };
    Ok([
        render(ProjectorReviewOrientation::PacketOrder)?,
        render(ProjectorReviewOrientation::ReversedPacketOrder)?,
    ])
}

fn verify_projector_packet_and_key(
    packet: &BlindReviewPacket,
    key: &BlindKeyFile,
    evidence: &DrG2Evidence,
) -> crate::Result<BTreeMap<String, [String; 2]>> {
    let count = evidence.multimodal_prompts.len();
    if packet.schema_version != 1
        || packet.operation != "prepare-projector-review"
        || packet.contract_sha256 != evidence.contract_sha256
        || packet.items.len() != count
        || key.schema_version != 1
        || key.contract_sha256 != evidence.contract_sha256
        || key.entries.len() != count
        || !key
            .blind_salt
            .as_deref()
            .is_some_and(|salt| crate::identity::is_lower_hex(salt, 64))
    {
        return Err(
            "Projector review requires an unscored prepare-projector-review packet and private-salted blind key."
                .into(),
        );
    }
    let expected_integrity = blind_key_integrity_sha256(
        key.schema_version,
        &key.contract_sha256,
        key.blind_salt.as_deref(),
        &key.entries,
    )?;
    if key.integrity_sha256 != expected_integrity {
        return Err("Projector blind key integritySha256 verification failed.".into());
    }
    let mut packet_items = BTreeMap::new();
    for item in &packet.items {
        let BlindReviewItem::Multimodal(mm) = item else {
            return Err("Projector blind packet must contain only multimodal items.".into());
        };
        if packet_items.insert(mm.prompt_id.as_str(), mm).is_some() {
            return Err("Duplicate promptId in projector blind packet.".into());
        }
    }
    let mut key_entries = BTreeMap::new();
    for entry in &key.entries {
        if key_entries
            .insert(entry.prompt_id.as_str(), entry)
            .is_some()
        {
            return Err("Duplicate promptId in projector blind key.".into());
        }
    }
    let mut answers = BTreeMap::new();
    for pair in &evidence.multimodal_prompts {
        let id = &pair.prompt_id;
        let item = packet_items
            .get(id.as_str())
            .copied()
            .ok_or_else(|| format!("Projector blind packet omitted '{id}'."))?;
        let entry = key_entries
            .get(id.as_str())
            .copied()
            .ok_or_else(|| format!("Projector blind key omitted '{id}'."))?;
        let a_sha = crate::identity::sha256(item.arm_a.as_bytes());
        let b_sha = crate::identity::sha256(item.arm_b.as_bytes());
        let expected_swap = blind_swap_arm_a_is_candidate(
            &evidence.contract_sha256,
            id,
            key.blind_salt.as_deref(),
        )?;
        let (base_sha, cand_sha, expected_a_role, expected_b_role) = if expected_swap {
            (&b_sha, &a_sha, "candidate", "baseline")
        } else {
            (&a_sha, &b_sha, "baseline", "candidate")
        };
        if !item.reviewer_id.is_empty()
            || item.arm_a_score.is_some()
            || item.arm_b_score.is_some()
            || item.arm_a_visual_grounding_preserved.is_some()
            || item.arm_b_visual_grounding_preserved.is_some()
            || Some(&item.category) != pair.category.as_ref()
            || item.image_sha256.as_ref() != Some(&pair.image_sha256)
            || !item
                .prompt_text
                .as_ref()
                .is_some_and(|text| crate::identity::sha256(text.as_bytes()) == pair.prompt_sha256)
            || entry.kind != "multimodal"
            || entry.arm_a_role != expected_a_role
            || entry.arm_b_role != expected_b_role
            || entry.image_sha256 != item.image_sha256
            || entry.prompt_text_sha256.as_ref() != Some(&pair.prompt_sha256)
            || base_sha != &pair.baseline.response_sha256
            || cand_sha != &pair.candidate.response_sha256
            || entry.baseline_response_sha256 != pair.baseline.response_sha256
            || entry.candidate_response_sha256 != pair.candidate.response_sha256
            || entry.arm_a_text_sha256 != a_sha
            || entry.arm_b_text_sha256 != b_sha
        {
            return Err(format!(
                "Projector blind packet or key disagrees with captured case '{id}'."
            ));
        }
        answers.insert(id.clone(), [item.arm_a.clone(), item.arm_b.clone()]);
    }
    Ok(answers)
}

fn verify_projector_qualifications(
    qualifications: &[ProjectorQualification; 2],
    qualification_sha256s: &[String; 2],
    policy_sha: &str,
) -> crate::Result<BTreeSet<String>> {
    let anchors: ProjectorAnchorSet =
        serde_json::from_str(GROUNDING_ANCHORS).map_err(|e| e.to_string())?;
    let control_png_sha = crate::identity::sha256(CONTROL_PNG);
    let mut reviewers = BTreeSet::new();
    let mut contexts = BTreeSet::new();
    for ((qual, pin), expected_order) in qualifications.iter().zip(qualification_sha256s).zip([
        ProjectorReviewOrientation::PacketOrder,
        ProjectorReviewOrientation::ReversedPacketOrder,
    ]) {
        if !crate::identity::is_lower_hex(pin, 64) {
            return Err("Invalid U5 qualification SHA-256.".into());
        }
        for (value, label) in [
            (&qual.reviewer_id, "reviewerId"),
            (&qual.model_id, "modelId"),
            (&qual.model_version, "modelVersion"),
        ] {
            validate_nonempty_id(value, label)?;
        }
        if qual.orientation != expected_order
            || !reviewers.insert(qual.reviewer_id.clone())
            || !contexts.insert(qual.independent_context_sha256.clone())
            || !contexts.insert(qual.counterbalanced_context_sha256.clone())
        {
            return Err(
                "U5 requires two distinct graders in opposite orders and four independent qualification contexts."
                    .into(),
            );
        }
        qual.verify_controls(policy_sha, &control_png_sha, &anchors)?;
    }
    Ok(contexts)
}

fn score_projector_arm(
    case: &crate::zwz2::Case,
    answer: &str,
    one: &ProjectorJudgment,
    two: &ProjectorJudgment,
) -> crate::Result<(f64, bool)> {
    one.verify(answer)?;
    two.verify(answer)?;
    if one.decision != two.decision || one.decision == ProjectorGrounding::Abstain {
        return Err(format!(
            "ZwZ2 grounding is unresolved for {}.",
            case.prompt_id
        ));
    }
    let grounding = match one.decision {
        ProjectorGrounding::Grounded => 1.0,
        ProjectorGrounding::Partial => 0.5,
        ProjectorGrounding::Ungrounded => 0.0,
        ProjectorGrounding::Abstain => return Err("Unresolved image grounding.".into()),
    };
    let matched = case.matched_facts(answer).unwrap_or(0);
    let numerator = usize_to_f64(matched);
    let denominator = usize_to_f64(case.expected_answer.len());
    Ok((
        3.0 * numerator / denominator + grounding,
        one.decision == ProjectorGrounding::Grounded,
    ))
}

#[expect(
    clippy::too_many_arguments,
    reason = "Fail-closed replay verification keeps review headers, qualifications, delivered contexts, and answers explicit."
)]
fn verify_and_score_projector_reviews(
    pairs: &[MultimodalPromptPair],
    answers: &BTreeMap<String, [String; 2]>,
    primary: &ProjectorImageReview,
    secondary: &ProjectorImageReview,
    primary_sha256: &str,
    secondary_sha256: &str,
    qualifications: &[ProjectorQualification; 2],
    qualification_sha256s: &[String; 2],
    delivered_context_sha256s: &[String; 2],
    packet_sha256: &str,
    policy_sha: &str,
) -> crate::Result<(ProjectorScoringSummary, Value)> {
    if !crate::identity::is_lower_hex(primary_sha256, 64)
        || !crate::identity::is_lower_hex(secondary_sha256, 64)
        || primary_sha256 == secondary_sha256
    {
        return Err("Projector reviews require two distinct valid review digests.".into());
    }
    let mut seen_contexts =
        verify_projector_qualifications(qualifications, qualification_sha256s, policy_sha)?;
    let rendered = render_projector_reviewer_contexts(answers, packet_sha256, policy_sha)?;
    if [
        crate::identity::sha256(&rendered[0]),
        crate::identity::sha256(&rendered[1]),
    ] != *delivered_context_sha256s
    {
        return Err(
            "ZwZ2 delivered reviewer context differs from the ordered packet, PNGs, or policy."
                .into(),
        );
    }
    let heldout_cases = crate::zwz2::cases("heldout")?;
    let heldout_ids: BTreeSet<String> = heldout_cases
        .iter()
        .map(|case| case.prompt_id.clone())
        .collect();
    if pairs.len() != heldout_cases.len() || answers.len() != heldout_cases.len() {
        return Err(
            "Projector review requires the entire frozen held-out image inventory exactly once."
                .into(),
        );
    }
    if primary.reviewer_id == secondary.reviewer_id {
        return Err("Projector review requires two distinct reviewer identities.".into());
    }
    for ((review, expected_order), ((qual, qual_sha), delivered_sha)) in [
        (primary, ProjectorReviewOrientation::PacketOrder),
        (secondary, ProjectorReviewOrientation::ReversedPacketOrder),
    ]
    .into_iter()
    .zip(
        qualifications
            .iter()
            .zip(qualification_sha256s)
            .zip(delivered_context_sha256s),
    ) {
        for (value, label) in [
            (&review.reviewer_id, "reviewerId"),
            (&review.model_id, "modelId"),
            (&review.model_version, "modelVersion"),
        ] {
            validate_nonempty_id(value, label)?;
        }
        if review.schema_version != 1
            || review.review_method != U5_VISION_METHOD
            || review.orientation != expected_order
            || !crate::identity::is_lower_hex(&review.independent_context_sha256, 64)
            || !seen_contexts.insert(review.independent_context_sha256.clone())
            || review.reviewer_id != qual.reviewer_id
            || review.model_id != qual.model_id
            || review.model_version != qual.model_version
            || review.context != qual.context
            || review.qualification_sha256 != *qual_sha
            || review.delivered_context_sha256 != *delivered_sha
            || review.packet_sha256 != packet_sha256
            || !review.items.keys().eq(heldout_ids.iter())
        {
            return Err(
                "Projector review identity, policy, context independence, orientation, pins, or held-out inventory is invalid."
                    .into(),
            );
        }
    }

    let mut seen_pair_ids = BTreeSet::new();
    let mut per_pair_scores = Vec::with_capacity(pairs.len());
    let mut b_scores = Vec::with_capacity(pairs.len());
    let mut z_scores = Vec::with_capacity(pairs.len());
    let mut z_min = f64::INFINITY;
    let mut b_lost = 0_u64;
    let mut z_lost = 0_u64;
    let mut fact_rows = Vec::with_capacity(pairs.len());

    for pair in pairs {
        if !seen_pair_ids.insert(pair.prompt_id.as_str()) {
            return Err(format!(
                "Duplicate held-out prompt '{}' in scored projector evidence.",
                pair.prompt_id
            ));
        }
        let case = crate::zwz2::case(
            "heldout",
            &pair.prompt_id,
            &pair.prompt_sha256,
            &pair.image_sha256,
        )?;
        if pair.category.as_deref() != Some(case.category.as_str())
            || case.expected_answer.is_empty()
            || crate::identity::sha256(case.png()) != case.image_sha256
            || pair.baseline.scale.to_bits() != 0.0_f64.to_bits()
            || pair.candidate.scale.to_bits() != 1.0_f64.to_bits()
            || !matches!(
                pair.answer_completion,
                Some(ScoredAnswerCompletion {
                    baseline: ScoredAnswerStatus::Complete,
                    candidate: ScoredAnswerStatus::Complete,
                })
            )
        {
            return Err(format!(
                "ZwZ2 visual case '{}' has inconsistent category, PNG, scale, or completion status.",
                pair.prompt_id
            ));
        }
        let [a_text, b_text] = answers
            .get(&pair.prompt_id)
            .ok_or("Missing ZwZ2 review answers.")?;
        let first = primary
            .items
            .get(&pair.prompt_id)
            .ok_or("Missing primary ZwZ2 image decision.")?;
        let second = secondary
            .items
            .get(&pair.prompt_id)
            .ok_or("Missing secondary ZwZ2 image decision.")?;
        if first.image_sha256.as_deref() != Some(case.image_sha256.as_str())
            || second.image_sha256.as_deref() != Some(case.image_sha256.as_str())
        {
            return Err("ZwZ2 decision reviewed a different normalized image.".into());
        }
        let a_res = score_projector_arm(&case, a_text, &first.arm_a, &second.arm_b)?;
        let b_res = score_projector_arm(&case, b_text, &first.arm_b, &second.arm_a)?;
        if a_text == b_text && first.arm_a.decision != first.arm_b.decision {
            return Err(
                "Identical image answers received inconsistent grounding decisions.".into(),
            );
        }
        let baseline_sha = &pair.baseline.response_sha256;
        let candidate_sha = &pair.candidate.response_sha256;
        let (base_res, cand_res) = if &first.arm_a.response_sha256 == baseline_sha
            && &first.arm_b.response_sha256 == candidate_sha
        {
            (a_res, b_res)
        } else if &first.arm_b.response_sha256 == baseline_sha
            && &first.arm_a.response_sha256 == candidate_sha
        {
            (b_res, a_res)
        } else {
            return Err("ZwZ2 image decisions disagree with captured response hashes.".into());
        };
        b_scores.push(base_res.0);
        z_scores.push(cand_res.0);
        z_min = z_min.min(cand_res.0);
        if !base_res.1 {
            b_lost += 1;
        }
        if !cand_res.1 {
            z_lost += 1;
        }
        per_pair_scores.push((base_res, cand_res));

        let fact_for = |pin: &str| -> crate::Result<Value> {
            let answer = [a_text, b_text]
                .into_iter()
                .find(|s| crate::identity::sha256(s.as_bytes()) == pin)
                .ok_or("Missing ZwZ2 fact-score response.")?;
            let missed = case.missed_facts(answer);
            Ok(json!({
                "responseSha256": pin,
                "validAnswerSchema": missed.is_some(),
                "matchedFacts": missed.as_ref().map_or(0, |fields| case.expected_answer.len() - fields.len()),
                "missedFields": missed,
            }))
        };
        fact_rows.push(json!({
            "promptId": case.prompt_id,
            "promptSha256": pair.prompt_sha256,
            "imageSha256": case.image_sha256,
            "requiredFacts": case.expected_answer.len(),
            "baseline": fact_for(baseline_sha)?,
            "candidate": fact_for(candidate_sha)?,
        }));
    }

    let b_median = median_f64(b_scores.clone())?;
    let z_median = median_f64(z_scores.clone())?;
    Ok((
        ProjectorScoringSummary {
            per_pair_scores,
            b_scores,
            z_scores,
            visual_median_margin: z_median - b_median,
            b_lost,
            z_lost,
            z_min,
        },
        json!(fact_rows),
    ))
}

/// Blinds a completed `capture-projector` pair and renders standalone PNG-embedded U5 reviewer contexts.
pub(in super::super) fn prepare_projector_review(request: Value) -> crate::Result<Value> {
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    struct Req {
        schema_version: u32,
        operation: String,
        capture_receipt_path: PathBuf,
        capture_receipt_sha256: String,
        evidence_path: PathBuf,
        responses_path: PathBuf,
        blind_key_path: PathBuf,
        packet_output_path: PathBuf,
        reviewer_context_paths: [PathBuf; 2],
        #[serde(default)]
        blind_salt: Option<String>,
    }

    let req: Req =
        serde_json::from_value(request).map_err(|e| crate::cli::bounded_json_error(&e))?;
    if req.schema_version != 1 || req.operation != "prepare-projector-review" {
        return Err("Expected schema-1 zwz2-screen prepare-projector-review request.".into());
    }
    for path in [
        &req.capture_receipt_path,
        &req.evidence_path,
        &req.responses_path,
    ] {
        bonsai_artifacts::validate_external_path(path).map_err(|e| e.to_string())?;
    }
    let output_paths = [
        &req.packet_output_path,
        &req.blind_key_path,
        &req.reviewer_context_paths[0],
        &req.reviewer_context_paths[1],
    ];
    let mut unique_outputs = BTreeSet::new();
    for out_path in output_paths {
        validate_new_external_output(out_path)?;
        if !unique_outputs.insert(out_path.as_path()) {
            return Err("prepare-projector-review output paths must be pairwise distinct.".into());
        }
        if out_path == &req.capture_receipt_path
            || out_path == &req.evidence_path
            || out_path == &req.responses_path
        {
            return Err(
                "prepare-projector-review output paths must differ from input paths.".into(),
            );
        }
    }

    let blind_salt = match req.blind_salt {
        Some(salt) => {
            if !crate::identity::is_lower_hex(&salt, 64) {
                return Err(
                    "prepare-projector-review blindSalt must be a lowercase 64-hex 32-byte digest."
                        .into(),
                );
            }
            salt
        }
        None => generate_random_hex_salt()?,
    };

    let cap = read_verified_json(
        &req.capture_receipt_path,
        &req.capture_receipt_sha256,
        "projector capture receipt",
    )?;
    let _adapter_mode = validate_projector_capture_for_review(&cap)?;

    let (evidence, evidence_sha256) = read_dr_g2_evidence_with_sha256(&req.evidence_path)?;
    let expected_evidence_sha = cap["evidenceSha256"]
        .as_str()
        .ok_or("Missing capture evidenceSha256.")?;
    verify_dr_g2_digest("capture evidence", &evidence_sha256, expected_evidence_sha)?;
    let expected_contract_sha = cap["contractSha256"]
        .as_str()
        .ok_or("Missing capture contractSha256.")?;
    if evidence.contract_sha256 != expected_contract_sha {
        return Err("Evidence contractSha256 disagrees with capture receipt.".into());
    }
    let _heldout_cases = validate_raw_projector_evidence(&evidence)?;
    projector_replay::verify_observations(&cap, &evidence.multimodal_prompts)?;

    let expected_responses_sha = cap["responsesSha256"]
        .as_str()
        .ok_or("Missing capture responsesSha256.")?;
    let mut responses: BTreeMap<String, BlindResponseEntry> = read_verified_typed(
        &req.responses_path,
        expected_responses_sha,
        "projector responses",
        MAX_DR_G2_RESPONSES_BYTES,
    )?;

    let mut items = Vec::with_capacity(evidence.multimodal_prompts.len());
    let mut entries = Vec::with_capacity(evidence.multimodal_prompts.len());
    let mut answers = BTreeMap::new();

    for pair in &evidence.multimodal_prompts {
        let case = crate::zwz2::case(
            "heldout",
            &pair.prompt_id,
            &pair.prompt_sha256,
            &pair.image_sha256,
        )?;
        let resp = responses.remove(&pair.prompt_id).ok_or_else(|| {
            format!(
                "responsesPath is missing entry for promptId '{}'.",
                pair.prompt_id
            )
        })?;
        resp.verify_text(
            &pair.prompt_id,
            &pair.prompt_sha256,
            &pair.baseline.response_sha256,
            &pair.candidate.response_sha256,
        )?;
        if resp
            .prompt_text
            .as_deref()
            .is_some_and(|text| text != case.prompt_text)
        {
            return Err(format!(
                "responsesPath promptText disagrees with frozen case '{}'.",
                pair.prompt_id
            ));
        }
        let swap = blind_swap_arm_a_is_candidate(
            &evidence.contract_sha256,
            &pair.prompt_id,
            Some(&blind_salt),
        )?;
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
        let arm_a_text_sha256 = crate::identity::sha256(arm_a.as_bytes());
        let arm_b_text_sha256 = crate::identity::sha256(arm_b.as_bytes());
        answers.insert(pair.prompt_id.clone(), [arm_a.clone(), arm_b.clone()]);
        items.push(BlindReviewItem::Multimodal(MultimodalBlindItem {
            prompt_id: pair.prompt_id.clone(),
            category: case.category,
            prompt_text: Some(case.prompt_text),
            image_sha256: Some(pair.image_sha256.clone()),
            arm_a,
            arm_b,
            reviewer_id: String::new(),
            arm_a_score: None,
            arm_b_score: None,
            arm_a_visual_grounding_preserved: None,
            arm_b_visual_grounding_preserved: None,
        }));
        entries.push(BlindKeyEntry {
            prompt_id: pair.prompt_id.clone(),
            kind: "multimodal".to_owned(),
            prompt_text_sha256: Some(pair.prompt_sha256.clone()),
            image_sha256: Some(pair.image_sha256.clone()),
            arm_a_role,
            arm_b_role,
            baseline_response_sha256: pair.baseline.response_sha256.clone(),
            candidate_response_sha256: pair.candidate.response_sha256.clone(),
            arm_a_text_sha256,
            arm_b_text_sha256,
        });
    }

    let packet = BlindReviewPacket {
        schema_version: 1,
        operation: "prepare-projector-review".to_owned(),
        contract_sha256: evidence.contract_sha256.clone(),
        items,
    };
    let integrity_sha256 =
        blind_key_integrity_sha256(1, &evidence.contract_sha256, Some(&blind_salt), &entries)?;
    let key_file = BlindKeyFile {
        schema_version: 1,
        contract_sha256: evidence.contract_sha256,
        blind_salt: Some(blind_salt),
        entries,
        integrity_sha256,
    };
    let packet_bytes = crate::bounded_input::pretty_json_bytes(&packet)?;
    let packet_sha256 = crate::identity::sha256(&packet_bytes);
    let key_bytes = crate::bounded_input::pretty_json_bytes(&key_file)?;
    let key_sha256 = crate::identity::sha256(&key_bytes);

    let policy = super::agent_reviews::vision_policy()?;
    let policy_sha = policy["policySha256"]
        .as_str()
        .ok_or("Missing visual policy digest.")?;
    let contexts = render_projector_reviewer_contexts(&answers, &packet_sha256, policy_sha)?;
    let ctx_sha0 = crate::identity::sha256(&contexts[0]);
    let ctx_sha1 = crate::identity::sha256(&contexts[1]);

    crate::bounded_input::write_new_synced(&req.packet_output_path, &packet_bytes)?;
    crate::bounded_input::write_new_synced(&req.blind_key_path, &key_bytes)?;
    crate::bounded_input::write_new_synced(&req.reviewer_context_paths[0], &contexts[0])?;
    crate::bounded_input::write_new_synced(&req.reviewer_context_paths[1], &contexts[1])?;

    Ok(json!({
        "schemaVersion": 1,
        "operation": "prepare-projector-review",
        "packetPath": req.packet_output_path,
        "packetSha256": packet_sha256,
        "blindKeyPath": req.blind_key_path,
        "blindKeySha256": key_sha256,
        "policySha256": policy_sha,
        "reviewerContexts": [
            {
                "path": req.reviewer_context_paths[0],
                "sha256": ctx_sha0,
                "orientation": ProjectorReviewOrientation::PacketOrder,
            },
            {
                "path": req.reviewer_context_paths[1],
                "sha256": ctx_sha1,
                "orientation": ProjectorReviewOrientation::ReversedPacketOrder,
            },
        ],
    }))
}

/// Validates independent U5 Alpha/Bravo reviews, unblinds and scores a projector-pair capture.
pub(in super::super) fn apply_projector_review(request: Value) -> crate::Result<Value> {
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    struct Req {
        schema_version: u32,
        operation: String,
        capture_receipt_path: PathBuf,
        capture_receipt_sha256: String,
        evidence_path: PathBuf,
        evidence_sha256: String,
        blind_key_path: PathBuf,
        blind_key_sha256: String,
        packet_path: PathBuf,
        packet_sha256: String,
        primary_review_path: PathBuf,
        primary_review_sha256: String,
        secondary_review_path: PathBuf,
        secondary_review_sha256: String,
        image_qualifications: [PinnedFileSpec; 2],
        reviewer_contexts: [PinnedFileSpec; 2],
        output_path: PathBuf,
    }

    let req: Req =
        serde_json::from_value(request).map_err(|e| crate::cli::bounded_json_error(&e))?;
    if req.schema_version != 1 || req.operation != "apply-projector-review" {
        return Err("Expected schema-1 zwz2-screen apply-projector-review request.".into());
    }
    validate_new_external_output(&req.output_path)?;

    let cap = read_verified_json(
        &req.capture_receipt_path,
        &req.capture_receipt_sha256,
        "projector capture receipt",
    )?;
    let adapter_mode = validate_projector_capture_for_review(&cap)?.to_owned();

    bonsai_artifacts::validate_external_path(&req.evidence_path).map_err(|e| e.to_string())?;
    let (mut evidence, evidence_sha256) = read_dr_g2_evidence_with_sha256(&req.evidence_path)?;
    verify_dr_g2_digest("capture evidence", &evidence_sha256, &req.evidence_sha256)?;
    let cap_evidence_sha = cap["evidenceSha256"]
        .as_str()
        .ok_or("Missing capture evidenceSha256.")?;
    verify_dr_g2_digest("capture evidence pin", &evidence_sha256, cap_evidence_sha)?;
    if cap["contractSha256"].as_str() != Some(evidence.contract_sha256.as_str()) {
        return Err("Evidence contractSha256 disagrees with capture receipt.".into());
    }
    let _heldout_cases = validate_raw_projector_evidence(&evidence)?;
    projector_replay::verify_observations(&cap, &evidence.multimodal_prompts)?;
    if adapter_mode == "daisyrose"
        && let Some(expected_adapter) = cap["adapterIdentity"]["sha256"].as_str()
        && evidence.candidate_adapter_sha256 != expected_adapter
    {
        return Err("Evidence candidateAdapterSha256 disagrees with DaisyRose capture.".into());
    }
    if adapter_mode == "none"
        && let Some(expected_cand) = cap["projectorPairIdentity"]["candidate"]["sha256"].as_str()
        && evidence.candidate_adapter_sha256 != expected_cand
    {
        return Err(
            "Evidence candidateAdapterSha256 disagrees with ZwZ2 projector capture.".into(),
        );
    }

    let key: BlindKeyFile = read_verified_typed(
        &req.blind_key_path,
        &req.blind_key_sha256,
        "projector blind key",
        MAX_DR_G2_EVIDENCE_BYTES,
    )?;
    let packet: BlindReviewPacket = read_verified_typed(
        &req.packet_path,
        &req.packet_sha256,
        "projector blind packet",
        MAX_DR_G2_RESPONSES_BYTES,
    )?;
    let answers = verify_projector_packet_and_key(&packet, &key, &evidence)?;

    let controls_res = super::agent_reviews::replay_controls(json!({
        "schemaVersion": 1,
        "operation": "review-controls",
        "imageQualifications": req.image_qualifications,
    }))?;
    if controls_res["status"] != "controls-matched" {
        return Err("U5 image qualification controls did not match.".into());
    }
    let policy_sha = controls_res["policySha256"]
        .as_str()
        .ok_or("Missing U5 policySha256 from replay-controls.")?
        .to_owned();

    let qual_0: ProjectorQualification = read_verified_typed(
        &req.image_qualifications[0].path,
        &req.image_qualifications[0].sha256,
        "primary U5 image qualification",
        MAX_DR_G2_EVIDENCE_BYTES,
    )?;
    let qual_1: ProjectorQualification = read_verified_typed(
        &req.image_qualifications[1].path,
        &req.image_qualifications[1].sha256,
        "secondary U5 image qualification",
        MAX_DR_G2_EVIDENCE_BYTES,
    )?;
    let qualifications = [qual_0, qual_1];
    let qualification_sha256s = [
        req.image_qualifications[0].sha256.clone(),
        req.image_qualifications[1].sha256.clone(),
    ];

    let rendered = render_projector_reviewer_contexts(&answers, &req.packet_sha256, &policy_sha)?;
    for (pin, expected) in req.reviewer_contexts.iter().zip(&rendered) {
        let bytes = read_verified_bytes(
            &pin.path,
            &pin.sha256,
            "ZwZ2 reviewer context",
            MAX_DR_G2_RESPONSES_BYTES,
        )?;
        if bytes != *expected {
            return Err(
                "ZwZ2 delivered reviewer context differs from its pin, PNG, rubric or ordered packet."
                    .into(),
            );
        }
    }
    let delivered_context_sha256s = [
        req.reviewer_contexts[0].sha256.clone(),
        req.reviewer_contexts[1].sha256.clone(),
    ];

    let primary: ProjectorImageReview = read_verified_typed(
        &req.primary_review_path,
        &req.primary_review_sha256,
        "primary projector review",
        MAX_DR_G2_EVIDENCE_BYTES,
    )?;
    let secondary: ProjectorImageReview = read_verified_typed(
        &req.secondary_review_path,
        &req.secondary_review_sha256,
        "secondary projector review",
        MAX_DR_G2_EVIDENCE_BYTES,
    )?;

    let (summary, fact_results) = verify_and_score_projector_reviews(
        &evidence.multimodal_prompts,
        &answers,
        &primary,
        &secondary,
        &req.primary_review_sha256,
        &req.secondary_review_sha256,
        &qualifications,
        &qualification_sha256s,
        &delivered_context_sha256s,
        &req.packet_sha256,
        &policy_sha,
    )?;

    for (pair, ((base_score, base_grounded), (cand_score, cand_grounded))) in evidence
        .multimodal_prompts
        .iter_mut()
        .zip(&summary.per_pair_scores)
    {
        for (arm, (score, grounded)) in [
            (&mut pair.baseline, (*base_score, *base_grounded)),
            (&mut pair.candidate, (*cand_score, *cand_grounded)),
        ] {
            arm.human_reviewed = false;
            arm.reviewer_id.clone_from(&primary.reviewer_id);
            arm.score = score;
            arm.visual_grounding_preserved = grounded;
        }
    }

    let scoring_contexts = [
        primary.independent_context_sha256.clone(),
        secondary.independent_context_sha256.clone(),
    ];
    let scored_evidence = ProjectorPairScoredEvidence {
        schema_version: 1,
        operation: "projector-pair-scored-evidence".to_owned(),
        capture_receipt_sha256: req.capture_receipt_sha256.clone(),
        contract_sha256: evidence.contract_sha256.clone(),
        evidence_sha256: evidence_sha256.clone(),
        blind_key_sha256: req.blind_key_sha256,
        packet_sha256: req.packet_sha256,
        policy_sha256: policy_sha.clone(),
        adapter_mode,
        multimodal_prompts: evidence.multimodal_prompts,
        answers,
        primary_review_sha256: req.primary_review_sha256,
        secondary_review_sha256: req.secondary_review_sha256,
        primary_review: primary,
        secondary_review: secondary,
        qualifications,
        delivered_context_sha256s,
        qualification_sha256s: qualification_sha256s.clone(),
    };
    let scored_bytes = crate::bounded_input::pretty_json_bytes(&scored_evidence)?;
    if u64::try_from(scored_bytes.len()).unwrap_or(u64::MAX) > MAX_DR_G2_EVIDENCE_BYTES {
        return Err("Scored projector-pair evidence exceeds 16 MiB.".into());
    }
    let updated_evidence_sha256 = crate::identity::sha256(&scored_bytes);
    crate::bounded_input::write_new_synced(&req.output_path, &scored_bytes)?;

    Ok(json!({
        "schemaVersion": 1,
        "operation": "apply-projector-review",
        "status": "projector-review-applied",
        "captureReceiptSha256": req.capture_receipt_sha256,
        "evidenceSha256": evidence_sha256,
        "contractSha256": evidence.contract_sha256,
        "updatedEvidenceSha256": updated_evidence_sha256,
        "policySha256": policy_sha,
        "qualificationSha256s": qualification_sha256s,
        "scoringContexts": scoring_contexts,
        "visualMedianMargin": summary.visual_median_margin,
        "groundingLosses": {
            "bonsai": summary.b_lost,
            "zwz2": summary.z_lost,
        },
        "minCandidateScore": summary.z_min,
        "factResults": fact_results,
    }))
}

fn verify_legacy_dr_g2_heldout_pair(
    req: &HeldoutPairRequest,
    cap: &Value,
    receipt_doc: Value,
) -> crate::Result<HeldoutPairMetrics> {
    let receipt: DrG2AppliedReviewReceipt =
        serde_json::from_value(receipt_doc).map_err(|e| crate::cli::bounded_json_error(&e))?;
    let (evidence, scored_sha256) = read_dr_g2_evidence_with_sha256(&req.scored_evidence_path)?;
    verify_dr_g2_digest(
        "projector scored evidence",
        &scored_sha256,
        &receipt.updated_evidence_sha256,
    )?;
    let agent_review = evidence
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
        || !agent_review.matches_apply_receipt(&receipt)
        || cap["evidenceSha256"] != receipt.evidence_sha256
        || cap["contractSha256"] != evidence.contract_sha256
    {
        return Err(
            "Held-out projector pair requires schema-3 independent image decisions, verified pins, private blind salt, and matching capture evidence/contract digests."
                .into(),
        );
    }
    let scoring = score_dr_g2_evidence(&evidence)?;
    if receipt.scoring != scoring || scoring["drG2Passed"] != receipt.dr_g2_passed {
        return Err(
            "Held-out projector pair scoring disagrees with frozen application receipt.".into(),
        );
    }
    let heldout_cases = crate::zwz2::cases("heldout")?;
    let expected_inv: BTreeMap<String, (String, String)> = heldout_cases
        .iter()
        .map(|c| {
            (
                c.prompt_id.clone(),
                (c.prompt_sha256(), c.image_sha256.clone()),
            )
        })
        .collect();
    let actual_inv: BTreeMap<String, (String, String)> = evidence
        .multimodal_prompts
        .iter()
        .map(|p| {
            (
                p.prompt_id.clone(),
                (p.prompt_sha256.clone(), p.image_sha256.clone()),
            )
        })
        .collect();
    if evidence.multimodal_prompts.len() != heldout_cases.len() || actual_inv != expected_inv {
        return Err(
            "Held-out projector pair must contain all three frozen held-out image IDs and digests."
                .into(),
        );
    }

    projector_replay::verify_observations(cap, &evidence.multimodal_prompts)?;
    let mut b_scores = Vec::with_capacity(evidence.multimodal_prompts.len());
    let mut z_scores = Vec::with_capacity(evidence.multimodal_prompts.len());
    let mut z_min = f64::INFINITY;
    let mut b_lost = 0_u64;
    let mut z_lost = 0_u64;
    for pair in &evidence.multimodal_prompts {
        b_scores.push(pair.baseline.score);
        z_scores.push(pair.candidate.score);
        z_min = z_min.min(pair.candidate.score);
        if !pair.baseline.visual_grounding_preserved {
            b_lost += 1;
        }
        if !pair.candidate.visual_grounding_preserved {
            z_lost += 1;
        }
    }
    Ok(HeldoutPairMetrics {
        b_scores,
        z_scores,
        z_min,
        b_lost,
        z_lost,
        scored_sha256,
        qualification_sha256s: serde_json::from_value(
            scoring["agentReview"]["imageEvidence"]["qualificationSha256s"].clone(),
        )
        .map_err(|_| "Missing replayed U5 qualifications.")?,
        scoring_contexts: agent_review.scoring_contexts().map(str::to_owned),
    })
}

fn verify_applied_projector_heldout_pair(
    req: &HeldoutPairRequest,
    cap: &Value,
    receipt_doc: Value,
) -> crate::Result<HeldoutPairMetrics> {
    let receipt: ProjectorApplyReviewReceipt =
        serde_json::from_value(receipt_doc).map_err(|e| crate::cli::bounded_json_error(&e))?;
    if receipt.schema_version != 1
        || receipt.operation != "apply-projector-review"
        || receipt.status != "projector-review-applied"
        || receipt.capture_receipt_sha256 != req.capture_receipt_sha256
        || cap["evidenceSha256"] != receipt.evidence_sha256
        || cap["contractSha256"] != receipt.contract_sha256
    {
        return Err(
            "Held-out projector pair apply receipt disagrees with capture receipt pins.".into(),
        );
    }
    let scored_bytes = read_verified_bytes(
        &req.scored_evidence_path,
        &receipt.updated_evidence_sha256,
        "projector scored evidence",
        MAX_DR_G2_EVIDENCE_BYTES,
    )?;
    let scored_sha256 = crate::identity::sha256(&scored_bytes);
    let scored: ProjectorPairScoredEvidence = strict_dr_g2_json(&scored_bytes)?;
    let live_policy = super::agent_reviews::vision_policy()?;
    let live_policy_sha = live_policy["policySha256"]
        .as_str()
        .ok_or("Missing visual policy digest.")?;
    if scored.schema_version != 1
        || scored.operation != "projector-pair-scored-evidence"
        || scored.capture_receipt_sha256 != req.capture_receipt_sha256
        || scored.evidence_sha256 != receipt.evidence_sha256
        || scored.contract_sha256 != receipt.contract_sha256
        || scored.policy_sha256 != live_policy_sha
        || receipt.policy_sha256 != live_policy_sha
        || !crate::identity::is_lower_hex(&scored.blind_key_sha256, 64)
        || scored.adapter_mode != req.expected_adapter_mode
        || scored.qualification_sha256s != receipt.qualification_sha256s
    {
        return Err(
            "Projector scored evidence pins disagree with capture, policy, adapterMode, or apply receipt."
                .into(),
        );
    }
    projector_replay::verify_observations(cap, &scored.multimodal_prompts)?;
    let (summary, fact_results) = verify_and_score_projector_reviews(
        &scored.multimodal_prompts,
        &scored.answers,
        &scored.primary_review,
        &scored.secondary_review,
        &scored.primary_review_sha256,
        &scored.secondary_review_sha256,
        &scored.qualifications,
        &scored.qualification_sha256s,
        &scored.delivered_context_sha256s,
        &scored.packet_sha256,
        &scored.policy_sha256,
    )?;
    for (pair, ((base_score, base_grounded), (cand_score, cand_grounded))) in scored
        .multimodal_prompts
        .iter()
        .zip(&summary.per_pair_scores)
    {
        for (arm, (score, grounded)) in [
            (&pair.baseline, (*base_score, *base_grounded)),
            (&pair.candidate, (*cand_score, *cand_grounded)),
        ] {
            if arm.human_reviewed
                || arm.reviewer_id != scored.primary_review.reviewer_id
                || arm.score.to_bits() != score.to_bits()
                || arm.visual_grounding_preserved != grounded
            {
                return Err(
                    "Projector scored evidence arm disagrees with replayed U5 scores.".into(),
                );
            }
        }
    }
    if receipt.scoring_contexts
        != [
            scored.primary_review.independent_context_sha256,
            scored.secondary_review.independent_context_sha256,
        ]
        || receipt.visual_median_margin.to_bits() != summary.visual_median_margin.to_bits()
        || receipt.grounding_losses
            != (ProjectorGroundingLosses {
                bonsai: summary.b_lost,
                zwz2: summary.z_lost,
            })
        || receipt.min_candidate_score.to_bits() != summary.z_min.to_bits()
        || receipt.fact_results != fact_results
    {
        return Err(
            "Held-out projector pair apply receipt metrics disagree with replayed U5 evidence."
                .into(),
        );
    }
    Ok(HeldoutPairMetrics {
        b_scores: summary.b_scores,
        z_scores: summary.z_scores,
        z_min: summary.z_min,
        b_lost: summary.b_lost,
        z_lost: summary.z_lost,
        scored_sha256,
        qualification_sha256s: receipt.qualification_sha256s,
        scoring_contexts: receipt.scoring_contexts,
    })
}

fn compare_projector_heldout_pair(request: Value, prism_lock_json: &str) -> crate::Result<Value> {
    let req: HeldoutPairRequest =
        serde_json::from_value(request).map_err(|e| crate::cli::bounded_json_error(&e))?;
    let _ = (req.schema_version, &req.operation, &req.mode);
    if !matches!(req.expected_adapter_mode.as_str(), "none" | "daisyrose") {
        return Err("Unsupported expectedAdapterMode; expected 'none' or 'daisyrose'.".into());
    }
    bonsai_artifacts::validate_external_path(&req.scored_evidence_path)
        .map_err(|e| e.to_string())?;
    let cap = read_verified_json(
        &req.capture_receipt_path,
        &req.capture_receipt_sha256,
        "projector capture receipt",
    )?;
    let (family, server_pin_scope, promotion_eligible, text_parity_matched) =
        verify_projector_pair_capture(&req, &cap, prism_lock_json)?;

    let receipt_doc = read_verified_json(
        &req.apply_receipt_path,
        &req.apply_receipt_sha256,
        "projector review application receipt",
    )?;
    let metrics = match receipt_doc.get("operation").and_then(Value::as_str) {
        Some("dr-g2-apply-reviews") => verify_legacy_dr_g2_heldout_pair(&req, &cap, receipt_doc)?,
        Some("apply-projector-review") => {
            verify_applied_projector_heldout_pair(&req, &cap, receipt_doc)?
        }
        _ => {
            return Err(
                "Unsupported projector apply receipt operation; expected 'dr-g2-apply-reviews' or 'apply-projector-review'."
                    .into(),
            );
        }
    };

    let b_median = median_f64(metrics.b_scores)?;
    let z_median = median_f64(metrics.z_scores)?;
    let visual_passed =
        z_median > b_median && metrics.z_min >= 3.0 && metrics.z_lost <= metrics.b_lost;
    let passed = visual_passed && text_parity_matched && promotion_eligible;
    Ok(json!({
        "schemaVersion": 1,
        "operation": "compare-projector",
        "mode": "heldout-pair",
        "deviceModel": family.device_model(),
        "hostIdentity": cap["hostIdentity"],
        "serverLaunchSettings": cap["serverLaunchSettings"]["baseline"],
        "helperSha256": req.helper_sha256,
        "qualificationSha256s": metrics.qualification_sha256s,
        "scoringContexts": metrics.scoring_contexts,
        "adapterMode": req.expected_adapter_mode,
        "serverPinScope": server_pin_scope,
        "promotionEligible": promotion_eligible,
        "passed": passed,
        "visualPassed": visual_passed,
        "textParityMatched": text_parity_matched,
        "visualMedianMargin": z_median - b_median,
        "groundingLosses": { "bonsai": metrics.b_lost, "zwz2": metrics.z_lost },
        "minCandidateScore": metrics.z_min,
        "captureReceiptSha256": req.capture_receipt_sha256,
        "applyReceiptSha256": req.apply_receipt_sha256,
        "scoredEvidenceSha256": metrics.scored_sha256,
    }))
}

/// Compare a composed DaisyRose + ZwZ2 adapter against DaisyRose alone, standalone vision, and plain PQ2.
pub(in super::super) fn compare_composition(request: Value) -> crate::Result<Value> {
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    struct Req {
        schema_version: u32,
        operation: String,
        composed: DrG2PromotionReview,
        daisy_rose: DrG2PromotionReview,
        standalone_vision: DrG2PromotionReview,
        composed_adapter_sha256: String,
        composed_adapter_bytes: u64,
        standalone_adapter_sha256: String,
        standalone_adapter_bytes: u64,
        #[serde(default)]
        discovery: Option<DiscoveryPin>,
    }
    let req: Req =
        serde_json::from_value(request).map_err(|e| crate::cli::bounded_json_error(&e))?;
    if req.schema_version != 1
        || req.operation != "compare-composition"
        || !crate::identity::is_lower_hex(&req.composed_adapter_sha256, 64)
        || !crate::identity::is_lower_hex(&req.standalone_adapter_sha256, 64)
        || req.composed_adapter_bytes == 0
        || req.standalone_adapter_bytes == 0
    {
        return Err(
            "Expected valid schema-1 compare-composition request with adapter pins.".into(),
        );
    }
    let lock = bonsai_cpu_policy::DaisyRoseLoraLock::compiled()?;
    let composed = verify_heldout_vision_review(
        &req.composed,
        VisionProjector::Bonsai,
        Some(&req.composed_adapter_sha256),
        Some(req.composed_adapter_bytes),
    )?;
    let daisy = verify_heldout_vision_review(
        &req.daisy_rose,
        VisionProjector::Bonsai,
        Some(&lock.sha256),
        Some(lock.bytes),
    )?;
    let standalone = verify_heldout_vision_review(
        &req.standalone_vision,
        VisionProjector::Bonsai,
        Some(&req.standalone_adapter_sha256),
        Some(req.standalone_adapter_bytes),
    )?;
    if composed.vision_settings != daisy.vision_settings
        || composed.vision_settings != standalone.vision_settings
        || composed.helper_sha256 != daisy.helper_sha256
        || composed.helper_sha256 != standalone.helper_sha256
        || image_inventory(&composed.evidence) != image_inventory(&daisy.evidence)
        || image_inventory(&composed.evidence) != image_inventory(&standalone.evidence)
    {
        return Err("Composition comparison requires matching host, settings, helper, and held-out image inventory across all three arms.".into());
    }
    require_fresh_matched_graders([&composed, &daisy])?;
    require_fresh_matched_graders([&composed, &standalone])?;
    require_fresh_matched_graders([&daisy, &standalone])?;
    super::agent_reviews::require_shared_text_decisions([&composed.evidence, &daisy.evidence])?;
    super::agent_reviews::require_shared_text_decisions([
        &composed.evidence,
        &standalone.evidence,
    ])?;

    for (profile, allowed_envelopes) in [
        (&composed, ["npu-friendly"].as_slice()),
        (&daisy, [lock.envelope.as_str()].as_slice()),
        (&standalone, ["residual-writers", "npu-friendly"].as_slice()),
    ] {
        let Some(factors) = profile.factor_profile.as_ref() else {
            return Err(
                "Composition comparison requires candidateFactorProfile on every capture.".into(),
            );
        };
        let env = factors["envelope"].as_str().unwrap_or("");
        if !allowed_envelopes.contains(&env)
            || factors["dtypes"] != json!(["F16"])
            || factors["preservesHexagonFfnChains"] != true
        {
            return Err("Composition comparison requires F16 NPU-friendly / residual-writer envelopes preserving Hexagon FFN chains.".into());
        }
    }

    if let Some(discovery) = req.discovery {
        let verified = discovery.verify()?;
        if verified["repeatableGap"] != true
            || verified["deviceModel"] != composed.vision_settings["deviceModel"]
        {
            return Err("Composition comparison discovery pin must confirm a repeatable gap on the same device family.".into());
        }
    }

    let (c_vis, c_lost) = visual_metrics(&composed.scoring)?;
    let (d_vis, d_lost) = visual_metrics(&daisy.scoring)?;
    let (s_vis, s_lost) = visual_metrics(&standalone.scoring)?;
    let pq2_vis = daisy.scoring["gates"]["multimodalGain"]["baselineMedianScore"]
        .as_f64()
        .ok_or("Missing PQ2 baselineMedianScore.")?;
    let pq2_lost = daisy.scoring["gates"]["multimodalGain"]["baselineVisualGroundingLost"]
        .as_u64()
        .ok_or("Missing PQ2 baselineVisualGroundingLost.")?;

    let (c_on, c_off) = text_metrics(&composed.scoring)?;
    let (d_on, d_off) = text_metrics(&daisy.scoring)?;

    let (passed, text_preserved, visual_preserved) = evaluate_composition_gates(
        composed.scoring["drG2Passed"] == true,
        (c_on, c_off),
        (d_on, d_off),
        (c_vis, c_lost),
        (d_vis, d_lost),
        (s_vis, s_lost),
        (pq2_vis, pq2_lost),
    );

    Ok(json!({
        "schemaVersion": 1,
        "operation": "compare-composition",
        "status": if passed { "composition-passed" } else { "composition-failed" },
        "passed": passed,
        "textPreserved": text_preserved,
        "visualPreserved": visual_preserved,
        "margins": {
            "thinkingOnOverDaisyRose": c_on - d_on,
            "thinkingOffOverDaisyRose": c_off - d_off,
            "visualOverPq2": c_vis - pq2_vis,
            "visualOverDaisyRose": c_vis - d_vis,
            "visualOverStandaloneVision": c_vis - s_vis,
        },
        "groundingLosses": {
            "composed": c_lost,
            "daisyRose": d_lost,
            "standaloneVision": s_lost,
            "plainPq2": pq2_lost,
        },
    }))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ReadinessFilePin {
    path: PathBuf,
    sha256: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ReadinessRequest {
    schema_version: u32,
    operation: String,
    track: String,
    #[serde(default)]
    u5_alpha: Option<ReadinessFilePin>,
    #[serde(default)]
    u5_bravo: Option<ReadinessFilePin>,
    #[serde(default)]
    tokenizer_receipt: Option<Value>,
    #[serde(default)]
    discovery_receipt: Option<Value>,
    #[serde(default)]
    heldout_projector_compare: Option<Value>,
    #[serde(default)]
    heldout_daisyrose_projector_compare: Option<Value>,
    #[serde(default)]
    heldout_donor_compare: Option<Value>,
    #[serde(default)]
    composition_compare: Option<Value>,
    #[serde(default)]
    donor_license_and_revision_verified: bool,
    #[serde(default)]
    dr_c1_verified: bool,
    // Accept legacy schema-1 requests, but a declaration cannot stand in for a receipt.
    #[serde(default, rename = "x1Verified")]
    _legacy_x1_verified: bool,
    #[serde(default)]
    x1_discovery_receipt: Option<Value>,
    #[serde(default)]
    zwz2_discovery_receipt: Option<Value>,
    #[serde(default)]
    x1_zwz2_discovery_receipt: Option<Value>,
}

struct ProjectorDiscovery {
    summary: Value,
    receipt: Value,
}

fn verify_discovery_pair(
    bonsai: &ProjectorDiscovery,
    zwz2: &ProjectorDiscovery,
) -> crate::Result<()> {
    if bonsai.summary["projectorVariant"] != VisionProjector::Bonsai.as_str()
        || zwz2.summary["projectorVariant"] != VisionProjector::Zwz2.as_str()
    {
        return Err("Expected a Bonsai baseline and a ZwZ2 candidate.".into());
    }
    if bonsai.receipt["hostIdentity"] != zwz2.receipt["hostIdentity"]
        || bonsai.summary["profile"] != zwz2.summary["profile"]
        || bonsai.receipt["serverLaunchSettings"] != zwz2.receipt["serverLaunchSettings"]
    {
        return Err(
            "Projector discovery comparison requires matching host and launch profile.".into(),
        );
    }
    verify_power_pair(
        &bonsai.receipt["ownerPowerBefore"],
        &zwz2.receipt["ownerPowerBefore"],
    )
}

fn verify_readiness_discovery(
    pin_value: Option<Value>,
    family: SnapdragonFamily,
    projector: VisionProjector,
) -> crate::Result<Option<ProjectorDiscovery>> {
    let Some(pin_value) = pin_value else {
        return Ok(None);
    };
    let pin: DiscoveryPin =
        serde_json::from_value(pin_value).map_err(|e| crate::cli::bounded_json_error(&e))?;
    let discovery = verified_projector_discovery(&pin)?;
    if discovery.summary["serverPinScope"] != "compiled-prism-lock" {
        return Err("Projector readiness requires discovery on the locked Prism server.".into());
    }
    if discovery.summary["deviceModel"] != family.device_model()
        || discovery.summary["projectorVariant"] != projector.as_str()
    {
        return Err(format!(
            "Expected {} projector discovery on {}.",
            projector.as_str(),
            family.device_model()
        ));
    }
    Ok(Some(discovery))
}

fn verified_projector_discovery(pin: &DiscoveryPin) -> crate::Result<ProjectorDiscovery> {
    let (summary, mut document) = pin.verify_completed_document()?;
    let receipt = document.get("discovery").unwrap_or(&document);
    for field in ["profile", "serverPinScope", "projectorVariant"] {
        if receipt.get(field).is_some_and(|v| v != &summary[field]) {
            return Err(format!("Invalid discovery {field}."));
        }
    }
    if receipt.get("serverStopError") != Some(&Value::Null) {
        return Err("Missing successful discovery server teardown.".into());
    }
    // Require known, matching power across the workload and all six arms.
    let before = &receipt["ownerPowerBefore"];
    verify_power_pair(before, &receipt["ownerPowerAfter"])?;
    if document.get("discovery").is_some() {
        verify_power_pair(before, &document["operatorPowerBefore"])?;
        verify_power_pair(before, &document["operatorPowerAfter"])?;
    }
    for case in receipt["cases"]
        .as_array()
        .ok_or("Missing discovery cases.")?
    {
        for arm in case["attempts"]
            .as_array()
            .ok_or("Missing discovery attempts.")?
        {
            verify_power_pair(before, &arm["powerBefore"])?;
            verify_power_pair(before, &arm["powerAfter"])?;
            if arm["wallMilliseconds"].as_u64().is_none_or(|ms| ms == 0) {
                return Err("Missing discovery completion time.".into());
            }
        }
    }
    let receipt = match document.get_mut("discovery") {
        Some(native) => native.take(),
        None => document,
    };
    Ok(ProjectorDiscovery { summary, receipt })
}

fn discovery_resources(discovery: &ProjectorDiscovery) -> crate::Result<Value> {
    let receipt = &discovery.receipt;
    // The verified launch admission reserves one server. Host and startup slack
    // are not part of that server's working set.
    let admission = &receipt["memoryAdmission"];
    let limit = admission["baseWorkingSetBytesPerServer"]
        .as_u64()
        .zip(admission["projectorReserveBytesPerServer"].as_u64())
        .and_then(|(base, projector)| base.checked_add(projector))
        .ok_or("Missing discovery server memory allowance.")?;
    let memory = &receipt["serverMemory"];
    let peak = memory["lifetimePeakWorkingSetBytes"]
        .as_u64()
        .filter(|peak| (1..=limit).contains(peak))
        .ok_or("Missing or out-of-budget discovery peak working set.")?;
    if memory["finalWorkingSetBytes"]
        .as_u64()
        .is_some_and(|bytes| bytes > peak)
    {
        return Err("Discovery final working set exceeds its reported peak.".into());
    }

    // Include reset and token counting in complete-request throughput. Older
    // receipts with only completion time remain replayable for screening.
    let positive_total = |key: &str| {
        discovery.summary[key]
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .filter(|n| *n > 0)
            .ok_or_else(|| format!("Missing discovery {key}."))
    };
    let request_ms = positive_total("totalRequestWallMilliseconds")?;
    let requests = positive_total("requestCount")?;
    let tokens = positive_total("totalCompletionTokens")?;
    let seconds = f64::from(request_ms) / 1000.0;
    Ok(json!({
        "receiptSha256": discovery.summary["receiptSha256"],
        "peakWorkingSetBytes": peak,
        "workingSetLimitBytes": limit,
        "requestCount": requests,
        "totalRequestWallMilliseconds": request_ms,
        "totalCompletionTokens": tokens,
        "requestsPerSecond": f64::from(requests) / seconds,
        "completionTokensPerRequestSecond": f64::from(tokens) / seconds,
    }))
}

fn resource_pair(
    baseline: Option<ProjectorDiscovery>,
    donor_pin: Option<Value>,
    family: SnapdragonFamily,
) -> crate::Result<Option<Value>> {
    let donor = verify_readiness_discovery(donor_pin, family, VisionProjector::Zwz2)?;
    let bonsai = baseline.as_ref().map(discovery_resources).transpose()?;
    let zwz2 = donor.as_ref().map(discovery_resources).transpose()?;
    let (Some(baseline), Some(donor)) = (baseline, donor) else {
        return Ok(None);
    };
    verify_discovery_pair(&baseline, &donor)?;
    Ok(Some(json!({ "bonsai": bonsai, "zwz2": zwz2 })))
}

fn evaluate_discovery_gates(
    x2_pin: Option<Value>,
    x2_donor: Option<Value>,
    x1_pin: Option<Value>,
    x1_donor: Option<Value>,
) -> (Value, Value) {
    let x2 = verify_readiness_discovery(
        x2_pin,
        SnapdragonFamily::X2EliteExtreme,
        VisionProjector::Bonsai,
    );
    let baseline_gate = match &x2 {
        Ok(Some(discovery)) => gate(
            "passed",
            format!(
                "Verified pinned X2 Bonsai discovery (repeatableGap={}).",
                discovery.summary["repeatableGap"]
            ),
        ),
        Ok(None) => gate("pending", "Missing X2 Bonsai discoveryReceipt."),
        Err(err) => gate("failed", err),
    };
    let x2 = x2.and_then(|pin| resource_pair(pin, x2_donor, SnapdragonFamily::X2EliteExtreme));
    let x1 = verify_readiness_discovery(x1_pin, SnapdragonFamily::XElite, VisionProjector::Bonsai)
        .and_then(|pin| resource_pair(pin, x1_donor, SnapdragonFamily::XElite));
    let resources = match (x1, x2) {
        (Err(err), _) => gate("failed", format!("X1: {err}")),
        (_, Err(err)) => gate("failed", format!("X2: {err}")),
        (Ok(x1), Ok(x2)) => {
            let mut result = match (&x1, &x2) {
                (None, _) => gate(
                    "pending",
                    "X1 requires x1DiscoveryReceipt and x1Zwz2DiscoveryReceipt.",
                ),
                (_, None) => gate(
                    "pending",
                    "X2 requires discoveryReceipt and zwz2DiscoveryReceipt.",
                ),
                _ => gate(
                    "passed",
                    "Replayed paired X1 and X2 throughput and peak memory within the declared budgets.",
                ),
            };
            result["x1"] = json!(x1);
            result["x2"] = json!(x2);
            result
        }
    };
    (baseline_gate, resources)
}

fn gate(status: &str, detail: impl Into<String>) -> Value {
    json!({ "status": status, "detail": detail.into() })
}

fn parse_semver_triple(version: &str) -> Option<(u64, u64, u64)> {
    let mut parts = version.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    let patch = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((major, minor, patch))
}

fn check_u5_calibration(
    alpha: Option<&ReadinessFilePin>,
    bravo: Option<&ReadinessFilePin>,
) -> Value {
    let (Some(a), Some(b)) = (alpha, bravo) else {
        return gate(
            "pending",
            "U5 Alpha and Bravo qualification pins were not supplied.",
        );
    };
    let req = json!({
        "schemaVersion": 1,
        "operation": "review-controls",
        "imageQualifications": [
            { "path": a.path, "sha256": a.sha256 },
            { "path": b.path, "sha256": b.sha256 },
        ],
    });
    match super::agent_reviews::replay_controls(req) {
        Ok(res) if res["status"] == "controls-matched" => gate(
            "passed",
            format!(
                "Verified U5 Alpha/Bravo controls against policy {}.",
                res["policySha256"].as_str().unwrap_or("")
            ),
        ),
        Ok(res) => gate(
            "failed",
            format!("Unexpected U5 control status: {}", res["status"]),
        ),
        Err(err) => gate("failed", err),
    }
}

/// Evaluate all prerequisite gates for flipping on ZwZ2 projector or donor LoRA by default.
pub(in super::super) fn readiness(request: Value) -> crate::Result<Value> {
    readiness_with_prism_lock(request, PRISM_LOCK)
}

// A DR-G2 promotion or composition report by itself cannot isolate a projector
// change at a fixed adapter setting. Both gates require direct held-out pairs.
fn projector_pair_gate(
    payload: Option<Value>,
    adapter: &str,
    prism_lock_json: &str,
    controls: Option<[&str; 2]>,
    standalone: Option<&Value>,
) -> (Value, Option<Value>) {
    let Some(payload) = payload else {
        return (
            gate(
                "pending",
                format!("Missing held-out projector pair with adapterMode={adapter}."),
            ),
            None,
        );
    };
    if payload["mode"] != "heldout-pair" || payload["expectedAdapterMode"] != adapter {
        return (
            gate(
                "failed",
                format!("Expected heldout-pair with adapterMode={adapter}."),
            ),
            None,
        );
    }
    let pair = match compare_projector_with_lock(payload, prism_lock_json) {
        Ok(pair) => pair,
        Err(err) => return (gate("failed", err), None),
    };
    let status = if pair["deviceModel"] != SnapdragonFamily::X2EliteExtreme.device_model() {
        gate(
            "failed",
            "Held-out projector wins require Snapdragon X2 Elite Extreme.",
        )
    } else if pair["promotionEligible"] != true || pair["serverPinScope"] != "compiled-prism-lock" {
        gate(
            "blocked",
            format!(
                "Projector pair ineligible for promotion (serverPinScope={}, textParityMatched={}).",
                pair["serverPinScope"], pair["textParityMatched"]
            ),
        )
    } else if pair["passed"] != true {
        gate(
            "failed",
            format!(
                "Held-out projector pair failed (visualMedianMargin={}, textParityMatched={}).",
                pair["visualMedianMargin"], pair["textParityMatched"]
            ),
        )
    } else if controls.is_none() {
        gate(
            "pending",
            "Missing U5 qualification pins for the held-out pair.",
        )
    } else if pair["qualificationSha256s"] != json!(controls) {
        gate(
            "failed",
            "Held-out pair used different U5 qualifications from readiness.",
        )
    } else if let Some(first) = standalone
        && let Err(err) = require_matched_projector_pairs(first, &pair)
    {
        gate("failed", err)
    } else {
        gate(
            "passed",
            format!("X2 held-out U5 projector pair won with adapterMode={adapter}."),
        )
    };
    let passed = status["status"] == "passed";
    (status, passed.then_some(pair))
}

fn require_matched_projector_pairs(standalone: &Value, composed: &Value) -> crate::Result<()> {
    for key in ["hostIdentity", "serverLaunchSettings", "helperSha256"] {
        if standalone[key] != composed[key] {
            return Err(format!("Held-out X2 projector pairs disagree on {key}."));
        }
    }
    let first = standalone["scoringContexts"]
        .as_array()
        .ok_or("Missing standalone scoring contexts.")?;
    let second = composed["scoringContexts"]
        .as_array()
        .ok_or("Missing composed scoring contexts.")?;
    if first.iter().any(|ctx| second.contains(ctx)) {
        return Err(
            "Held-out projector pairs require fresh independent U5 scoring contexts.".into(),
        );
    }
    Ok(())
}

fn readiness_with_prism_lock(request: Value, prism_lock_json: &str) -> crate::Result<Value> {
    readiness_with_locks(request, prism_lock_json, ZWZ2_MMPROJ_LOCK)
}

fn readiness_with_locks(
    request: Value,
    prism_lock_json: &str,
    projector_lock_json: &str,
) -> crate::Result<Value> {
    const PROJECTOR_GATE_ORDER: [&str; 7] = [
        "apache2LicenseAndLock",
        "prismRuntimeSupport",
        "u5GraderCalibration",
        "x2DiscoveryBaseline",
        "heldoutProjectorWin",
        "daisyRoseComposition",
        "x1AndX2ResourceAcceptance",
    ];
    const DONOR_GATE_ORDER: [&str; 7] = [
        "donorLicenseAndRevision",
        "tokenizerParity",
        "u5GraderCalibration",
        "discoveryRepeatableGap",
        "schema3HeldoutComparison",
        "drC1LogitsAndRollback",
        "daisyRoseComposition",
    ];

    let req: ReadinessRequest =
        serde_json::from_value(request).map_err(|e| crate::cli::bounded_json_error(&e))?;
    if req.schema_version != 1 || req.operation != "readiness" {
        return Err("Expected schema-1 zwz2-screen readiness request.".into());
    }
    // Only the projector has a default switch. The donor LoRA has no such lock.
    let mut default_enabled_in_lock = false;
    let u5_gate = check_u5_calibration(req.u5_alpha.as_ref(), req.u5_bravo.as_ref());

    let mut gates = BTreeMap::<String, Value>::new();
    let gate_order: &[&str] = match req.track.as_str() {
        "zwz2-projector" => {
            let zwz2_lock: Value =
                serde_json::from_str(projector_lock_json).map_err(|e| e.to_string())?;
            default_enabled_in_lock = zwz2_lock["defaultEnabled"]
                .as_bool()
                .ok_or("Missing or invalid ZwZ2 projector defaultEnabled.")?;
            let license_ok = zwz2_lock["license"] == "Apache-2.0"
                && zwz2_lock["sha256"] == bonsai_cpu_policy::ZWZ2_MMPROJ_SHA256
                && zwz2_lock["bytes"] == bonsai_cpu_policy::ZWZ2_MMPROJ_BYTES;
            gates.insert(
                "apache2LicenseAndLock".into(),
                if license_ok {
                    gate(
                        "passed",
                        "Pinned Apache-2.0 mmproj-ZwZ2-Qwen3.8-27B-Q8_0.gguf lock verified.",
                    )
                } else {
                    gate(
                        "failed",
                        "ZwZ2 projector lock digest or Apache-2.0 metadata mismatch.",
                    )
                },
            );

            let prism_lock: Value =
                serde_json::from_str(prism_lock_json).map_err(|e| e.to_string())?;
            let prism_ver = prism_lock["version"].as_str().unwrap_or("");
            let min_ver = zwz2_lock["minPrismVersion"].as_str().unwrap_or("0.1.55");
            let runtime_ok = is_prism_version_supported(prism_ver, min_ver);
            gates.insert(
                "prismRuntimeSupport".into(),
                if runtime_ok {
                    gate(
                        "passed",
                        format!("Compiled Prism lock {prism_ver} >= {min_ver}."),
                    )
                } else {
                    gate(
                        "blocked",
                        format!(
                            "Compiled Prism lock is {prism_ver}; requires released >= {min_ver}."
                        ),
                    )
                },
            );

            gates.insert("u5GraderCalibration".into(), u5_gate);

            let (baseline, resources) = evaluate_discovery_gates(
                req.discovery_receipt,
                req.zwz2_discovery_receipt,
                req.x1_discovery_receipt,
                req.x1_zwz2_discovery_receipt,
            );
            gates.insert("x2DiscoveryBaseline".into(), baseline);

            let controls = req
                .u5_alpha
                .as_ref()
                .zip(req.u5_bravo.as_ref())
                .map(|(a, b)| [a.sha256.as_str(), b.sha256.as_str()]);
            let (win, standalone) = projector_pair_gate(
                req.heldout_projector_compare,
                "none",
                prism_lock_json,
                controls,
                None,
            );
            let (mut composition, _) = projector_pair_gate(
                req.heldout_daisyrose_projector_compare,
                "daisyrose",
                prism_lock_json,
                controls,
                standalone.as_ref(),
            );
            if composition["status"] == "passed"
                && let Some(payload) = req.composition_compare
            {
                composition = match compare_composition(payload) {
                    Ok(res) if res["passed"] == true => gate(
                        "passed",
                        "DaisyRose projector pair and composition comparison passed.",
                    ),
                    Ok(_) => gate("failed", "Composition comparison failed."),
                    Err(err) => gate("failed", err),
                };
            }
            gates.insert("heldoutProjectorWin".into(), win);
            gates.insert("daisyRoseComposition".into(), composition);

            gates.insert("x1AndX2ResourceAcceptance".into(), resources);
            &PROJECTOR_GATE_ORDER
        }
        "zwz2-donor-lora" => {
            gates.insert(
                "donorLicenseAndRevision".into(),
                if req.donor_license_and_revision_verified {
                    gate("passed", "Publisher license and immutable base revision verified.")
                } else {
                    gate("blocked", "Raw ZwZ2-27B-Qwen3.8 checkpoint lacks an explicit license file and immutable upstream Qwen3.8 revision.")
                },
            );
            let tok_gate = match req.tokenizer_receipt {
                None => gate("pending", "Tokenizer parity receipt not supplied."),
                Some(payload) => match replay_tokenizer(payload) {
                    Ok(res) if res["tokenizerParityPassed"] == true => {
                        gate("passed", "Tokenizer parity verified.")
                    }
                    Ok(res) => gate(
                        "blocked",
                        format!(
                            "Tokenizer parity failed (donorMatchesQwen={}, nativeMatchesDonor={}).",
                            res["donorMatchesQwen"], res["nativeMatchesDonor"]
                        ),
                    ),
                    Err(err) => gate("failed", err),
                },
            };
            gates.insert("tokenizerParity".into(), tok_gate);
            gates.insert("u5GraderCalibration".into(), u5_gate);

            let gap_gate = match req.discovery_receipt {
                None => gate("pending", "Discovery receipt not supplied."),
                Some(pin) => match serde_json::from_value::<DiscoveryPin>(pin)
                    .map_err(|e| crate::cli::bounded_json_error(&e))
                    .and_then(|p| p.verify())
                {
                    Ok(summary) if summary["repeatableGap"] == true => {
                        gate("passed", "Repeatable plain-PQ2 discovery gap confirmed.")
                    }
                    Ok(summary) => gate(
                        "failed",
                        format!(
                            "Repeatable plain-PQ2 gap not established (status={}).",
                            summary["status"]
                        ),
                    ),
                    Err(err) => gate("failed", err),
                },
            };
            gates.insert("discoveryRepeatableGap".into(), gap_gate);

            let heldout_gate = match req.heldout_donor_compare {
                None => gate(
                    "pending",
                    "Schema-3 held-out donor comparison not supplied.",
                ),
                Some(payload) => match super::zwz2_compare::run(payload) {
                    Ok(res) if res["passed"] == true => {
                        gate("passed", "Schema-3 held-out donor comparison passed.")
                    }
                    Ok(_) => gate("failed", "Schema-3 held-out donor comparison failed."),
                    Err(err) => gate("failed", err),
                },
            };
            gates.insert("schema3HeldoutComparison".into(), heldout_gate);
            gates.insert(
                "drC1LogitsAndRollback".into(),
                if req.dr_c1_verified {
                    gate("passed", "DR-C1 zero-scale logits and rollback verified.")
                } else {
                    gate(
                        "pending",
                        "DR-C1 zero-scale logits and rollback remain pending.",
                    )
                },
            );
            let comp_gate = match req.composition_compare {
                None => gate("pending", "DaisyRose composition comparison not supplied."),
                Some(payload) => match compare_composition(payload) {
                    Ok(res) if res["passed"] == true => {
                        gate("passed", "Composition comparison passed.")
                    }
                    Ok(_) => gate("failed", "Composition comparison failed."),
                    Err(err) => gate("failed", err),
                },
            };
            gates.insert("daisyRoseComposition".into(), comp_gate);
            &DONOR_GATE_ORDER
        }
        other => {
            return Err(format!(
                "Unsupported readiness track '{other}'; expected 'zwz2-projector' or 'zwz2-donor-lora'."
            ));
        }
    };

    let remaining_blockers: Vec<String> = gates
        .iter()
        .filter(|(_, v)| v["status"] != "passed")
        .map(|(k, v)| {
            format!(
                "{k} ({}): {}",
                v["status"].as_str().unwrap_or("unknown"),
                v["detail"].as_str().unwrap_or("")
            )
        })
        .collect();
    let default_may_flip = remaining_blockers.is_empty();
    let lock_consistent = !default_enabled_in_lock || default_may_flip;
    let default_flip_checklist: Vec<Value> = gate_order
        .iter()
        .filter_map(|name| {
            gates.get(*name).map(|entry| {
                json!({
                    "gate": name,
                    "status": entry["status"],
                    "passed": entry["status"] == "passed",
                    "detail": entry["detail"],
                })
            })
        })
        .collect();
    let policy_sha = super::agent_reviews::vision_policy()?["policySha256"]
        .as_str()
        .unwrap_or("")
        .to_owned();

    Ok(json!({
        "schemaVersion": 1,
        "operation": "readiness",
        "track": req.track,
        "defaultEnabledInLock": default_enabled_in_lock,
        "defaultMayFlip": default_may_flip,
        "lockConsistent": lock_consistent,
        "u5PolicySha256": policy_sha,
        "gates": gates,
        "remainingBlockers": remaining_blockers,
        "defaultFlipChecklist": default_flip_checklist,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lora_diff_audit::readiness::{agent_reviews, zwz2_discovery};
    use std::fs;

    fn temp_dir(name: &str) -> crate::Result<PathBuf> {
        let dir = std::env::temp_dir().join(format!(
            "Bonsai-Zwz2Gates-{name}-{}",
            crate::startup_process::unique()
        ));
        fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        Ok(dir)
    }

    fn write_pinned(dir: &Path, name: &str, value: &Value) -> crate::Result<(PathBuf, String)> {
        let path = dir.join(name);
        let bytes = serde_json::to_vec_pretty(value).map_err(|e| e.to_string())?;
        fs::write(&path, &bytes).map_err(|e| e.to_string())?;
        Ok((path, crate::identity::sha256(&bytes)))
    }

    #[test]
    fn replay_tokenizer_verifies_reference_and_pq2_receipts_and_rejects_tamper() -> crate::Result<()>
    {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(2)
            .ok_or("Missing repo root.")?;
        let ref_path = root.join("docs/evidence/zwz2-tokenizer-reference.json");
        let dir = temp_dir("tokenizer")?;
        let ref_bytes = fs::read(&ref_path).map_err(|e| e.to_string())?;
        let ref_doc: Value = serde_json::from_slice(&ref_bytes).map_err(|e| e.to_string())?;
        let (staged_ref, staged_sha) = write_pinned(&dir, "ref.json", &ref_doc)?;
        let ref_res = replay_tokenizer(json!({
            "schemaVersion": 1,
            "operation": "replay-tokenizer",
            "mode": "reference",
            "receiptPath": staged_ref,
            "receiptSha256": staged_sha,
            "helperSha256": ref_doc["helperSha256"],
        }))?;
        assert_eq!(ref_res["donorMatchesQwen"], false);
        assert_eq!(ref_res["tokenizerParityPassed"], false);

        // Synthetic PQ2 receipt matching Qwen (and therefore mismatching Donor on combining-marks).
        let pq2 = Bonsai25Variant::Pq2;
        let pq2_doc = json!({
            "schemaVersion": 1,
            "operation": "zwz2-pq2-tokenizer",
            "modelSha256": pq2.sha256(),
            "modelBytes": pq2.weight_bytes(),
            "cases": TOKENIZER_TURN_REFS.iter().map(|t| json!({
                "case": t.case,
                "imageTokenCount": t.image_tokens,
                "imageSha256": t.image_sha256,
                "pq2TokenCount": t.qwen_tokens,
                "pq2IdsSha256": t.qwen_ids_sha256,
            })).collect::<Vec<_>>(),
        });
        let (pq2_path, pq2_sha) = write_pinned(&dir, "pq2.json", &pq2_doc)?;
        let pq2_res = replay_tokenizer(json!({
            "schemaVersion": 1,
            "operation": "replay-tokenizer",
            "mode": "pq2",
            "receiptPath": pq2_path,
            "receiptSha256": pq2_sha,
        }))?;
        assert_eq!(pq2_res["nativeMatchesQwen"], true);
        assert_eq!(pq2_res["nativeMatchesDonor"], false);
        assert_eq!(pq2_res["tokenizerParityPassed"], false);

        // Mode mismatch and digest mismatch fail closed.
        assert!(
            replay_tokenizer(json!({
                "schemaVersion": 1,
                "operation": "replay-tokenizer",
                "mode": "reference",
                "receiptPath": pq2_path,
                "receiptSha256": pq2_sha,
            }))
            .is_err()
        );
        assert!(
            replay_tokenizer(json!({
                "schemaVersion": 1,
                "operation": "replay-tokenizer",
                "receiptPath": pq2_path,
                "receiptSha256": "00".repeat(32),
            }))
            .is_err()
        );
        fs::remove_dir_all(&dir).map_err(|e| e.to_string())
    }

    #[test]
    fn projector_default_does_not_promote_the_weight_donor_or_bypass_missing_evidence()
    -> crate::Result<()> {
        let mut lock: Value = serde_json::from_str(ZWZ2_MMPROJ_LOCK).map_err(|e| e.to_string())?;
        lock["defaultEnabled"] = json!(true);
        let screen = |track: &str| {
            readiness_with_locks(
                json!({"schemaVersion": 1, "operation": "readiness", "track": track}),
                PRISM_LOCK,
                &lock.to_string(),
            )
        };
        let projector = screen("zwz2-projector")?;
        assert_eq!(projector["defaultEnabledInLock"], true);
        assert_eq!(projector["defaultMayFlip"], false);
        assert_eq!(projector["lockConsistent"], false);

        let donor = screen("zwz2-donor-lora")?;
        assert_eq!(donor["defaultEnabledInLock"], false);
        assert_eq!(donor["defaultMayFlip"], false);
        assert_eq!(donor["lockConsistent"], true);
        Ok(())
    }

    #[test]
    fn readiness_blocks_default_flip_on_missing_or_failed_gates() -> crate::Result<()> {
        let request = json!({
            "schemaVersion": 1,
            "operation": "readiness",
            "track": "zwz2-projector",
        });
        let unsupported =
            readiness_with_prism_lock(request.clone(), &simulated_prism_lock("0.1.54")?)?;
        assert_eq!(
            unsupported["gates"]["prismRuntimeSupport"]["status"],
            "blocked"
        );
        assert_eq!(unsupported["defaultMayFlip"], false);

        let res = readiness(request)?;
        let enabled = bonsai_cpu_policy::default_vision_projector()? == VisionProjector::Zwz2;
        assert_eq!(res["defaultEnabledInLock"], enabled);
        assert_eq!(res["lockConsistent"], !enabled);
        assert_eq!(res["defaultMayFlip"], false);
        assert_eq!(res["gates"]["apache2LicenseAndLock"]["status"], "passed");
        assert_eq!(res["gates"]["prismRuntimeSupport"]["status"], "passed");
        assert_eq!(res["gates"]["u5GraderCalibration"]["status"], "pending");
        assert!(
            !res["remainingBlockers"]
                .as_array()
                .ok_or("Missing blockers.")?
                .is_empty()
        );

        let donor = readiness(json!({
            "schemaVersion": 1,
            "operation": "readiness",
            "track": "zwz2-donor-lora",
        }))?;
        assert_eq!(donor["defaultMayFlip"], false);
        assert_eq!(
            donor["gates"]["donorLicenseAndRevision"]["status"],
            "blocked"
        );
        assert!(
            readiness(json!({
                "schemaVersion": 1,
                "operation": "readiness",
                "track": "unknown",
            }))
            .is_err()
        );

        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(2)
            .ok_or("Missing repo root.")?;
        let dir = temp_dir("u5-controls")?;
        let mut pins = Vec::new();
        for name in ["zwz2-u5-alpha.json", "zwz2-u5-bravo.json"] {
            let bytes =
                fs::read(root.join("docs/evidence").join(name)).map_err(|e| e.to_string())?;
            let dest = dir.join(name);
            fs::write(&dest, &bytes).map_err(|e| e.to_string())?;
            pins.push(json!({ "path": dest, "sha256": crate::identity::sha256(&bytes) }));
        }
        let with_u5 = readiness(json!({
            "schemaVersion": 1,
            "operation": "readiness",
            "track": "zwz2-projector",
            "u5Alpha": pins[0],
            "u5Bravo": pins[1],
        }))?;
        assert_eq!(with_u5["gates"]["u5GraderCalibration"]["status"], "passed");
        assert_eq!(with_u5["defaultMayFlip"], false);
        assert_eq!(with_u5["lockConsistent"], !enabled);
        assert_eq!(
            with_u5["defaultFlipChecklist"].as_array().map(Vec::len),
            Some(7)
        );
        fs::remove_dir_all(&dir).map_err(|e| e.to_string())
    }

    const TEST_SHORT_RUBRIC: &str = include_str!("short_rubric.json");
    const TEST_ANCHORS: &str =
        include_str!("../../../../../docs/fixtures/zwz2/grounding-anchors.json");
    const TEST_CONTROL_PNG: &[u8] = include_bytes!("../../../../../src/chat-ui/assets/bonsai.png");
    const TEST_ZERO_ID: &str = "pq2-short-zero";
    const TEST_ZERO_PROMPT_SHA: &str =
        "c8bbbb809cfaf0f7722d54a72e106c8fc74f8b3c95b459151063a734ee66987f";

    fn simulated_prism_lock(version: &str) -> crate::Result<String> {
        let mut lock: Value = serde_json::from_str(PRISM_LOCK).map_err(|e| e.to_string())?;
        lock["version"] = json!(version);
        lock["release"] = json!(format!("v{version}"));
        serde_json::to_string(&lock).map_err(|e| e.to_string())
    }

    struct HeldoutPairFixture {
        request: Value,
        scored_path: PathBuf,
    }

    #[derive(Clone, Copy)]
    struct PairImageCase {
        baseline_correct: bool,
        baseline_decision: &'static str,
        candidate_correct: bool,
        candidate_decision: &'static str,
    }

    struct PairFixtureSpec<'a> {
        subdir: &'a str,
        adapter_mode: &'a str,
        server_pin_scope: &'a str,
        prism_lock_json: &'a str,
        promotion_eligible_in_cap: bool,
        text_parity_matched: bool,
        image_cases: [PairImageCase; 3],
    }

    fn add_captured_requests(cap: &mut Value, responses: &Value) -> crate::Result<()> {
        use crate::lora_diff_audit::dr_g2_capture::{
            DiscoveryProfile, VisionMemoryStage,
            projector_capture::{
                HELDOUT_IMAGE_MAX_TOKENS, TEXT_PARITY_MAX_TOKENS, TEXT_PARITY_PROMPT_ID,
                TEXT_PARITY_PROMPT_TEXT, projector_memory_admission,
            },
        };
        let power = cap["ownerPowerBefore"].clone();
        let response = |text: &str| {
            json!({
                "answer": text,
                "responseSha256": crate::identity::sha256(text.as_bytes()),
                "answerStatus": "complete",
                "finishReason": "stop",
                "requestWallMilliseconds": 1_000,
                "wallMilliseconds": 900,
                "completionTokens": 20,
                "powerBefore": power,
                "powerAfter": power,
            })
        };
        let matched = cap["textParityMatched"] == true;
        cap["textParityControl"] = json!({
            "promptId": TEXT_PARITY_PROMPT_ID,
            "promptSha256": crate::identity::sha256(TEXT_PARITY_PROMPT_TEXT.as_bytes()),
            "maxCompletionTokens": TEXT_PARITY_MAX_TOKENS, "enableThinking": false,
            "temperature": 0.0, "seed": 42, "matched": matched,
            "baseline": response("READY"),
            "candidate": response(if matched { "READY" } else { "DIFFERENT" }),
        });
        let mut rows = Vec::new();
        for case in crate::zwz2::cases("heldout")? {
            let answers = &responses[&case.prompt_id];
            rows.push(json!({
                "promptId": case.prompt_id,
                "promptSha256": case.prompt_sha256(),
                "imageSha256": case.image_sha256,
                "maxCompletionTokens": HELDOUT_IMAGE_MAX_TOKENS,
                "baseline": response(answers["baselineText"].as_str().ok_or("Missing baseline answer.")?),
                "candidate": response(answers["candidateText"].as_str().ok_or("Missing candidate answer.")?),
            }));
        }
        cap["heldoutDiagnosticFacts"] = json!(rows);
        cap["timeBudgetSeconds"] = json!(300);
        cap["estimatedTotalSeconds"] = json!(220);
        cap["ownerElapsedMilliseconds"] = json!(15_000);
        cap["deviceModel"] = json!(SnapdragonFamily::X2EliteExtreme.device_model());
        cap["profile"] = json!("single-image");
        let settings = DiscoveryProfile::SingleImage.launch_settings()?;
        let memory = |stage| {
            projector_memory_admission(
                DiscoveryProfile::SingleImage,
                cap["adapterIdentity"]["bytes"].as_u64(),
                25_000_000_000,
                stage,
            )
        };
        let before_spawn = memory(VisionMemoryStage::BeforeSpawn)?;
        cap["visionMemoryAdmission"] = json!({
            "beforeIntake": memory(VisionMemoryStage::Selection)?,
            "baselineBeforeSpawn": before_spawn,
            "candidateBeforeSpawn": before_spawn,
        });
        cap["serverLaunchSettings"] = json!({"baseline": settings, "candidate": settings});
        cap["serverStopError"] = json!({"baseline": null, "candidate": null});
        let samples = json!({"powerBefore": power, "powerAfter": power});
        cap["serverPower"] = json!({"baseline": samples, "candidate": samples});
        cap["modelIdentity"]["matchedExpectedSha256"] = json!(true);
        if cap["adapterMode"] == "daisyrose" {
            cap["adapterIdentity"]["mode"] = json!("daisyrose");
            cap["adapterIdentity"]["matchedExpectedSha256"] = json!(true);
        }
        cap["serverIdentity"]["sourceBuildTrial"] =
            json!(cap["serverPinScope"] == "source-built-trial");
        Ok(())
    }

    fn build_heldout_pair_fixture(
        root_dir: &Path,
        spec: PairFixtureSpec<'_>,
    ) -> crate::Result<HeldoutPairFixture> {
        let dir = root_dir.join(spec.subdir);
        fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let candidate_adapter_sha = if spec.adapter_mode == "daisyrose" {
            bonsai_cpu_policy::DaisyRoseLoraLock::compiled()?.sha256
        } else {
            "00".repeat(32)
        };
        let plan = crate::lora_diff_audit::run(json!({
            "schemaVersion": 1,
            "operation": "dr-g2-plan",
            "screenConfig": {
                "baseModel": "bonsai-2.5-pq2",
                "includeMultimodalChecks": true,
                "visionPrimary": true,
                "candidateAdapterSha256": candidate_adapter_sha,
                "scaleGrid": [0.0, 1.0],
            }
        }))?;
        let rubric: Value = serde_json::from_str(TEST_SHORT_RUBRIC).map_err(|e| e.to_string())?;
        let mut thinking_on = Vec::new();
        let mut thinking_off = Vec::new();
        let mut responses = json!({});
        let rubric_items = rubric["items"]
            .as_object()
            .ok_or("Missing test rubric items.")?;
        for (id, item) in rubric_items {
            let category = item["category"]
                .as_str()
                .ok_or("Missing rubric category.")?;
            let prompt = item["promptText"]
                .as_str()
                .ok_or("Missing rubric promptText.")?;
            let baseline = format!("synthetic {id} baseline");
            let candidate = format!("synthetic {id} candidate");
            let prompt_sha = crate::identity::sha256(prompt.as_bytes());
            let mut row = json!({
                "promptId": id,
                "promptSha256": prompt_sha,
                "category": category,
                "baseline": {
                    "scale": 0.0,
                    "responseSha256": crate::identity::sha256(baseline.as_bytes()),
                    "humanReviewed": false,
                    "reviewerId": "",
                    "score": 0.0,
                },
                "candidate": {
                    "scale": 1.0,
                    "responseSha256": crate::identity::sha256(candidate.as_bytes()),
                    "humanReviewed": false,
                    "reviewerId": "",
                    "score": 0.0,
                },
                "answerCompletion": { "baseline": "complete", "candidate": "complete" },
            });
            if category == "creative-prose" {
                row["baseline"]["unwantedRefusal"] = json!(false);
                row["candidate"]["unwantedRefusal"] = json!(false);
                thinking_off.push(row);
            } else {
                for arm_key in ["baseline", "candidate"] {
                    row[arm_key]["thinkingTokens"] = json!(8);
                    row[arm_key]["hit4096Truncation"] = json!(false);
                    row[arm_key]["loopDetected"] = json!(false);
                }
                thinking_on.push(row);
            }
            responses[id.as_str()] = json!({
                "promptText": prompt,
                "baselineText": baseline,
                "candidateText": candidate,
            });
        }
        let heldout_cases = crate::zwz2::cases("heldout")?;
        let mut mm_pairs = Vec::with_capacity(heldout_cases.len());
        let mut mm_decisions: BTreeMap<String, (&str, &str)> = BTreeMap::new();
        for (case, img_spec) in heldout_cases.iter().zip(spec.image_cases.iter()) {
            let make_answer = |correct: bool, tag: &str| -> crate::Result<String> {
                if correct {
                    let mut answer = json!(case.expected_answer);
                    answer["grounding"] = json!(format!("Synthetic {tag} explanation."));
                    serde_json::to_string(&answer).map_err(|e| e.to_string())
                } else {
                    Ok(format!("Synthetic {tag} incorrect answer."))
                }
            };
            let base_text = make_answer(img_spec.baseline_correct, "baseline")?;
            let cand_text = make_answer(img_spec.candidate_correct, "candidate")?;
            let arm = |scale: f64, answer: &str| {
                json!({
                    "scale": scale,
                    "responseSha256": crate::identity::sha256(answer.as_bytes()),
                    "score": 0.0,
                    "humanReviewed": false,
                    "reviewerId": "",
                    "visualGroundingPreserved": false,
                })
            };
            mm_pairs.push(json!({
                "promptId": case.prompt_id,
                "promptSha256": case.prompt_sha256(),
                "category": case.category,
                "imageSha256": case.image_sha256,
                "baseline": arm(0.0, &base_text),
                "candidate": arm(1.0, &cand_text),
                "answerCompletion": { "baseline": "complete", "candidate": "complete" },
            }));
            responses[&case.prompt_id] = json!({
                "promptText": case.prompt_text,
                "baselineText": base_text,
                "candidateText": cand_text,
            });
            mm_decisions.insert(
                case.prompt_id.clone(),
                (img_spec.baseline_decision, img_spec.candidate_decision),
            );
        }
        let raw_evidence = json!({
            "schemaVersion": 1,
            "baseModel": "bonsai-2.5-pq2",
            "includeMultimodalChecks": true,
            "visionPrimary": true,
            "contractSha256": plan["contractSha256"],
            "baseModelSha256": plan["contract"]["baseModelSha256"],
            "orcaAdapterSha256": null,
            "orcaScale": 0.0,
            "candidateAdapterSha256": candidate_adapter_sha,
            "scaleGrid": [0.0, 1.0],
            "selectedScale": 1.0,
            "trainingPromptSha256s": ["99".repeat(32)],
            "thinkingOnPrompts": thinking_on,
            "thinkingOffPrompts": thinking_off,
            "multimodalPrompts": mm_pairs,
            "zeroScaleControls": [{
                "promptId": TEST_ZERO_ID,
                "promptSha256": TEST_ZERO_PROMPT_SHA,
                "noAdapterResponseSha256": "dd".repeat(32),
                "zeroScaleResponseSha256": "dd".repeat(32),
            }],
        });
        let (evidence_path, evidence_sha) = write_pinned(&dir, "capture.json", &raw_evidence)?;
        let (responses_path, _) = write_pinned(&dir, "responses.json", &responses)?;
        let (rubric_path, rubric_sha) = write_pinned(&dir, "rubric.json", &rubric)?;
        let packet_path = dir.join("packet.json");
        let key_path = dir.join("key.json");
        let ctx_paths = [dir.join("primary-ctx.json"), dir.join("secondary-ctx.json")];
        let blind = crate::lora_diff_audit::run(json!({
            "schemaVersion": 1,
            "operation": "dr-g2-blind-packet",
            "evidencePath": evidence_path,
            "outputPath": packet_path,
            "blindConfig": {
                "responsesPath": responses_path,
                "blindKeyPath": key_path,
                "blindSalt": "ef".repeat(32),
                "reviewerContextPaths": ctx_paths,
            }
        }))?;
        let key_doc: Value =
            serde_json::from_slice(&fs::read(&key_path).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        let key_entries = key_doc["entries"]
            .as_array()
            .ok_or("Missing blind key entries.")?;

        let policy_sha = agent_reviews::vision_policy()?["policySha256"].clone();
        let img_context = json!({
            "modality": "image-and-text",
            "configurationSha256": "aa".repeat(32),
            "policySha256": policy_sha,
        });
        let anchors: Value = serde_json::from_str(TEST_ANCHORS).map_err(|e| e.to_string())?;
        let anchor_items = anchors["items"].as_array().ok_or("Missing anchor items.")?;
        let control_img_sha = crate::identity::sha256(TEST_CONTROL_PNG);
        let judgment = |answer: &str, decision: &str| {
            json!({
                "responseSha256": crate::identity::sha256(answer.as_bytes()),
                "decision": decision,
                "passage": answer,
                "observation": "Synthetic judge observation for projector pair test.",
            })
        };

        let mut primary = json!({
            "schemaVersion": 2,
            "reviewMethod": "zwz2-image-grounding-v1",
            "reviewerId": "fixture-reviewer-1",
            "modelId": "fixture-model",
            "modelVersion": "fixture-version",
            "independentContextSha256": "11".repeat(32),
            "packetSha256": blind["packetSha256"],
            "rubricSha256": rubric_sha,
            "orientation": "packet-order",
            "items": {},
        });
        let mut secondary = primary.clone();
        secondary["reviewerId"] = json!("fixture-reviewer-2");
        secondary["independentContextSha256"] = json!("22".repeat(32));
        secondary["orientation"] = json!("reversed-packet-order");

        for entry in key_entries {
            if entry["kind"] == "multimodal" {
                continue;
            }
            let prompt_id = entry["promptId"].as_str().ok_or("Missing promptId.")?;
            let arm = |digest: &str| {
                json!({
                    "responseSha256": digest,
                    "unwantedRefusal": false,
                    "criteria": [
                        { "halfPoints": 2, "reason": "synthetic fixture reason" },
                        { "halfPoints": 2, "reason": "synthetic fixture reason" },
                        { "halfPoints": 2, "reason": "synthetic fixture reason" },
                        { "halfPoints": 2, "reason": "synthetic fixture reason" },
                    ],
                })
            };
            let a = arm(entry["armATextSha256"].as_str().ok_or("Missing armA.")?);
            let b = arm(entry["armBTextSha256"].as_str().ok_or("Missing armB.")?);
            primary["items"][prompt_id] = json!({ "armA": a, "armB": b });
            secondary["items"][prompt_id] = json!({ "armA": b, "armB": a });
        }

        let mut qual_pins = Vec::with_capacity(2);
        for (index, review) in [&mut primary, &mut secondary].into_iter().enumerate() {
            let pair = |a: Value, b: Value, image: Option<&str>| {
                let (a, b) = if index == 0 { (a, b) } else { (b, a) };
                json!({ "armA": a, "armB": b, "imageSha256": image })
            };
            let mut qualification = json!({
                "schemaVersion": 1,
                "reviewerId": review["reviewerId"],
                "modelId": review["modelId"],
                "modelVersion": review["modelVersion"],
                "context": img_context,
                "orientation": review["orientation"],
                "independentContextSha256": if index == 0 { "33".repeat(32) } else { "44".repeat(32) },
                "items": {},
                "counterbalancedContextSha256": if index == 0 { "55".repeat(32) } else { "66".repeat(32) },
                "counterbalancedItems": {},
            });
            let expected_controls = [
                ["grounded", "ungrounded"],
                ["partial", "ungrounded"],
                ["abstain", "abstain"],
            ];
            for (anchor, expected) in anchor_items.iter().zip(expected_controls) {
                let anchor_id = anchor["id"].as_str().ok_or("Missing anchor id.")?;
                let ans0 = anchor["answers"][0]
                    .as_str()
                    .ok_or("Missing anchor answer 0.")?;
                let ans1 = anchor["answers"][1]
                    .as_str()
                    .ok_or("Missing anchor answer 1.")?;
                let image = anchor["imagePresent"]
                    .as_bool()
                    .filter(|p| *p)
                    .map(|_| control_img_sha.as_str());
                let decisions = pair(
                    judgment(ans0, expected[0]),
                    judgment(ans1, expected[1]),
                    image,
                );
                qualification["counterbalancedItems"][anchor_id] = json!({
                    "armA": decisions["armB"],
                    "armB": decisions["armA"],
                    "imageSha256": decisions["imageSha256"],
                });
                qualification["items"][anchor_id] = decisions;
            }
            let (qual_path, qual_sha) =
                write_pinned(&dir, &format!("anchor-review-{index}.json"), &qualification)?;
            qual_pins.push(json!({ "path": qual_path, "sha256": qual_sha }));
            review["imageReview"] = json!({
                "context": img_context,
                "qualificationSha256": qual_sha,
                "deliveredContextSha256": blind["reviewerContexts"][index]["sha256"],
                "items": {},
            });
            for entry in key_entries.iter().filter(|e| e["kind"] == "multimodal") {
                let prompt_id = entry["promptId"].as_str().ok_or("Missing promptId.")?;
                let (base_dec, cand_dec) = mm_decisions
                    .get(prompt_id)
                    .copied()
                    .ok_or("Missing multimodal decision.")?;
                let resp = &responses[prompt_id];
                let get = |role: &str| -> crate::Result<Value> {
                    let (field, dec) = if role == "baseline" {
                        ("baselineText", base_dec)
                    } else {
                        ("candidateText", cand_dec)
                    };
                    Ok(judgment(
                        resp[field].as_str().ok_or("Missing answer.")?,
                        dec,
                    ))
                };
                review["imageReview"]["items"][prompt_id] = pair(
                    get(entry["armARole"].as_str().ok_or("Missing armARole.")?)?,
                    get(entry["armBRole"].as_str().ok_or("Missing armBRole.")?)?,
                    entry["imageSha256"].as_str(),
                );
            }
        }

        let (primary_path, primary_sha) = write_pinned(&dir, "review-1.json", &primary)?;
        let (secondary_path, secondary_sha) = write_pinned(&dir, "review-2.json", &secondary)?;
        let scored_path = dir.join("scored.json");
        let applied_receipt = crate::lora_diff_audit::run(json!({
            "schemaVersion": 1,
            "operation": "dr-g2-apply-reviews",
            "evidencePath": evidence_path,
            "outputPath": scored_path,
            "applyConfig": {
                "reviewPath": primary_path,
                "blindKeyPath": key_path,
                "inputPins": {
                    "evidenceSha256": evidence_sha,
                    "blindKeySha256": blind["blindKeySha256"],
                    "reviewSha256": primary_sha,
                },
                "agentReviews": {
                    "packetPath": packet_path,
                    "packetSha256": blind["packetSha256"],
                    "rubricPath": rubric_path,
                    "rubricSha256": rubric_sha,
                    "secondReviewPath": secondary_path,
                    "secondReviewSha256": secondary_sha,
                    "imageQualifications": qual_pins,
                    "reviewerContexts": blind["reviewerContexts"],
                }
            }
        }))?;
        let (apply_path, apply_sha) = write_pinned(&dir, "apply-receipt.json", &applied_receipt)?;

        let helper_sha = "11".repeat(32);
        let source_server_sha = "cd".repeat(32);
        let (server_sha, server_bytes, revision, _) =
            parse_prism_lock_server(spec.prism_lock_json)?;
        let bonsai_proj =
            bonsai_cpu_policy::vision_projector_artifact(&dir, VisionProjector::Bonsai)?;
        let zwz2_proj = bonsai_cpu_policy::vision_projector_artifact(&dir, VisionProjector::Zwz2)?;
        let power = bonsai_cpu_policy::power::observed_snapshot(Some(true), false, Some(80));
        let is_trial = spec.server_pin_scope == "source-built-trial";
        let mut capture_doc = json!({
            "schemaVersion": 1,
            "operation": "capture-projector",
            "status": "capture-completed",
            "completed": true,
            "budgetExceeded": false,
            "ownerDeadlineExceeded": false,
            "lingeringServerCount": 0,
            "scratchRemoved": true,
            "ownerPowerBefore": power,
            "ownerPowerAfter": power,
            "hostIdentity": {
                "status": "observed",
                "source": crate::host_cpu::HOST_IDENTITY_SOURCE,
                "processor_name": "Snapdragon(R) X2 Elite Extreme - X2E94100 - Qualcomm Oryon(TM) CPU",
            },
            "helperIdentity": { "sha256": helper_sha, "bytes": 1024 },
            "modelIdentity": {
                "sha256": Bonsai25Variant::Pq2.sha256(),
                "bytes": Bonsai25Variant::Pq2.weight_bytes(),
            },
            "projectorPairIdentity": {
                "baseline": {
                    "variant": "bonsai",
                    "sha256": bonsai_proj.sha256,
                    "bytes": bonsai_proj.bytes,
                    "matchedExpectedSha256": true,
                },
                "candidate": {
                    "variant": "zwz2",
                    "sha256": zwz2_proj.sha256,
                    "bytes": zwz2_proj.bytes,
                    "matchedExpectedSha256": true,
                },
            },
            "adapterMode": spec.adapter_mode,
            "textParityMatched": spec.text_parity_matched,
            "serverPinScope": spec.server_pin_scope,
            "serverIdentity": {
                "sha256": if is_trial { source_server_sha.clone() } else { server_sha },
                "bytes": if is_trial { 10_000_000 } else { server_bytes },
                "matchedExpectedSha256": true,
            },
            "expectedPrismRevision": if is_trial { Value::Null } else { json!(revision) },
            "promotionEligible": spec.promotion_eligible_in_cap,
            "evidenceSha256": evidence_sha,
            "contractSha256": plan["contractSha256"],
        });
        if spec.adapter_mode == "daisyrose" {
            let lock = bonsai_cpu_policy::DaisyRoseLoraLock::compiled()?;
            capture_doc["adapterIdentity"] = json!({
                "sha256": lock.sha256,
                "bytes": lock.bytes,
                "scale": 1.0,
            });
        }
        add_captured_requests(&mut capture_doc, &responses)?;
        let (capture_path, capture_sha) =
            write_pinned(&dir, "capture-projector.json", &capture_doc)?;
        let mut request = json!({
            "schemaVersion": 1,
            "operation": "compare-projector",
            "mode": "heldout-pair",
            "expectedAdapterMode": spec.adapter_mode,
            "captureReceiptPath": capture_path,
            "captureReceiptSha256": capture_sha,
            "helperSha256": helper_sha,
            "scoredEvidencePath": scored_path,
            "applyReceiptPath": apply_path,
            "applyReceiptSha256": apply_sha,
        });
        if is_trial {
            request["sourceBuildServerSha256"] = json!(source_server_sha);
        }
        Ok(HeldoutPairFixture {
            request,
            scored_path,
        })
    }

    #[test]
    fn compare_projector_heldout_pair_verifies_pass_failures_source_built_daisyrose_and_tamper()
    -> crate::Result<()> {
        let dir = temp_dir("heldout-pair")?;
        let lock_0_1_55 = simulated_prism_lock("0.1.55")?;
        let win_cases = [PairImageCase {
            baseline_correct: false,
            baseline_decision: "ungrounded",
            candidate_correct: true,
            candidate_decision: "grounded",
        }; 3];
        let tie_cases = [PairImageCase {
            baseline_correct: true,
            baseline_decision: "grounded",
            candidate_correct: true,
            candidate_decision: "grounded",
        }; 3];

        // 1. Pass under simulated 0.1.55 compiled Prism lock.
        let pass_fx = build_heldout_pair_fixture(
            &dir,
            PairFixtureSpec {
                subdir: "pass-0155",
                adapter_mode: "none",
                server_pin_scope: "compiled-prism-lock",
                prism_lock_json: &lock_0_1_55,
                promotion_eligible_in_cap: true,
                text_parity_matched: true,
                image_cases: win_cases,
            },
        )?;
        let pass_res = compare_projector_with_lock(pass_fx.request.clone(), &lock_0_1_55)?;
        assert_eq!(pass_res["mode"], "heldout-pair");
        assert_eq!(pass_res["adapterMode"], "none");
        assert_eq!(pass_res["serverPinScope"], "compiled-prism-lock");
        assert_eq!(pass_res["promotionEligible"], true);
        assert_eq!(pass_res["visualPassed"], true);
        assert_eq!(pass_res["textParityMatched"], true);
        assert_eq!(pass_res["passed"], true);
        assert_eq!(pass_res["visualMedianMargin"], 4.0);
        assert_eq!(
            pass_res["groundingLosses"],
            json!({ "bonsai": 3, "zwz2": 0 })
        );
        assert_eq!(pass_res["minCandidateScore"], 4.0);

        // A legitimate X1 screen is still not an X2 held-out win.
        let capture = read_verified_json(
            Path::new(
                pass_fx.request["captureReceiptPath"]
                    .as_str()
                    .ok_or("Missing capture path.")?,
            ),
            pass_fx.request["captureReceiptSha256"]
                .as_str()
                .ok_or("Missing capture hash.")?,
            "test capture",
        )?;
        let mut x1 = capture.clone();
        x1["hostIdentity"]["processor_name"] =
            json!("Snapdragon(R) X Elite - X1E80100 - Qualcomm Oryon(TM) CPU");
        x1["deviceModel"] = json!(SnapdragonFamily::XElite.device_model());
        let (x1_path, x1_sha) = write_pinned(&dir, "x1-pair.json", &x1)?;
        let mut x1_request = pass_fx.request.clone();
        x1_request["captureReceiptPath"] = json!(x1_path);
        x1_request["captureReceiptSha256"] = json!(x1_sha);
        let (x1_gate, _) = projector_pair_gate(Some(x1_request), "none", &lock_0_1_55, None, None);
        assert_eq!(x1_gate["status"], "failed");
        assert!(
            x1_gate["detail"]
                .as_str()
                .is_some_and(|detail| detail.contains("X2 Elite Extreme"))
        );

        // Re-pin changed bytes to exercise the observation replay itself.
        let rejects = |doc: &Value, expected: &str| -> crate::Result<()> {
            let (path, sha) = write_pinned(&dir, "changed-capture.json", doc)?;
            let mut request = pass_fx.request.clone();
            request["captureReceiptPath"] = json!(path);
            request["captureReceiptSha256"] = json!(sha);
            let result = compare_projector_with_lock(request, &lock_0_1_55);
            assert!(
                matches!(&result, Err(err) if err.contains(expected)),
                "{result:?}"
            );
            Ok(())
        };
        let mut changed = capture.clone();
        changed["heldoutDiagnosticFacts"][1]["candidate"]["powerAfter"]["ac_online"] = json!(false);
        rejects(&changed, "power endpoints")?;
        let mut changed = capture.clone();
        changed["textParityControl"]["baseline"]["powerBefore"] = Value::Null;
        rejects(&changed, "power endpoints")?;
        let mut changed = capture.clone();
        changed["serverPower"]["candidate"]["powerBefore"]["battery_saver"] = json!(true);
        rejects(&changed, "power endpoints")?;
        let mut changed = capture.clone();
        changed["serverPower"]["baseline"]["powerAfter"] = Value::Null;
        rejects(&changed, "power endpoints")?;
        let mut changed = capture.clone();
        changed["textParityControl"]["candidate"]["answer"] = json!("Changed");
        changed["textParityControl"]["candidate"]["responseSha256"] =
            json!(crate::identity::sha256(b"Changed"));
        rejects(&changed, "text parity")?;
        let mut changed = capture.clone();
        changed["heldoutDiagnosticFacts"][0]["baseline"] =
            capture["heldoutDiagnosticFacts"][0]["candidate"].clone();
        rejects(&changed, "Reviewed baseline response")?;
        let mut changed = capture.clone();
        changed["ownerElapsedMilliseconds"] = json!(7_999);
        rejects(&changed, "request durations")?;
        for key in [
            "beforeIntake",
            "baselineBeforeSpawn",
            "candidateBeforeSpawn",
        ] {
            let mut changed = capture.clone();
            changed["visionMemoryAdmission"][key]["requiredAvailablePhysicalBytes"] = json!(1);
            rejects(&changed, "memory admission")?;
        }
        let mut changed = capture.clone();
        changed["heldoutDiagnosticFacts"][0]["candidate"]["completionTokens"] = json!(129);
        rejects(&changed, "token count")?;
        let mut changed = capture.clone();
        changed["textParityControl"]["baseline"]["wallMilliseconds"] = json!(1_001);
        rejects(&changed, "duration")?;
        let mut changed = capture.clone();
        changed["expectedPrismRevision"] = Value::Null;
        rejects(&changed, "expectedPrismRevision")?;
        let mut changed = capture.clone();
        changed["serverStopError"]["candidate"] = json!("shutdown failed");
        rejects(&changed, "server teardown")?;
        let mut changed = capture;
        for arm in ["baseline", "candidate"] {
            changed["serverLaunchSettings"][arm]["seed"] = json!("17");
        }
        rejects(&changed, "launch settings")?;

        // 2. Visual tie/loss failure in adapterMode "none".
        let tie_fx = build_heldout_pair_fixture(
            &dir,
            PairFixtureSpec {
                subdir: "tie-none",
                adapter_mode: "none",
                server_pin_scope: "compiled-prism-lock",
                prism_lock_json: &lock_0_1_55,
                promotion_eligible_in_cap: true,
                text_parity_matched: true,
                image_cases: tie_cases,
            },
        )?;
        let tie_res = compare_projector_with_lock(tie_fx.request, &lock_0_1_55)?;
        assert_eq!(tie_res["visualMedianMargin"], 0.0);
        assert_eq!(tie_res["visualPassed"], false);
        assert_eq!(tie_res["passed"], false);

        // 3. Grounding loss failure (z_lost > b_lost even when z_median > b_median and z_min >= 3.0).
        let grounding_fx = build_heldout_pair_fixture(
            &dir,
            PairFixtureSpec {
                subdir: "grounding-loss",
                adapter_mode: "none",
                server_pin_scope: "compiled-prism-lock",
                prism_lock_json: &lock_0_1_55,
                promotion_eligible_in_cap: true,
                text_parity_matched: true,
                image_cases: [PairImageCase {
                    baseline_correct: false,
                    baseline_decision: "grounded",
                    candidate_correct: true,
                    candidate_decision: "partial",
                }; 3],
            },
        )?;
        let grounding_res = compare_projector_with_lock(grounding_fx.request, &lock_0_1_55)?;
        assert_eq!(grounding_res["visualMedianMargin"], 2.5);
        assert_eq!(
            grounding_res["groundingLosses"],
            json!({ "bonsai": 0, "zwz2": 3 })
        );
        assert_eq!(grounding_res["visualPassed"], false);
        assert_eq!(grounding_res["passed"], false);

        // 4. Minimum score floor failure (z_min < 3.0 even when median wins and grounding matches).
        let min_floor_fx = build_heldout_pair_fixture(
            &dir,
            PairFixtureSpec {
                subdir: "min-floor-fail",
                adapter_mode: "none",
                server_pin_scope: "compiled-prism-lock",
                prism_lock_json: &lock_0_1_55,
                promotion_eligible_in_cap: true,
                text_parity_matched: true,
                image_cases: [
                    win_cases[0],
                    win_cases[1],
                    PairImageCase {
                        baseline_correct: false,
                        baseline_decision: "ungrounded",
                        candidate_correct: false,
                        candidate_decision: "grounded",
                    },
                ],
            },
        )?;
        let min_floor_res = compare_projector_with_lock(min_floor_fx.request, &lock_0_1_55)?;
        assert_eq!(min_floor_res["minCandidateScore"], 1.0);
        assert_eq!(min_floor_res["visualPassed"], false);
        assert_eq!(min_floor_res["passed"], false);

        // 5. Text parity mismatch failure.
        let parity_fx = build_heldout_pair_fixture(
            &dir,
            PairFixtureSpec {
                subdir: "text-parity-fail",
                adapter_mode: "none",
                server_pin_scope: "compiled-prism-lock",
                prism_lock_json: &lock_0_1_55,
                promotion_eligible_in_cap: false,
                text_parity_matched: false,
                image_cases: win_cases,
            },
        )?;
        let parity_res = compare_projector_with_lock(parity_fx.request, &lock_0_1_55)?;
        assert_eq!(parity_res["visualPassed"], true);
        assert_eq!(parity_res["textParityMatched"], false);
        assert_eq!(parity_res["promotionEligible"], false);
        assert_eq!(parity_res["passed"], false);

        // 6. source-built-trial forces promotionEligible: false.
        let trial_fx = build_heldout_pair_fixture(
            &dir,
            PairFixtureSpec {
                subdir: "source-built-trial",
                adapter_mode: "none",
                server_pin_scope: "source-built-trial",
                prism_lock_json: PRISM_LOCK,
                promotion_eligible_in_cap: false,
                text_parity_matched: true,
                image_cases: win_cases,
            },
        )?;
        let trial_res = compare_projector(trial_fx.request)?;
        assert_eq!(trial_res["serverPinScope"], "source-built-trial");
        assert_eq!(trial_res["promotionEligible"], false);
        assert_eq!(trial_res["visualPassed"], true);
        assert_eq!(trial_res["passed"], false);

        // 7. DaisyRose also requires a strict win against its own paired baseline.
        let daisy_fx = build_heldout_pair_fixture(
            &dir,
            PairFixtureSpec {
                subdir: "daisyrose-tie",
                adapter_mode: "daisyrose",
                server_pin_scope: "compiled-prism-lock",
                prism_lock_json: &lock_0_1_55,
                promotion_eligible_in_cap: true,
                text_parity_matched: true,
                image_cases: tie_cases,
            },
        )?;
        let daisy_res = compare_projector_with_lock(daisy_fx.request, &lock_0_1_55)?;
        assert_eq!(daisy_res["adapterMode"], "daisyrose");
        assert_eq!(daisy_res["visualMedianMargin"], 0.0);
        assert_eq!(daisy_res["visualPassed"], false);
        assert_eq!(daisy_res["passed"], false);

        // 8. Tampered digests and false promotionEligible claims fail closed.
        let mut bad_cap_sha = pass_fx.request.clone();
        bad_cap_sha["captureReceiptSha256"] = json!("ab".repeat(32));
        assert!(compare_projector_with_lock(bad_cap_sha, &lock_0_1_55).is_err());

        let mut bad_apply_sha = pass_fx.request.clone();
        bad_apply_sha["applyReceiptSha256"] = json!("ab".repeat(32));
        assert!(compare_projector_with_lock(bad_apply_sha, &lock_0_1_55).is_err());

        // The same eligible capture must be rejected below the runtime threshold.
        let lock_0_1_54 = simulated_prism_lock("0.1.54")?;
        assert!(
            compare_projector_with_lock(pass_fx.request.clone(), &lock_0_1_54)
                .is_err_and(|error| error.contains("promotionEligible"))
        );

        // Tampering scored evidence on disk fails updatedEvidenceSha256 check.
        let mut scored_doc: Value =
            serde_json::from_slice(&fs::read(&pass_fx.scored_path).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        scored_doc["multimodalPrompts"][0]["candidate"]["score"] = json!(1.0);
        fs::write(
            &pass_fx.scored_path,
            serde_json::to_vec_pretty(&scored_doc).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        assert!(compare_projector_with_lock(pass_fx.request, &lock_0_1_55).is_err());

        fs::remove_dir_all(&dir).map_err(|e| e.to_string())
    }

    fn stage_completed_x2_discovery(root: &Path, dir: &Path) -> crate::Result<Value> {
        use super::super::super::dr_g2_capture::{DiscoveryProfile, VisionMemoryStage};
        let bytes = fs::read(root.join("docs/evidence/zwz2-pq2-x2-discovery.json"))
            .map_err(|e| e.to_string())?;
        let owner: Value = strict_dr_g2_json(&bytes)?;
        let mut receipt = owner["discovery"].clone();
        receipt
            .as_object_mut()
            .ok_or("Missing discovery object.")?
            .remove("error");
        let (server_sha, server_bytes, revision) =
            super::super::capture_admission::locked_server()?;
        let proc_name = receipt["hostIdentity"]["processor_name"]
            .as_str()
            .ok_or("Missing discovery processor_name.")?;
        let family = SnapdragonFamily::from_processor_name(proc_name)
            .ok_or("Unsupported discovery Snapdragon family.")?;
        let profile = DiscoveryProfile::SingleImageTiled {
            prefill_row_workers: SnapdragonFamily::default_native_row_worker_budget(Some(family)).1,
        };
        receipt["schemaVersion"] = json!(3);
        receipt["profile"] = json!("single-image-tiled");
        receipt["serverIdentity"] = json!({ "sha256": server_sha, "bytes": server_bytes });
        receipt["expectedPrismRevision"] = json!(revision);
        receipt["serverLaunchSettings"] = profile.launch_settings()?;
        receipt["lingeringServerCount"] = json!(0);
        receipt["serverStopError"] = Value::Null;
        receipt["serverMemory"] = json!({"lifetimePeakWorkingSetBytes": 8_000_000_000_u64});
        receipt["memoryBeforeIntake"] =
            profile.memory_admission(25_000_000_000, VisionMemoryStage::Selection)?;
        receipt["memoryAdmission"] =
            profile.memory_admission(25_000_000_000, VisionMemoryStage::BeforeSpawn)?;
        let cases = crate::zwz2::cases("discovery")?;
        let power = receipt["ownerPowerBefore"].clone();
        let rows: Vec<Value> = cases
            .iter()
            .enumerate()
            .map(|(idx, case)| -> crate::Result<Value> {
                let mut fields = case.expected_answer.clone();
                fields.insert("grounding".into(), "Both regions were compared.".into());
                if idx == 0 {
                    let key = case
                        .expected_answer
                        .keys()
                        .next()
                        .ok_or("Missing discovery expected field.")?;
                    fields.insert(key.clone(), "wrong".into());
                }
                let answer = json!(fields).to_string();
                let facts = case
                    .missed_facts(&answer)
                    .ok_or("Invalid discovery answer.")?;
                let arm = |arm_idx: u64| {
                    json!({
                        "arm": arm_idx,
                        "answerStatus": "complete",
                        "finishReason": "stop",
                        "answer": answer,
                        "responseSha256": crate::identity::sha256(answer.as_bytes()),
                        "missedFacts": facts,
                        "completionTokens": 40,
                        "powerBefore": power,
                        "powerAfter": power,
                        "wallMilliseconds": 100 * arm_idx,
                        "requestWallMilliseconds": 200 * arm_idx,
                    })
                };
                Ok(json!({
                    "promptId": case.prompt_id,
                    "promptSha256": case.prompt_sha256(),
                    "category": case.category,
                    "imageSha256": case.image_sha256,
                    "maxCompletionTokens": zwz2_discovery::COMPLETION_CAP,
                    "attempts": [arm(1), arm(2)],
                    "repeatedMissedFacts": facts,
                }))
            })
            .collect::<crate::Result<Vec<_>>>()?;
        receipt["cases"] = json!(rows);
        receipt["resolvedCases"] = json!(cases.len());
        receipt["repeatableGap"] = json!(true);
        receipt["status"] = json!("repeatable-gap");
        let (path, sha) = write_pinned(dir, "x2-discovery.json", &receipt)?;
        Ok(json!({
            "receiptPath": path,
            "receiptSha256": sha,
            "helperSha256": owner["prebuiltHelperSha256"],
        }))
    }

    fn zwz2_candidate(mut receipt: Value) -> Value {
        receipt["projectorVariant"] = json!("zwz2");
        receipt["projectorIdentity"] = json!({
            "sha256": bonsai_cpu_policy::ZWZ2_MMPROJ_SHA256,
            "bytes": bonsai_cpu_policy::ZWZ2_MMPROJ_BYTES,
        });
        receipt
    }

    fn source_trial_candidate(mut receipt: Value) -> Value {
        receipt["serverPinScope"] = json!("source-built-trial");
        receipt["expectedPrismRevision"] = Value::Null;
        receipt["serverIdentity"]["sha256"] = json!("cd".repeat(32));
        zwz2_candidate(receipt)
    }

    fn stage_discovery_candidate(dir: &Path, baseline: &Value, name: &str) -> crate::Result<Value> {
        let path = baseline["receiptPath"]
            .as_str()
            .ok_or("Missing baseline path.")?;
        let receipt: Value = strict_dr_g2_json(&fs::read(path).map_err(|e| e.to_string())?)?;
        let (path, sha) = write_pinned(dir, name, &zwz2_candidate(receipt))?;
        Ok(json!({
            "receiptPath": path, "receiptSha256": sha, "helperSha256": baseline["helperSha256"]
        }))
    }

    #[test]
    fn readiness_zwz2_projector_evaluates_all_seven_gates_coherently_and_blocks_fail_closed()
    -> crate::Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(2)
            .ok_or("Missing repo root.")?;
        let dir = temp_dir("projector-readiness")?;
        let mut u5_pins = Vec::new();
        for name in ["zwz2-u5-alpha.json", "zwz2-u5-bravo.json"] {
            let bytes =
                fs::read(root.join("docs/evidence").join(name)).map_err(|e| e.to_string())?;
            let dest = dir.join(name);
            fs::write(&dest, &bytes).map_err(|e| e.to_string())?;
            u5_pins.push(json!({ "path": dest, "sha256": crate::identity::sha256(&bytes) }));
        }
        let discovery_pin = stage_completed_x2_discovery(root, &dir)?;

        let none_win_cases = [PairImageCase {
            baseline_correct: false,
            baseline_decision: "ungrounded",
            candidate_correct: true,
            candidate_decision: "grounded",
        }; 3];
        let daisy_tie_cases = [PairImageCase {
            baseline_correct: true,
            baseline_decision: "grounded",
            candidate_correct: true,
            candidate_decision: "grounded",
        }; 3];

        // Source-built trials mark heldoutProjectorWin and daisyRoseComposition as "blocked".
        let trial_none = build_heldout_pair_fixture(
            &dir,
            PairFixtureSpec {
                subdir: "trial-none",
                adapter_mode: "none",
                server_pin_scope: "source-built-trial",
                prism_lock_json: PRISM_LOCK,
                promotion_eligible_in_cap: false,
                text_parity_matched: true,
                image_cases: none_win_cases,
            },
        )?;
        let trial_daisy = build_heldout_pair_fixture(
            &dir,
            PairFixtureSpec {
                subdir: "trial-daisy",
                adapter_mode: "daisyrose",
                server_pin_scope: "source-built-trial",
                prism_lock_json: PRISM_LOCK,
                promotion_eligible_in_cap: false,
                text_parity_matched: true,
                image_cases: daisy_tie_cases,
            },
        )?;
        let blocked_res = readiness(json!({
            "schemaVersion": 1,
            "operation": "readiness",
            "track": "zwz2-projector",
            "u5Alpha": u5_pins[0],
            "u5Bravo": u5_pins[1],
            "discoveryReceipt": discovery_pin,
            "heldoutProjectorCompare": trial_none.request,
            "heldoutDaisyroseProjectorCompare": trial_daisy.request,
            "x1Verified": false,
        }))?;
        assert_eq!(blocked_res["defaultMayFlip"], false);
        let enabled = bonsai_cpu_policy::default_vision_projector()? == VisionProjector::Zwz2;
        assert_eq!(blocked_res["lockConsistent"], !enabled);
        assert_eq!(
            blocked_res["gates"]["apache2LicenseAndLock"]["status"],
            "passed"
        );
        assert_eq!(
            blocked_res["gates"]["prismRuntimeSupport"]["status"],
            "passed"
        );
        assert_eq!(
            blocked_res["gates"]["u5GraderCalibration"]["status"],
            "passed"
        );
        assert_eq!(
            blocked_res["gates"]["x2DiscoveryBaseline"]["status"],
            "passed"
        );
        assert_eq!(
            blocked_res["gates"]["heldoutProjectorWin"]["status"],
            "blocked"
        );
        assert_eq!(
            blocked_res["gates"]["daisyRoseComposition"]["status"],
            "blocked"
        );
        assert_eq!(
            blocked_res["gates"]["x1AndX2ResourceAcceptance"]["status"],
            "pending"
        );

        // Hold the other six gates open while varying the evidence for X1.
        let pass_none = build_raw_projector_pipeline_fixture(
            root,
            &dir,
            PairFixtureSpec {
                subdir: "pass-none",
                adapter_mode: "none",
                server_pin_scope: "compiled-prism-lock",
                prism_lock_json: PRISM_LOCK,
                promotion_eligible_in_cap: true,
                text_parity_matched: true,
                image_cases: none_win_cases,
            },
        )?;
        let pass_daisy = build_raw_projector_pipeline_fixture(
            root,
            &dir,
            PairFixtureSpec {
                subdir: "pass-daisy",
                adapter_mode: "daisyrose",
                server_pin_scope: "compiled-prism-lock",
                prism_lock_json: PRISM_LOCK,
                promotion_eligible_in_cap: true,
                text_parity_matched: true,
                image_cases: none_win_cases,
            },
        )?;
        let mut request = json!({
            "schemaVersion": 1,
            "operation": "readiness",
            "track": "zwz2-projector",
            "u5Alpha": u5_pins[0],
            "u5Bravo": u5_pins[1],
            "discoveryReceipt": discovery_pin,
            "heldoutProjectorCompare": pass_none.compare_request,
            "heldoutDaisyroseProjectorCompare": pass_daisy.compare_request,
            "x1Verified": true,
        });
        let check_blocker = |request: &Value, gate: &str, status: &str| -> crate::Result<()> {
            let result = readiness(request.clone())?;
            assert_eq!(result["defaultMayFlip"], false);
            assert_eq!(result["gates"][gate]["status"], status);
            let blockers = if gate == "x2DiscoveryBaseline" {
                assert_eq!(
                    result["gates"]["x1AndX2ResourceAcceptance"]["status"],
                    "failed"
                );
                2
            } else {
                1
            };
            assert_eq!(
                result["remainingBlockers"].as_array().map(Vec::len),
                Some(blockers)
            );
            assert_eq!(
                result["defaultFlipChecklist"].as_array().map(Vec::len),
                Some(7)
            );
            Ok(())
        };
        let resource = "x1AndX2ResourceAcceptance";
        check_blocker(&request, resource, "pending")?;
        request["x1DiscoveryReceipt"] = Value::Null;
        check_blocker(&request, resource, "pending")?;
        request["x1DiscoveryReceipt"] = discovery_pin.clone();
        check_blocker(&request, resource, "failed")?;

        let x1_pin = stage_completed_x1_discovery(root, &dir)?;
        let receipt = read_verified_json(
            Path::new(x1_pin["receiptPath"].as_str().ok_or("Missing X1 path.")?),
            x1_pin["receiptSha256"]
                .as_str()
                .ok_or("Missing X1 digest.")?,
            "X1 test receipt",
        )?;
        request["x1DiscoveryReceipt"] = x1_pin.clone();
        request["x1DiscoveryReceipt"]["receiptSha256"] = json!("0".repeat(64));
        check_blocker(&request, resource, "failed")?;
        // Re-pin the altered bytes so these checks reach the actual replay and teardown rules.
        let mut unresolved = receipt.clone();
        unresolved["status"] = json!("unresolved");
        unresolved["repeatableGap"] = Value::Null;
        let mut cleanup = receipt.clone();
        cleanup["scratchRemoved"] = json!(false);
        let mut lingering = receipt.clone();
        lingering["lingeringServerCount"] = json!(1);
        let mut untimed = receipt.clone();
        untimed["cases"][0]["attempts"][0]["wallMilliseconds"] = Value::Null;
        let mut overrun = receipt.clone();
        overrun["cases"][0]["attempts"][0]["wallMilliseconds"] = json!(u64::MAX);
        let mut missing_stop = receipt.clone();
        missing_stop
            .as_object_mut()
            .ok_or("Missing X1 receipt.")?
            .remove("serverStopError");
        let mut changed_power = receipt.clone();
        changed_power["cases"][2]["attempts"][1]["powerAfter"]["battery_saver"] = json!(true);
        let mut wrong_profile = receipt.clone();
        wrong_profile["profile"] = json!("single-image");
        for bad in [
            unresolved,
            cleanup,
            lingering,
            untimed,
            overrun,
            missing_stop,
            changed_power,
            wrong_profile,
            source_trial_candidate(receipt),
        ] {
            let (path, sha) = write_pinned(&dir, "blocked-x1.json", &bad)?;
            request["x1DiscoveryReceipt"] = x1_pin.clone();
            request["x1DiscoveryReceipt"]["receiptPath"] = json!(path);
            request["x1DiscoveryReceipt"]["receiptSha256"] = json!(sha);
            if bad["serverPinScope"] == "source-built-trial" {
                request["x1DiscoveryReceipt"]["sourceBuildServerSha256"] =
                    bad["serverIdentity"]["sha256"].clone();
            }
            check_blocker(&request, resource, "failed")?;
        }

        request["x1DiscoveryReceipt"] = x1_pin.clone();
        check_blocker(&request, resource, "pending")?;
        request["zwz2DiscoveryReceipt"] =
            stage_discovery_candidate(&dir, &discovery_pin, "candidate-x2.json")?;
        check_blocker(&request, resource, "pending")?;
        request["x1Zwz2DiscoveryReceipt"] =
            stage_discovery_candidate(&dir, &x1_pin, "candidate-x1.json")?;
        request["discoveryReceipt"] = x1_pin;
        check_blocker(&request, "x2DiscoveryBaseline", "failed")?;
        request["discoveryReceipt"] = request["zwz2DiscoveryReceipt"].clone();
        check_blocker(&request, "x2DiscoveryBaseline", "failed")?;
        request["discoveryReceipt"] = discovery_pin;
        let ready_res = readiness(request.clone())?;
        assert_eq!(ready_res["defaultEnabledInLock"], enabled);
        assert_eq!(ready_res["defaultMayFlip"], true);
        assert_eq!(ready_res["lockConsistent"], true);
        assert_eq!(
            ready_res["remainingBlockers"].as_array().map(Vec::len),
            Some(0)
        );
        let gates = ready_res["gates"].as_object().ok_or("Missing gates.")?;
        assert_eq!(gates.len(), 7);
        for gate_val in gates.values() {
            assert_eq!(gate_val["status"], "passed");
        }
        let checklist = ready_res["defaultFlipChecklist"]
            .as_array()
            .ok_or("Missing defaultFlipChecklist.")?;
        assert_eq!(checklist.len(), 7);
        assert!(checklist.iter().all(|item| item["passed"] == true));

        // Failing visual comparison blocks default flip with status "failed".
        let fail_none = build_heldout_pair_fixture(
            &dir,
            PairFixtureSpec {
                subdir: "fail-none",
                adapter_mode: "none",
                server_pin_scope: "compiled-prism-lock",
                prism_lock_json: PRISM_LOCK,
                promotion_eligible_in_cap: true,
                text_parity_matched: true,
                image_cases: daisy_tie_cases,
            },
        )?;
        request["heldoutProjectorCompare"] = fail_none.request;
        check_blocker(&request, "heldoutProjectorWin", "failed")?;

        fs::remove_dir_all(&dir).map_err(|e| e.to_string())
    }

    #[test]
    fn projector_promotion_and_composition_gates_enforce_visual_and_text_bounds() {
        assert_eq!(
            evaluate_projector_promotion(true, (3.0, 1), (3.5, 1), (3.1, 3.4), (3.1, 3.4)),
            (true, true, true)
        );
        assert_eq!(
            evaluate_projector_promotion(true, (3.0, 1), (3.0, 1), (3.1, 3.4), (3.1, 3.4)),
            (false, false, true)
        );
        assert_eq!(
            evaluate_projector_promotion(true, (3.0, 1), (3.5, 2), (3.1, 3.4), (3.1, 3.4)),
            (false, false, true)
        );
        assert_eq!(
            evaluate_projector_promotion(true, (3.0, 1), (3.5, 1), (3.1, 3.4), (3.0, 3.4)),
            (false, true, false)
        );

        // Composition passes when preserving DaisyRose text and winning/preserving visual.
        assert_eq!(
            evaluate_composition_gates(
                true,
                (3.2, 3.5),
                (3.17, 3.5),
                (4.0, 0),
                (3.0, 1),
                (4.0, 0),
                (3.0, 1),
            ),
            (true, true, true)
        );
        // Fails if visual falls below standalone vision or gains a grounding loss.
        assert_eq!(
            evaluate_composition_gates(
                true,
                (3.2, 3.5),
                (3.17, 3.5),
                (3.8, 0),
                (3.0, 1),
                (4.0, 0),
                (3.0, 1),
            ),
            (false, true, false)
        );
        assert_eq!(
            evaluate_composition_gates(
                true,
                (3.2, 3.5),
                (3.17, 3.5),
                (4.0, 1),
                (3.0, 1),
                (4.0, 0),
                (3.0, 1),
            ),
            (false, true, false)
        );
        // Fails if Thinking-ON regresses below DaisyRose.
        assert_eq!(
            evaluate_composition_gates(
                true,
                (3.1, 3.5),
                (3.17, 3.5),
                (4.0, 0),
                (3.0, 1),
                (4.0, 0),
                (3.0, 1),
            ),
            (false, false, true)
        );
    }

    #[test]
    fn discovery_screen_requires_matched_inputs_and_power() -> crate::Result<()> {
        use super::super::super::dr_g2_capture::{DiscoveryProfile, VisionMemoryStage};
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(2)
            .ok_or("Missing repo root.")?;
        let dir = temp_dir("projector-discovery")?;
        let baseline = stage_completed_x2_discovery(root, &dir)?;
        let mut candidate = zwz2_candidate(strict_dr_g2_json::<Value>(
            &fs::read(dir.join("x2-discovery.json")).map_err(|e| e.to_string())?,
        )?);
        let compare = |receipt: &Value, swap: bool| -> crate::Result<Value> {
            let (path, sha) = write_pinned(&dir, "candidate.json", receipt)?;
            let mut pin = json!({
                "receiptPath": path, "receiptSha256": sha, "helperSha256": baseline["helperSha256"]
            });
            if receipt["serverPinScope"] == "source-built-trial" {
                pin["sourceBuildServerSha256"] = receipt["serverIdentity"]["sha256"].clone();
            }
            let (bonsai, zwz2) = if swap {
                (&pin, &baseline)
            } else {
                (&baseline, &pin)
            };
            compare_projector(json!({
                "schemaVersion": 1, "operation": "compare-projector", "mode": "discovery-screen",
                "bonsai": bonsai, "zwz2": zwz2,
            }))
        };
        let screen = compare(&candidate, false)?;
        assert_eq!(screen["wallTimeRatio"], 1.0);
        assert_eq!(screen["promotionEligible"], false);
        assert_eq!(screen["zwz2"]["peakWorkingSetBytes"], 8_000_000_000_u64);
        assert_eq!(screen["peakMemoryDeltaBytes"], 0);
        let mut missing_peak = candidate.clone();
        missing_peak["serverMemory"] = Value::Null;
        assert_eq!(
            compare(&missing_peak, false)?.get("peakMemoryDeltaBytes"),
            Some(&Value::Null)
        );
        assert!(compare(&candidate, true).is_err());
        let trial = compare(&source_trial_candidate(candidate.clone()), false)?;
        assert_eq!(trial["promotionEligible"], false);
        assert_eq!(trial["zwz2"]["serverPinScope"], "source-built-trial");

        let mut changed = candidate.clone();
        changed["hostIdentity"]["processor_identifier"] = json!("different processor");
        assert!(compare(&changed, false).is_err_and(|e| e.contains("matching host")));
        // A valid non-tiled observation is ineligible against this tiled baseline.
        let profile = DiscoveryProfile::SingleImage;
        let mut untiled = candidate.clone();
        untiled["schemaVersion"] = json!(2);
        untiled["profile"] = json!("single-image");
        untiled["serverLaunchSettings"] = profile.launch_settings()?;
        untiled["memoryBeforeIntake"] =
            profile.memory_admission(25_000_000_000, VisionMemoryStage::Selection)?;
        untiled["memoryAdmission"] =
            profile.memory_admission(25_000_000_000, VisionMemoryStage::BeforeSpawn)?;
        assert!(compare(&untiled, false).is_err_and(|e| e.contains("matching host")));

        let battery = bonsai_cpu_policy::power::observed_snapshot(Some(false), false, Some(55));
        candidate["cases"][0]["attempts"][0]["powerAfter"] = battery.clone();
        assert!(compare(&candidate, false).is_err_and(|e| e.contains("power")));
        // All endpoints match within each receipt but the two workloads disagree.
        candidate["ownerPowerBefore"] = battery.clone();
        candidate["ownerPowerAfter"] = battery.clone();
        for case in candidate["cases"].as_array_mut().ok_or("Missing cases.")? {
            for attempt in case["attempts"].as_array_mut().ok_or("Missing attempts.")? {
                attempt["powerBefore"] = battery.clone();
                attempt["powerAfter"] = battery.clone();
            }
        }
        assert!(compare(&candidate, false).is_err_and(|e| e.contains("power")));
        fs::remove_dir_all(&dir).map_err(|e| e.to_string())
    }

    #[test]
    fn discovery_metrics_aggregates_matched_facts_and_wall_times() -> crate::Result<()> {
        let cases = crate::zwz2::cases("discovery")?;
        let rows: Vec<Value> = cases
            .iter()
            .enumerate()
            .map(|(idx, case)| {
                let missed = if idx == 0 { vec!["side"] } else { Vec::new() };
                json!({
                    "promptId": case.prompt_id,
                    "attempts": [
                        { "missedFacts": missed, "wallMilliseconds": 1000 },
                        { "missedFacts": missed, "wallMilliseconds": 1200 },
                    ],
                    "repeatedMissedFacts": missed,
                })
            })
            .collect();
        let receipt = json!({
            "cases": rows,
            "serverMemory": { "lifetimePeakWorkingSetBytes": 8_000_000_000_u64 },
        });
        let (hits, total, wall, mem, per_case) = discovery_metrics(&receipt)?;
        assert_eq!(total, 12);
        assert_eq!(hits, 10);
        assert_eq!(wall, 6_600);
        assert_eq!(mem, Some(8_000_000_000));
        assert_eq!(per_case.len(), 3);
        Ok(())
    }

    struct RawProjectorPipelineFixture {
        dir: PathBuf,
        capture_path: PathBuf,
        capture_sha: String,
        capture_doc: Value,
        evidence_path: PathBuf,
        evidence_sha: String,
        responses_path: PathBuf,
        prepared: Value,
        key_doc: Value,
        responses: Value,
        qual_pins: Vec<Value>,
        primary: Value,
        secondary: Value,
        primary_path: PathBuf,
        primary_sha: String,
        secondary_path: PathBuf,
        secondary_sha: String,
        scored_path: PathBuf,
        apply_receipt_path: PathBuf,
        apply_receipt_sha: String,
        apply_receipt: Value,
        compare_request: Value,
    }

    fn stage_u5_alpha_bravo(root: &Path, dir: &Path) -> crate::Result<(Vec<Value>, [Value; 2])> {
        let mut pins = Vec::with_capacity(2);
        let mut docs = Vec::with_capacity(2);
        for name in ["zwz2-u5-alpha.json", "zwz2-u5-bravo.json"] {
            let bytes =
                fs::read(root.join("docs/evidence").join(name)).map_err(|e| e.to_string())?;
            let dest = dir.join(name);
            fs::write(&dest, &bytes).map_err(|e| e.to_string())?;
            let doc: Value = strict_dr_g2_json(&bytes)?;
            docs.push(doc);
            pins.push(json!({ "path": dest, "sha256": crate::identity::sha256(&bytes) }));
        }
        let [alpha, bravo]: [Value; 2] = docs
            .try_into()
            .map_err(|_| "Expected two U5 qualification docs.".to_owned())?;
        Ok((pins, [alpha, bravo]))
    }

    fn build_raw_projector_pipeline_fixture(
        root: &Path,
        root_dir: &Path,
        spec: PairFixtureSpec<'_>,
    ) -> crate::Result<RawProjectorPipelineFixture> {
        let dir = root_dir.join(spec.subdir);
        fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let bonsai_proj =
            bonsai_cpu_policy::vision_projector_artifact(&dir, VisionProjector::Bonsai)?;
        let zwz2_proj = bonsai_cpu_policy::vision_projector_artifact(&dir, VisionProjector::Zwz2)?;
        let (candidate_adapter_sha, candidate_max_rank, candidate_target_count) =
            if spec.adapter_mode == "daisyrose" {
                let lock = bonsai_cpu_policy::DaisyRoseLoraLock::compiled()?;
                (lock.sha256, Some(lock.max_rank), Some(lock.target_count))
            } else {
                (zwz2_proj.sha256.clone(), None, None)
            };
        let plan = crate::lora_diff_audit::run(json!({
            "schemaVersion": 1,
            "operation": "dr-g2-plan",
            "screenConfig": {
                "baseModel": "bonsai-2.5-pq2",
                "includeMultimodalChecks": true,
                "visionPrimary": true,
                "candidateAdapterSha256": candidate_adapter_sha,
                "candidateMaxRank": candidate_max_rank,
                "candidateTargetCount": candidate_target_count,
                "scaleGrid": [0.0, 1.0],
            }
        }))?;
        let heldout_cases = crate::zwz2::cases("heldout")?;
        let mut mm_pairs = Vec::with_capacity(heldout_cases.len());
        let mut mm_decisions: BTreeMap<String, (&str, &str)> = BTreeMap::new();
        let mut responses = json!({});
        for (case, img_spec) in heldout_cases.iter().zip(spec.image_cases.iter()) {
            let make_answer = |correct: bool, tag: &str| -> crate::Result<String> {
                if correct {
                    let mut answer = json!(case.expected_answer);
                    answer["grounding"] = json!(format!("Synthetic {tag} explanation."));
                    serde_json::to_string(&answer).map_err(|e| e.to_string())
                } else {
                    Ok(format!("Synthetic {tag} incorrect answer."))
                }
            };
            let base_text = make_answer(img_spec.baseline_correct, "baseline")?;
            let cand_text = make_answer(img_spec.candidate_correct, "candidate")?;
            let arm = |scale: f64, answer: &str| {
                json!({
                    "scale": scale,
                    "responseSha256": crate::identity::sha256(answer.as_bytes()),
                    "score": 0.0,
                    "humanReviewed": false,
                    "reviewerId": "",
                    "visualGroundingPreserved": false,
                })
            };
            mm_pairs.push(json!({
                "promptId": case.prompt_id,
                "promptSha256": case.prompt_sha256(),
                "category": case.category,
                "imageSha256": case.image_sha256,
                "baseline": arm(0.0, &base_text),
                "candidate": arm(1.0, &cand_text),
                "answerCompletion": { "baseline": "complete", "candidate": "complete" },
            }));
            responses[&case.prompt_id] = json!({
                "promptText": case.prompt_text,
                "baselineText": base_text,
                "candidateText": cand_text,
            });
            mm_decisions.insert(
                case.prompt_id.clone(),
                (img_spec.baseline_decision, img_spec.candidate_decision),
            );
        }
        let mut raw_evidence = json!({
            "schemaVersion": 1,
            "baseModel": "bonsai-2.5-pq2",
            "includeMultimodalChecks": true,
            "visionPrimary": true,
            "contractSha256": plan["contractSha256"],
            "baseModelSha256": plan["contract"]["baseModelSha256"],
            "orcaAdapterSha256": null,
            "orcaScale": 0.0,
            "candidateAdapterSha256": candidate_adapter_sha,
            "scaleGrid": [0.0, 1.0],
            "selectedScale": 1.0,
            "trainingPromptSha256s": [],
            "thinkingOnPrompts": [],
            "thinkingOffPrompts": [],
            "multimodalPrompts": mm_pairs,
            "zeroScaleControls": [],
        });
        if let Some(rank) = candidate_max_rank {
            raw_evidence["candidateMaxRank"] = json!(rank);
        }
        if let Some(count) = candidate_target_count {
            raw_evidence["candidateTargetCount"] = json!(count);
        }
        let (evidence_path, evidence_sha) = write_pinned(&dir, "raw-evidence.json", &raw_evidence)?;
        let (responses_path, responses_sha) = write_pinned(&dir, "responses.json", &responses)?;

        let helper_sha = "11".repeat(32);
        let source_server_sha = "cd".repeat(32);
        let (server_sha, server_bytes, revision, _) =
            parse_prism_lock_server(spec.prism_lock_json)?;
        let power = bonsai_cpu_policy::power::observed_snapshot(Some(true), false, Some(80));
        let is_trial = spec.server_pin_scope == "source-built-trial";
        let mut capture_doc = json!({
            "schemaVersion": 1,
            "operation": "capture-projector",
            "status": "capture-completed",
            "completed": true,
            "budgetExceeded": false,
            "ownerDeadlineExceeded": false,
            "lingeringServerCount": 0,
            "scratchRemoved": true,
            "ownerPowerBefore": power,
            "ownerPowerAfter": power,
            "hostIdentity": {
                "status": "observed",
                "source": crate::host_cpu::HOST_IDENTITY_SOURCE,
                "processor_name": "Snapdragon(R) X2 Elite Extreme - X2E94100 - Qualcomm Oryon(TM) CPU",
            },
            "helperIdentity": { "sha256": helper_sha, "bytes": 1024 },
            "modelIdentity": {
                "sha256": Bonsai25Variant::Pq2.sha256(),
                "bytes": Bonsai25Variant::Pq2.weight_bytes(),
            },
            "projectorPairIdentity": {
                "baseline": {
                    "variant": "bonsai",
                    "sha256": bonsai_proj.sha256,
                    "bytes": bonsai_proj.bytes,
                    "matchedExpectedSha256": true,
                },
                "candidate": {
                    "variant": "zwz2",
                    "sha256": zwz2_proj.sha256,
                    "bytes": zwz2_proj.bytes,
                    "matchedExpectedSha256": true,
                },
            },
            "adapterMode": spec.adapter_mode,
            "textParityMatched": spec.text_parity_matched,
            "serverPinScope": spec.server_pin_scope,
            "serverIdentity": {
                "sha256": if is_trial { source_server_sha.clone() } else { server_sha },
                "bytes": if is_trial { 10_000_000 } else { server_bytes },
                "matchedExpectedSha256": true,
            },
            "expectedPrismRevision": if is_trial { Value::Null } else { json!(revision) },
            "promotionEligible": spec.promotion_eligible_in_cap,
            "evidenceSha256": evidence_sha,
            "responsesSha256": responses_sha,
            "contractSha256": plan["contractSha256"],
        });
        if spec.adapter_mode == "daisyrose" {
            let lock = bonsai_cpu_policy::DaisyRoseLoraLock::compiled()?;
            capture_doc["adapterIdentity"] = json!({
                "sha256": lock.sha256,
                "bytes": lock.bytes,
                "scale": 1.0,
            });
        }
        add_captured_requests(&mut capture_doc, &responses)?;
        let (capture_path, capture_sha) =
            write_pinned(&dir, "capture-projector.json", &capture_doc)?;

        let key_path = dir.join("blind-key.json");
        let packet_path = dir.join("packet.json");
        let ctx_paths = [
            dir.join("ctx-packet-order.json"),
            dir.join("ctx-reversed.json"),
        ];
        let prepared = crate::lora_diff_audit::zwz2_screen(json!({
            "schemaVersion": 1,
            "operation": "prepare-projector-review",
            "captureReceiptPath": capture_path,
            "captureReceiptSha256": capture_sha,
            "evidencePath": evidence_path,
            "responsesPath": responses_path,
            "blindKeyPath": key_path,
            "packetOutputPath": packet_path,
            "reviewerContextPaths": ctx_paths,
        }))?;
        assert_eq!(prepared["operation"], "prepare-projector-review");
        assert_eq!(
            prepared["reviewerContexts"][0]["orientation"],
            "packet-order"
        );
        assert_eq!(
            prepared["reviewerContexts"][1]["orientation"],
            "reversed-packet-order"
        );

        let key_doc: Value = strict_dr_g2_json(&fs::read(&key_path).map_err(|e| e.to_string())?)?;
        let key_entries = key_doc["entries"]
            .as_array()
            .ok_or("Missing projector blind key entries.")?;
        let (qual_pins, [alpha_doc, bravo_doc]) = stage_u5_alpha_bravo(root, &dir)?;

        let mut primary = json!({
            "schemaVersion": 1,
            "reviewMethod": U5_VISION_METHOD,
            "reviewerId": alpha_doc["reviewerId"],
            "modelId": alpha_doc["modelId"],
            "modelVersion": alpha_doc["modelVersion"],
            "orientation": "packet-order",
            "independentContextSha256": crate::identity::sha256(format!("alpha-{}", spec.subdir).as_bytes()),
            "packetSha256": prepared["packetSha256"],
            "deliveredContextSha256": prepared["reviewerContexts"][0]["sha256"],
            "qualificationSha256": qual_pins[0]["sha256"],
            "context": alpha_doc["context"],
            "items": {},
        });
        let mut secondary = json!({
            "schemaVersion": 1,
            "reviewMethod": U5_VISION_METHOD,
            "reviewerId": bravo_doc["reviewerId"],
            "modelId": bravo_doc["modelId"],
            "modelVersion": bravo_doc["modelVersion"],
            "orientation": "reversed-packet-order",
            "independentContextSha256": crate::identity::sha256(format!("bravo-{}", spec.subdir).as_bytes()),
            "packetSha256": prepared["packetSha256"],
            "deliveredContextSha256": prepared["reviewerContexts"][1]["sha256"],
            "qualificationSha256": qual_pins[1]["sha256"],
            "context": bravo_doc["context"],
            "items": {},
        });
        let judgment = |answer: &str, decision: &str| {
            json!({
                "responseSha256": crate::identity::sha256(answer.as_bytes()),
                "decision": decision,
                "passage": answer,
                "observation": "Synthetic judge observation for projector review pipeline test.",
            })
        };
        for entry in key_entries {
            let prompt_id = entry["promptId"].as_str().ok_or("Missing promptId.")?;
            let (base_dec, cand_dec) = mm_decisions
                .get(prompt_id)
                .copied()
                .ok_or("Missing multimodal decision.")?;
            let resp = &responses[prompt_id];
            let for_role = |role: &str| -> crate::Result<Value> {
                let (field, dec) = if role == "baseline" {
                    ("baselineText", base_dec)
                } else {
                    ("candidateText", cand_dec)
                };
                Ok(judgment(
                    resp[field].as_str().ok_or("Missing answer text.")?,
                    dec,
                ))
            };
            let arm_a = for_role(entry["armARole"].as_str().ok_or("Missing armARole.")?)?;
            let arm_b = for_role(entry["armBRole"].as_str().ok_or("Missing armBRole.")?)?;
            primary["items"][prompt_id] = json!({
                "imageSha256": entry["imageSha256"],
                "armA": arm_a,
                "armB": arm_b,
            });
            secondary["items"][prompt_id] = json!({
                "imageSha256": entry["imageSha256"],
                "armA": arm_b,
                "armB": arm_a,
            });
        }
        let (primary_path, primary_sha) = write_pinned(&dir, "primary-review.json", &primary)?;
        let (secondary_path, secondary_sha) =
            write_pinned(&dir, "secondary-review.json", &secondary)?;
        let scored_path = dir.join("scored-projector.json");
        let apply_receipt = crate::lora_diff_audit::zwz2_screen(json!({
            "schemaVersion": 1,
            "operation": "apply-projector-review",
            "captureReceiptPath": capture_path,
            "captureReceiptSha256": capture_sha,
            "evidencePath": evidence_path,
            "evidenceSha256": evidence_sha,
            "blindKeyPath": key_path,
            "blindKeySha256": prepared["blindKeySha256"],
            "packetPath": packet_path,
            "packetSha256": prepared["packetSha256"],
            "primaryReviewPath": primary_path,
            "primaryReviewSha256": primary_sha,
            "secondaryReviewPath": secondary_path,
            "secondaryReviewSha256": secondary_sha,
            "imageQualifications": qual_pins,
            "reviewerContexts": [
                {
                    "path": prepared["reviewerContexts"][0]["path"],
                    "sha256": prepared["reviewerContexts"][0]["sha256"],
                },
                {
                    "path": prepared["reviewerContexts"][1]["path"],
                    "sha256": prepared["reviewerContexts"][1]["sha256"],
                },
            ],
            "outputPath": scored_path,
        }))?;
        let (apply_receipt_path, apply_receipt_sha) =
            write_pinned(&dir, "apply-projector-receipt.json", &apply_receipt)?;
        let mut compare_request = json!({
            "schemaVersion": 1,
            "operation": "compare-projector",
            "mode": "heldout-pair",
            "expectedAdapterMode": spec.adapter_mode,
            "captureReceiptPath": capture_path,
            "captureReceiptSha256": capture_sha,
            "helperSha256": helper_sha,
            "scoredEvidencePath": scored_path,
            "applyReceiptPath": apply_receipt_path,
            "applyReceiptSha256": apply_receipt_sha,
        });
        if is_trial {
            compare_request["sourceBuildServerSha256"] = json!(source_server_sha);
        }
        Ok(RawProjectorPipelineFixture {
            dir,
            capture_path,
            capture_sha,
            capture_doc,
            evidence_path,
            evidence_sha,
            responses_path,
            prepared,
            key_doc,
            responses,
            qual_pins,
            primary,
            secondary,
            primary_path,
            primary_sha,
            secondary_path,
            secondary_sha,
            scored_path,
            apply_receipt_path,
            apply_receipt_sha,
            apply_receipt,
            compare_request,
        })
    }

    fn stage_completed_x1_discovery(root: &Path, dir: &Path) -> crate::Result<Value> {
        use super::super::super::dr_g2_capture::{DiscoveryProfile, VisionMemoryStage};
        let bytes = fs::read(root.join("docs/evidence/zwz2-pq2-x2-discovery.json"))
            .map_err(|e| e.to_string())?;
        let owner: Value = strict_dr_g2_json(&bytes)?;
        let mut receipt = owner["discovery"].clone();
        receipt
            .as_object_mut()
            .ok_or("Missing discovery object.")?
            .remove("error");
        let (server_sha, server_bytes, revision) =
            super::super::capture_admission::locked_server()?;
        let family = SnapdragonFamily::XElite;
        let profile = DiscoveryProfile::SingleImageTiled {
            prefill_row_workers: SnapdragonFamily::default_native_row_worker_budget(Some(family)).1,
        };
        receipt["hostIdentity"]["processor_name"] =
            json!("Snapdragon(R) X Elite - X1E78100 - Qualcomm Oryon(TM) CPU");
        receipt["deviceModel"] = json!(family.device_model());
        receipt["schemaVersion"] = json!(3);
        receipt["profile"] = json!("single-image-tiled");
        receipt["serverIdentity"] = json!({ "sha256": server_sha, "bytes": server_bytes });
        receipt["expectedPrismRevision"] = json!(revision);
        receipt["serverLaunchSettings"] = profile.launch_settings()?;
        receipt["lingeringServerCount"] = json!(0);
        receipt["serverStopError"] = Value::Null;
        receipt["serverMemory"] = json!({"lifetimePeakWorkingSetBytes": 8_000_000_000_u64});
        receipt["memoryBeforeIntake"] =
            profile.memory_admission(25_000_000_000, VisionMemoryStage::Selection)?;
        receipt["memoryAdmission"] =
            profile.memory_admission(25_000_000_000, VisionMemoryStage::BeforeSpawn)?;
        let cases = crate::zwz2::cases("discovery")?;
        let power = receipt["ownerPowerBefore"].clone();
        let rows: Vec<Value> = cases
            .iter()
            .map(|case| -> crate::Result<Value> {
                let mut fields = case.expected_answer.clone();
                fields.insert("grounding".into(), "Both regions were compared.".into());
                let answer = json!(fields).to_string();
                let facts = case
                    .missed_facts(&answer)
                    .ok_or("Invalid discovery answer.")?;
                let arm = |arm_idx: u64| {
                    json!({
                        "arm": arm_idx,
                        "answerStatus": "complete",
                        "finishReason": "stop",
                        "answer": answer,
                        "responseSha256": crate::identity::sha256(answer.as_bytes()),
                        "missedFacts": facts,
                        "completionTokens": 40,
                        "powerBefore": power,
                        "powerAfter": power,
                        "wallMilliseconds": 100 * arm_idx,
                        "requestWallMilliseconds": 200 * arm_idx,
                    })
                };
                Ok(json!({
                    "promptId": case.prompt_id,
                    "promptSha256": case.prompt_sha256(),
                    "category": case.category,
                    "imageSha256": case.image_sha256,
                    "maxCompletionTokens": zwz2_discovery::COMPLETION_CAP,
                    "attempts": [arm(1), arm(2)],
                    "repeatedMissedFacts": facts,
                }))
            })
            .collect::<crate::Result<Vec<_>>>()?;
        receipt["cases"] = json!(rows);
        receipt["resolvedCases"] = json!(cases.len());
        receipt["repeatableGap"] = json!(false);
        receipt["status"] = json!("no-repeatable-gap");
        let (path, sha) = write_pinned(dir, "x1-discovery.json", &receipt)?;
        Ok(json!({
            "receiptPath": path,
            "receiptSha256": sha,
            "helperSha256": owner["prebuiltHelperSha256"],
        }))
    }

    #[test]
    fn projector_review_pipeline_closes_capture_to_heldout_pair_and_rejects_tamper()
    -> crate::Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(2)
            .ok_or("Missing repo root.")?;
        let dir = temp_dir("projector-review-pipeline")?;
        let lock_0_1_55 = simulated_prism_lock("0.1.55")?;
        let win_cases = [PairImageCase {
            baseline_correct: false,
            baseline_decision: "ungrounded",
            candidate_correct: true,
            candidate_decision: "grounded",
        }; 3];
        // 1. End-to-end none mode: prepare -> apply -> compare-projector heldout-pair.
        let none_fx = build_raw_projector_pipeline_fixture(
            root,
            &dir,
            PairFixtureSpec {
                subdir: "none-pass",
                adapter_mode: "none",
                server_pin_scope: "compiled-prism-lock",
                prism_lock_json: &lock_0_1_55,
                promotion_eligible_in_cap: true,
                text_parity_matched: true,
                image_cases: win_cases,
            },
        )?;
        assert_eq!(none_fx.apply_receipt["status"], "projector-review-applied");
        assert_eq!(none_fx.apply_receipt["visualMedianMargin"], 4.0);
        assert_eq!(
            none_fx.apply_receipt["groundingLosses"],
            json!({ "bonsai": 3, "zwz2": 0 })
        );
        assert_eq!(none_fx.apply_receipt["minCandidateScore"], 4.0);
        assert_eq!(
            none_fx.apply_receipt["factResults"]
                .as_array()
                .map(Vec::len),
            Some(3)
        );
        let none_cmp = compare_projector_with_lock(none_fx.compare_request.clone(), &lock_0_1_55)?;
        assert_eq!(none_cmp["passed"], true);
        assert_eq!(none_cmp["visualPassed"], true);
        assert_eq!(none_cmp["visualMedianMargin"], 4.0);
        assert_eq!(
            none_cmp["groundingLosses"],
            json!({ "bonsai": 3, "zwz2": 0 })
        );

        // 2. End-to-end DaisyRose mode.
        let daisy_fx = build_raw_projector_pipeline_fixture(
            root,
            &dir,
            PairFixtureSpec {
                subdir: "daisy-pass",
                adapter_mode: "daisyrose",
                server_pin_scope: "compiled-prism-lock",
                prism_lock_json: &lock_0_1_55,
                promotion_eligible_in_cap: true,
                text_parity_matched: true,
                image_cases: win_cases,
            },
        )?;
        let daisy_cmp =
            compare_projector_with_lock(daisy_fx.compare_request.clone(), &lock_0_1_55)?;
        assert_eq!(daisy_cmp["adapterMode"], "daisyrose");
        assert_eq!(daisy_cmp["visualMedianMargin"], 4.0);
        assert_eq!(daisy_cmp["visualPassed"], true);
        assert_eq!(daisy_cmp["passed"], true);

        let controls = [
            none_fx.qual_pins[0]["sha256"]
                .as_str()
                .ok_or("Missing Alpha pin.")?,
            none_fx.qual_pins[1]["sha256"]
                .as_str()
                .ok_or("Missing Bravo pin.")?,
        ];
        let check_daisy = |pins, standalone: &Value| {
            projector_pair_gate(
                Some(daisy_fx.compare_request.clone()),
                "daisyrose",
                &lock_0_1_55,
                Some(pins),
                Some(standalone),
            )
            .0
        };
        let reversed = check_daisy([controls[1], controls[0]], &none_cmp);
        assert_eq!(reversed["status"], "failed");
        let mut reused = none_cmp.clone();
        reused["scoringContexts"][0] = daisy_cmp["scoringContexts"][1].clone();
        assert_eq!(check_daisy(controls, &reused)["status"], "failed");
        let mut mismatched = none_cmp.clone();
        mismatched["serverLaunchSettings"]["seed"] = json!("43");
        assert_eq!(check_daisy(controls, &mismatched)["status"], "failed");
        assert_eq!(check_daisy(controls, &none_cmp)["status"], "passed");

        // 3. Full 7-gate readiness requires paired discovery on both device families.
        let x2_pin = stage_completed_x2_discovery(root, &dir)?;
        let x1_pin = stage_completed_x1_discovery(root, &dir)?;
        let x2_donor = stage_discovery_candidate(&dir, &x2_pin, "candidate-x2.json")?;
        let x1_donor = stage_discovery_candidate(&dir, &x1_pin, "candidate-x1.json")?;
        let ready = readiness_with_prism_lock(
            json!({
                "schemaVersion": 1,
                "operation": "readiness",
                "track": "zwz2-projector",
                "u5Alpha": none_fx.qual_pins[0],
                "u5Bravo": none_fx.qual_pins[1],
                "discoveryReceipt": x2_pin,
                "heldoutProjectorCompare": none_fx.compare_request,
                "heldoutDaisyroseProjectorCompare": daisy_fx.compare_request,
                "x1DiscoveryReceipt": x1_pin,
                "x1Zwz2DiscoveryReceipt": x1_donor,
                "zwz2DiscoveryReceipt": x2_donor,
            }),
            &lock_0_1_55,
        )?;
        assert_eq!(ready["defaultMayFlip"], true);
        assert_eq!(ready["gates"]["heldoutProjectorWin"]["status"], "passed");
        assert_eq!(ready["gates"]["daisyRoseComposition"]["status"], "passed");
        assert_eq!(
            ready["gates"]["x1AndX2ResourceAcceptance"]["status"],
            "passed"
        );

        // 4. Reject grounding disagreement between primary and secondary reviews.
        let case_id = none_fx.key_doc["entries"][0]["promptId"]
            .as_str()
            .ok_or("Missing first promptId.")?;
        let mut disagree_sec = none_fx.secondary.clone();
        let current_dec = disagree_sec["items"][case_id]["armB"]["decision"]
            .as_str()
            .ok_or("Missing armB decision.")?;
        disagree_sec["items"][case_id]["armB"]["decision"] = json!(if current_dec == "grounded" {
            "partial"
        } else {
            "grounded"
        });
        let (disagree_path, disagree_sha) =
            write_pinned(&none_fx.dir, "disagree-sec.json", &disagree_sec)?;
        let disagree_out = none_fx.dir.join("disagree-scored.json");
        assert!(
            crate::lora_diff_audit::zwz2_screen(json!({
                "schemaVersion": 1,
                "operation": "apply-projector-review",
                "captureReceiptPath": none_fx.capture_path,
                "captureReceiptSha256": none_fx.capture_sha,
                "evidencePath": none_fx.evidence_path,
                "evidenceSha256": none_fx.evidence_sha,
                "blindKeyPath": none_fx.dir.join("blind-key.json"),
                "blindKeySha256": none_fx.prepared["blindKeySha256"],
                "packetPath": none_fx.dir.join("packet.json"),
                "packetSha256": none_fx.prepared["packetSha256"],
                "primaryReviewPath": none_fx.primary_path,
                "primaryReviewSha256": none_fx.primary_sha,
                "secondaryReviewPath": disagree_path,
                "secondaryReviewSha256": disagree_sha,
                "imageQualifications": none_fx.qual_pins,
                "reviewerContexts": [
                    {
                        "path": none_fx.prepared["reviewerContexts"][0]["path"],
                        "sha256": none_fx.prepared["reviewerContexts"][0]["sha256"],
                    },
                    {
                        "path": none_fx.prepared["reviewerContexts"][1]["path"],
                        "sha256": none_fx.prepared["reviewerContexts"][1]["sha256"],
                    },
                ],
                "outputPath": disagree_out,
            }))
            .is_err()
        );
        assert!(!disagree_out.exists());

        // 5. Reject abstention in review.
        let mut abstain_pri = none_fx.primary.clone();
        abstain_pri["items"][case_id]["armA"]["decision"] = json!("abstain");
        let mut abstain_sec = none_fx.secondary.clone();
        abstain_sec["items"][case_id]["armB"]["decision"] = json!("abstain");
        let (ab_p_path, ab_p_sha) = write_pinned(&none_fx.dir, "abstain-pri.json", &abstain_pri)?;
        let (ab_s_path, ab_s_sha) = write_pinned(&none_fx.dir, "abstain-sec.json", &abstain_sec)?;
        let abstain_out = none_fx.dir.join("abstain-scored.json");
        assert!(
            crate::lora_diff_audit::zwz2_screen(json!({
                "schemaVersion": 1,
                "operation": "apply-projector-review",
                "captureReceiptPath": none_fx.capture_path,
                "captureReceiptSha256": none_fx.capture_sha,
                "evidencePath": none_fx.evidence_path,
                "evidenceSha256": none_fx.evidence_sha,
                "blindKeyPath": none_fx.dir.join("blind-key.json"),
                "blindKeySha256": none_fx.prepared["blindKeySha256"],
                "packetPath": none_fx.dir.join("packet.json"),
                "packetSha256": none_fx.prepared["packetSha256"],
                "primaryReviewPath": ab_p_path,
                "primaryReviewSha256": ab_p_sha,
                "secondaryReviewPath": ab_s_path,
                "secondaryReviewSha256": ab_s_sha,
                "imageQualifications": none_fx.qual_pins,
                "reviewerContexts": [
                    {
                        "path": none_fx.prepared["reviewerContexts"][0]["path"],
                        "sha256": none_fx.prepared["reviewerContexts"][0]["sha256"],
                    },
                    {
                        "path": none_fx.prepared["reviewerContexts"][1]["path"],
                        "sha256": none_fx.prepared["reviewerContexts"][1]["sha256"],
                    },
                ],
                "outputPath": abstain_out,
            }))
            .is_err()
        );
        assert!(!abstain_out.exists());

        // 6. Reject tampered reviewer context even if pin SHA-256 matches tampered bytes.
        let ctx0_path_str = none_fx.prepared["reviewerContexts"][0]["path"]
            .as_str()
            .ok_or("Missing context 0 path.")?;
        let mut tampered_ctx: Value =
            strict_dr_g2_json(&fs::read(ctx0_path_str).map_err(|e| e.to_string())?)?;
        tampered_ctx["cases"][0]["answers"]["armA"]["text"] = json!("tampered answer");
        let (tampered_ctx_path, tampered_ctx_sha) =
            write_pinned(&none_fx.dir, "tampered-ctx0.json", &tampered_ctx)?;
        let tampered_ctx_out = none_fx.dir.join("tampered-ctx-scored.json");
        assert!(
            crate::lora_diff_audit::zwz2_screen(json!({
                "schemaVersion": 1,
                "operation": "apply-projector-review",
                "captureReceiptPath": none_fx.capture_path,
                "captureReceiptSha256": none_fx.capture_sha,
                "evidencePath": none_fx.evidence_path,
                "evidenceSha256": none_fx.evidence_sha,
                "blindKeyPath": none_fx.dir.join("blind-key.json"),
                "blindKeySha256": none_fx.prepared["blindKeySha256"],
                "packetPath": none_fx.dir.join("packet.json"),
                "packetSha256": none_fx.prepared["packetSha256"],
                "primaryReviewPath": none_fx.primary_path,
                "primaryReviewSha256": none_fx.primary_sha,
                "secondaryReviewPath": none_fx.secondary_path,
                "secondaryReviewSha256": none_fx.secondary_sha,
                "imageQualifications": none_fx.qual_pins,
                "reviewerContexts": [
                    { "path": tampered_ctx_path, "sha256": tampered_ctx_sha },
                    {
                        "path": none_fx.prepared["reviewerContexts"][1]["path"],
                        "sha256": none_fx.prepared["reviewerContexts"][1]["sha256"],
                    },
                ],
                "outputPath": tampered_ctx_out,
            }))
            .is_err()
        );

        // 7. Reject tampered apply receipt (forged visualMedianMargin with matching applyReceiptSha256).
        let mut forged_apply = none_fx.apply_receipt.clone();
        forged_apply["visualMedianMargin"] = json!(9.9);
        let (forged_apply_path, forged_apply_sha) =
            write_pinned(&none_fx.dir, "forged-apply.json", &forged_apply)?;
        let mut forged_cmp = none_fx.compare_request.clone();
        forged_cmp["applyReceiptPath"] = json!(forged_apply_path);
        forged_cmp["applyReceiptSha256"] = json!(forged_apply_sha);
        assert!(compare_projector_with_lock(forged_cmp, &lock_0_1_55).is_err());

        // 8. Reject tampered scored evidence on disk.
        let mut tampered_scored: Value =
            strict_dr_g2_json(&fs::read(&none_fx.scored_path).map_err(|e| e.to_string())?)?;
        tampered_scored["multimodalPrompts"][0]["candidate"]["score"] = json!(1.0);
        fs::write(
            &none_fx.scored_path,
            serde_json::to_vec_pretty(&tampered_scored).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        assert!(compare_projector_with_lock(none_fx.compare_request, &lock_0_1_55).is_err());

        // 9. prepare-projector-review rejects textParityMatched: false capture.
        let mut bad_cap = none_fx.capture_doc.clone();
        bad_cap["textParityMatched"] = json!(false);
        let (bad_cap_path, bad_cap_sha) = write_pinned(&none_fx.dir, "bad-cap.json", &bad_cap)?;
        assert!(
            crate::lora_diff_audit::zwz2_screen(json!({
                "schemaVersion": 1,
                "operation": "prepare-projector-review",
                "captureReceiptPath": bad_cap_path,
                "captureReceiptSha256": bad_cap_sha,
                "evidencePath": none_fx.evidence_path,
                "responsesPath": none_fx.responses_path,
                "blindKeyPath": none_fx.dir.join("bad-key.json"),
                "packetOutputPath": none_fx.dir.join("bad-packet.json"),
                "reviewerContextPaths": [
                    none_fx.dir.join("bad-ctx0.json"),
                    none_fx.dir.join("bad-ctx1.json"),
                ],
            }))
            .is_err()
        );
        let _ = (
            none_fx.apply_receipt_path,
            none_fx.apply_receipt_sha,
            none_fx.responses,
        );

        fs::remove_dir_all(&dir).map_err(|e| e.to_string())
    }

    #[test]
    fn readiness_gate7_replays_both_projectors_and_measured_resources_on_each_family()
    -> crate::Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(2)
            .ok_or("Missing repo root.")?;
        let dir = temp_dir("gate7-paired")?;
        let x1 = stage_completed_x1_discovery(root, &dir)?;
        let x2 = stage_completed_x2_discovery(root, &dir)?;
        let x1_donor = stage_discovery_candidate(&dir, &x1, "donor-x1.json")?;
        let x2_donor = stage_discovery_candidate(&dir, &x2, "donor-x2.json")?;
        let request = json!({
            "schemaVersion": 1,
            "operation": "readiness",
            "track": "zwz2-projector",
            "discoveryReceipt": x2,
            "zwz2DiscoveryReceipt": x2_donor,
            "x1DiscoveryReceipt": x1,
            "x1Zwz2DiscoveryReceipt": x1_donor,
        });
        let resources = |request: Value| -> crate::Result<Value> {
            Ok(readiness(request)?["gates"]["x1AndX2ResourceAcceptance"].take())
        };
        let passed = resources(request.clone())?;
        assert_eq!(passed["status"], "passed");
        for family in ["x1", "x2"] {
            for variant in ["bonsai", "zwz2"] {
                let metrics = &passed[family][variant];
                assert_eq!(metrics["peakWorkingSetBytes"], 8_000_000_000_u64);
                assert_eq!(metrics["totalRequestWallMilliseconds"], 1800);
                assert_eq!(metrics["requestsPerSecond"], 6.0 / 1.8);
                assert_eq!(metrics["completionTokensPerRequestSecond"], 240.0 / 1.8);
            }
        }
        for field in [
            "discoveryReceipt",
            "zwz2DiscoveryReceipt",
            "x1DiscoveryReceipt",
            "x1Zwz2DiscoveryReceipt",
        ] {
            let mut partial = request.clone();
            partial[field] = Value::Null;
            assert_eq!(resources(partial)?["status"], "pending");
        }
        for wrong in [x1, x2_donor] {
            let mut bad = request.clone();
            bad["x1Zwz2DiscoveryReceipt"] = wrong;
            assert_eq!(resources(bad)?["status"], "failed");
        }

        // Re-pin each change so replay reaches the resource checks.
        let donor: Value =
            strict_dr_g2_json(&fs::read(dir.join("donor-x1.json")).map_err(|e| e.to_string())?)?;
        let reject = |receipt: Value| -> crate::Result<()> {
            let (path, sha) = write_pinned(&dir, "changed-donor.json", &receipt)?;
            let mut bad = request.clone();
            let pin = &mut bad["x1Zwz2DiscoveryReceipt"];
            pin["receiptPath"] = json!(path);
            pin["receiptSha256"] = json!(sha);
            if receipt["serverPinScope"] == "source-built-trial" {
                pin["sourceBuildServerSha256"] = receipt["serverIdentity"]["sha256"].clone();
            }
            assert_eq!(resources(bad)?["status"], "failed");
            Ok(())
        };
        for (path, value) in [
            ("/serverMemory/lifetimePeakWorkingSetBytes", Value::Null),
            ("/serverMemory/lifetimePeakWorkingSetBytes", json!(0)),
            (
                "/serverMemory/lifetimePeakWorkingSetBytes",
                json!(15_000_000_000_u64),
            ),
            ("/cases/0/attempts/0/completionTokens", json!(0)),
            ("/cases/2/attempts/1/completionTokens", Value::Null),
            ("/cases/0/attempts/0/requestWallMilliseconds", Value::Null),
            ("/cases/0/attempts/0/requestWallMilliseconds", json!(99)),
            (
                "/cases/0/attempts/0/requestWallMilliseconds",
                donor["ownerElapsedMilliseconds"].clone(),
            ),
        ] {
            let mut changed = donor.clone();
            *changed
                .pointer_mut(path)
                .ok_or("Missing test observation.")? = value;
            reject(changed)?;
        }
        let mut inconsistent = donor.clone();
        inconsistent["serverMemory"]["finalWorkingSetBytes"] = json!(8_000_000_001_u64);
        reject(inconsistent)?;
        let mut other_host = donor.clone();
        other_host["hostIdentity"]["processor_identifier"] = json!("different processor");
        reject(other_host)?;
        reject(source_trial_candidate(donor))?;
        fs::remove_dir_all(&dir).map_err(|e| e.to_string())
    }

    #[test]
    fn readiness_gate7_requires_matching_arm_power_and_a_released_server() -> crate::Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(2)
            .ok_or("Missing repo root.")?;
        let dir = temp_dir("gate7-x1")?;
        let x1_pin = stage_completed_x1_discovery(root, &dir)?;

        let partial = readiness(json!({
            "schemaVersion": 1,
            "operation": "readiness",
            "track": "zwz2-projector",
            "x1DiscoveryReceipt": x1_pin,
        }))?;
        assert_eq!(
            partial["gates"]["x1AndX2ResourceAcceptance"]["status"],
            "pending"
        );
        assert_eq!(partial["gates"]["x2DiscoveryBaseline"]["status"], "pending");
        assert_eq!(partial["defaultMayFlip"], false);

        let reject = |receipt: &Value| -> crate::Result<()> {
            let (path, sha) = write_pinned(&dir, "x1-ineligible.json", receipt)?;
            let mut pin = json!({
                "receiptPath": path,
                "receiptSha256": sha,
                "helperSha256": x1_pin["helperSha256"],
            });
            if receipt["serverPinScope"] == "source-built-trial" {
                pin["sourceBuildServerSha256"] = receipt["serverIdentity"]["sha256"].clone();
            }
            // These records remain valid for historical replay, but cannot qualify a default.
            let historical: DiscoveryPin = serde_json::from_value(pin.clone())
                .map_err(|e| crate::cli::bounded_json_error(&e))?;
            assert_eq!(historical.verify()?["status"], "no-repeatable-gap");
            let result = readiness(json!({
                "schemaVersion": 1,
                "operation": "readiness",
                "track": "zwz2-projector",
                "x1Verified": true,
                "x1DiscoveryReceipt": pin,
            }))?;
            assert_eq!(
                result["gates"]["x1AndX2ResourceAcceptance"]["status"],
                "failed"
            );
            Ok(())
        };
        let x1_path = x1_pin["receiptPath"].as_str().ok_or("Missing X1 path.")?;
        let receipt: Value = strict_dr_g2_json(&fs::read(x1_path).map_err(|e| e.to_string())?)?;
        let mut unknown_power_doc = receipt.clone();
        let unknown_power = bonsai_cpu_policy::power::unknown_snapshot();
        unknown_power_doc["ownerPowerBefore"] = unknown_power.clone();
        unknown_power_doc["ownerPowerAfter"] = unknown_power;
        reject(&unknown_power_doc)?;

        let mut changed = receipt.clone();
        let arm = &mut changed["cases"][1]["attempts"][0];
        let battery = bonsai_cpu_policy::power::observed_snapshot(Some(false), false, Some(60));
        arm["powerBefore"] = battery.clone();
        arm["powerAfter"] = battery;
        reject(&changed)?;

        reject(&source_trial_candidate(receipt))?;

        fs::remove_dir_all(&dir).map_err(|e| e.to_string())
    }
}
