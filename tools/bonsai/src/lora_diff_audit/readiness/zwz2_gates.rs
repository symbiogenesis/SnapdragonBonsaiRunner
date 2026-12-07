//! Fail-closed ZwZ2 tokenizer, projector, composition, and master readiness gates.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use bonsai_cpu_policy::{Bonsai25Variant, VisionProjector, ZWZ2_MMPROJ_LOCK, hardware::SnapdragonFamily};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{
    BaseModelProfile, DrG2AppliedReviewReceipt, DrG2Evidence, DrG2PromotionReview,
    MAX_DR_G2_EVIDENCE_BYTES, read_dr_g2_evidence_with_sha256, score_dr_g2_evidence,
    strict_dr_g2_json, verify_dr_g2_digest, zwz2_discovery::DiscoveryPin,
};

const PRISM_LOCK: &str = include_str!("../../../../../config/prism-inference.lock.json");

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
            _ => return Err("Unsupported replay-tokenizer mode; expected 'reference' or 'pq2'.".into()),
        };
        if !valid {
            return Err(format!("Tokenizer receipt operation '{op}' disagrees with requested mode '{mode}'."));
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
                return Err("Tokenizer reference allCaseIdsMatch disagrees with case digests.".into());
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
            if payload["modelSha256"] != pq2.sha256() || payload["modelBytes"] != pq2.weight_bytes() {
                return Err("PQ2 tokenizer receipt model identity differs from locked Bonsai 2.5 PQ2.".into());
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
                let matches_donor = count == expected.donor_tokens && sha == expected.donor_ids_sha256;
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
        other => Err(format!("Unsupported tokenizer receipt operation '{other}'.")),
    }
}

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
struct ProjectorDiscoveryInput {
    receipt_path: PathBuf,
    receipt_sha256: String,
    helper_sha256: String,
    #[serde(default)]
    source_build_server_sha256: Option<String>,
}

impl ProjectorDiscoveryInput {
    fn verify_and_read(&self, expected_projector: VisionProjector) -> crate::Result<(Value, Value)> {
        let pin_json = json!({
            "receiptPath": self.receipt_path,
            "receiptSha256": self.receipt_sha256,
            "helperSha256": self.helper_sha256,
            "sourceBuildServerSha256": self.source_build_server_sha256,
        });
        let pin: DiscoveryPin = serde_json::from_value(pin_json)
            .map_err(|e| crate::cli::bounded_json_error(&e))?;
        let summary = pin.verify()?;
        if summary["status"] == "unresolved" || summary["repeatableGap"].is_null() {
            return Err("Projector discovery comparison requires completed discovery receipts.".into());
        }
        let doc = read_verified_json(
            &self.receipt_path,
            &self.receipt_sha256,
            "discovery receipt",
        )?;
        let receipt = doc.get("discovery").unwrap_or(&doc).clone();
        let actual_variant = receipt
            .get("projectorVariant")
            .and_then(Value::as_str)
            .unwrap_or("bonsai");
        if actual_variant != expected_projector.as_str() {
            return Err(format!(
                "Expected projectorVariant '{}' in discovery receipt, got '{actual_variant}'.",
                expected_projector.as_str()
            ));
        }
        verify_power_pair(&receipt["ownerPowerBefore"], &receipt["ownerPowerAfter"])?;
        Ok((summary, receipt))
    }
}

fn discovery_metrics(receipt: &Value) -> crate::Result<(usize, usize, u64, u64, Vec<Value>)> {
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
                .or_else(|| attempt["requestWallMilliseconds"].as_u64())
                .unwrap_or(0);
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
        .unwrap_or(0);
    Ok((matched_facts, total_facts, total_wall_ms, peak_ws, per_case))
}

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
struct HeldoutProjectorReviewInput {
    review: DrG2PromotionReview,
    projector: VisionProjector,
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
        return Err("Held-out vision capture receipt failed completeness, teardown, or pin checks.".into());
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
    let expected_proj = bonsai_cpu_policy::vision_projector_artifact(receipt_dir, expected_projector)?;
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
        return Err("Comparison requires the same qualified U5 graders in distinct fresh scoring sessions.".into());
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

/// Compare Bonsai vs ZwZ2 Q8_0 vision projectors in discovery-screen or held-out promotion mode.
pub(in super::super) fn compare_projector(request: Value) -> crate::Result<Value> {
    let schema = request["schemaVersion"].as_u64();
    let op = request["operation"].as_str();
    let mode = request["mode"].as_str();
    if schema != Some(1) || op != Some("compare-projector") {
        return Err("Expected schema-1 zwz2-screen compare-projector request.".into());
    }
    match mode {
        Some("discovery-screen") => {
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
            struct Req {
                schema_version: u32,
                operation: String,
                mode: String,
                bonsai: ProjectorDiscoveryInput,
                zwz2: ProjectorDiscoveryInput,
            }
            let req: Req =
                serde_json::from_value(request).map_err(|e| crate::cli::bounded_json_error(&e))?;
            let _ = (req.schema_version, req.operation, req.mode);
            let (bonsai_summary, bonsai_receipt) = req.bonsai.verify_and_read(VisionProjector::Bonsai)?;
            let (zwz2_summary, zwz2_receipt) = req.zwz2.verify_and_read(VisionProjector::Zwz2)?;
            if bonsai_summary["deviceModel"] != zwz2_summary["deviceModel"] {
                return Err("Projector discovery comparison requires the same Snapdragon device family.".into());
            }
            let (b_hits, b_total, b_wall, b_mem, b_cases) = discovery_metrics(&bonsai_receipt)?;
            let (z_hits, z_total, z_wall, z_mem, z_cases) = discovery_metrics(&zwz2_receipt)?;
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
            let mem_delta = i64::try_from(z_mem).unwrap_or(0) - i64::try_from(b_mem).unwrap_or(0);
            Ok(json!({
                "schemaVersion": 1,
                "operation": "compare-projector",
                "mode": "discovery-screen",
                "deviceModel": bonsai_summary["deviceModel"],
                "promotionEligible": false,
                "bonsai": {
                    "receiptSha256": req.bonsai.receipt_sha256,
                    "matchedFacts": b_hits,
                    "totalFacts": b_total,
                    "totalWallMilliseconds": b_wall,
                    "peakWorkingSetBytes": b_mem,
                    "repeatableGap": bonsai_summary["repeatableGap"],
                },
                "zwz2": {
                    "receiptSha256": req.zwz2.receipt_sha256,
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
        Some("heldout-promotion") => {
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
            struct Req {
                schema_version: u32,
                operation: String,
                mode: String,
                bonsai: DrG2PromotionReview,
                zwz2: DrG2PromotionReview,
            }
            let req: Req =
                serde_json::from_value(request).map_err(|e| crate::cli::bounded_json_error(&e))?;
            let _ = (req.schema_version, req.operation, req.mode);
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
        _ => Err("Unsupported compare-projector mode; expected 'discovery-screen' or 'heldout-promotion'.".into()),
    }
}

/// Compare a composed DaisyRose + ZwZ2 adapter against DaisyRose alone, standalone vision, and plain PQ2.
pub(in super::super) fn compare_composition(request: Value) -> crate::Result<Value> {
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
        return Err("Expected valid schema-1 compare-composition request with adapter pins.".into());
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
    super::agent_reviews::require_shared_text_decisions([&composed.evidence, &standalone.evidence])?;

    for (profile, allowed_envelopes) in [
        (&composed, ["npu-friendly"].as_slice()),
        (&daisy, [lock.envelope.as_str()].as_slice()),
        (&standalone, ["residual-writers", "npu-friendly"].as_slice()),
    ] {
        let Some(factors) = profile.factor_profile.as_ref() else {
            return Err("Composition comparison requires candidateFactorProfile on every capture.".into());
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
struct ReadinessFilePin {
    path: PathBuf,
    sha256: String,
}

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
    heldout_donor_compare: Option<Value>,
    #[serde(default)]
    composition_compare: Option<Value>,
    #[serde(default)]
    donor_license_and_revision_verified: bool,
    #[serde(default)]
    dr_c1_verified: bool,
    #[serde(default)]
    x1_verified: bool,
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
        return gate("pending", "U5 Alpha and Bravo qualification pins were not supplied.");
    };
    let req = json!({
        "schemaVersion": 1,
        "operation": "review-controls",
        "alpha": { "path": a.path, "sha256": a.sha256 },
        "bravo": { "path": b.path, "sha256": b.sha256 },
    });
    match super::agent_reviews::replay_controls(req) {
        Ok(res) if res["status"] == "controls-verified" => {
            gate("passed", format!("Verified U5 Alpha/Bravo controls against policy {}.", res["policySha256"].as_str().unwrap_or("")))
        }
        Ok(res) => gate("failed", format!("Unexpected U5 control status: {}", res["status"])),
        Err(err) => gate("failed", err),
    }
}

/// Evaluate all prerequisite gates for flipping on ZwZ2 projector or donor LoRA by default.
pub(in super::super) fn readiness(request: Value) -> crate::Result<Value> {
    let req: ReadinessRequest =
        serde_json::from_value(request).map_err(|e| crate::cli::bounded_json_error(&e))?;
    if req.schema_version != 1 || req.operation != "readiness" {
        return Err("Expected schema-1 zwz2-screen readiness request.".into());
    }
    let zwz2_lock: Value = serde_json::from_str(ZWZ2_MMPROJ_LOCK).map_err(|e| e.to_string())?;
    let default_enabled_in_lock = zwz2_lock["defaultEnabled"].as_bool() == Some(true);
    let u5_gate = check_u5_calibration(req.u5_alpha.as_ref(), req.u5_bravo.as_ref());

    let mut gates = BTreeMap::<String, Value>::new();
    match req.track.as_str() {
        "zwz2-projector" => {
            let license_ok = zwz2_lock["license"] == "Apache-2.0"
                && zwz2_lock["sha256"] == bonsai_cpu_policy::ZWZ2_MMPROJ_SHA256
                && zwz2_lock["bytes"] == bonsai_cpu_policy::ZWZ2_MMPROJ_BYTES;
            gates.insert(
                "apache2LicenseAndLock".into(),
                if license_ok {
                    gate("passed", "Pinned Apache-2.0 mmproj-ZwZ2-Qwen3.8-27B-Q8_0.gguf lock verified.")
                } else {
                    gate("failed", "ZwZ2 projector lock digest or Apache-2.0 metadata mismatch.")
                },
            );

            let prism_lock: Value = serde_json::from_str(PRISM_LOCK).map_err(|e| e.to_string())?;
            let prism_ver = prism_lock["version"].as_str().unwrap_or("");
            let min_ver = zwz2_lock["minPrismVersion"].as_str().unwrap_or("0.1.55");
            let runtime_ok = matches!(
                (parse_semver_triple(prism_ver), parse_semver_triple(min_ver)),
                (Some(cur), Some(min)) if cur >= min
            );
            gates.insert(
                "prismRuntimeSupport".into(),
                if runtime_ok {
                    gate("passed", format!("Compiled Prism lock {prism_ver} >= {min_ver}."))
                } else {
                    gate("blocked", format!("Compiled Prism lock is {prism_ver}; requires released >= {min_ver}."))
                },
            );

            gates.insert("u5GraderCalibration".into(), u5_gate);

            let discovery_gate = match req.discovery_receipt {
                None => gate("pending", "X2 plain-PQ2 discovery receipt pin not supplied."),
                Some(pin) => match serde_json::from_value::<DiscoveryPin>(pin)
                    .map_err(|e| crate::cli::bounded_json_error(&e))
                    .and_then(|p| p.verify())
                {
                    Ok(summary) if summary["status"] != "unresolved" => gate(
                        "passed",
                        format!(
                            "Discovery completed on {} (repeatableGap={}).",
                            summary["deviceModel"].as_str().unwrap_or("unknown"),
                            summary["repeatableGap"]
                        ),
                    ),
                    Ok(_) => gate("failed", "Discovery receipt is unresolved."),
                    Err(err) => gate("failed", err),
                },
            };
            gates.insert("x2DiscoveryBaseline".into(), discovery_gate);

            let heldout_gate = match req.heldout_projector_compare {
                None => gate("pending", "Held-out U5 projector comparison not supplied."),
                Some(payload) => match compare_projector(payload) {
                    Ok(res) if res["mode"] == "heldout-promotion" && res["passed"] == true => {
                        gate("passed", "Held-out U5 projector comparison passed.")
                    }
                    Ok(res) => gate("failed", format!("Held-out projector comparison failed or wrong mode ({}).", res["mode"])),
                    Err(err) => gate("failed", err),
                },
            };
            gates.insert("heldoutProjectorWin".into(), heldout_gate);

            let comp_gate = match req.composition_compare {
                None => gate("pending", "DaisyRose composition visual/text preservation comparison not supplied."),
                Some(payload) => match compare_composition(payload) {
                    Ok(res) if res["passed"] == true => gate("passed", "Composition comparison passed."),
                    Ok(_) => gate("failed", "Composition comparison failed."),
                    Err(err) => gate("failed", err),
                },
            };
            gates.insert("daisyRoseComposition".into(), comp_gate);

            gates.insert(
                "x1AndX2ResourceAcceptance".into(),
                if req.x1_verified {
                    gate("passed", "X1 and X2 resource acceptance verified.")
                } else {
                    gate("pending", "X1 device resource/throughput acceptance remains pending.")
                },
            );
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
                    Ok(res) if res["tokenizerParityPassed"] == true => gate("passed", "Tokenizer parity verified."),
                    Ok(res) => gate("blocked", format!("Tokenizer parity failed (donorMatchesQwen={}, nativeMatchesDonor={}).", res["donorMatchesQwen"], res["nativeMatchesDonor"])),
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
                    Ok(summary) => gate("failed", format!("Repeatable plain-PQ2 gap not established (status={}).", summary["status"])),
                    Err(err) => gate("failed", err),
                },
            };
            gates.insert("discoveryRepeatableGap".into(), gap_gate);

            let heldout_gate = match req.heldout_donor_compare {
                None => gate("pending", "Schema-3 held-out donor comparison not supplied."),
                Some(payload) => match super::zwz2_compare::run(payload) {
                    Ok(res) if res["passed"] == true => gate("passed", "Schema-3 held-out donor comparison passed."),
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
                    gate("pending", "DR-C1 zero-scale logits and rollback remain pending.")
                },
            );
            let comp_gate = match req.composition_compare {
                None => gate("pending", "DaisyRose composition comparison not supplied."),
                Some(payload) => match compare_composition(payload) {
                    Ok(res) if res["passed"] == true => gate("passed", "Composition comparison passed."),
                    Ok(_) => gate("failed", "Composition comparison failed."),
                    Err(err) => gate("failed", err),
                },
            };
            gates.insert("daisyRoseComposition".into(), comp_gate);
        }
        other => {
            return Err(format!(
                "Unsupported readiness track '{other}'; expected 'zwz2-projector' or 'zwz2-donor-lora'."
            ));
        }
    }

    let remaining_blockers: Vec<String> = gates
        .iter()
        .filter(|(_, v)| v["status"] != "passed")
        .map(|(k, v)| format!("{k} ({}): {}", v["status"].as_str().unwrap_or("unknown"), v["detail"].as_str().unwrap_or("")))
        .collect();
    let default_may_flip = remaining_blockers.is_empty();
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
        "u5PolicySha256": policy_sha,
        "gates": gates,
        "remainingBlockers": remaining_blockers,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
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
    fn readiness_blocks_default_flip_on_missing_or_failed_gates() -> crate::Result<()> {
        let res = readiness(json!({
            "schemaVersion": 1,
            "operation": "readiness",
            "track": "zwz2-projector",
        }))?;
        assert_eq!(res["defaultEnabledInLock"], false);
        assert_eq!(res["defaultMayFlip"], false);
        assert_eq!(res["gates"]["apache2LicenseAndLock"]["status"], "passed");
        assert_eq!(res["gates"]["prismRuntimeSupport"]["status"], "blocked");
        assert_eq!(res["gates"]["u5GraderCalibration"]["status"], "pending");
        assert!(!res["remainingBlockers"].as_array().ok_or("Missing blockers.")?.is_empty());

        let donor = readiness(json!({
            "schemaVersion": 1,
            "operation": "readiness",
            "track": "zwz2-donor-lora",
        }))?;
        assert_eq!(donor["defaultMayFlip"], false);
        assert_eq!(donor["gates"]["donorLicenseAndRevision"]["status"], "blocked");
        assert!(
            readiness(json!({
                "schemaVersion": 1,
                "operation": "readiness",
                "track": "unknown",
            }))
            .is_err()
        );
        Ok(())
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
    fn discovery_metrics_aggregates_matched_facts_and_wall_times() -> crate::Result<()> {
        let cases = crate::zwz2::cases("discovery")?;
        let rows: Vec<Value> = cases
            .iter()
            .enumerate()
            .map(|(idx, case)| {
                let missed = if idx == 0 {
                    vec!["side"]
                } else {
                    Vec::new()
                };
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
        assert_eq!(mem, 8_000_000_000);
        assert_eq!(per_case.len(), 3);
        Ok(())
    }
}
