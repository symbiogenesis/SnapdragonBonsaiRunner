//! Pair frozen voice edits with independently scored original WAVs.

use std::collections::{BTreeMap, BTreeSet};

use bonsai_artifacts::tts_edit_capture::{
    ADAPTER_SCALE as FROZEN_ADAPTER_SCALE, ADAPTER_SHA256 as FROZEN_ADAPTER_SHA256,
    REQUESTS as FROZEN_REQUESTS, SAMPLE_RATE as FROZEN_SAMPLE_RATE, request_body,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::FilePin;
use crate::{Result, bounded_input, identity};

mod consensus;
pub(super) use consensus::{ConsensusRequest, ContextsRequest, consensus, contexts};

/// Independently reviewed runtime identities. The planner never fabricates a
/// runtime pin or reads a model to infer one from a filename.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct PlanRequest {
    executable_sha256: String,
    model_set_sha256: String,
    settings_sha256: String,
    #[serde(default)]
    workload: Option<Workload>,
}

/// Independently declared full-work allowance, including the fixed two-arm
/// schedule, intake, cleanup and evidence retention.
#[derive(Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Workload {
    pub(super) total_allowance_seconds: u64,
    pub(super) estimated_seconds: u64,
    pub(super) workload_reason: String,
}

impl Workload {
    fn validate(&self) -> Result<()> {
        if !(60..=900).contains(&self.total_allowance_seconds)
            || !(30..=self.total_allowance_seconds).contains(&self.estimated_seconds)
            || self.workload_reason.trim().is_empty()
            || self.workload_reason.len() > 1024
            || self.workload_reason.chars().any(char::is_control)
        {
            return Err("Invalid frozen TTS capture allowance, estimate or reason.".into());
        }
        Ok(())
    }

    pub(super) fn verify_run(&self, run: &Value) -> Result<()> {
        self.validate()?;
        if run["totalAllowanceSeconds"] != self.total_allowance_seconds
            || run["estimatedSeconds"] != self.estimated_seconds
            || run["workloadReason"] != self.workload_reason
        {
            return Err(
                "TTS capture substituted the independently declared workload budget.".into(),
            );
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Request {
    captures: FilePin,
    review: FilePin,
    #[serde(default)]
    assessment: Option<FilePin>,
}

/// Reviewed identities and held-out inventory, frozen before capture/listening.
/// The caller is responsible for authenticating this independent document.
#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Assessment {
    schema_version: u32,
    pub(super) executable_sha256: String,
    pub(super) model_set_sha256: String,
    pub(super) settings_sha256: String,
    adapter_sha256: String,
    adapter_scale: f32,
    sample_rate: u32,
    pairs: Vec<PlannedPair>,
    // Earlier receipts can still be replayed, but cannot establish current
    // independent workload admission.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) workload: Option<Workload>,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct PlannedPair {
    request_sha256: String,
    voice_description_sha256: String,
    text_sha256: String,
}

pub(super) fn plan(request: &PlanRequest) -> Result<Value> {
    if [
        &request.executable_sha256,
        &request.model_set_sha256,
        &request.settings_sha256,
    ]
    .iter()
    .any(|hash| !identity::is_lower_hex(hash, 64))
    {
        return Err("The TTS edit plan requires reviewed lowercase SHA-256 pins.".into());
    }
    if let Some(workload) = &request.workload {
        workload.validate()?;
    }
    let mut requests = Vec::with_capacity(FROZEN_REQUESTS.len());
    let mut pairs = Vec::with_capacity(FROZEN_REQUESTS.len());
    for (index, (text, voice_description)) in FROZEN_REQUESTS.into_iter().enumerate() {
        let body = request_body(index).map_err(|error| error.to_string())?;
        let pair = PlannedPair {
            request_sha256: identity::sha256(body.as_bytes()),
            voice_description_sha256: identity::sha256(voice_description.as_bytes()),
            text_sha256: identity::sha256(text.as_bytes()),
        };
        requests.push(json!({"requestSha256":&pair.request_sha256,"bodyUtf8":body}));
        pairs.push(pair);
    }
    let inventory = serde_json::to_vec(&requests).map_err(|error| error.to_string())?;
    let assessment = Assessment {
        schema_version: 1,
        executable_sha256: request.executable_sha256.clone(),
        model_set_sha256: request.model_set_sha256.clone(),
        settings_sha256: request.settings_sha256.clone(),
        adapter_sha256: FROZEN_ADAPTER_SHA256.to_owned(),
        adapter_scale: FROZEN_ADAPTER_SCALE,
        sample_rate: FROZEN_SAMPLE_RATE,
        pairs,
        workload: request.workload.clone(),
    };
    let assessment_json = serde_json::to_string(&assessment).map_err(|error| error.to_string())?;
    Ok(json!({
        "schemaVersion":1,
        "kind":"bonsai-tts-edit-plan",
        "inventorySha256":identity::sha256(&inventory),
        "assessmentSha256":identity::sha256(assessment_json.as_bytes()),
        "assessmentJson":assessment_json,
        "requests":requests,
        "modelProcessStarted":false,
        "independentProvenanceVerified":false,
        "productionQualified":false,
    }))
}

/// Recompute the entire frozen plan, including original embedded assessment and
/// exact request bytes, rather than accepting matching digest-shaped labels.
pub(super) fn admit_plan(bytes: &[u8]) -> Result<(Value, Assessment)> {
    let value = crate::strict_json::decode(bytes).map_err(|error| error.to_string())?;
    let assessment_json = value["assessmentJson"]
        .as_str()
        .ok_or("Missing frozen TTS assessment.")?;
    let assessment: Assessment = bounded_input::read_json_bytes(assessment_json.as_bytes())?;
    let expected = plan(&PlanRequest {
        executable_sha256: assessment.executable_sha256.clone(),
        model_set_sha256: assessment.model_set_sha256.clone(),
        settings_sha256: assessment.settings_sha256.clone(),
        workload: assessment.workload.clone(),
    })?;
    if value != expected {
        return Err("TTS capture requires the exact canonical frozen plan.".into());
    }
    Ok((value, assessment))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Captures {
    schema_version: u32,
    executable_sha256: String,
    model_set_sha256: String,
    settings_sha256: String,
    adapter_sha256: String,
    adapter_scale: f32,
    sample_rate: u32,
    pairs: Vec<Pair>,
    #[serde(default)]
    producer: Option<Producer>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Producer {
    plan: FilePin,
    run: FilePin,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Pair {
    request_sha256: String,
    voice_description_sha256: String,
    text_sha256: String,
    original: FilePin,
    edited: FilePin,
    #[serde(default)]
    original_reference: Option<FilePin>,
    #[serde(default)]
    edited_reference: Option<FilePin>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Review {
    schema_version: u32,
    #[serde(default)]
    captures_sha256: Option<String>,
    #[serde(default)]
    assessment_sha256: Option<String>,
    #[serde(default)]
    review_method: Option<String>,
    listener: String,
    playback_device: String,
    playback_level: String,
    observations: Vec<Observation>,
    #[serde(default)]
    provenance: Option<consensus::Provenance>,
    #[serde(default)]
    abstentions: Vec<consensus::Abstention>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Observation {
    request_sha256: String,
    wav_sha256: String,
    ratings: Ratings,
    dropouts: u32,
    missing_words: u32,
    truncated: bool,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Ratings {
    design_adherence: Dimension,
    intelligibility: Dimension,
    voice_consistency: Dimension,
    pronunciation: Dimension,
    prosody: Dimension,
    continuity: Dimension,
}

impl Ratings {
    fn dimensions(&self) -> [&Dimension; 6] {
        [
            &self.design_adherence,
            &self.intelligibility,
            &self.voice_consistency,
            &self.pronunciation,
            &self.prosody,
            &self.continuity,
        ]
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Dimension {
    score: u8,
    reason: String,
}

fn concise(text: &str) -> bool {
    !text.trim().is_empty() && text.len() <= 1024 && !text.contains('\0')
}

fn checked_rating(
    clip: &FilePin,
    sample_rate: u32,
    review: &(usize, Observation),
) -> Result<Value> {
    let max_samples = sample_rate * 120;
    let wav = clip.read(u64::from(max_samples) * 2 + 44)?;
    let pcm = bonsai_audio::mono_pcm16_data(&wav, sample_rate, max_samples)
        .filter(|pcm| !pcm.is_empty())
        .ok_or("Expected an original bounded mono PCM16 WAV.")?;
    let (position, observation) = review;
    let ratings = &observation.ratings;
    let dimensions = ratings.dimensions();
    if dimensions
        .iter()
        .any(|rating| rating.score > 4 || !concise(&rating.reason))
    {
        return Err("Every listening dimension needs a 0..4 score and a concise reason.".into());
    }
    Ok(
        json!({"wavSha256":clip.sha256, "pcmSha256":identity::sha256(pcm), "sampleCount":pcm.len()/2, "reviewPosition":position+1,
        "ratings":ratings, "allDimensionsAtLeastThree":dimensions.iter().all(|rating| rating.score >= 3),
        "dropouts":observation.dropouts,"missingWords":observation.missing_words,"truncated":observation.truncated}),
    )
}

fn admit_assessment(assessment: &Assessment, captures: &Captures) -> Result<()> {
    if assessment.schema_version != 1
        || assessment.executable_sha256 != captures.executable_sha256
        || assessment.model_set_sha256 != captures.model_set_sha256
        || assessment.settings_sha256 != captures.settings_sha256
        || assessment.adapter_sha256 != captures.adapter_sha256
        || assessment.adapter_scale != captures.adapter_scale
        || assessment.sample_rate != captures.sample_rate
        || assessment.pairs.len() != captures.pairs.len()
    {
        return Err(
            "TTS capture identities or denominator differ from the frozen assessment.".into(),
        );
    }
    let planned: BTreeSet<_> = assessment
        .pairs
        .iter()
        .map(|pair| {
            (
                &pair.request_sha256,
                &pair.voice_description_sha256,
                &pair.text_sha256,
            )
        })
        .collect();
    let actual: BTreeSet<_> = captures
        .pairs
        .iter()
        .map(|pair| {
            (
                &pair.request_sha256,
                &pair.voice_description_sha256,
                &pair.text_sha256,
            )
        })
        .collect();
    let voices: BTreeSet<_> = assessment
        .pairs
        .iter()
        .map(|pair| &pair.voice_description_sha256)
        .collect();
    let texts: BTreeSet<_> = assessment
        .pairs
        .iter()
        .map(|pair| &pair.text_sha256)
        .collect();
    if let Some(workload) = &assessment.workload {
        workload.validate()?;
    }
    if planned.len() != assessment.pairs.len()
        || planned != actual
        || voices.len() < 2
        || texts.len() < 2
    {
        return Err("TTS held-out assessment requires the exact frozen pairs and at least two distinct texts and voice designs.".into());
    }
    Ok(())
}

fn verify_source_bound(
    captures: &Captures,
    producer: &Producer,
    assessment_pin: &FilePin,
) -> Result<bool> {
    let (plan, assessment) = admit_plan(&producer.plan.read(128 * 1024)?)?;
    if plan["assessmentSha256"] != assessment_pin.sha256
        || plan["assessmentJson"].as_str().map(str::as_bytes)
            != Some(assessment_pin.read(128 * 1024)?.as_slice())
    {
        return Err("TTS producer plan does not bind the independently frozen assessment.".into());
    }
    admit_assessment(&assessment, captures)?;
    let run = super::edit_capture::read_run(&producer.run)?;
    let [original, edited] =
        super::edit_capture::verify_run(&producer.plan, &plan, &assessment, &run)?;
    for (index, pair) in captures.pairs.iter().enumerate() {
        let same = |a: &FilePin, b: &FilePin| a.path == b.path && a.sha256 == b.sha256;
        if pair.request_sha256 != assessment.pairs[index].request_sha256
            || !same(&pair.original, &original[index].wav)
            || !same(&pair.edited, &edited[index].wav)
            || !pair
                .original_reference
                .as_ref()
                .is_some_and(|pin| same(pin, &original[index].reference))
            || !pair
                .edited_reference
                .as_ref()
                .is_some_and(|pin| same(pin, &edited[index].reference))
        {
            return Err(
                "TTS listening manifest substitutes or reorders captured arm evidence.".into(),
            );
        }
    }
    Ok(assessment.workload.is_some())
}

pub(super) fn score(request: &Request) -> Result<Value> {
    score_with(request, false)
}

fn score_with(request: &Request, consensus: bool) -> Result<Value> {
    let captures: Captures = bounded_input::read_json_bytes(&request.captures.read(256 * 1024)?)?;
    let review: Review = bounded_input::read_json_bytes(&request.review.read(1024 * 1024)?)?;
    if !matches!(captures.schema_version, 1 | 2)
        || if consensus {
            captures.schema_version != 2
                || review.schema_version != 3
                || review.provenance.is_none()
                || !review.abstentions.is_empty()
        } else {
            !matches!(
                (captures.schema_version, review.schema_version),
                (1, 1) | (2, 2)
            ) || review.provenance.is_some()
                || !review.abstentions.is_empty()
        }
        || if captures.schema_version == 2 {
            review.review_method.as_deref() != Some("independent-blinded-audio-capable-agent")
        } else {
            review.review_method.is_some()
        }
        || !(1..=32).contains(&captures.pairs.len())
        || review.observations.len() > 2 * captures.pairs.len()
        || !matches!(captures.sample_rate, 24_000 | 48_000)
        || !(0.0 < captures.adapter_scale && captures.adapter_scale <= 2.0)
        || [
            &captures.executable_sha256,
            &captures.model_set_sha256,
            &captures.settings_sha256,
            &captures.adapter_sha256,
        ]
        .iter()
        .any(|hash| !identity::is_lower_hex(hash, 64))
        || [
            &review.listener,
            &review.playback_device,
            &review.playback_level,
        ]
        .iter()
        .any(|s| !concise(s))
    {
        return Err(
            "Invalid TTS listening packet identities, extent or playback information.".into(),
        );
    }
    let (source_bound, frozen_workload_verified) =
        match (&captures.producer, captures.schema_version) {
            (Some(producer), 2) => {
                let assessment_pin = request.assessment.as_ref().ok_or(
                    "Source-bound TTS captures require the independently pinned assessment.",
                )?;
                (
                    true,
                    verify_source_bound(&captures, producer, assessment_pin)?,
                )
            }
            (None, 1)
                if captures.pairs.iter().all(|pair| {
                    pair.original_reference.is_none() && pair.edited_reference.is_none()
                }) =>
            {
                (false, false)
            }
            _ => return Err("Missing or unexpected TTS capture producer evidence.".into()),
        };
    if let Some(pin) = &request.assessment {
        let assessment: Assessment = bounded_input::read_json_bytes(&pin.read(128 * 1024)?)?;
        admit_assessment(&assessment, &captures)?;
        if review.captures_sha256.as_deref() != Some(request.captures.sha256.as_str())
            || review.assessment_sha256.as_deref() != Some(pin.sha256.as_str())
        {
            return Err(
                "Independent TTS listening review must bind the exact capture manifest and frozen assessment.".into(),
            );
        }
    } else if review.assessment_sha256.is_some()
        || review
            .captures_sha256
            .as_ref()
            .is_some_and(|hash| hash != &request.captures.sha256)
    {
        return Err("TTS review refers to a different capture manifest.".into());
    }
    let mut observations = BTreeMap::new();
    for (i, entry) in review.observations.into_iter().enumerate() {
        let key = (entry.request_sha256.clone(), entry.wav_sha256.clone());
        if observations.insert(key, (i, entry)).is_some() {
            return Err("Duplicate TTS listening observation.".into());
        }
    }
    let mut seen = BTreeSet::new();
    let mut content = BTreeSet::new();
    let mut wave_texts = BTreeMap::new();
    let mut pcm_texts = BTreeMap::new();
    let mut pairs = Vec::new();
    let mut improved = 0_u32;
    let mut regressed = 0_u32;
    let mut preservation_failures = 0_u32;
    for pair in &captures.pairs {
        if [
            &pair.request_sha256,
            &pair.voice_description_sha256,
            &pair.text_sha256,
        ]
        .iter()
        .any(|hash| !identity::is_lower_hex(hash, 64))
            || !seen.insert(&pair.request_sha256)
            || !content.insert((&pair.voice_description_sha256, &pair.text_sha256))
        {
            return Err("Invalid or repeated TTS text and voice-design pair.".into());
        }
        if request.assessment.is_some() {
            for wav in [&pair.original, &pair.edited] {
                if wave_texts
                    .insert(&wav.sha256, &pair.text_sha256)
                    .is_some_and(|previous| previous != &pair.text_sha256)
                {
                    return Err(
                        "TTS assessment reuses the same captured WAV across distinct texts.".into(),
                    );
                }
            }
        }
        let key = |wav: &FilePin| (pair.request_sha256.clone(), wav.sha256.clone());
        let observation = observations
            .remove(&key(&pair.original))
            .ok_or("Missing baseline listening observation.")?;
        let original = checked_rating(&pair.original, captures.sample_rate, &observation)?;
        let baseline = observation.1.ratings.design_adherence.score;
        let original_scores = observation
            .1
            .ratings
            .dimensions()
            .map(|rating| rating.score);
        let edited_review = if pair.original.sha256 == pair.edited.sha256 {
            observation
        } else {
            observations
                .remove(&key(&pair.edited))
                .ok_or("Missing edited listening observation.")?
        };
        let edited = checked_rating(&pair.edited, captures.sample_rate, &edited_review)?;
        if request.assessment.is_some() {
            for report in [&original, &edited] {
                let pcm_hash = report["pcmSha256"]
                    .as_str()
                    .ok_or("Missing PCM identity.")?;
                if pcm_texts
                    .insert(pcm_hash.to_owned(), &pair.text_sha256)
                    .is_some_and(|previous| previous != &pair.text_sha256)
                {
                    return Err("TTS assessment reuses the same PCM across distinct texts.".into());
                }
            }
        }
        let difference =
            i16::from(edited_review.1.ratings.design_adherence.score) - i16::from(baseline);
        let candidate_scores = edited_review
            .1
            .ratings
            .dimensions()
            .map(|rating| rating.score);
        let preserved = candidate_scores
            .iter()
            .zip(original_scores)
            .all(|(new, old)| *new >= 3 && *new >= old)
            && edited_review.1.dropouts == 0
            && edited_review.1.missing_words == 0
            && !edited_review.1.truncated;
        improved += u32::from(difference > 0);
        regressed += u32::from(difference < 0);
        preservation_failures += u32::from(!preserved);
        pairs.push(json!({"requestSha256":pair.request_sha256,"voiceDescriptionSha256":pair.voice_description_sha256,
            "textSha256":pair.text_sha256,"original":original,"edited":edited,"editedMinusOriginalDesignAdherence":difference,
            "candidatePreservesAllDimensionsAndHasNoReportedDefects":preserved}));
    }
    if !observations.is_empty() {
        return Err("Listening review contains clips outside the frozen comparison.".into());
    }
    Ok(
        json!({"schemaVersion":1,"capturesSha256":request.captures.sha256,"reviewSha256":request.review.sha256,
        "assessmentSha256":request.assessment.as_ref().map(|pin| &pin.sha256),
        "listener":review.listener,"playbackDevice":review.playback_device,"playbackLevel":review.playback_level,
        "adapterSha256":captures.adapter_sha256,"adapterScale":captures.adapter_scale,"pairs":pairs,
        "improvedDesignPairs":improved, "regressedDesignPairs":regressed,
        "preservationFailurePairs":preservation_failures,
        "sourceBoundCaptureVerified":source_bound,
        "independentlyFrozenWorkloadVerified":frozen_workload_verified,
        "sourceBoundHeldOutScreenPassed":source_bound.then_some(
            improved > 0 && regressed == 0 && preservation_failures == 0
        ),
        "reviewMethod":review.review_method,
        "independentReviewProvenanceVerified":false,
        "heldOutScreenPassed":request.assessment.as_ref().map(|_| {
            improved > 0 && regressed == 0 && preservation_failures == 0
        }),
        "productionQualified":false}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn tts_edit_plan_binds_frozen_owner_allowance_estimate_and_reason() -> Result<()> {
        let mut request = json!({"operation":"tts-edit-plan",
        "executableSha256":"1".repeat(64), "modelSetSha256":"2".repeat(64),
        "settingsSha256":"3".repeat(64), "workload":{
            "totalAllowanceSeconds":300,"estimatedSeconds":240,
            "workloadReason":"Two fresh arms with both fixed pairs and teardown."
        }});
        let plan = super::super::run(request.clone())?;
        let (_, assessment) = admit_plan(plan.to_string().as_bytes())?;
        let workload = assessment.workload.ok_or("Missing workload.")?;
        workload.verify_run(&request["workload"])?;
        for (field, invalid) in [
            ("totalAllowanceSeconds", json!(901)),
            ("estimatedSeconds", json!(301)),
            ("workloadReason", json!(" ")),
        ] {
            let original = request["workload"][field].clone();
            request["workload"][field] = invalid;
            assert!(super::super::run(request.clone()).is_err());
            request["workload"][field] = original;
        }
        request["workload"]["totalAllowanceSeconds"] = json!(600);
        let expanded = super::super::run(request.clone())?;
        assert_ne!(plan["assessmentSha256"], expanded["assessmentSha256"]);
        assert_eq!(plan["inventorySha256"], expanded["inventorySha256"]);
        assert!(workload.verify_run(&request["workload"]).is_err());
        Ok(())
    }

    #[test]
    fn tts_edit_plan_freezes_exact_requests_and_rejects_changed_capture_identity() -> Result<()> {
        let request = json!({"operation":"tts-edit-plan",
            "executableSha256":"1".repeat(64), "modelSetSha256":"2".repeat(64),
            "settingsSha256":"3".repeat(64)});
        let report = super::super::run(request.clone())?;
        let assessment_json = report["assessmentJson"]
            .as_str()
            .ok_or("Missing assessment bytes.")?;
        assert_eq!(
            report["assessmentSha256"],
            identity::sha256(assessment_json.as_bytes())
        );
        assert_eq!(report["modelProcessStarted"], false);
        assert_eq!(report["independentProvenanceVerified"], false);
        assert_eq!(report["productionQualified"], false);
        let assessment: Assessment =
            serde_json::from_str(assessment_json).map_err(|error| error.to_string())?;
        let bodies = report["requests"]
            .as_array()
            .ok_or("Missing request bodies.")?;
        assert_eq!(bodies.len(), 2);
        assert_eq!(assessment.pairs.len(), 2);
        assert_eq!(assessment.adapter_sha256, FROZEN_ADAPTER_SHA256);
        assert_eq!(assessment.sample_rate, FROZEN_SAMPLE_RATE);
        assert_eq!(
            assessment.adapter_scale.to_bits(),
            FROZEN_ADAPTER_SCALE.to_bits()
        );
        for ((entry, pair), (text, description)) in
            bodies.iter().zip(&assessment.pairs).zip(FROZEN_REQUESTS)
        {
            let body = entry["bodyUtf8"].as_str().ok_or("Missing body bytes.")?;
            let value: Value = serde_json::from_str(body).map_err(|error| error.to_string())?;
            assert_eq!(entry["requestSha256"], pair.request_sha256);
            assert_eq!(pair.request_sha256, identity::sha256(body.as_bytes()));
            assert_eq!(pair.text_sha256, identity::sha256(text.as_bytes()));
            assert_eq!(
                pair.voice_description_sha256,
                identity::sha256(description.as_bytes())
            );
            assert_eq!(value["input"], text);
            assert_eq!(value["voice_description"], description);
            assert_eq!(value["language"], "Auto");
            assert_eq!(value["response_format"], "wav");
        }
        assert_eq!(
            report["inventorySha256"],
            identity::sha256(&serde_json::to_vec(bodies).map_err(|error| error.to_string())?)
        );

        // Metadata-only synthetic capture: the same admission function used by
        // the listening scorer must accept the generated assessment unchanged.
        // WAV byte verification and independent listening have separate tests.
        let mut captures: Value =
            serde_json::from_str(assessment_json).map_err(|error| error.to_string())?;
        for pair in captures["pairs"].as_array_mut().ok_or("Missing pairs.")? {
            pair["original"] = json!({"path":"unused-baseline.wav", "sha256":"a".repeat(64)});
            pair["edited"] = json!({"path":"unused-edited.wav", "sha256":"b".repeat(64)});
        }
        let check_capture = |value: Value| -> Result<()> {
            let captures: Captures =
                serde_json::from_value(value).map_err(|error| error.to_string())?;
            admit_assessment(&assessment, &captures)
        };
        check_capture(captures.clone())?;
        for field in ["executableSha256", "modelSetSha256", "settingsSha256"] {
            let mut changed = request.clone();
            changed[field] = json!("9".repeat(64));
            let next = super::super::run(changed.clone())?;
            assert_ne!(next["assessmentSha256"], report["assessmentSha256"]);
            assert_eq!(next["inventorySha256"], report["inventorySha256"]);
            changed[field] = json!("A".repeat(64));
            assert!(super::super::run(changed).is_err());
            let mut mismatched = captures.clone();
            mismatched[field] = json!("9".repeat(64));
            assert!(check_capture(mismatched).is_err());
        }
        for field in ["adapterSha256", "adapterScale", "sampleRate", "pairs"] {
            let mut changed = request.clone();
            changed[field] = Value::Null;
            assert!(super::super::run(changed).is_err());
        }
        let mut mismatched = captures.clone();
        mismatched["pairs"][0]["textSha256"] = json!("f".repeat(64));
        assert!(check_capture(mismatched).is_err());
        captures["pairs"]
            .as_array_mut()
            .ok_or("Missing captured pairs.")?
            .truncate(1);
        assert!(check_capture(captures).is_err());
        Ok(())
    }

    #[test]
    fn tts_edit_listening_scores_blind_wav_pairs_and_rejects_substitution() -> Result<()> {
        let dir = bounded_input::ScratchDir::new("tts-edit-listening")?;
        let pin = |name: &str, bytes: &[u8]| -> Result<Value> {
            let path = dir.join(name);
            fs::write(&path, bytes).map_err(|error| error.to_string())?;
            Ok(json!({"path":path,"sha256":identity::sha256(bytes)}))
        };
        let wave = |sample: i16| -> Result<Vec<u8>> {
            let mut wav = bonsai_audio::mono_pcm16_header(24_000, 1)
                .ok_or("WAV header")?
                .to_vec();
            wav.extend(sample.to_le_bytes());
            Ok(wav)
        };
        let original = pin("one.wav", &wave(0)?)?;
        let edited = pin("two.wav", &wave(42)?)?;
        let request_id = "a".repeat(64);
        let captures = json!({"schemaVersion":1, "executableSha256":"1".repeat(64),
            "modelSetSha256":"2".repeat(64), "settingsSha256":"3".repeat(64),
            "adapterSha256":"4".repeat(64),"adapterScale":1,"sampleRate":24000,
            "pairs":[{"requestSha256":request_id,"voiceDescriptionSha256":"5".repeat(64),
                "textSha256":"6".repeat(64),"original":original,"edited":edited}]});
        let captures_pin = pin("captures.json", captures.to_string().as_bytes())?;
        let observation = |clip: &Value, score: u8| {
            let rating = json!({"score":3,"reason":"Complete and clear."});
            json!({"requestSha256":request_id, "wavSha256":clip["sha256"],"dropouts":0,"missingWords":0,
                "truncated":false,"ratings":{"designAdherence":{"score":score,"reason":"Compared to the requested pacing."},
                "intelligibility":rating,"voiceConsistency":rating,"pronunciation":rating,"prosody":rating,"continuity":rating}})
        };
        let mut review = json!({"schemaVersion":1,"listener":"listener-1","playbackDevice":"headphones",
            "playbackLevel":"fixed 50%","observations":[observation(&edited,2),observation(&original,3)]});
        let request = |review: &Value| -> Result<Value> {
            let review_pin = pin("review.json", review.to_string().as_bytes())?;
            super::super::run(
                json!({"operation":"tts-edit-listening","captures":captures_pin,"review":review_pin}),
            )
        };
        let report = request(&review)?;
        let pair = &report["pairs"][0];
        assert_eq!(pair["original"]["reviewPosition"], 2);
        assert_eq!(pair["edited"]["allDimensionsAtLeastThree"], false);
        assert_eq!(pair["editedMinusOriginalDesignAdherence"], -1);
        review["observations"][0]["ratings"]["designAdherence"]["score"] = json!(5);
        assert!(request(&review).is_err());
        review["observations"][0] = observation(&original, 3);
        assert!(request(&review).is_err());
        review["observations"][0] = observation(&edited, 3);
        pin("two.wav", &wave(99)?)?;
        assert!(request(&review).is_err());
        Ok(())
    }

    #[test]
    fn tts_edit_assessment_requires_frozen_identity_inventory_and_review() -> Result<()> {
        let dir = bounded_input::ScratchDir::new("tts-edit-assessment")?;
        let pin = |name: &str, bytes: &[u8]| -> Result<Value> {
            let path = dir.join(name);
            fs::write(&path, bytes).map_err(|error| error.to_string())?;
            Ok(json!({"path":path,"sha256":identity::sha256(bytes)}))
        };
        let wave = |name: &str, sample: i16| -> Result<Value> {
            let mut wav = bonsai_audio::mono_pcm16_header(24_000, 1)
                .ok_or("WAV header")?
                .to_vec();
            wav.extend(sample.to_le_bytes());
            pin(name, &wav)
        };
        let mut planned = vec![];
        let mut captured = vec![];
        let mut observations = vec![];
        for index in 0_i16..2 {
            let request =
                const_hex::encode([u8::try_from(index + 10).map_err(|err| err.to_string())?; 32]);
            let voice =
                const_hex::encode([u8::try_from(index + 20).map_err(|err| err.to_string())?; 32]);
            let text =
                const_hex::encode([u8::try_from(index + 30).map_err(|err| err.to_string())?; 32]);
            let original = wave(&format!("original-{index}.wav"), index * 2 + 1)?;
            let edited = wave(&format!("edited-{index}.wav"), index * 2 + 2)?;
            let pair =
                json!({"requestSha256":request,"voiceDescriptionSha256":voice,"textSha256":text});
            planned.push(pair.clone());
            let mut pair = pair;
            pair["original"] = original.clone();
            pair["edited"] = edited.clone();
            captured.push(pair);
            for (wav, design) in [(&edited, 4), (&original, 3)] {
                let rating = json!({"score":3,"reason":"Clear and complete."});
                observations.push(json!({"requestSha256":request,"wavSha256":wav["sha256"],
                    "ratings":{"designAdherence":{"score":design,"reason":"Requested style."},
                    "intelligibility":rating,"voiceConsistency":rating,"pronunciation":rating,
                    "prosody":rating,"continuity":rating},
                    "dropouts":0,"missingWords":0,"truncated":false}));
            }
        }
        let mut plan = json!({"schemaVersion":1,"executableSha256":"1".repeat(64),
            "modelSetSha256":"2".repeat(64),"settingsSha256":"3".repeat(64),
            "adapterSha256":"4".repeat(64),"adapterScale":1,"sampleRate":24000,"pairs":planned});
        let mut captures = plan.clone();
        captures["pairs"] = json!(captured);
        let capture = pin("captures.json", captures.to_string().as_bytes())?;
        let assessment = pin("assessment.json", plan.to_string().as_bytes())?;
        let mut review = json!({"schemaVersion":1,"capturesSha256":capture["sha256"],
            "assessmentSha256":assessment["sha256"],
            "listener":"independent","playbackDevice":"headphones","playbackLevel":"fixed",
            "observations":observations});
        let evaluate = |plan: &Value, review: &Value| -> Result<Value> {
            super::super::run(json!({
                "operation":"tts-edit-listening","captures":capture,
                "assessment":pin("assessment.json",plan.to_string().as_bytes())?,
                "review":pin("review.json",review.to_string().as_bytes())?
            }))
        };
        let report = evaluate(&plan, &review)?;
        assert_eq!(report["heldOutScreenPassed"], true);
        assert_eq!(report["listener"], "independent");
        assert_eq!(report["improvedDesignPairs"], 2);
        review["assessmentSha256"] = json!("f".repeat(64));
        assert!(evaluate(&plan, &review).is_err());
        review["assessmentSha256"] = assessment["sha256"].clone();
        review["observations"][0]["missingWords"] = json!(1);
        assert_eq!(evaluate(&plan, &review)?["heldOutScreenPassed"], false);
        review["observations"][0]["missingWords"] = json!(0);
        review["capturesSha256"] = json!("f".repeat(64));
        assert!(evaluate(&plan, &review).is_err());
        review["capturesSha256"] = capture["sha256"].clone();
        plan["pairs"][0]["textSha256"] = json!("a".repeat(64));
        assert!(evaluate(&plan, &review).is_err());
        Ok(())
    }
}
