//! Pair frozen voice edits with independently scored original WAVs.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::FilePin;
use crate::{Result, bounded_input, identity};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Request {
    captures: FilePin,
    review: FilePin,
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
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Pair {
    request_sha256: String,
    voice_description_sha256: String,
    text_sha256: String,
    original: FilePin,
    edited: FilePin,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Review {
    schema_version: u32,
    listener: String,
    playback_device: String,
    playback_level: String,
    observations: Vec<Observation>,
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
    let dimensions = [
        &ratings.design_adherence,
        &ratings.intelligibility,
        &ratings.voice_consistency,
        &ratings.pronunciation,
        &ratings.prosody,
        &ratings.continuity,
    ];
    if dimensions
        .iter()
        .any(|rating| rating.score > 4 || !concise(&rating.reason))
    {
        return Err("Every listening dimension needs a 0..4 score and a concise reason.".into());
    }
    Ok(
        json!({"wavSha256":clip.sha256, "sampleCount":pcm.len()/2, "reviewPosition":position+1,
        "ratings":ratings, "allDimensionsAtLeastThree":dimensions.iter().all(|rating| rating.score >= 3),
        "dropouts":observation.dropouts,"missingWords":observation.missing_words,"truncated":observation.truncated}),
    )
}

pub(super) fn score(request: &Request) -> Result<Value> {
    let captures: Captures = bounded_input::read_json_bytes(&request.captures.read(256 * 1024)?)?;
    let review: Review = bounded_input::read_json_bytes(&request.review.read(1024 * 1024)?)?;
    if captures.schema_version != 1
        || review.schema_version != 1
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
    let mut observations = BTreeMap::new();
    for (i, entry) in review.observations.into_iter().enumerate() {
        let key = (entry.request_sha256.clone(), entry.wav_sha256.clone());
        if observations.insert(key, (i, entry)).is_some() {
            return Err("Duplicate TTS listening observation.".into());
        }
    }
    let mut seen = BTreeSet::new();
    let mut content = BTreeSet::new();
    let mut pairs = Vec::new();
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
        let key = |wav: &FilePin| (pair.request_sha256.clone(), wav.sha256.clone());
        let observation = observations
            .remove(&key(&pair.original))
            .ok_or("Missing baseline listening observation.")?;
        let original = checked_rating(&pair.original, captures.sample_rate, &observation)?;
        let baseline = observation.1.ratings.design_adherence.score;
        let edited_review = if pair.original.sha256 == pair.edited.sha256 {
            observation
        } else {
            observations
                .remove(&key(&pair.edited))
                .ok_or("Missing edited listening observation.")?
        };
        let edited = checked_rating(&pair.edited, captures.sample_rate, &edited_review)?;
        let difference =
            i16::from(edited_review.1.ratings.design_adherence.score) - i16::from(baseline);
        pairs.push(json!({"requestSha256":pair.request_sha256,"voiceDescriptionSha256":pair.voice_description_sha256,
            "textSha256":pair.text_sha256,"original":original,"edited":edited,"editedMinusOriginalDesignAdherence":difference}));
    }
    if !observations.is_empty() {
        return Err("Listening review contains clips outside the frozen comparison.".into());
    }
    Ok(
        json!({"schemaVersion":1,"capturesSha256":request.captures.sha256,"reviewSha256":request.review.sha256,
        "adapterSha256":captures.adapter_sha256,"adapterScale":captures.adapter_scale,"pairs":pairs,"productionQualified":false}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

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
}
