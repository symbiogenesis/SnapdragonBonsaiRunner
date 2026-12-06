//! Admit two separately assigned opposite-order listening reviews of exact clips.
//!
//! Independent authentication and actual audio-capable review remain external.

use super::{Captures, FilePin, Request, Review, concise, score_with, verify_source_bound};
use crate::{Result, bounded_input, identity};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::speech_evaluation) struct ConsensusRequest {
    captures: FilePin,
    assessment: FilePin,
    policy: FilePin,
    reviews: [FilePin; 2],
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Policy {
    schema_version: u32,
    captures_sha256: String,
    assessment_sha256: String,
    rubric: FilePin,
    reviewers: [Reviewer; 2],
    first_reviewer_edited_first: Vec<bool>,
}

#[derive(Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Reviewer {
    listener: String,
    model_version: String,
    configuration_sha256: String,
    context_sha256: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Provenance {
    reviewer: Reviewer,
    policy_sha256: String,
    rubric_sha256: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Abstention {
    request_sha256: String,
    wav_sha256: String,
    position: usize,
    reason: String,
}

fn decode<T: serde::de::DeserializeOwned>(pin: &FilePin, limit: u64) -> Result<T> {
    let value = crate::strict_json::decode(&pin.read(limit)?).map_err(|error| error.to_string())?;
    serde_json::from_value(value).map_err(|error| error.to_string())
}

fn reviewer_valid(reviewer: &Reviewer) -> bool {
    concise(&reviewer.listener)
        && concise(&reviewer.model_version)
        && identity::is_lower_hex(&reviewer.configuration_sha256, 64)
        && identity::is_lower_hex(&reviewer.context_sha256, 64)
}

fn admit_review(
    review: &Review,
    reviewer: &Reviewer,
    policy: &Policy,
    policy_pin: &FilePin,
    captures: &Captures,
    opposite: bool,
) -> Result<bool> {
    let provenance = review
        .provenance
        .as_ref()
        .ok_or("Missing independent audio review provenance.")?;
    if review.schema_version != 3
        || review.review_method.as_deref() != Some("independent-blinded-audio-capable-agent")
        || &provenance.reviewer != reviewer
        || review.listener != reviewer.listener
        || provenance.policy_sha256 != policy_pin.sha256
        || provenance.rubric_sha256 != policy.rubric.sha256
        || review.captures_sha256.as_deref() != Some(policy.captures_sha256.as_str())
        || review.assessment_sha256.as_deref() != Some(policy.assessment_sha256.as_str())
        || !concise(&review.playback_device)
        || !concise(&review.playback_level)
    {
        return Err(
            "Independent TTS review does not bind its assigned context, rubric and exact evidence."
                .into(),
        );
    }
    let mut expected = Vec::new();
    for (pair, edited_first) in captures
        .pairs
        .iter()
        .zip(&policy.first_reviewer_edited_first)
    {
        // Equal bytes cannot supply independently different ratings. Review the
        // unchanged clip once, with no possibility of a synthetic improvement.
        let edited_first = *edited_first ^ opposite;
        let [first, second] = if edited_first {
            [&pair.edited, &pair.original]
        } else {
            [&pair.original, &pair.edited]
        };
        expected.push((&pair.request_sha256, &first.sha256));
        if first.sha256 != second.sha256 {
            expected.push((&pair.request_sha256, &second.sha256));
        }
    }
    let mut observations = review.observations.iter();
    let mut abstentions = review.abstentions.iter().peekable();
    for (index, (request, wav)) in expected.into_iter().enumerate() {
        if abstentions
            .peek()
            .is_some_and(|item| item.position == index + 1)
        {
            let item = abstentions.next().ok_or("Missing TTS abstention.")?;
            if &item.request_sha256 != request || &item.wav_sha256 != wav || !concise(&item.reason)
            {
                return Err("TTS abstention differs from the assigned review inventory.".into());
            }
        } else {
            let observed = observations.next().ok_or("Missing TTS review slot.")?;
            if &observed.request_sha256 != request
                || &observed.wav_sha256 != wav
                || observed
                    .ratings
                    .dimensions()
                    .iter()
                    .any(|rating| rating.score > 4 || !concise(&rating.reason))
            {
                return Err(
                    "Independent TTS review changed the assigned order, clip or rating.".into(),
                );
            }
        }
    }
    if observations.next().is_some() || abstentions.next().is_some() {
        return Err("Independent TTS review contains duplicate or unexpected slots.".into());
    }
    Ok(!review.abstentions.is_empty())
}

fn material_disagreement(reports: &[Value; 2]) -> bool {
    if reports[0]["sourceBoundHeldOutScreenPassed"] != reports[1]["sourceBoundHeldOutScreenPassed"]
    {
        return true;
    }
    let Some(first) = reports[0]["pairs"].as_array() else {
        return true;
    };
    let Some(second) = reports[1]["pairs"].as_array() else {
        return true;
    };
    first.len() != second.len()
        || first.iter().zip(second).any(|(a, b)| {
            a["requestSha256"] != b["requestSha256"]
                || a["candidatePreservesAllDimensionsAndHasNoReportedDefects"]
                    != b["candidatePreservesAllDimensionsAndHasNoReportedDefects"]
                || a["editedMinusOriginalDesignAdherence"]
                    .as_i64()
                    .map(i64::signum)
                    != b["editedMinusOriginalDesignAdherence"]
                        .as_i64()
                        .map(i64::signum)
                || ["original", "edited"].iter().any(|arm| {
                    ["dropouts", "missingWords", "truncated"]
                        .iter()
                        .any(|field| a[*arm][*field] != b[*arm][*field])
                        || [
                            "designAdherence",
                            "intelligibility",
                            "voiceConsistency",
                            "pronunciation",
                            "prosody",
                            "continuity",
                        ]
                        .iter()
                        .any(|dimension| {
                            let first = a[*arm]["ratings"][*dimension]["score"].as_u64();
                            let second = b[*arm]["ratings"][*dimension]["score"].as_u64();
                            first.zip(second).is_none_or(|(x, y)| x.abs_diff(y) > 1)
                        })
                })
        })
}

pub(in crate::speech_evaluation) fn consensus(request: &ConsensusRequest) -> Result<Value> {
    let captures: Captures = decode(&request.captures, 256 * 1024)?;
    let policy: Policy = decode(&request.policy, 128 * 1024)?;
    if captures.schema_version != 2
        || policy.schema_version != 1
        || policy.captures_sha256 != request.captures.sha256
        || policy.assessment_sha256 != request.assessment.sha256
        || policy.first_reviewer_edited_first.len() != captures.pairs.len()
        || !(2..=32).contains(&captures.pairs.len())
        || policy
            .reviewers
            .iter()
            .any(|reviewer| !reviewer_valid(reviewer))
        || policy.reviewers[0].listener == policy.reviewers[1].listener
        || policy.reviewers[0].context_sha256 == policy.reviewers[1].context_sha256
        || request.reviews[0].sha256 == request.reviews[1].sha256
        || policy
            .rubric
            .read(128 * 1024)?
            .iter()
            .all(u8::is_ascii_whitespace)
    {
        return Err("TTS consensus requires distinct frozen reviewers, rubric and exact source-bound pair inventory.".into());
    }
    verify_source_bound(
        &captures,
        captures.producer.as_ref().ok_or("Missing TTS producer.")?,
        &request.assessment,
    )?;
    let mut abstained = false;
    for (index, (pin, reviewer)) in request.reviews.iter().zip(&policy.reviewers).enumerate() {
        let review: Review = decode(pin, 1024 * 1024)?;
        abstained |= admit_review(
            &review,
            reviewer,
            &policy,
            &request.policy,
            &captures,
            index != 0,
        )?;
    }
    let repin = |pin: &FilePin| FilePin {
        path: pin.path.clone(),
        sha256: pin.sha256.clone(),
    };
    let report = |pin: &FilePin| {
        score_with(
            &Request {
                captures: repin(&request.captures),
                assessment: Some(repin(&request.assessment)),
                review: repin(pin),
            },
            true,
        )
    };
    let (verdict, reports) = if abstained {
        ("pending-abstention", None)
    } else {
        let reports = [report(&request.reviews[0])?, report(&request.reviews[1])?];
        let verdict = if material_disagreement(&reports) {
            "pending-review-disagreement"
        } else if reports
            .iter()
            .all(|report| report["sourceBoundHeldOutScreenPassed"] == true)
        {
            "screen-passed"
        } else {
            "screen-no-go"
        };
        (verdict, Some(reports))
    };
    Ok(json!({
        "schemaVersion":1,"capturesSha256":request.captures.sha256,"assessmentSha256":request.assessment.sha256,
        "policySha256":request.policy.sha256,"rubricSha256":policy.rubric.sha256,
        "reviewSha256s":request.reviews.iter().map(|pin| &pin.sha256).collect::<Vec<_>>(),
        "reviewBindingsVerified":true,"sourceBoundCaptureVerified":true,
        "verdict":verdict,"reviews":reports,"independentReviewProvenanceVerified":false,
        "productionQualified":false
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tts_consensus_rejects_same_order_wrong_context_and_unresolved_disagreement() -> Result<()> {
        let digest = |c: char| c.to_string().repeat(64);
        let reviewers = [
            json!({"listener":"one","modelVersion":"audio-review-model","configurationSha256":digest('1'),"contextSha256":digest('2')}),
            json!({"listener":"two","modelVersion":"audio-review-model","configurationSha256":digest('1'),"contextSha256":digest('3')}),
        ];
        let policy: Policy = serde_json::from_value(json!({
            "schemaVersion":1,"capturesSha256":digest('4'),"assessmentSha256":digest('5'),
            "rubric":{"path":"unused","sha256":digest('6')},"reviewers":reviewers,
            "firstReviewerEditedFirst":[false,true]
        }))
        .map_err(|error| error.to_string())?;
        let policy_pin = FilePin {
            path: "unused".into(),
            sha256: digest('7'),
        };
        let pair = |first, second, request| {
            json!({
                "requestSha256":digest(request),"voiceDescriptionSha256":digest('1'),"textSha256":digest('2'),
                "original":{"path":"unused-1","sha256":digest(first)},"edited":{"path":"unused-2","sha256":digest(second)}
            })
        };
        let captures: Captures = serde_json::from_value(json!({
            "schemaVersion":2,"executableSha256":digest('4'),"modelSetSha256":digest('5'),
            "settingsSha256":digest('6'),"adapterSha256":digest('7'),"adapterScale":1.0,"sampleRate":24000,
            "pairs":[pair('a','b','8'),pair('c','d','9')]
        })).map_err(|error| error.to_string())?;
        let observation = |request, wav| {
            let rating = json!({"score":3,"reason":"Complete and clear at the final phrase."});
            json!({"requestSha256":digest(request),"wavSha256":digest(wav),
                "ratings":{"designAdherence":rating,"intelligibility":rating,"voiceConsistency":rating,
                    "pronunciation":rating,"prosody":rating,"continuity":rating},
                "dropouts":0,"missingWords":0,"truncated":false})
        };
        let review = |index: usize, entries: Vec<Value>| {
            json!({
                "schemaVersion":3,"capturesSha256":policy.captures_sha256,"assessmentSha256":policy.assessment_sha256,
                "reviewMethod":"independent-blinded-audio-capable-agent","listener":policy.reviewers[index].listener,
                "playbackDevice":"audio-input","playbackLevel":"fixed","observations":entries,
                "provenance":{"reviewer":reviewers[index],"policySha256":policy_pin.sha256,"rubricSha256":policy.rubric.sha256}
            })
        };
        let first = vec![
            observation('8', 'a'),
            observation('8', 'b'),
            observation('9', 'd'),
            observation('9', 'c'),
        ];
        let second = vec![
            observation('8', 'b'),
            observation('8', 'a'),
            observation('9', 'c'),
            observation('9', 'd'),
        ];
        let check = |value: Value, index: usize| -> Result<bool> {
            let review: Review =
                serde_json::from_value(value).map_err(|error| error.to_string())?;
            admit_review(
                &review,
                &policy.reviewers[index],
                &policy,
                &policy_pin,
                &captures,
                index == 1,
            )
        };
        assert!(!check(review(0, first.clone()), 0)?);
        assert!(!check(review(1, second.clone()), 1)?);
        assert!(check(review(1, first), 1).is_err());
        let mut wrong = review(1, second.clone());
        wrong["provenance"]["reviewer"]["contextSha256"] = json!(digest('2'));
        assert!(check(wrong, 1).is_err());
        let mut abstained = review(1, second[1..].to_vec());
        abstained["abstentions"] = json!([{"position":1,"requestSha256":digest('8'),"wavSha256":digest('b'),"reason":"Actual audio unavailable."}]);
        assert!(check(abstained, 1)?);
        assert!(material_disagreement(&[
            json!({"sourceBoundHeldOutScreenPassed":true}),
            json!({"sourceBoundHeldOutScreenPassed":false})
        ]));
        Ok(())
    }
}
