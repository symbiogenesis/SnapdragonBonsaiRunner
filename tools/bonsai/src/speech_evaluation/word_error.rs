//! Offline corpus word error rate over paired, independently pinned transcripts.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::FilePin;
use crate::{Result, bounded_input, identity};

mod edit_resources;
pub(super) use edit_resources::{PlanRequest, plan, profile};
#[cfg(windows)]
pub(super) use edit_resources::{CaptureRequest, capture};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Request {
    reference: FilePin,
    recognition: FilePin,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Corpus {
    schema_version: u32,
    role: Role,
    clips: Vec<Clip>,
    #[serde(default)]
    profile: Option<Profile>,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Profile {
    executable_sha256: String,
    settings_sha256: String,
    model_sha256: String,
    adapter_sha256: Option<String>,
    adapter_scale: Option<f32>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct EditComparison {
    reference: FilePin,
    executable_sha256: String,
    settings_sha256: String,
    reference_model_sha256: String,
    smaller_model_sha256: String,
    adapter_sha256: String,
    adapter_scale: f32,
    original: FilePin,
    smaller: FilePin,
    edited: FilePin,
    #[serde(default)]
    resource_assessment: Option<edit_resources::Request>,
}

#[derive(Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Role {
    Reference,
    Recognition,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Clip {
    pcm_sha256: String,
    text: String,
}

fn read_corpus(
    pin: &FilePin,
    role: Role,
    expected: Option<&Profile>,
) -> Result<BTreeMap<String, String>> {
    let bytes = pin.read(2 * 1024 * 1024)?;
    let corpus: Corpus = bounded_input::read_json_bytes(&bytes)?;
    if corpus.schema_version != if expected.is_some() { 2 } else { 1 }
        || corpus.role != role
        || corpus.profile.as_ref() != expected
        || !(1..=64).contains(&corpus.clips.len())
    {
        return Err(
            "ASR corpus schema, role, producer profile or clip count differs from the comparison."
                .into(),
        );
    }
    let mut clips = BTreeMap::new();
    for clip in corpus.clips {
        if !identity::is_lower_hex(&clip.pcm_sha256, 64)
            || clip.text.contains('\0')
            || clip.text.len() > 32 * 1024
            || clip.text.split_whitespace().count() > 1024
        {
            return Err("Invalid PCM identity or transcript extent in ASR corpus.".into());
        }
        if clips.insert(clip.pcm_sha256, clip.text).is_some() {
            return Err("An ASR corpus contains a duplicate PCM identity.".into());
        }
    }
    Ok(clips)
}

#[derive(Clone, Copy, Default)]
struct Edits {
    substitutions: u32,
    deletions: u32,
    insertions: u32,
}

impl Edits {
    fn total(self) -> u32 {
        self.substitutions + self.deletions + self.insertions
    }
}

fn align(reference: &[&str], recognition: &[&str]) -> Edits {
    // Each cell tracks one minimum-cost alignment. Equal-cost mismatches choose
    // substitution, deletion, then insertion, making the component counts stable.
    let mut row = vec![Edits::default(); recognition.len() + 1];
    for index in 1..row.len() {
        row[index].insertions = row[index - 1].insertions + 1;
    }
    for &expected in reference {
        let mut diagonal = row[0];
        row[0].deletions += 1;
        for (index, &actual) in recognition.iter().enumerate() {
            let above = row[index + 1];
            let left = row[index];
            row[index + 1] = if expected == actual {
                diagonal
            } else if diagonal.total() <= above.total() && diagonal.total() <= left.total() {
                Edits {
                    substitutions: diagonal.substitutions + 1,
                    ..diagonal
                }
            } else if above.total() <= left.total() {
                Edits {
                    deletions: above.deletions + 1,
                    ..above
                }
            } else {
                Edits {
                    insertions: left.insertions + 1,
                    ..left
                }
            };
            diagonal = above;
        }
    }
    row[recognition.len()]
}

#[derive(Default)]
struct Counts {
    reference_words: u32,
    recognized_words: u32,
    edits: Edits,
}

impl Counts {
    fn report(&self) -> Value {
        let errors = self.edits.total();
        let rate = (self.reference_words != 0)
            .then(|| f64::from(errors) / f64::from(self.reference_words));
        json!({
            "referenceWords": self.reference_words, "recognizedWords": self.recognized_words,
            "substitutions": self.edits.substitutions, "deletions": self.edits.deletions,
            "insertions": self.edits.insertions, "wordErrors": errors, "wordErrorRate": rate
        })
    }
}

pub(super) fn score(request: &Request) -> Result<Value> {
    let references = read_corpus(&request.reference, Role::Reference, None)?;
    let (totals, clips) = score_arm(&references, &request.recognition, None, &mut 0)?;
    Ok(json!({
        "schemaVersion": 1, "metric": "literal-unicode-whitespace-wer-v1",
        "referenceSha256": request.reference.sha256, "recognitionSha256": request.recognition.sha256,
        "clips": clips, "corpus": totals.report(), "productionQualified": false
    }))
}

fn score_arm(
    references: &BTreeMap<String, String>,
    recognition: &FilePin,
    profile: Option<&Profile>,
    cells: &mut usize,
) -> Result<(Counts, Vec<Value>)> {
    let recognitions = read_corpus(recognition, Role::Recognition, profile)?;
    if references.keys().ne(recognitions.keys()) {
        return Err(
            "ASR reference and recognition corpora must cover the same PCM identities.".into(),
        );
    }
    let mut totals = Counts::default();
    let mut clips = Vec::with_capacity(references.len());
    for (pcm, text) in references {
        let reference = text.split_whitespace().collect::<Vec<_>>();
        let recognition = recognitions[pcm].split_whitespace().collect::<Vec<_>>();
        *cells += reference.len() * recognition.len();
        if *cells > 8 * 1024 * 1024 {
            return Err("ASR corpus exceeds the word-alignment work limit.".into());
        }
        let edits = align(&reference, &recognition);
        let counts = Counts {
            reference_words: u32::try_from(reference.len()).map_err(|error| error.to_string())?,
            recognized_words: u32::try_from(recognition.len())
                .map_err(|error| error.to_string())?,
            edits,
        };
        totals.reference_words += counts.reference_words;
        totals.recognized_words += counts.recognized_words;
        totals.edits.substitutions += edits.substitutions;
        totals.edits.deletions += edits.deletions;
        totals.edits.insertions += edits.insertions;
        let mut report = counts.report();
        report["pcmSha256"] = pcm.as_str().into();
        clips.push(report);
    }
    Ok((totals, clips))
}

pub(super) fn compare(request: &EditComparison) -> Result<Value> {
    if [
        &request.executable_sha256,
        &request.settings_sha256,
        &request.reference_model_sha256,
        &request.smaller_model_sha256,
        &request.adapter_sha256,
    ]
    .iter()
    .any(|pin| !identity::is_lower_hex(pin, 64))
        || request.reference_model_sha256 == request.smaller_model_sha256
        || !(0.0 < request.adapter_scale && request.adapter_scale <= 2.0)
    {
        return Err("ASR comparison requires distinct model pins, source and settings pins, and an active pinned adapter.".into());
    }
    let references = read_corpus(&request.reference, Role::Reference, None)?;
    let mut cells = 0;
    let mut profile = Profile {
        executable_sha256: request.executable_sha256.clone(),
        settings_sha256: request.settings_sha256.clone(),
        model_sha256: request.reference_model_sha256.clone(),
        adapter_sha256: None,
        adapter_scale: None,
    };
    let mut arms = serde_json::Map::new();
    let mut score = |name: &str, pin: &FilePin, profile: &Profile| -> Result<u32> {
        let (totals, clips) = score_arm(&references, pin, Some(profile), &mut cells)?;
        let errors = totals.edits.total();
        arms.insert(
            name.into(),
            json!({"recognitionSha256": pin.sha256, "profile": profile,
            "clips": clips, "corpus": totals.report()}),
        );
        Ok(errors)
    };
    let original_errors = score("original", &request.original, &profile)?;
    profile
        .model_sha256
        .clone_from(&request.smaller_model_sha256);
    let smaller_errors = score("smaller", &request.smaller, &profile)?;
    profile.adapter_sha256 = Some(request.adapter_sha256.clone());
    profile.adapter_scale = Some(request.adapter_scale);
    let edited_errors = score("edited", &request.edited, &profile)?;
    let resource_screen = request
        .resource_assessment
        .as_ref()
        .map(|assessment| {
            edit_resources::assess(
                assessment,
                request,
                original_errors,
                smaller_errors,
                edited_errors,
                &references,
            )
        })
        .transpose()?;
    Ok(
        json!({"schemaVersion":1, "metric":"literal-unicode-whitespace-wer-v1",
        "referenceSha256":request.reference.sha256, "arms":arms,
        "editedMinusOriginalWordErrors": i64::from(edited_errors) - i64::from(original_errors),
        "editedMinusSmallerWordErrors": i64::from(edited_errors) - i64::from(smaller_errors),
        "resourceScreen":resource_screen,
        "productionQualified":false}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bounded_input::ScratchDir;
    use std::{fs, path::Path};

    fn clip(byte: u8, text: &str) -> Value {
        json!({"pcmSha256": const_hex::encode([byte; 32]), "text": text})
    }

    fn pinned(path: &Path, role: &str, clips: &[Value]) -> Result<Value> {
        let corpus = json!({"schemaVersion": 1, "role": role, "clips": clips});
        let bytes = serde_json::to_vec(&corpus).map_err(|error| error.to_string())?;
        fs::write(path, &bytes).map_err(|error| error.to_string())?;
        Ok(json!({"path": path, "sha256": identity::sha256(&bytes)}))
    }

    #[test]
    fn asr_edit_compare_binds_three_producer_profiles_to_one_reference() -> Result<()> {
        let dir = ScratchDir::new("asr-edit-comparison")?;
        let make_pcm = |name: &str, sample: f32| -> Result<Value> {
            let path = dir.join(name);
            let bytes = sample.to_le_bytes();
            fs::write(&path, bytes).map_err(|error| error.to_string())?;
            Ok(json!({"path":path,"sha256":identity::sha256(&bytes)}))
        };
        let pcm_one = make_pcm("one.pcm", 0.0)?;
        let pcm_two = make_pcm("two.pcm", 0.5)?;
        let cmp_clip = |pcm: &Value, text: &str| json!({"pcmSha256":pcm["sha256"],"text":text});
        let reference = pinned(
            &dir.join("ref.json"),
            "reference",
            &[cmp_clip(&pcm_one, "one"), cmp_clip(&pcm_two, "two")],
        )?;
        let digest = |byte| const_hex::encode([byte; 32]);
        let lock: Value =
            serde_json::from_str(include_str!("../../../../src/speech-asr/model.lock.json"))
                .map_err(|error| error.to_string())?;
        let reference_model = lock["sha256"].as_str().ok_or("Missing reference digest.")?;
        let arm = |name: &str, model: &str, active: bool, words: [&str; 2]| -> Result<Value> {
            let path = dir.join(name);
            let corpus = json!({"schemaVersion":2, "role":"recognition", "profile":{
                "executableSha256":digest(40), "settingsSha256":digest(41), "modelSha256":model,
                "adapterSha256":active.then(|| digest(44)), "adapterScale":active.then_some(0.75)
            }, "clips":[cmp_clip(&pcm_two,words[1]),cmp_clip(&pcm_one,words[0])]});
            let bytes = serde_json::to_vec(&corpus).map_err(|error| error.to_string())?;
            fs::write(&path, &bytes).map_err(|error| error.to_string())?;
            Ok(json!({"path":path, "sha256":identity::sha256(&bytes)}))
        };
        let original = arm("original.json", reference_model, false, ["one", "two"])?;
        let smaller = arm("smaller.json", &digest(43), false, ["one", "too"])?;
        let edited = arm("edited.json", &digest(43), true, ["won", "two"])?;
        let mut request = json!({"operation":"asr-edit-compare", "reference":reference,
            "executableSha256":digest(40), "settingsSha256":digest(41), "referenceModelSha256":reference_model,
            "smallerModelSha256":digest(43), "adapterSha256":digest(44), "adapterScale":0.75,
            "original":original, "smaller":smaller, "edited":edited});
        let report = super::super::run(request.clone())?;
        assert_eq!(report["editedMinusOriginalWordErrors"], 1);
        assert_eq!(report["editedMinusSmallerWordErrors"], 0);
        let edited_clips = report["arms"]["edited"]["clips"]
            .as_array()
            .ok_or("edited clips")?;
        assert!(
            edited_clips
                .iter()
                .any(|clip| clip["pcmSha256"] == pcm_one["sha256"] && clip["wordErrors"] == 1)
        );
        assert!(
            edited_clips
                .iter()
                .any(|clip| clip["pcmSha256"] == pcm_two["sha256"] && clip["wordErrors"] == 0)
        );
        request["adapterScale"] = json!(1);
        assert!(super::super::run(request.clone()).is_err());
        request["adapterScale"] = json!(0.75);
        request["edited"] = smaller.clone();
        assert!(super::super::run(request.clone()).is_err());
        request["edited"] = arm("edited-correct.json", &digest(43), true, ["one", "two"])?;
        let pin_json = |name: &str, value: &Value| -> Result<Value> {
            let path = dir.join(name);
            let bytes = serde_json::to_vec(value).map_err(|error| error.to_string())?;
            fs::write(&path, &bytes).map_err(|error| error.to_string())?;
            Ok(json!({"path":path, "sha256":identity::sha256(&bytes)}))
        };
        let derivation = pin_json(
            "derivation.json",
            &json!({
                "schemaVersion":2,"kind":"bonsai-speech-lora-diff-extract","target":"asr",
                "sourcePinsVerified":true,"asrRecoveryGeometryCompared":true,
                "asrRecoveryRetainedTensorBytes":1,"published":true,
                "baseGgufSha256":digest(43),"baseGgufBytes":10,
                "tunedGgufSha256":reference_model,"tunedGgufBytes":lock["bytes"],"artifactSha256":digest(44),"artifactBytes":100
            }),
        )?;
        let workload = pin_json(
            "workload.json",
            &json!({"schemaVersion":1,"referenceSha256":reference["sha256"],
                "settingsSha256":digest(41),
                "clips":[{"pcm":pcm_one,"sampleCount":1},{"pcm":pcm_two,"sampleCount":1}]}),
        )?;
        let plan = pin_json(
            "resource-plan.json",
            &json!({
                "schemaVersion":1,"referenceSha256":reference["sha256"],"executableSha256":digest(40),
                "settingsSha256":digest(41),"referenceModelSha256":reference_model,
                "smallerModelSha256":digest(43),"adapterSha256":digest(44),"adapterScale":0.75,
                "derivation":derivation,"workloadSha256":workload["sha256"],"order":["smaller","original","edited"],
                "budgetMs":1000,"budgetReason":"Fixed synthetic corpus.","minLatencySavingsBasisPoints":1000,
                "minPrivateSavingsBytes":10
            }),
        )?;
        let power = json!({"acStatus":"connected","batterySaver":false,"chargePercent":75});
        let observation = |name: &str, ms: u32, private: u64| {
            json!({"arm":name,"recognitionSha256":request[name]["sha256"],
                "totalMs":ms,"peakPrivateBytes":private,"complete":true,
                "pcmSha256s":[pcm_one["sha256"],pcm_two["sha256"]],
                "cleanupComplete":true,"before":power,"after":power})
        };
        let mut capture = json!({"schemaVersion":1,"planSha256":plan["sha256"],
            "workloadSha256":workload["sha256"],"aggregateMs":400,"aggregateCleanupComplete":true,
            "observedPowerChange":false,"before":power,"after":power,
            "observations":[observation("smaller",75,75),observation("original",100,100),observation("edited",80,80)]});
        let evaluate = |capture: &Value| -> Result<Value> {
            let mut request = request.clone();
            request["resourceAssessment"] = json!({"plan":plan, "capture":pin_json("resources.json",capture)?,"workload":workload});
            super::super::run(request)
        };
        let screen = evaluate(&capture)?["resourceScreen"].clone();
        assert_eq!(screen["screenPassed"], true);
        assert_eq!(screen["workloadBytesVerified"], true);
        assert_eq!(screen["captureOrderVerified"], true);
        assert_eq!(screen["editImprovedSmaller"], true);
        assert_eq!(screen["independentProvenanceVerified"], false);
        let mut legacy = request.clone();
        legacy["resourceAssessment"] =
            json!({"plan":plan,"capture":pin_json("legacy-resources.json",&capture)?});
        let pending = super::super::run(legacy)?["resourceScreen"].clone();
        assert_eq!(pending["screenPassed"], false);
        assert_eq!(pending["workloadBytesVerified"], false);
        let mut missing = capture.clone();
        missing["observations"][1]
            .as_object_mut()
            .ok_or("observation")?
            .remove("pcmSha256s");
        assert_eq!(
            evaluate(&missing)?["resourceScreen"]["captureOrderVerified"],
            false
        );
        let mut wrong_order = capture.clone();
        wrong_order["observations"][1]["pcmSha256s"] =
            json!([pcm_two["sha256"], pcm_one["sha256"]]);
        assert!(evaluate(&wrong_order).is_err());
        capture["observations"][2]["after"]["acStatus"] = json!("unknown");
        let screen = evaluate(&capture)?["resourceScreen"].clone();
        assert_eq!(screen["screenPassed"], false);
        assert!(screen["latencyThresholdMet"].is_null());
        capture["observations"][2]["after"] = power.clone();
        capture["observations"][2]["recognitionSha256"] = smaller["sha256"].clone();
        assert!(evaluate(&capture).is_err());
        capture["observations"][2]["recognitionSha256"] = request["edited"]["sha256"].clone();
        fs::write(dir.join("one.pcm"), 0.25_f32.to_le_bytes())
            .map_err(|error| error.to_string())?;
        assert!(evaluate(&capture).is_err());
        Ok(())
    }

    #[test]
    fn asr_word_error_pairs_frozen_clips_and_weights_the_corpus() -> Result<()> {
        let dir = ScratchDir::new("asr-wer")?;
        let reference = pinned(
            &dir.join("ref.json"),
            "reference",
            &[
                clip(1, "Un café\u{2003}ici."),
                clip(2, "a b"),
                clip(3, ""),
                clip(4, "fin"),
            ],
        )?;
        let recognition = pinned(
            &dir.join("observed.json"),
            "recognition",
            &[
                clip(4, ""),
                clip(3, "unexpected speech"),
                clip(2, "b a"),
                clip(1, "un café\nici."),
            ],
        )?;
        let report = super::super::run(json!({
            "operation": "asr-word-error", "reference": reference, "recognition": recognition
        }))?;
        assert_eq!(report["referenceSha256"], reference["sha256"]);
        assert_eq!(report["recognitionSha256"], recognition["sha256"]);
        assert_eq!(report["clips"][0]["wordErrorRate"], 1.0 / 3.0);
        // The tied "a b" -> "b a" alignment chooses two substitutions.
        assert_eq!(report["clips"][1]["substitutions"], 2);
        assert!(report["clips"][2]["wordErrorRate"].is_null());
        assert_eq!(report["clips"][2]["insertions"], 2);
        assert_eq!(
            report["corpus"],
            json!({
                "referenceWords": 6, "recognizedWords": 7, "substitutions": 3,
                "deletions": 1, "insertions": 2, "wordErrors": 6, "wordErrorRate": 1.0
            })
        );
        assert!(!report.to_string().contains("café"));
        let difference = align(&["café", "here."], &["cafe\u{301}", "here"]);
        assert_eq!(difference.substitutions, 2);
        Ok(())
    }

    #[test]
    fn asr_word_error_rejects_changed_bytes_duplicate_or_unpaired_clips() -> Result<()> {
        let dir = ScratchDir::new("asr-wer-admit")?;
        let reference = pinned(&dir.join("ref.json"), "reference", &[clip(1, "one")])?;
        let path = dir.join("observed.json");
        let request = |recognition: &Value| {
            json!({
                "operation": "asr-word-error", "reference": reference, "recognition": recognition
            })
        };
        for (role, clips) in [
            ("recognition", vec![]),
            ("recognition", vec![clip(1, "one"), clip(1, "two")]),
            ("recognition", vec![clip(2, "one")]),
            ("recognition", vec![clip(1, &"w ".repeat(1025))]),
            ("reference", vec![clip(1, "one")]),
        ] {
            let pin = pinned(&path, role, &clips)?;
            assert!(super::super::run(request(&pin)).is_err());
        }
        let pin = pinned(&path, "recognition", &[clip(1, "one")])?;
        let _changed = pinned(&path, "recognition", &[clip(1, "two")])?;
        assert!(super::super::run(request(&pin)).is_err());
        Ok(())
    }
}
