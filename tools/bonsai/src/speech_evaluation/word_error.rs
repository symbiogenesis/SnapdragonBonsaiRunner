//! Offline corpus word error rate over paired, independently pinned transcripts.

use std::{collections::BTreeMap, path::PathBuf};

use serde::Deserialize;
use serde_json::{Value, json};

use crate::{Result, bounded_input, identity};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Request {
    reference: FilePin,
    recognition: FilePin,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FilePin {
    path: PathBuf,
    sha256: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Corpus {
    schema_version: u32,
    role: Role,
    clips: Vec<Clip>,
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

fn read_corpus(pin: &FilePin, role: Role) -> Result<BTreeMap<String, String>> {
    if !identity::is_lower_hex(&pin.sha256, 64) {
        return Err("Expected the lowercase SHA-256 of the original ASR corpus file.".into());
    }
    let file = bounded_input::open_plain_regular_file(&pin.path)?;
    let bytes = bounded_input::read_open_file(file, 2 * 1024 * 1024, "ASR corpus exceeds 2 MiB.")?;
    if identity::sha256(&bytes) != pin.sha256 {
        return Err("ASR corpus digest differs from its supplied pin.".into());
    }
    let corpus: Corpus = bounded_input::read_json_bytes(&bytes)?;
    if corpus.schema_version != 1 || corpus.role != role || !(1..=64).contains(&corpus.clips.len())
    {
        return Err("Expected the specified schema-1 ASR corpus role and 1 to 64 clips.".into());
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
    let references = read_corpus(&request.reference, Role::Reference)?;
    let recognitions = read_corpus(&request.recognition, Role::Recognition)?;
    if references.keys().ne(recognitions.keys()) {
        return Err(
            "ASR reference and recognition corpora must cover the same PCM identities.".into(),
        );
    }
    let mut totals = Counts::default();
    let mut clips = Vec::with_capacity(references.len());
    let mut cells = 0;
    for (pcm, text) in &references {
        let reference = text.split_whitespace().collect::<Vec<_>>();
        let recognition = recognitions[pcm].split_whitespace().collect::<Vec<_>>();
        cells += reference.len() * recognition.len();
        if cells > 8 * 1024 * 1024 {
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
    Ok(json!({
        "schemaVersion": 1, "metric": "literal-unicode-whitespace-wer-v1",
        "referenceSha256": request.reference.sha256, "recognitionSha256": request.recognition.sha256,
        "clips": clips, "corpus": totals.report(), "productionQualified": false
    }))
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
