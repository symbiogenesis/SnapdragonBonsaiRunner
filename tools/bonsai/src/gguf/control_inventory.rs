//! Offline control-token inventory for explicitly locked native chat weights.

use std::collections::BTreeSet;
use std::path::PathBuf;

use bonsai_gguf::{Metadata, MetadataArray, MetadataValue, VerifiedModel};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{INFERENCE, count, external, pin, text};
use crate::identity::Hasher;

const BONSAI: &str = include_str!("../../../../config/bonsai-2-5-27b.lock.json");
const NARIQ: &str = include_str!("../../../../config/nariq-qwen38.lock.json");
// The broker checks this fixture against every production matcher group.
const BROKER_POLICY: &str =
    include_str!("../../../../src/broker/tests/fixtures/swift-control-tokens.json");
const BROKER_DIGEST_FORMAT: &str = "bonsai-broker-control-spellings-v1";
const HEADER_LIMIT: usize = 128 * 1024 * 1024;
const MAX_SPECIALS: usize = 4096;
const MAX_SPELLING_BYTES: usize = 256;

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "kebab-case")]
enum Profile {
    Bonsai25Pq2,
    Bonsai25Ptq1,
    #[serde(rename = "nariq-2.0bpw")]
    Nariq20,
    #[serde(rename = "nariq-2.5bpw")]
    Nariq25,
    #[serde(rename = "nariq-3.0bpw")]
    Nariq30,
}

impl Profile {
    const fn selection(self) -> (&'static str, &'static str, &'static str) {
        match self {
            Self::Bonsai25Pq2 => (BONSAI, "pq2", bonsai_gguf::PRISM_DIALECT),
            Self::Bonsai25Ptq1 => (BONSAI, "ptq1", bonsai_gguf::PRISM_DIALECT),
            Self::Nariq20 => (NARIQ, "2.0bpw", bonsai_gguf::NARIQ_DIALECT),
            Self::Nariq25 => (NARIQ, "2.5bpw", bonsai_gguf::NARIQ_DIALECT),
            Self::Nariq30 => (NARIQ, "3.0bpw", bonsai_gguf::NARIQ_DIALECT),
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Request {
    profile: Profile,
    model_path: PathBuf,
}

#[derive(Debug, Serialize, PartialEq, Eq)]
struct Entry<'a> {
    id: usize,
    kind: i32,
    spelling: &'a str,
}

#[derive(Deserialize)]
struct BrokerPolicyFixture {
    entries: Vec<BrokerPolicyEntry>,
}

#[derive(Deserialize)]
struct BrokerPolicyEntry {
    spelling: String,
}

fn add_len(hash: &mut Hasher, length: usize) -> crate::Result<()> {
    hash.update(
        &u64::try_from(length)
            .map_err(|error| error.to_string())?
            .to_le_bytes(),
    )
}

fn add_text(hash: &mut Hasher, value: &str) -> crate::Result<()> {
    add_len(hash, value.len())?;
    hash.update(value.as_bytes())
}

fn tokenizer_text<'a>(metadata: &'a Metadata, key: &str) -> crate::Result<&'a str> {
    metadata
        .get(key)
        .and_then(MetadataValue::as_str)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| format!("Locked GGUF requires nonempty {key} text."))
}

fn string_array<'a>(metadata: &'a Metadata, key: &str) -> crate::Result<&'a [String]> {
    match metadata.get(key).and_then(MetadataValue::as_array) {
        Some(MetadataArray::String(values)) if !values.is_empty() => Ok(values),
        _ => Err(format!(
            "Locked GGUF requires a nonempty {key} STRING array."
        )),
    }
}

fn inventory(metadata: &Metadata) -> crate::Result<(String, Vec<Entry<'_>>)> {
    let model = tokenizer_text(metadata, "tokenizer.ggml.model")?;
    let pre = tokenizer_text(metadata, "tokenizer.ggml.pre")?;
    if model != "gpt2" || pre != "qwen35" {
        return Err("Locked chat inventory requires the gpt2/qwen35 tokenizer.".into());
    }
    let tokens = string_array(metadata, "tokenizer.ggml.tokens")?;
    let merges = string_array(metadata, "tokenizer.ggml.merges")?;
    let template = tokenizer_text(metadata, "tokenizer.chat_template")?;
    let Some(MetadataArray::I32(kinds)) = metadata
        .get("tokenizer.ggml.token_type")
        .and_then(MetadataValue::as_array)
        .filter(|array| array.len() == tokens.len())
    else {
        return Err("Token types must be an INT32 array with one entry per spelling.".into());
    };

    let mut hash = Hasher::new()?;
    hash.update(b"bonsai-chat-tokenizer-v1\0")?;
    for value in [model, pre, template] {
        add_text(&mut hash, value)?;
    }
    add_len(&mut hash, tokens.len())?;
    let mut entries = Vec::new();
    let mut spellings = BTreeSet::new();
    for (id, (spelling, &kind)) in tokens.iter().zip(kinds).enumerate() {
        if !(1..=6).contains(&kind) {
            return Err("Locked GGUF has an unsupported tokenizer token type.".into());
        }
        if matches!(kind, 3 | 4) {
            if spelling.is_empty()
                || spelling.len() > MAX_SPELLING_BYTES
                || entries.len() == MAX_SPECIALS
                || !spellings.insert(spelling)
            {
                return Err(
                    "Control spellings must be nonempty, unique and within their bounds.".into(),
                );
            }
            entries.push(Entry { id, kind, spelling });
        }
        hash.update(&kind.to_le_bytes())?;
        add_text(&mut hash, spelling)?;
    }
    add_len(&mut hash, merges.len())?;
    for merge in merges {
        add_text(&mut hash, merge)?;
    }
    Ok((hash.finalize_hex()?, entries))
}

fn compare_broker_policy(entries: &[Entry<'_>]) -> crate::Result<Value> {
    let fixture: BrokerPolicyFixture =
        serde_json::from_str(BROKER_POLICY).map_err(|error| error.to_string())?;
    let broker_spellings: BTreeSet<_> = fixture
        .entries
        .iter()
        .map(|entry| entry.spelling.as_str())
        .collect();
    if broker_spellings.is_empty()
        || broker_spellings.contains("")
        || broker_spellings.len() != fixture.entries.len()
    {
        return Err("Broker control spellings must be nonempty and unique.".into());
    }
    let model_spellings: BTreeSet<_> = entries.iter().map(|entry| entry.spelling).collect();
    let model_only: Vec<_> = entries
        .iter()
        .filter(|entry| !broker_spellings.contains(entry.spelling))
        .collect();
    let broker_only: Vec<_> = broker_spellings.difference(&model_spellings).collect();

    let mut digest = Hasher::new()?;
    digest.update(BROKER_DIGEST_FORMAT.as_bytes())?;
    digest.update(b"\0")?;
    add_len(&mut digest, broker_spellings.len())?;
    for spelling in &broker_spellings {
        add_text(&mut digest, spelling)?;
    }
    Ok(json!({
        "spellingDigestFormat": BROKER_DIGEST_FORMAT,
        "spellingSha256": digest.finalize_hex()?,
        "spellingCount": broker_spellings.len(),
        "sameExactSpellings": model_only.is_empty() && broker_only.is_empty(),
        "modelOnly": model_only,
        "brokerOnly": broker_only,
    }))
}

pub(super) fn run(request: &Request) -> crate::Result<Value> {
    external(&request.model_path)?;
    let (lock, variant, dialect) = request.profile.selection();
    let lock = pin(lock)?;
    let model = &lock["variants"][variant];
    let bytes = count(model, "bytes")?;
    let sha256 = text(model, "sha256")?;
    let verified = VerifiedModel::open(&request.model_path, dialect, bytes, sha256, HEADER_LIMIT)
        .map_err(|error| error.to_string())?;
    if verified.tensors().len()
        != usize::try_from(count(model, "tensorCount")?).map_err(|error| error.to_string())?
    {
        return Err("Verified GGUF tensor count differs from the compiled lock.".into());
    }
    let (tokenizer_sha256, entries) = inventory(verified.metadata())?;
    let comparison = compare_broker_policy(&entries)?;
    let prism = pin(INFERENCE)?;
    Ok(json!({
        "schemaVersion": 1,
        "model": {
            "repository": text(&lock, "repository")?, "revision": text(&lock, "revision")?,
            "variant": variant, "filename": text(model, "filename")?, "bytes": bytes,
            "sha256": sha256, "dialect": dialect,
        },
        "prismRevision": text(&prism, "commit")?,
        "tokenizerDigestFormat": "bonsai-chat-tokenizer-v1",
        "tokenizerSha256": tokenizer_sha256,
        "entries": entries,
        "brokerPolicyComparison": comparison,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn metadata(tokens: &[&str], kinds: Vec<i32>) -> Metadata {
        Metadata::from([
            (
                "tokenizer.ggml.model".into(),
                MetadataValue::String("gpt2".into()),
            ),
            (
                "tokenizer.ggml.pre".into(),
                MetadataValue::String("qwen35".into()),
            ),
            (
                "tokenizer.chat_template".into(),
                MetadataValue::String("template".into()),
            ),
            (
                "tokenizer.ggml.merges".into(),
                MetadataValue::Array(MetadataArray::String(vec!["a b".into()])),
            ),
            (
                "tokenizer.ggml.tokens".into(),
                MetadataValue::Array(MetadataArray::String(
                    tokens.iter().map(|token| (*token).into()).collect(),
                )),
            ),
            (
                "tokenizer.ggml.token_type".into(),
                MetadataValue::Array(MetadataArray::I32(kinds)),
            ),
        ])
    }

    #[test]
    fn active_control_inventory_binds_tokens_types_and_chat_template() -> crate::Result<()> {
        let original = metadata(
            &["normal", "<control>", "予約", "<control>"],
            vec![1, 3, 4, 1],
        );
        let (digest, entries) = inventory(&original)?;
        assert_eq!(
            entries,
            [
                Entry {
                    id: 1,
                    kind: 3,
                    spelling: "<control>"
                },
                Entry {
                    id: 2,
                    kind: 4,
                    spelling: "予約"
                }
            ]
        );
        assert!(crate::identity::is_lower_hex(&digest, 64));
        let changed_types = metadata(
            &["normal", "<control>", "予約", "<control>"],
            vec![1, 4, 3, 1],
        );
        assert_ne!(inventory(&changed_types)?.0, digest);
        let mut changed_template = original.clone();
        changed_template.insert(
            "tokenizer.chat_template".into(),
            MetadataValue::String("template ".into()),
        );
        assert_ne!(inventory(&changed_template)?.0, digest);
        let mut changed_merges = original.clone();
        changed_merges.insert(
            "tokenizer.ggml.merges".into(),
            MetadataValue::Array(MetadataArray::String(vec!["b a".into()])),
        );
        assert_ne!(inventory(&changed_merges)?.0, digest);
        for invalid in [
            metadata(&["<same>", "<same>"], vec![3, 4]),
            metadata(&["<short>"], Vec::new()),
            metadata(&["invalid-kind"], vec![0]),
            metadata(&[""], vec![4]),
        ] {
            assert!(inventory(&invalid).is_err());
        }
        for (profile, expected) in [
            ("bonsai25-pq2", "pq2"),
            ("bonsai25-ptq1", "ptq1"),
            ("nariq-2.0bpw", "2.0bpw"),
            ("nariq-2.5bpw", "2.5bpw"),
            ("nariq-3.0bpw", "3.0bpw"),
        ] {
            let request: Request =
                serde_json::from_value(json!({"profile": profile, "modelPath": "fixture.gguf"}))
                    .map_err(|error| error.to_string())?;
            let (lock, selected, _) = request.profile.selection();
            assert_eq!(selected, expected);
            assert!(crate::identity::is_lower_hex(
                text(&pin(lock)?["variants"][selected], "sha256")?,
                64
            ));
        }
        Ok(())
    }

    #[test]
    fn active_control_inventory_reports_both_exact_spelling_differences() -> crate::Result<()> {
        let fixture: BrokerPolicyFixture =
            serde_json::from_str(BROKER_POLICY).map_err(|error| error.to_string())?;
        let mut entries: Vec<_> = fixture
            .entries
            .iter()
            .rev()
            .enumerate()
            .map(|(id, entry)| Entry {
                id,
                kind: 4,
                spelling: &entry.spelling,
            })
            .collect();
        let identical = compare_broker_policy(&entries)?;
        assert_eq!(identical["spellingCount"], 33);
        assert_eq!(identical["sameExactSpellings"], true);
        assert_eq!(identical["modelOnly"], json!([]));
        assert_eq!(identical["brokerOnly"], json!([]));
        assert!(
            identical["spellingSha256"]
                .as_str()
                .is_some_and(|digest| crate::identity::is_lower_hex(digest, 64))
        );

        let omitted = entries[0].spelling;
        entries[0] = Entry {
            id: 0,
            kind: 3,
            spelling: "<fixture-only>",
        };
        let different = compare_broker_policy(&entries)?;
        assert_eq!(different["sameExactSpellings"], false);
        assert_eq!(different["spellingSha256"], identical["spellingSha256"]);
        assert_eq!(different["brokerOnly"], json!([omitted]));
        assert_eq!(
            different["modelOnly"],
            json!([{ "id": 0, "kind": 3, "spelling": "<fixture-only>" }])
        );
        Ok(())
    }
}
