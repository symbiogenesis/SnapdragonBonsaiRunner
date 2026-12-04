//! Load the shared speech LoRA artifact into the ASR inference types.
#![forbid(unsafe_code)]

use std::{io, path::Path};

use bonsai_artifacts::speech_lora::{self, SpeechLoraA, SpeechLoraArtifact, SpeechTarget};

use crate::lora::{AsrLoraAdapter, AsrLoraDownStorage, AsrLoraProjectionPatch, SparseLoraRow};

fn into_adapter(artifact: SpeechLoraArtifact) -> io::Result<AsrLoraAdapter> {
    let patches = artifact
        .patches
        .into_iter()
        .map(|(site, patch)| {
            let lora_a = match patch.lora_a {
                SpeechLoraA::Dense { values } => AsrLoraDownStorage::Dense(values),
                SpeechLoraA::Sparse { rows } => AsrLoraDownStorage::Sparse(
                    rows.into_iter()
                        .map(|row| SparseLoraRow {
                            indices: row.indices,
                            values: row.values,
                        })
                        .collect(),
                ),
            };
            (
                site,
                AsrLoraProjectionPatch {
                    in_dim: patch.in_dim,
                    out_dim: patch.out_dim,
                    rank: patch.rank,
                    alpha_over_rank: patch.alpha_over_rank,
                    scale: patch.scale,
                    lora_a,
                    lora_b: patch.lora_b,
                },
            )
        })
        .collect();
    AsrLoraAdapter::new(artifact.name, patches)
}

/// Parses a speech LoRA JSON string for the ASR runtime.
///
/// # Errors
/// Rejects malformed JSON, invalid artifacts and artifacts for another target.
pub fn from_json_str(json: &str) -> io::Result<AsrLoraAdapter> {
    into_adapter(speech_lora::from_json_str(json, SpeechTarget::Asr)?)
}

/// Reads an ASR LoRA artifact from an absolute path with an optional SHA-256 pin.
///
/// # Errors
/// Rejects non-absolute or redirected leaf paths, oversized files, digest mismatches,
/// and invalid artifacts.
pub fn load_asr_lora_from_file(
    path: &Path,
    expected_sha256: Option<&str>,
) -> io::Result<AsrLoraAdapter> {
    into_adapter(speech_lora::load_from_file(
        path,
        expected_sha256,
        SpeechTarget::Asr,
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::{Block, CachePrecision, Config, Model, Projection};
    use crate::protocol::PromptTokens;
    use std::{
        fs,
        sync::Arc,
        time::{SystemTime, UNIX_EPOCH},
    };

    fn sha256_lower_hex(bytes: &[u8]) -> io::Result<String> {
        let digest = bonsai_native_hash::hash_bytes(bytes)?;
        let mut out = String::with_capacity(64);
        for byte in digest {
            use std::fmt::Write as _;
            let _ = write!(out, "{byte:02x}");
        }
        Ok(out)
    }

    fn dense_json(scale: f32) -> String {
        serde_json::json!({
            "schemaVersion": 1,
            "kind": "bonsai-speech-lora-v1",
            "target": "asr",
            "name": "asr-accent-r1",
            "patches": {
                "dec.blocks.0.attn.o.weight": {
                    "inDim": 2,
                    "outDim": 2,
                    "rank": 1,
                    "alphaOverRank": 1.0,
                    "scale": scale,
                    "loraA": {
                        "format": "dense",
                        "values": [0.5, -1.0]
                    },
                    "loraB": [0.25, 1.5]
                },
                "dec.token_embd.weight": {
                    "inDim": 2,
                    "outDim": 2,
                    "rank": 1,
                    "alphaOverRank": 1.0,
                    "scale": scale,
                    "loraA": {
                        "format": "dense",
                        "values": [1.0, 0.5]
                    },
                    "loraB": [-10.0, 10.0]
                }
            }
        })
        .to_string()
    }

    fn sparse_json(scale: f32) -> String {
        serde_json::json!({
            "schemaVersion": 1,
            "kind": "bonsai-speech-lora-v1",
            "target": "asr",
            "name": "asr-accent-r1",
            "patches": {
                "dec.blocks.0.attn.o.weight": {
                    "inDim": 2,
                    "outDim": 2,
                    "rank": 1,
                    "alphaOverRank": 1.0,
                    "scale": scale,
                    "loraA": {
                        "format": "sparse",
                        "rows": [
                            { "indices": [0, 1], "values": [0.5, -1.0] }
                        ]
                    },
                    "loraB": [0.25, 1.5]
                },
                "dec.token_embd.weight": {
                    "inDim": 2,
                    "outDim": 2,
                    "rank": 1,
                    "alphaOverRank": 1.0,
                    "scale": scale,
                    "loraA": {
                        "format": "sparse",
                        "rows": [
                            { "indices": [0, 1], "values": [1.0, 0.5] }
                        ]
                    },
                    "loraB": [-10.0, 10.0]
                }
            }
        })
        .to_string()
    }

    fn tiny_model() -> io::Result<Arc<Model>> {
        let proj = |vals: &[f32]| Projection::f32(2, 2, vals.to_vec());
        let identity = [1.0, 0.0, 0.0, 1.0];
        let zero = [0.0; 4];
        Ok(Arc::new(Model::new(
            Config {
                hidden: 2,
                heads: 1,
                kv_heads: 1,
                head_dim: 2,
                intermediate: 2,
                context: 512,
                epsilon: 1.0,
                rope_theta: 1_000_000.0,
                cache_precision: CachePrecision::F16,
            },
            proj(&identity)?,
            vec![Block {
                attention_norm: vec![1.0; 2],
                ffn_norm: vec![1.0; 2],
                query: proj(&zero)?,
                key: proj(&zero)?,
                value: proj(&identity)?,
                attention_out: proj(&identity)?,
                query_norm: vec![1.0; 2],
                key_norm: vec![1.0; 2],
                gate: proj(&zero)?,
                up: proj(&identity)?,
                down: proj(&identity)?,
            }],
            vec![1.0; 2],
        )?))
    }

    #[test]
    fn json_load_wires_step_and_prefill_argmax_with_token_embd_and_zero_bypass() -> io::Result<()> {
        let dense = from_json_str(&dense_json(1.0))?;
        let sparse = from_json_str(&sparse_json(1.0))?;
        let zero = from_json_str(&sparse_json(0.0))?;

        let model = tiny_model()?;
        let prompt = PromptTokens::new([0; 6], [0; 3], 2)?.automatic_prompt(1, 512)?;
        let audio = [1.0_f32, 0.25];

        // Zero scale matches base argmax exactly.
        let mut base_s = model.session();
        let mut zero_s = model.session();
        let base_pre = base_s.prefill_argmax(&prompt, &audio, None, &mut || false)?;
        let zero_pre = zero_s.prefill_argmax(&prompt, &audio, Some(&zero), &mut || false)?;
        assert_eq!(base_pre, zero_pre);
        let base_step = base_s.step_argmax(0, None, &mut || false)?;
        let zero_step = zero_s.step_argmax(0, Some(&zero), &mut || false)?;
        assert_eq!(base_step, zero_step);

        // Active dense vs sparse parity and exact agreement with full logits argmax.
        let mut dense_s = model.session();
        let mut sparse_s = model.session();
        let mut ref_s = model.session();

        let dense_pre = dense_s.prefill_argmax(&prompt, &audio, Some(&dense), &mut || false)?;
        let sparse_pre = sparse_s.prefill_argmax(&prompt, &audio, Some(&sparse), &mut || false)?;
        let ref_pre_logits =
            ref_s.prefill_with_lora(&prompt, &audio, Some(&sparse), &mut || false)?;
        let ref_pre = crate::packed::argmax_finite_f32(&ref_pre_logits)
            .and_then(|idx| u32::try_from(idx).ok())
            .ok_or_else(|| io::Error::other("argmax"))?;
        assert_eq!(dense_pre, sparse_pre);
        assert_eq!(sparse_pre, ref_pre);
        // dec.token_embd.weight LoRA flips argmax from 0 to 1.
        assert_ne!(sparse_pre, base_pre);

        let dense_step = dense_s.step_argmax(0, Some(&dense), &mut || false)?;
        let sparse_step = sparse_s.step_argmax(0, Some(&sparse), &mut || false)?;
        let ref_step_logits = ref_s.step_with_lora(0, Some(&sparse), &mut || false)?;
        let ref_step = crate::packed::argmax_finite_f32(&ref_step_logits)
            .and_then(|idx| u32::try_from(idx).ok())
            .ok_or_else(|| io::Error::other("argmax"))?;
        assert_eq!(dense_step, sparse_step);
        assert_eq!(sparse_step, ref_step);
        assert_ne!(sparse_step, base_step);
        Ok(())
    }

    #[test]
    fn file_load_verifies_sha256_and_rejects_invalid_artifacts() -> io::Result<()> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir =
            std::env::temp_dir().join(format!("bonsai-asr-lora-io-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&dir)?;
        let path = dir.join("asr-lora.json");
        let payload = sparse_json(1.0);
        fs::write(&path, payload.as_bytes())?;
        let digest = sha256_lower_hex(payload.as_bytes())?;

        let loaded = load_asr_lora_from_file(&path, Some(&digest))?;
        assert_eq!(loaded.name, "asr-accent-r1");
        assert!(load_asr_lora_from_file(&path, Some(&"f".repeat(64))).is_err());
        assert!(load_asr_lora_from_file(Path::new("relative.json"), None).is_err());

        assert!(from_json_str(&dense_json(1.0).replace("\"asr\"", "\"tts\"")).is_err());
        assert!(
            from_json_str(&dense_json(1.0).replace("bonsai-speech-lora-v1", "bad-kind")).is_err()
        );
        assert!(from_json_str(&dense_json(1.0).replace("0.5", "1e40")).is_err());
        assert!(from_json_str(&dense_json(-0.1)).is_err());
        assert!(from_json_str(&dense_json(2.01)).is_err());
        assert!(from_json_str(&sparse_json(-0.5)).is_err());
        assert!(from_json_str(&sparse_json(2.5)).is_err());
        assert!(from_json_str(&dense_json(2.0)).is_ok());
        let unsorted = sparse_json(1.0).replace("[0,1]", "[1,0]");
        assert_ne!(unsorted, sparse_json(1.0));
        assert!(from_json_str(&unsorted).is_err());

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }
}
