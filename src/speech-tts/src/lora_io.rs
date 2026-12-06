//! Load the shared speech LoRA artifact into the Talker inference types.
#![forbid(unsafe_code)]

use std::{io, path::Path};

use bonsai_artifacts::speech_lora::{self, SpeechLoraA, SpeechLoraArtifact, SpeechTarget};

use crate::engine::{LoraDownStorage, LoraProjectionPatch, SparseLoraRow, TalkerLoraAdapter};

fn into_adapter(artifact: SpeechLoraArtifact) -> io::Result<TalkerLoraAdapter> {
    let patches = artifact
        .patches
        .into_iter()
        .map(|(site, patch)| {
            let lora_a = match patch.lora_a {
                SpeechLoraA::Dense { values } => LoraDownStorage::Dense(values),
                SpeechLoraA::Sparse { rows } => LoraDownStorage::Sparse(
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
                LoraProjectionPatch {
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
    TalkerLoraAdapter::new(artifact.name, patches)
}

/// Parses a speech LoRA JSON string for the Talker runtime.
///
/// # Errors
/// Rejects malformed JSON, invalid artifacts and artifacts for another target.
pub fn from_json_str(json: &str) -> io::Result<TalkerLoraAdapter> {
    into_adapter(speech_lora::from_json_str(json, SpeechTarget::Tts)?)
}

/// Load the frozen rank-one Base edit against the service's verified model lock.
///
/// # Errors
/// Rejects a changed talker or codec identity, candidate bytes or artifact schema.
pub fn voice_design_edit(verified_lock: &str) -> io::Result<TalkerLoraAdapter> {
    use bonsai_artifacts::tts_edit_capture::{ADAPTER_SHA256, sha256};
    const CANDIDATE: &str = include_str!("../voicedesign-to-base-k0-r1.json");
    let lock: serde_json::Value = serde_json::from_str(verified_lock)?;
    for (role, digest) in [
        (
            "talker",
            "575610ab1ddcca4dca6bd9a64bcd859d93bbad8764f9cab24e1dbc0c51f62276",
        ),
        (
            "voice_talker",
            "4b9a33a236908dd9435a42f7a396e38038329d053b704342a6413c08544c4fda",
        ),
        (
            "codec",
            "1883beeed99348fc35e23dd225e9082f93f6f8c109330a33d935baa8acdbfd94",
        ),
    ] {
        if lock["files"][role]["sha256"].as_str() != Some(digest) {
            return Err(io::Error::other("Incompatible VoiceDesign edit model set."));
        }
    }
    if sha256(CANDIDATE.as_bytes())? != ADAPTER_SHA256 {
        return Err(io::Error::other(
            "Invalid embedded VoiceDesign edit digest.",
        ));
    }
    from_json_str(CANDIDATE)
}

/// Reads a Talker LoRA artifact from an absolute path with an optional SHA-256 pin.
///
/// # Errors
/// Rejects non-absolute or redirected leaf paths, oversized files, digest mismatches,
/// and invalid artifacts.
pub fn load_talker_lora_from_file(
    path: &Path,
    expected_sha256: Option<&str>,
) -> io::Result<TalkerLoraAdapter> {
    into_adapter(speech_lora::load_from_file(
        path,
        expected_sha256,
        SpeechTarget::Tts,
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{LinearProjection, LoraScratch, WeightQuantization};
    use std::{
        fs,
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
            "target": "tts",
            "name": "tts-indic-r2",
            "patches": {
                "talker.blk.0.attn_q.weight": {
                    "inDim": 4,
                    "outDim": 2,
                    "rank": 2,
                    "alphaOverRank": 1.5,
                    "scale": scale,
                    "loraA": {
                        "format": "dense",
                        "values": [0.5, 0.0, -0.25, 1.0, 0.0, 0.75, -0.5, 0.0]
                    },
                    "loraB": [0.2, -0.4, 0.3, 0.1]
                }
            }
        })
        .to_string()
    }

    #[test]
    fn embedded_voice_design_edit_matches_frozen_factors_and_locked_models() -> io::Result<()> {
        let lock = include_str!("../model.lock.json");
        let adapter = voice_design_edit(lock)?;
        assert_eq!(adapter.name, "voicedesign-to-base-k0-r1");
        assert_eq!(adapter.patches.len(), 1);
        let patch = &adapter.patches["talker.blk.0.attn_k.weight"];
        assert_eq!((patch.in_dim, patch.out_dim, patch.rank), (2048, 1024, 1));
        assert_eq!(patch.scale.to_bits(), 1.0_f32.to_bits());
        assert!(voice_design_edit(include_str!("../model-q4.lock.json")).is_err());
        assert!(voice_design_edit(&lock.replace("1883beeed99348fc", "9883beeed99348fc")).is_err());
        Ok(())
    }

    fn sparse_json(scale: f32) -> String {
        serde_json::json!({
            "schemaVersion": 1,
            "kind": "bonsai-speech-lora-v1",
            "target": "tts",
            "name": "tts-indic-r2",
            "patches": {
                "talker.blk.0.attn_q.weight": {
                    "inDim": 4,
                    "outDim": 2,
                    "rank": 2,
                    "alphaOverRank": 1.5,
                    "scale": scale,
                    "loraA": {
                        "format": "sparse",
                        "rows": [
                            { "indices": [0, 2, 3], "values": [0.5, -0.25, 1.0] },
                            { "indices": [1, 2], "values": [0.75, -0.5] }
                        ]
                    },
                    "loraB": [0.2, -0.4, 0.3, 0.1]
                }
            }
        })
        .to_string()
    }

    #[test]
    fn json_load_dense_sparse_parity_and_zero_scale_bypass() -> io::Result<()> {
        let dense = from_json_str(&dense_json(1.0))?;
        let sparse = from_json_str(&sparse_json(1.0))?;
        let zero = from_json_str(&sparse_json(0.0))?;

        let proj = LinearProjection::new(
            "talker.blk.0.attn_q.weight",
            4,
            2,
            WeightQuantization::F32(vec![0.1, -0.2, 0.3, 0.4, -0.5, 0.25, 0.15, -0.35]),
            Some(vec![0.05, -0.05]),
        )?;
        let input = [1.0_f32, -0.5, 0.25, 2.0];
        let base_out = proj.forward_vec(&input, None)?;
        let zero_out = proj.forward_vec(&input, zero.patches.get("talker.blk.0.attn_q.weight"))?;
        assert_eq!(
            base_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            zero_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        );

        let dense_out =
            proj.forward_vec(&input, dense.patches.get("talker.blk.0.attn_q.weight"))?;
        let sparse_out =
            proj.forward_vec(&input, sparse.patches.get("talker.blk.0.attn_q.weight"))?;
        for (d, s) in dense_out.iter().zip(&sparse_out) {
            assert!((d - s).abs() < 1e-6, "dense={d} sparse={s}");
        }
        assert_ne!(dense_out, base_out);
        Ok(())
    }

    #[test]
    fn file_load_verifies_sha256_and_error_safety() -> io::Result<()> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir =
            std::env::temp_dir().join(format!("bonsai-tts-lora-io-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&dir)?;
        let path = dir.join("tts-lora.json");
        let payload = sparse_json(1.0);
        fs::write(&path, payload.as_bytes())?;
        let digest = sha256_lower_hex(payload.as_bytes())?;

        let loaded = load_talker_lora_from_file(&path, Some(&digest))?;
        assert_eq!(loaded.name, "tts-indic-r2");
        assert!(load_talker_lora_from_file(&path, Some(&"0".repeat(64))).is_err());
        assert!(load_talker_lora_from_file(Path::new("relative.json"), None).is_err());

        // Reject wrong target, wrong kind, nonfinite, and unsorted sparse indices.
        assert!(from_json_str(&dense_json(1.0).replace("\"tts\"", "\"asr\"")).is_err());
        assert!(
            from_json_str(&dense_json(1.0).replace("bonsai-speech-lora-v1", "wrong-kind")).is_err()
        );
        assert!(from_json_str(&dense_json(1.0).replace("0.5", "1e40")).is_err());
        assert!(from_json_str(&dense_json(-0.1)).is_err());
        assert!(from_json_str(&dense_json(2.01)).is_err());
        assert!(from_json_str(&sparse_json(-0.5)).is_err());
        assert!(from_json_str(&sparse_json(2.5)).is_err());
        assert!(from_json_str(&dense_json(2.0)).is_ok());
        let unsorted = sparse_json(1.0).replace("[0,2,3]", "[2,0,3]");
        assert_ne!(unsorted, sparse_json(1.0));
        assert!(from_json_str(&unsorted).is_err());

        // Zero-partial-mutation error safety on overflow output.
        let mut overflow = loaded.patches["talker.blk.0.attn_q.weight"].clone();
        overflow.lora_b = vec![0.1, f32::MAX];
        let mut output = [-0.0_f32, f32::MAX];
        let before = [output[0].to_bits(), output[1].to_bits()];
        let mut scratch = LoraScratch::default();
        assert!(
            overflow
                .apply_with_scratch(&[1.0, 1.0, 1.0, 1.0], &mut output, &mut scratch)
                .is_err()
        );
        assert_eq!([output[0].to_bits(), output[1].to_bits()], before);

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }
}
