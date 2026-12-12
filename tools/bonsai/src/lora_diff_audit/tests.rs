use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Write as _;
use std::path::Path;

use serde_json::{Value, json};

use super::gguf_adapter::{
    ExportDtype, ExportTensorPair, build_balanced_factors, encode_f16_le, read_lora_gguf_pairs,
    write_lora_gguf,
};
use super::safetensors::{FloatDtype, TensorCategory, decode_scalar_f32, swift_tensor_inventory};
use super::svd::{
    StreamingTwoSidedSketch, exact_gram_svd, gavish_donoho_frobenius_shrink,
    randomized_subspace_denoised_factors, randomized_subspace_svd,
};
use super::{DAISYROSE_REVISION, QWEN38_REVISION, Request, run, run_export_denoised_with_dims};
use crate::bounded_input::ScratchDir;

#[expect(
    clippy::as_conversions,
    reason = "Deterministic test fixture narrows f64 synthetic elements to f32 before BF16 quantization."
)]
#[inline]
const fn f64_to_f32(v: f64) -> f32 {
    v as f32
}

#[expect(
    clippy::as_conversions,
    reason = "Deterministic test fixture converts row/col/index integers to f64."
)]
#[inline]
const fn usize_to_f64(v: usize) -> f64 {
    v as f64
}

fn f32_to_bf16_le(v: f32) -> [u8; 2] {
    let bits = v.to_bits();
    // Round to nearest even in BF16.
    let rounding = 0x7FFF_u32 + ((bits >> 16) & 1);
    let rounded = bits.wrapping_add(rounding);
    let hi = u16::try_from(rounded >> 16).unwrap_or(0);
    hi.to_le_bytes()
}

fn synthetic_low_rank_matrix(rows: usize, cols: usize, rank: usize, seed: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * cols];
    for k in 0..rank {
        let scale = 1.0 / usize_to_f64(k + 1);
        let columns: Vec<_> = (0..cols)
            .map(|c| (usize_to_f64((c + 1) * (k + 5) + seed * 7) * 0.371).cos() * scale)
            .collect();
        for r in 0..rows {
            let u = ((usize_to_f64((r + 1) * (k + 3) + seed) * 0.713).sin()) * scale;
            for (c, &v) in columns.iter().enumerate() {
                out[r * cols + c] += f64_to_f32(u * v);
            }
        }
    }
    out
}

fn synthetic_flat_spectrum_matrix(rows: usize, cols: usize, value: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * cols];
    for i in 0..rows.min(cols) {
        out[i * cols + i] = value;
    }
    out
}

fn energy_of(values: &[f32]) -> f64 {
    values.iter().map(|&v| f64::from(v) * f64::from(v)).sum()
}

#[test]
fn svd_exact_and_randomized_recover_known_low_rank_spectra() -> crate::Result<()> {
    let rows = 96;
    let cols = 80;
    let rank4 = synthetic_low_rank_matrix(rows, cols, 4, 11);
    let total_energy = energy_of(&rank4);

    let exact = exact_gram_svd("test-exact", &rank4, rows, cols, total_energy, true, 32, 2)?;
    assert_eq!(exact.method, "exact-gram-jacobi-f64");
    assert!(exact.cumulative_energy.r4 > 0.999);

    let rand1 = randomized_subspace_svd(
        "test-rank4",
        &rank4,
        rows,
        cols,
        24,
        2,
        total_energy,
        true,
        16,
        2,
    )?;
    let rand1_repeat = randomized_subspace_svd(
        "test-rank4",
        &rank4,
        rows,
        cols,
        24,
        2,
        total_energy,
        true,
        16,
        2,
    )?;
    let rand2 = randomized_subspace_svd(
        "test-rank4",
        &rank4,
        rows,
        cols,
        24,
        2,
        total_energy,
        true,
        16,
        4,
    )?;
    assert!((rand1.cumulative_energy.r4 - exact.cumulative_energy.r4).abs() < 1e-4);
    assert!((rand1.cumulative_energy.r1 - exact.cumulative_energy.r1).abs() < 1e-4);
    assert_eq!(
        rand1.top_singular_values[0].to_bits(),
        rand1_repeat.top_singular_values[0].to_bits()
    );
    assert!((rand1.top_singular_values[0] - rand2.top_singular_values[0]).abs() < 1e-12);

    let mut sketch = StreamingTwoSidedSketch::new("test-stream-rank4", rows, cols, 24)?;
    sketch.update_chunk(0, &rank4[..48 * cols], 48, 2)?;
    sketch.update_chunk(48, &rank4[48 * cols..], 48, 2)?;
    let streamed = sketch.finish(total_energy, true, 16, 2)?;
    assert!(streamed.cumulative_energy.r4 > 0.99);

    let flat = synthetic_flat_spectrum_matrix(128, 128, 0.25);
    let flat_energy = energy_of(&flat);
    let flat_spec = randomized_subspace_svd(
        "test-flat",
        &flat,
        128,
        128,
        40,
        2,
        flat_energy,
        true,
        32,
        2,
    )?;
    assert!((flat_spec.cumulative_energy.r32 - 0.25).abs() < 1e-4);

    let zeros = vec![0.0_f32; 32 * 32];
    let zero_spec = randomized_subspace_svd("test-zero", &zeros, 32, 32, 16, 2, 0.0, true, 16, 2)?;
    assert_eq!(zero_spec.method, "zero-delta-skipped");
    assert_eq!(zero_spec.cumulative_energy.r32, 0.0);
    Ok(())
}

#[test]
fn hf_to_gguf_mapping_covers_all_851_swift_tensors_bijectively() -> crate::Result<()> {
    let inventory = swift_tensor_inventory();
    assert_eq!(inventory.len(), 851);
    let mut hf_seen = BTreeSet::new();
    let mut gguf_seen = BTreeSet::new();
    let mut full_attn_layers = BTreeSet::new();
    let mut gdn_layers = BTreeSet::new();
    for spec in &inventory {
        assert!(hf_seen.insert(spec.hf_name.as_str()));
        assert!(gguf_seen.insert(spec.gguf_name.as_str()));
        if spec.family == "attn_output" {
            let layer = spec.layer.ok_or("Missing layer index on attn_output.")?;
            assert_eq!((layer + 1) % 4, 0);
            full_attn_layers.insert(layer);
        }
        if spec.family == "ssm_out" {
            let layer = spec.layer.ok_or("Missing layer index on ssm_out.")?;
            assert_ne!((layer + 1) % 4, 0);
            gdn_layers.insert(layer);
        }
    }
    assert_eq!(full_attn_layers.len(), 16);
    assert_eq!(gdn_layers.len(), 48);
    assert!(full_attn_layers.is_disjoint(&gdn_layers));
    assert_eq!(
        inventory
            .iter()
            .filter(|s| s.category == TensorCategory::VocabMatrix)
            .count(),
        2
    );
    Ok(())
}

fn write_safetensors_dir(
    dir: &Path,
    shards: &[(&str, Vec<(String, Vec<usize>, Vec<u8>)>)],
) -> crate::Result<()> {
    let mut weight_map = BTreeMap::new();
    for (shard_name, tensors) in shards {
        let mut header_map = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, shape, bytes) in tensors {
            let begin = u64::try_from(payload.len()).map_err(|e| e.to_string())?;
            payload.extend_from_slice(bytes);
            let end = u64::try_from(payload.len()).map_err(|e| e.to_string())?;
            header_map.insert(
                name.clone(),
                json!({
                    "dtype": "BF16",
                    "shape": shape,
                    "data_offsets": [begin, end],
                }),
            );
            weight_map.insert(name.clone(), (*shard_name).to_owned());
        }
        let header_bytes =
            serde_json::to_vec(&Value::Object(header_map)).map_err(|e| e.to_string())?;
        let header_len = u64::try_from(header_bytes.len()).map_err(|e| e.to_string())?;
        let mut file = File::create(dir.join(shard_name)).map_err(|e| e.to_string())?;
        file.write_all(&header_len.to_le_bytes())
            .map_err(|e| e.to_string())?;
        file.write_all(&header_bytes).map_err(|e| e.to_string())?;
        file.write_all(&payload).map_err(|e| e.to_string())?;
    }
    let index = json!({
        "metadata": {"total_size": 0},
        "weight_map": weight_map,
    });
    fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&index).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())
}

fn encode_bf16_tensor(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&f32_to_bf16_le(v));
    }
    out
}

enum AuditFixture {
    Baseline,
    LowRank,
    HighRank,
    DominantNorm,
}

fn build_audit_fixture(dir: &Path, variant: AuditFixture) -> crate::Result<()> {
    fs::create_dir(dir).map_err(|e| e.to_string())?;
    let mut first_shard = Vec::new();
    let mut second_shard = Vec::new();

    for spec in swift_tensor_inventory() {
        let include = spec.layer.is_none_or(|l| l == 0 || l == 3);
        if !include {
            continue;
        }
        let shape: Vec<usize> = match spec.category {
            TensorCategory::NonMatrix => vec![64],
            TensorCategory::GdnSmallMatrix => vec![8, 64],
            TensorCategory::LinearMatrix => {
                if spec.family == "ffn_down"
                    || spec.family == "attn_output"
                    || spec.family == "ssm_out"
                {
                    vec![128, 160]
                } else {
                    vec![160, 128]
                }
            }
            TensorCategory::VocabMatrix => vec![128, 64],
        };
        let count = shape.iter().product();
        let bytes = match (&variant, spec.category) {
            (AuditFixture::Baseline, _) => f32_to_bf16_le(1.0).repeat(count),
            (AuditFixture::DominantNorm, TensorCategory::NonMatrix) => {
                f32_to_bf16_le(1.0 + 2.0).repeat(count)
            }
            (_, TensorCategory::NonMatrix) => f32_to_bf16_le(1.0 + 0.001).repeat(count),
            (_, TensorCategory::GdnSmallMatrix) => {
                synthetic_low_rank_matrix(shape[0], shape[1], 2, 3)
                    .into_iter()
                    .flat_map(|v| f32_to_bf16_le(1.0 + v * 0.05))
                    .collect()
            }
            (AuditFixture::HighRank, TensorCategory::LinearMatrix) => {
                synthetic_flat_spectrum_matrix(shape[0], shape[1], 1.0)
                    .into_iter()
                    .flat_map(|v| f32_to_bf16_le(1.0 + v))
                    .collect()
            }
            (_, TensorCategory::LinearMatrix)
                if matches!(spec.family, "ffn_down" | "attn_output") =>
            {
                synthetic_low_rank_matrix(shape[0], shape[1], 2, 13)
                    .into_iter()
                    .flat_map(|v| f32_to_bf16_le(1.0 + v))
                    .collect()
            }
            (_, TensorCategory::LinearMatrix) => {
                synthetic_low_rank_matrix(shape[0], shape[1], 2, 19)
                    .into_iter()
                    .flat_map(|v| f32_to_bf16_le(1.0 + v * 0.1))
                    .collect()
            }
            (_, TensorCategory::VocabMatrix) => {
                synthetic_low_rank_matrix(shape[0], shape[1], 2, 23)
                    .into_iter()
                    .flat_map(|v| f32_to_bf16_le(1.0 + v * 0.05))
                    .collect()
            }
        };
        let shard = if spec.layer == Some(3) {
            &mut second_shard
        } else {
            &mut first_shard
        };
        shard.push((spec.hf_name, shape, bytes));
    }

    write_safetensors_dir(
        dir,
        &[
            ("model-00001-of-00002.safetensors", first_shard),
            ("model-00002-of-00002.safetensors", second_shard),
        ],
    )
}

#[test]
fn local_directory_audit_passes_low_rank_and_rejects_high_rank_or_norm_dominant_fixtures()
-> crate::Result<()> {
    let scratch = ScratchDir::new("Bonsai-LoraDiffAudit")?;
    let baseline = scratch.join("baseline");
    build_audit_fixture(&baseline, AuditFixture::Baseline)?;
    std::thread::scope(|scope| -> crate::Result<()> {
        let h_pass = scope.spawn(|| -> crate::Result<()> {
            let cand_pass = scratch.join("cand_pass");
            build_audit_fixture(&cand_pass, AuditFixture::LowRank)?;

            let out_file = scratch.join("pass-receipt.json");
            let pass_report = run(json!({
                "schemaVersion": 1,
                "operation": "audit",
                "source": {
                    "kind": "local-directories",
                    "candidateDirectory": cand_pass,
                    "baseDirectory": baseline,
                },
                "scope": {
                    "layers": [0, 3],
                    "includeOutputNorm": true,
                    "includeVocab": true,
                    "includeSvd": true,
                    "maxRank": 32,
                    "oversampling": 8,
                    "powerIterations": 2
                },
                "controls": {
                    "timeBudgetSeconds": 30,
                    "workers": 2,
                    "httpConcurrency": 1
                },
                "outputPath": out_file,
            }))?;
            assert_eq!(pass_report["completed"], true);
            assert_eq!(pass_report["gate1Screen"]["passed"], true);
            assert_eq!(pass_report["gate1Screen"]["verdict"], "pass-candidate-a");
            assert!(out_file.is_file());
            // Refuses overwriting existing outputPath.
            assert!(
                run(json!({
                    "schemaVersion": 1,
                    "operation": "plan",
                    "source": { "kind": "pinned-daisyrose" },
                    "outputPath": out_file,
                }))
                .is_err()
            );
            Ok(())
        });

        let h_hr = scope.spawn(|| -> crate::Result<()> {
            let cand_hr = scratch.join("cand_hr");
            build_audit_fixture(&cand_hr, AuditFixture::HighRank)?;
            let hr_report = run(json!({
                "schemaVersion": 1,
                "operation": "audit",
                "source": {
                    "kind": "local-directories",
                    "candidateDirectory": cand_hr,
                    "baseDirectory": baseline,
                },
                "scope": {
                    "layers": [0, 3],
                    "includeOutputNorm": true,
                    "includeVocab": false,
                    "includeSvd": true,
                    "maxRank": 32,
                    "oversampling": 8,
                    "powerIterations": 2
                }
            }))?;
            assert_eq!(hr_report["gate1Screen"]["passed"], false);
            assert_eq!(hr_report["gate1Screen"]["verdict"], "no-go-high-rank");
            Ok(())
        });

        let h_norm = scope.spawn(|| -> crate::Result<()> {
            let cand_norm = scratch.join("cand_norm");
            build_audit_fixture(&cand_norm, AuditFixture::DominantNorm)?;
            let norm_report = run(json!({
                "schemaVersion": 1,
                "operation": "audit",
                "source": {
                    "kind": "local-directories",
                    "candidateDirectory": cand_norm,
                    "baseDirectory": baseline,
                },
                "scope": {
                    "layers": [0, 3],
                    "includeOutputNorm": true,
                    "includeVocab": false,
                    "includeSvd": true,
                    "maxRank": 32,
                    "oversampling": 8,
                    "powerIterations": 2
                }
            }))?;
            assert_eq!(norm_report["gate1Screen"]["passed"], false);
            assert_eq!(
                norm_report["gate1Screen"]["verdict"],
                "no-go-non-matrix-dominant"
            );
            Ok(())
        });

        let h_nan = scope.spawn(|| -> crate::Result<()> {
            // Nonfinite BF16 (0x7FC0 NaN) must be rejected.
            let nan_dir = scratch.join("cand_nan");
            fs::create_dir(&nan_dir).map_err(|e| e.to_string())?;
            write_safetensors_dir(
                &nan_dir,
                &[(
                    "model-00001-of-00001.safetensors",
                    vec![(
                        "model.language_model.norm.weight".into(),
                        vec![4],
                        vec![0xc0, 0x7f, 0, 0, 0, 0, 0, 0],
                    )],
                )],
            )?;
            let nan_base = scratch.join("base_nan");
            fs::create_dir(&nan_base).map_err(|e| e.to_string())?;
            write_safetensors_dir(
                &nan_base,
                &[(
                    "model-00001-of-00001.safetensors",
                    vec![(
                        "model.language_model.norm.weight".into(),
                        vec![4],
                        vec![0, 0, 0, 0, 0, 0, 0, 0],
                    )],
                )],
            )?;
            assert!(
                run(json!({
                    "schemaVersion": 1,
                    "operation": "audit",
                    "source": {
                        "kind": "local-directories",
                        "candidateDirectory": nan_dir,
                        "baseDirectory": nan_base,
                    },
                    "scope": {
                        "layers": [],
                        "includeOutputNorm": true,
                        "includeVocab": false,
                        "includeSvd": false,
                    }
                }))
                .is_err()
            );
            Ok(())
        });

        for handle in [h_pass, h_hr, h_norm, h_nan] {
            handle
                .join()
                .map_err(|_| String::from("Local directory audit thread panicked."))??;
        }
        Ok(())
    })?;

    Ok(())
}

#[test]
fn plan_operation_reports_pinned_revisions_without_network() -> crate::Result<()> {
    let plan = run(json!({
        "schemaVersion": 1,
        "operation": "plan",
        "source": { "kind": "pinned-daisyrose" }
    }))?;
    assert_eq!(plan["status"], "planned-no-io");
    assert_eq!(plan["source"]["candidate"]["revision"], DAISYROSE_REVISION);
    assert_eq!(plan["source"]["base"]["revision"], QWEN38_REVISION);
    assert_eq!(plan["scope"]["layers"], json!([0, 3, 31, 63]));
    assert_eq!(plan["selectedTensorCount"], 50);
    Ok(())
}

fn rademacher_noise_matrix(rows: usize, cols: usize, amp: f32, seed: u64) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * cols);
    let mut state = seed;
    for _ in 0..(rows * cols) {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        out.push(if (z & 1) == 1 { amp } else { -amp });
    }
    out
}

fn synthetic_orthonormal_rank_matrix(
    rows: usize,
    cols: usize,
    sigmas: &[f64],
    seed: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * cols];
    for (k, &sigma) in sigmas.iter().enumerate() {
        let mut u = vec![0.0_f64; rows];
        for (r, dst) in u.iter_mut().enumerate() {
            *dst = (usize_to_f64((r + 1) * (k + 3) + seed) * 0.713).sin();
        }
        let u_norm: f64 = u.iter().map(|v| v * v).sum::<f64>().sqrt();
        for val in &mut u {
            *val /= u_norm;
        }
        let mut v = vec![0.0_f64; cols];
        for (c, dst) in v.iter_mut().enumerate() {
            *dst = (usize_to_f64((c + 1) * (k + 5) + seed * 7) * 0.371).cos();
        }
        let v_norm: f64 = v.iter().map(|val| val * val).sum::<f64>().sqrt();
        for val in &mut v {
            *val /= v_norm;
        }
        for r in 0..rows {
            for c in 0..cols {
                out[r * cols + c] += f64_to_f32(sigma * u[r] * v[c]);
            }
        }
    }
    out
}

fn frobenius_diff_sq(left: &[f32], right: &[f32]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(&a, &b)| {
            let d = f64::from(a) - f64::from(b);
            d * d
        })
        .sum()
}

fn read_gguf_f32_or_f16_tensors(
    path: &Path,
) -> crate::Result<(f32, BTreeMap<String, (Vec<usize>, Vec<f32>)>)> {
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    let mut pos = 0_usize;
    let take = |p: &mut usize, n: usize| -> crate::Result<&[u8]> {
        let end = p.checked_add(n).ok_or("GGUF read overflow.")?;
        let slice = bytes.get(*p..end).ok_or("Truncated GGUF test file.")?;
        *p = end;
        Ok(slice)
    };
    let read_u32 = |p: &mut usize| -> crate::Result<u32> {
        Ok(u32::from_le_bytes(
            take(p, 4)?.try_into().map_err(|_| "Bad U32.")?,
        ))
    };
    let read_u64 = |p: &mut usize| -> crate::Result<u64> {
        Ok(u64::from_le_bytes(
            take(p, 8)?.try_into().map_err(|_| "Bad U64.")?,
        ))
    };
    let read_str = |p: &mut usize| -> crate::Result<String> {
        let len = usize::try_from(read_u64(p)?).map_err(|e| e.to_string())?;
        String::from_utf8(take(p, len)?.to_vec()).map_err(|e| e.to_string())
    };
    assert_eq!(take(&mut pos, 4)?, b"GGUF");
    assert_eq!(read_u32(&mut pos)?, 3);
    let tensor_count = usize::try_from(read_u64(&mut pos)?).map_err(|e| e.to_string())?;
    let meta_count = usize::try_from(read_u64(&mut pos)?).map_err(|e| e.to_string())?;
    let mut alpha = 0.0_f32;
    for _ in 0..meta_count {
        let key = read_str(&mut pos)?;
        let kind = read_u32(&mut pos)?;
        match kind {
            4 => {
                let _ = read_u32(&mut pos)?;
            }
            6 => {
                let val =
                    f32::from_le_bytes(take(&mut pos, 4)?.try_into().map_err(|_| "Bad F32.")?);
                if key == "adapter.lora.alpha" {
                    alpha = val;
                }
            }
            8 => {
                let _ = read_str(&mut pos)?;
            }
            _ => return Err(format!("Unexpected metadata kind {kind} in test reader.")),
        }
    }
    let mut descs = Vec::with_capacity(tensor_count);
    for _ in 0..tensor_count {
        let name = read_str(&mut pos)?;
        let ndim = read_u32(&mut pos)?;
        assert_eq!(ndim, 2);
        let d0 = usize::try_from(read_u64(&mut pos)?).map_err(|e| e.to_string())?;
        let d1 = usize::try_from(read_u64(&mut pos)?).map_err(|e| e.to_string())?;
        let dtype_id = read_u32(&mut pos)?;
        let offset = usize::try_from(read_u64(&mut pos)?).map_err(|e| e.to_string())?;
        descs.push((name, vec![d0, d1], dtype_id, offset));
    }
    let data_start = pos.checked_next_multiple_of(32).ok_or("Align overflow.")?;
    let mut out = BTreeMap::new();
    for (name, dims, dtype_id, offset) in descs {
        let count = dims[0] * dims[1];
        let begin = data_start + offset;
        let vals = match dtype_id {
            0 => (0..count)
                .map(|i| {
                    let s = begin + i * 4;
                    Ok(f32::from_le_bytes(
                        bytes[s..s + 4].try_into().map_err(|_| "Bad F32 elem.")?,
                    ))
                })
                .collect::<crate::Result<Vec<f32>>>()?,
            1 => (0..count)
                .map(|i| {
                    let s = begin + i * 2;
                    decode_scalar_f32(FloatDtype::F16, &bytes[s..s + 2])
                })
                .collect::<crate::Result<Vec<f32>>>()?,
            other => return Err(format!("Unexpected tensor dtype {other}.")),
        };
        out.insert(name, (dims, vals));
    }
    Ok((alpha, out))
}

#[test]
fn jacobi_eigendecomp_and_f16_encoding_match_exact_identities() -> crate::Result<()> {
    let n = 8_usize;
    let a = synthetic_low_rank_matrix(n, n, 4, 29);
    let mut gram = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            gram[i * n + j] = (0..n)
                .map(|k| f64::from(a[k * n + i]) * f64::from(a[k * n + j]))
                .sum();
        }
    }
    let orig = gram.clone();
    let (evals, evecs) = crate::dense_linalg::symmetric_eigen_psd_f64(&gram, n)?;
    assert_eq!(evals.len(), n);
    for w in evals.windows(2) {
        assert!(w[0] >= w[1]);
    }
    for (j, &lambda) in evals.iter().enumerate() {
        let v = &evecs[j];
        let norm_sq: f64 = v.iter().map(|x| x * x).sum();
        assert!((norm_sq - 1.0).abs() < 1e-11);
        for (k, other) in evecs.iter().enumerate() {
            if k != j {
                let dot: f64 = v.iter().zip(other).map(|(x, y)| x * y).sum();
                assert!(dot.abs() < 1e-11);
            }
        }
        for r in 0..n {
            let av_r: f64 = (0..n).map(|c| orig[r * n + c] * v[c]).sum();
            assert!((av_r - lambda * v[r]).abs() < 1e-11);
        }
    }

    for &val in &[0.0_f32, -0.0_f32, 1.0, -3.5, 65_504.0] {
        let bytes = encode_f16_le(val)?;
        let decoded = decode_scalar_f32(FloatDtype::F16, &bytes)?;
        assert_eq!(decoded.to_bits(), val.to_bits());
    }
    // 2^-25 exact tie rounds to even (0), slightly larger rounds to smallest subnormal (2^-24).
    let tie = 2.0_f32.powi(-25);
    assert_eq!(
        decode_scalar_f32(FloatDtype::F16, &encode_f16_le(tie)?)?,
        0.0
    );
    assert_eq!(
        decode_scalar_f32(FloatDtype::F16, &encode_f16_le(tie * 1.1)?)?,
        2.0_f32.powi(-24)
    );
    for &bad in &[65_520.0_f32, -65_520.0_f32, f32::NAN, f32::INFINITY] {
        assert!(encode_f16_le(bad).is_err());
    }
    Ok(())
}

#[test]
fn denoising_recovers_spiked_signal_buried_in_isotropic_bulk() -> crate::Result<()> {
    let rows = 256_usize;
    let cols = 320_usize;
    // Clean rank-3 signal (~13% energy) buried under ~87% Rademacher noise so raw E(32) < 50%.
    let signal = synthetic_orthonormal_rank_matrix(rows, cols, &[2.3, 1.7, 1.3], 41);
    let sig_energy = energy_of(&signal);
    let noise_amp = ((sig_energy * 6.5) / usize_to_f64(rows * cols)).sqrt();
    let noise = rademacher_noise_matrix(rows, cols, f64_to_f32(noise_amp), 0xfeed_face);
    let mixed: Vec<f32> = signal.iter().zip(&noise).map(|(&s, &n)| s + n).collect();
    let total_energy = energy_of(&mixed);

    let extracted = randomized_subspace_denoised_factors(
        "test-spiked-bulk",
        &mixed,
        rows,
        cols,
        48,
        2,
        total_energy,
        32,
        1.0,
        2,
    )?;
    assert!(extracted.spectrum.cumulative_energy.r32 < 0.50);
    let den = extracted
        .spectrum
        .denoised
        .as_ref()
        .ok_or("Missing denoised spectrum.")?;
    assert_eq!(den.above_bulk_rank, 3);
    assert!(!den.tail_saturated);
    assert!(den.sigma_max_to_bulk_edge_ratio > 2.5);
    assert_eq!(extracted.rank, 3);

    let mut shrunk_recon = vec![0.0_f32; rows * cols];
    let mut raw_recon = vec![0.0_f32; rows * cols];
    for k in 0..3 {
        let s_shrunk = extracted.shrunk_sigmas[k];
        let s_raw = extracted.spectrum.top_singular_values[k];
        assert!(
            (s_shrunk
                - gavish_donoho_frobenius_shrink(
                    s_raw,
                    den.effective_bulk_edge,
                    den.aspect_ratio_beta
                ))
            .abs()
                < 1e-9
        );
        for r in 0..rows {
            let u = f64::from(extracted.u_cols[k][r]);
            for c in 0..cols {
                let v = f64::from(extracted.v_cols[k][c]);
                shrunk_recon[r * cols + c] += f64_to_f32(s_shrunk * u * v);
                raw_recon[r * cols + c] += f64_to_f32(s_raw * u * v);
            }
        }
    }
    let shrunk_err = frobenius_diff_sq(&shrunk_recon, &signal);
    let raw_err = frobenius_diff_sq(&raw_recon, &signal);
    assert!(shrunk_err < raw_err);
    Ok(())
}

#[test]
fn denoising_preserves_noiseless_low_rank_and_rejects_flat_noise() -> crate::Result<()> {
    let rows = 96_usize;
    let cols = 80_usize;
    let rank4 = synthetic_orthonormal_rank_matrix(rows, cols, &[3.0, 2.0, 1.5, 1.0], 7);
    let e4 = energy_of(&rank4);
    let exact = exact_gram_svd("test-noiseless", &rank4, rows, cols, e4, true, 32, 2)?;
    let den4 = exact
        .denoised
        .as_ref()
        .ok_or("Missing denoised spectrum on noiseless rank-4.")?;
    assert_eq!(den4.above_bulk_rank, 4);
    assert!(!den4.tail_saturated);
    assert!(den4.estimated_bulk_energy_fraction < 0.02);

    let pure_noise = rademacher_noise_matrix(128, 160, 0.01, 0x1234_5678);
    let en = energy_of(&pure_noise);
    let noise_spec = randomized_subspace_svd(
        "test-pure-noise",
        &pure_noise,
        128,
        160,
        40,
        2,
        en,
        true,
        32,
        2,
    )?;
    let den_noise = noise_spec
        .denoised
        .as_ref()
        .ok_or("Missing denoised spectrum on noise matrix.")?;
    assert_eq!(den_noise.above_bulk_rank, 0);
    assert_eq!(den_noise.denoised_signal_energy, 0.0);
    Ok(())
}

#[test]
fn export_denoised_and_verify_adapter_roundtrip_f32_and_f16() -> crate::Result<()> {
    let scratch = ScratchDir::new("Bonsai-ExportDenoised")?;
    let base_dir = scratch.join("base");
    let cand_dir = scratch.join("cand");
    fs::create_dir(&base_dir).map_err(|e| e.to_string())?;
    fs::create_dir(&cand_dir).map_err(|e| e.to_string())?;

    // Synthetic layers [0, 3] restricted to npu-friendly targets with toy shapes (128x160 / 160x128).
    let mut toy_dims: BTreeMap<String, (usize, usize, &'static str)> = BTreeMap::new();
    let mut base_s0 = Vec::new();
    let mut cand_s0 = Vec::new();
    let mut base_s1 = Vec::new();
    let mut cand_s1 = Vec::new();
    let mut expected_targets: BTreeMap<String, (usize, usize, Vec<f32>)> = BTreeMap::new();

    for spec in swift_tensor_inventory() {
        let Some(layer) = spec.layer else {
            continue;
        };
        if (layer != 0 && layer != 3)
            || !matches!(
                spec.family,
                "ffn_down" | "attn_q" | "attn_k" | "attn_v" | "attn_output"
            )
        {
            continue;
        }
        let (rows, cols) = if matches!(spec.family, "ffn_down" | "attn_output") {
            (128_usize, 160_usize)
        } else {
            (160_usize, 128_usize)
        };
        toy_dims.insert(spec.gguf_name.clone(), (cols, rows, spec.family));

        let sigmas: &[f64] = if layer == 0 {
            &[2.0, 1.4]
        } else {
            &[2.2, 1.5, 1.1]
        };
        let signal = synthetic_orthonormal_rank_matrix(
            rows,
            cols,
            sigmas,
            usize::try_from(layer).unwrap_or(0) + 17,
        );
        let sig_e = energy_of(&signal);
        let noise_amp = ((sig_e * 3.0) / usize_to_f64(rows * cols)).sqrt();
        let noise =
            rademacher_noise_matrix(rows, cols, f64_to_f32(noise_amp), u64::from(layer) + 99);
        let delta: Vec<f32> = signal.iter().zip(&noise).map(|(&s, &n)| s + n).collect();
        let base_vals = vec![1.0_f32; rows * cols];
        let cand_vals: Vec<f32> = base_vals.iter().zip(&delta).map(|(&b, &d)| b + d).collect();
        let b_bytes = encode_bf16_tensor(&base_vals);
        let c_bytes = encode_bf16_tensor(&cand_vals);
        // Compute expected shrunk reconstruction directly from the BF16-encoded shard diff.
        let mut bf16_delta = Vec::with_capacity(rows * cols);
        for (c_elem, b_elem) in c_bytes.chunks_exact(2).zip(b_bytes.chunks_exact(2)) {
            let diff = decode_scalar_f32(FloatDtype::Bf16, c_elem)?
                - decode_scalar_f32(FloatDtype::Bf16, b_elem)?;
            bf16_delta.push(diff);
        }
        let factors = randomized_subspace_denoised_factors(
            &spec.hf_name,
            &bf16_delta,
            rows,
            cols,
            24,
            2,
            energy_of(&bf16_delta),
            16,
            1.0,
            2,
        )?;
        let mut target_recon = vec![0.0_f32; rows * cols];
        for k in 0..factors.rank {
            for r in 0..rows {
                for c in 0..cols {
                    target_recon[r * cols + c] += f64_to_f32(
                        factors.shrunk_sigmas[k]
                            * f64::from(factors.u_cols[k][r])
                            * f64::from(factors.v_cols[k][c]),
                    );
                }
            }
        }
        expected_targets.insert(spec.gguf_name.clone(), (rows, cols, target_recon));

        if layer == 0 {
            base_s0.push((spec.hf_name.clone(), vec![rows, cols], b_bytes));
            cand_s0.push((spec.hf_name, vec![rows, cols], c_bytes));
        } else {
            base_s1.push((spec.hf_name.clone(), vec![rows, cols], b_bytes));
            cand_s1.push((spec.hf_name, vec![rows, cols], c_bytes));
        }
    }
    write_safetensors_dir(
        &base_dir,
        &[
            ("model-00001-of-00002.safetensors", base_s0),
            ("model-00002-of-00002.safetensors", base_s1),
        ],
    )?;
    write_safetensors_dir(
        &cand_dir,
        &[
            ("model-00001-of-00002.safetensors", cand_s0),
            ("model-00002-of-00002.safetensors", cand_s1),
        ],
    )?;

    std::thread::scope(|scope| -> crate::Result<()> {
        let handles: Vec<_> = [("f32", 1e-4_f64), ("f16", 5e-3_f64)]
            .into_iter()
            .map(|(dtype_str, tol)| {
                let cand_dir = &cand_dir;
                let base_dir = &base_dir;
                let toy_dims = &toy_dims;
                let expected_targets = &expected_targets;
                let scratch = &scratch;
                scope.spawn(move || -> crate::Result<()> {
                    let out_gguf = scratch.join(format!("exported-{dtype_str}.gguf"));
                    let req: Request = serde_json::from_value(json!({
                        "schemaVersion": 1,
                        "operation": "export-denoised",
                        "source": {
                            "kind": "local-directories",
                            "candidateDirectory": cand_dir,
                            "baseDirectory": base_dir,
                        },
                        "scope": {
                            "layers": [0, 3],
                            "targetEnvelope": "npu-friendly",
                            "exportDtype": dtype_str,
                            "maxRank": 16,
                            "oversampling": 8,
                            "powerIterations": 2
                        },
                        "controls": {
                            "timeBudgetSeconds": 60,
                            "workers": 2,
                            "httpConcurrency": 1
                        },
                        "outputPath": out_gguf
                    }))
                    .map_err(|e| e.to_string())?;
                    let receipt = run_export_denoised_with_dims(&req, toy_dims)?;
                    assert_eq!(receipt["published"], true);
                    assert_eq!(receipt["pairCount"], 6);
                    assert_eq!(receipt["verification"]["verified"], true);
                    assert_eq!(receipt["verification"]["preservesHexagonFfnChains"], true);
                    assert_eq!(receipt["verification"]["excludesGroupedSsmOut"], true);
                    assert_eq!(
                        receipt["verification"]["publisherEngineAlphaCompatible"],
                        true
                    );
                    assert_eq!(
                        receipt["verification"]["prismInferenceAlphaCompatible"],
                        true
                    );

                    let (alpha, tensors) = read_gguf_f32_or_f16_tensors(&out_gguf)?;
                    for target in ["blk.0.ffn_down.weight", "blk.3.attn_output.weight"] {
                        let (rows, cols, expected) = expected_targets
                            .get(target)
                            .ok_or("Missing expected reconstruction.")?;
                        let (a_dims, a_vals) = tensors
                            .get(&format!("{target}.lora_a"))
                            .ok_or("Missing exported lora_a.")?;
                        let (b_dims, b_vals) = tensors
                            .get(&format!("{target}.lora_b"))
                            .ok_or("Missing exported lora_b.")?;
                        let r = a_dims[1];
                        assert_eq!(a_dims[0], *cols);
                        assert_eq!(*b_dims, vec![r, *rows]);
                        let scale = f64::from(alpha) / usize_to_f64(r);
                        let mut actual = vec![0.0_f32; rows * cols];
                        for row in 0..*rows {
                            for col in 0..*cols {
                                let mut sum = 0.0_f64;
                                for k in 0..r {
                                    sum += f64::from(b_vals[row * r + k])
                                        * f64::from(a_vals[k * cols + col]);
                                }
                                actual[row * cols + col] = f64_to_f32(scale * sum);
                            }
                        }
                        let rel_err =
                            (frobenius_diff_sq(&actual, expected) / energy_of(expected)).sqrt();
                        assert!(rel_err < tol, "{target} ({dtype_str}) rel_err={rel_err}");
                    }
                    Ok(())
                })
            })
            .collect();
        for handle in handles {
            handle
                .join()
                .map_err(|_| String::from("Export roundtrip thread panicked."))??;
        }
        Ok(())
    })?;

    // Reject targetEnvelope: "all" and missing outputPath on export-denoised.
    assert!(
        run(json!({
            "schemaVersion": 1,
            "operation": "export-denoised",
            "source": { "kind": "local-directories", "candidateDirectory": cand_dir, "baseDirectory": base_dir },
            "scope": { "layers": [0], "targetEnvelope": "all" },
            "outputPath": scratch.join("should-fail.gguf")
        }))
        .is_err()
    );
    assert!(
        run(json!({
            "schemaVersion": 1,
            "operation": "export-denoised",
            "source": { "kind": "local-directories", "candidateDirectory": cand_dir, "baseDirectory": base_dir }
        }))
        .is_err()
    );

    // Public verify-adapter tests on real Swift-Bonsai-2 matrix dimensions (attn_k & attn_v [5120, 1024]).
    let make_real_pair =
        |name: &str, in_f: usize, out_f: usize, rank: usize| -> crate::Result<ExportTensorPair> {
            let u: Vec<Vec<f32>> = (0..rank)
                .map(|k| vec![0.01_f32 * f64_to_f32(usize_to_f64(k + 1)); out_f])
                .collect();
            let v: Vec<Vec<f32>> = (0..rank)
                .map(|k| vec![0.02_f32 * f64_to_f32(usize_to_f64(k + 1)); in_f])
                .collect();
            let sigmas = vec![0.5_f64; rank];
            let (a, b) = build_balanced_factors(&u, &v, &sigmas, 3.0, ExportDtype::F16)?;
            Ok(ExportTensorPair {
                gguf_base_name: name.to_owned(),
                in_features: in_f,
                out_features: out_f,
                rank,
                lora_a_f32: a,
                lora_b_f32: b,
            })
        };

    let real_ok = scratch.join("real-npu-friendly.gguf");
    let written_ok = write_lora_gguf(
        &real_ok,
        ExportDtype::F16,
        3.0,
        &[("bonsai.composition.method", "test")],
        &[
            make_real_pair("blk.3.attn_k.weight", 5_120, 1_024, 2)?,
            make_real_pair("blk.7.attn_v.weight", 5_120, 1_024, 3)?,
        ],
    )?;
    let verify_ok = run(json!({
        "schemaVersion": 1,
        "operation": "verify-adapter",
        "adapterPath": real_ok,
        "verifyPolicy": {
            "expectedSha256": written_ok.sha256,
            "expectedEnvelope": "npu-friendly",
            "requireNpuFriendly": true,
            "requireNoGroupedSsm": true,
            "maxAllowedRank": 3
        }
    }))?;
    assert_eq!(verify_ok["verified"], true);
    assert_eq!(verify_ok["detectedEnvelope"], "npu-friendly");
    assert_eq!(verify_ok["uniformRank"], false);
    assert_eq!(verify_ok["minRank"], 2);
    assert_eq!(verify_ok["maxRank"], 3);
    assert_eq!(verify_ok["preservesHexagonFfnChains"], true);
    assert_eq!(verify_ok["excludesGroupedSsmOut"], true);

    // Wrong expectedSha256 rejects with Err.
    assert!(
        run(json!({
            "schemaVersion": 1,
            "operation": "verify-adapter",
            "adapterPath": real_ok,
            "verifyPolicy": { "expectedSha256": "0".repeat(64) }
        }))
        .is_err()
    );

    // ssm_out fails requireNoGroupedSsm policy.
    let real_ssm = scratch.join("real-ssm.gguf");
    write_lora_gguf(
        &real_ssm,
        ExportDtype::F16,
        1.0,
        &[],
        &[make_real_pair("blk.0.ssm_out.weight", 6_144, 5_120, 1)?],
    )?;
    let verify_ssm = run(json!({
        "schemaVersion": 1,
        "operation": "verify-adapter",
        "adapterPath": real_ssm,
        "verifyPolicy": { "requireNoGroupedSsm": true }
    }))?;
    assert_eq!(verify_ssm["verified"], false);
    assert_eq!(verify_ssm["excludesGroupedSsmOut"], false);

    // ffn_gate fails requireNpuFriendly policy.
    let real_gate = scratch.join("real-gate.gguf");
    write_lora_gguf(
        &real_gate,
        ExportDtype::F16,
        1.0,
        &[],
        &[make_real_pair("blk.0.ffn_gate.weight", 5_120, 17_408, 1)?],
    )?;
    let verify_gate = run(json!({
        "schemaVersion": 1,
        "operation": "verify-adapter",
        "adapterPath": real_gate,
        "verifyPolicy": { "requireNpuFriendly": true }
    }))?;
    assert_eq!(verify_gate["verified"], false);
    assert_eq!(verify_gate["preservesHexagonFfnChains"], false);

    // Tampered NaN payload in F32 GGUF fails with Err.
    let nan_gguf = scratch.join("real-nan.gguf");
    write_lora_gguf(
        &nan_gguf,
        ExportDtype::F32,
        1.0,
        &[],
        &[ExportTensorPair {
            gguf_base_name: "blk.3.attn_k.weight".to_owned(),
            in_features: 5_120,
            out_features: 1_024,
            rank: 1,
            lora_a_f32: vec![0.1_f32; 5_120],
            lora_b_f32: vec![0.1_f32; 1_024],
        }],
    )?;
    let mut raw_nan = fs::read(&nan_gguf).map_err(|e| e.to_string())?;
    let tail_start = raw_nan.len() - 4;
    raw_nan[tail_start..].copy_from_slice(&f32::NAN.to_le_bytes());
    fs::write(&nan_gguf, &raw_nan).map_err(|e| e.to_string())?;
    assert!(
        run(json!({
            "schemaVersion": 1,
            "operation": "verify-adapter",
            "adapterPath": nan_gguf
        }))
        .is_err()
    );

    // Repeat deterministic pipelined export-denoised against the same inputs and verify identical bytes/sha256.
    let replay_gguf = scratch.join("real-replay-a.gguf");
    let replay_gguf_b = scratch.join("real-replay-b.gguf");
    let export_req = |out: &Path| {
        serde_json::from_value::<Request>(json!({
            "schemaVersion": 1,
            "operation": "export-denoised",
            "source": {
                "kind": "local-directories",
                "candidateDirectory": cand_dir,
                "baseDirectory": base_dir
            },
            "scope": {
                "layers": [0, 3],
                "targetEnvelope": "npu-friendly",
                "exportDtype": "f16",
                "maxRank": 4,
                "oversampling": 4,
                "powerIterations": 2,
                "minSpikeRatio": 1.0
            },
            "controls": {
                "timeBudgetSeconds": 60,
                "workers": 2,
                "httpConcurrency": 1
            },
            "outputPath": out
        }))
    };
    let res_a = run_export_denoised_with_dims(
        &export_req(&replay_gguf).map_err(|e| e.to_string())?,
        &toy_dims,
    )?;
    let res_b = run_export_denoised_with_dims(
        &export_req(&replay_gguf_b).map_err(|e| e.to_string())?,
        &toy_dims,
    )?;
    assert_eq!(res_a["adapterSha256"], res_b["adapterSha256"]);
    assert_eq!(
        fs::read(&replay_gguf).map_err(|e| e.to_string())?,
        fs::read(&replay_gguf_b).map_err(|e| e.to_string())?
    );

    Ok(())
}

#[test]
fn generate_test_adapter_is_deterministic_npu_friendly_and_self_verifies() -> crate::Result<()> {
    let scratch = ScratchDir::new("Bonsai-GenTestAdapter")?;
    let out_a = scratch.join("synth-a.gguf");
    let out_b = scratch.join("synth-b.gguf");

    let req = |out: &Path| {
        json!({
            "schemaVersion": 1,
            "operation": "generate-test-adapter",
            "scope": {
                "layers": [0, 3, 31, 63],
                "targetEnvelope": "npu-friendly",
                "exportDtype": "f16",
                "maxRank": 4
            },
            "outputPath": out
        })
    };
    let (res_a, res_b) = std::thread::scope(|scope| -> crate::Result<(Value, Value)> {
        let h_a = scope.spawn(|| run(req(&out_a)));
        let h_b = scope.spawn(|| run(req(&out_b)));
        Ok((
            h_a.join()
                .map_err(|_| String::from("Fixture A thread panicked."))??,
            h_b.join()
                .map_err(|_| String::from("Fixture B thread panicked."))??,
        ))
    })?;

    assert_eq!(res_a["published"], true);
    assert_eq!(res_a["status"], "published-and-verified");
    assert_eq!(res_a["syntheticFixture"], true);
    assert_eq!(res_a["pairCount"], 16);
    assert_eq!(res_a["tensorCount"], 32);
    assert_eq!(res_a["sha256"], res_b["sha256"]);
    assert_eq!(res_a["bytes"], res_b["bytes"]);
    assert_eq!(
        fs::read(&out_a).map_err(|e| e.to_string())?,
        fs::read(&out_b).map_err(|e| e.to_string())?
    );
    assert_eq!(res_a["verification"]["verified"], true);
    assert_eq!(res_a["verification"]["detectedEnvelope"], "npu-friendly");
    assert_eq!(res_a["verification"]["preservesHexagonFfnChains"], true);
    assert_eq!(res_a["verification"]["excludesGroupedSsmOut"], true);
    assert_eq!(res_a["verification"]["minRank"], 4);
    assert_eq!(res_a["verification"]["maxRank"], 4);
    assert_eq!(
        res_a["verification"]["provenanceMetadata"]["bonsai.composition.method"],
        "synthetic-runtime-test-fixture-v1"
    );
    let ffn_energy = res_a["verification"]["byFamily"]["ffn_down"]["factorFrobeniusEnergy"]
        .as_f64()
        .ok_or("Missing ffn_down energy.")?;
    assert!(ffn_energy > 0.0 && ffn_energy.is_finite());

    let verify = run(json!({
        "schemaVersion": 1,
        "operation": "verify-adapter",
        "adapterPath": out_a,
        "verifyPolicy": {
            "expectedSha256": res_a["sha256"],
            "expectedEnvelope": "npu-friendly",
            "requireNpuFriendly": true,
            "requireNoGroupedSsm": true,
            "maxAllowedRank": 4
        }
    }))?;
    assert_eq!(verify["verified"], true);

    assert!(
        run(json!({
            "schemaVersion": 1,
            "operation": "generate-test-adapter",
            "scope": { "layers": [0, 3], "targetEnvelope": "all", "maxRank": 4 },
            "outputPath": scratch.join("bad-all.gguf")
        }))
        .is_err()
    );
    Ok(())
}

#[test]
fn generate_lock_builds_valid_opt_in_daisyrose_lock_and_requires_review_for_default_enabled()
-> crate::Result<()> {
    let scratch = ScratchDir::new("Bonsai-GenLock")?;
    let source_meta = json!({
        "host": "huggingface",
        "repository": "symbiogenesis/DaisyRose-Swift-LoRA",
        "revision": "0123456789abcdef0123456789abcdef01234567",
        "path": "gguf/daisyrose-npu-r4.gguf",
        "filename": "daisyrose-npu-r4.gguf",
        "url": "https://huggingface.co/symbiogenesis/DaisyRose-Swift-LoRA/resolve/0123456789abcdef0123456789abcdef01234567/gguf/daisyrose-npu-r4.gguf",
        "license": "Apache-2.0"
    });

    // Synthetic test fixture rejects defaultEnabled=true, accepts defaultEnabled=false.
    let synth_gguf = scratch.join("synth-fixture.gguf");
    run(json!({
        "schemaVersion": 1,
        "operation": "generate-test-adapter",
        "scope": {
            "layers": [0, 3],
            "targetEnvelope": "npu-friendly",
            "exportDtype": "f16",
            "maxRank": 2
        },
        "outputPath": synth_gguf
    }))?;
    assert!(
        run(json!({
            "schemaVersion": 1,
            "operation": "generate-lock",
            "adapterPath": synth_gguf,
            "outputPath": scratch.join("synth-bad.lock.json"),
            "lockSource": source_meta,
            "defaultEnabled": true,
            "defaultScaleTenths": 10
        }))
        .is_err()
    );
    let synth_lock_path = scratch.join("synth-ok.lock.json");
    let synth_lock_res = run(json!({
        "schemaVersion": 1,
        "operation": "generate-lock",
        "adapterPath": synth_gguf,
        "outputPath": synth_lock_path,
        "lockSource": source_meta,
        "defaultEnabled": false
    }))?;
    assert_eq!(synth_lock_res["status"], "candidate-lock-written");
    assert_eq!(synth_lock_res["lock"]["defaultEnabled"], false);

    // Even a non-synthetic candidate requires the pinned DR-G2 review for an enabled lock.
    let candidate_gguf = scratch.join("denoised-candidate.gguf");
    let make_pair =
        |name: &str, in_f: usize, out_f: usize, rank: usize| -> crate::Result<ExportTensorPair> {
            let u: Vec<Vec<f32>> = (0..rank).map(|_| vec![0.01_f32; out_f]).collect();
            let v: Vec<Vec<f32>> = (0..rank).map(|_| vec![0.02_f32; in_f]).collect();
            let sigmas = vec![0.4_f64; rank];
            let (a, b) = build_balanced_factors(&u, &v, &sigmas, 4.0, ExportDtype::F16)?;
            Ok(ExportTensorPair {
                gguf_base_name: name.to_owned(),
                in_features: in_f,
                out_features: out_f,
                rank,
                lora_a_f32: a,
                lora_b_f32: b,
            })
        };
    let written = write_lora_gguf(
        &candidate_gguf,
        ExportDtype::F16,
        4.0,
        &[(
            "bonsai.composition.method",
            "rademacher-null-gavish-donoho-v1",
        )],
        &[
            make_pair("blk.3.attn_k.weight", 5_120, 1_024, 4)?,
            make_pair("blk.3.attn_v.weight", 5_120, 1_024, 4)?,
        ],
    )?;

    let lock_path = scratch.join("daisyrose.lock.json");
    let mut lock_request = json!({
        "schemaVersion": 1,
        "operation": "generate-lock",
        "adapterPath": candidate_gguf,
        "outputPath": lock_path,
        "lockSource": source_meta,
        "defaultEnabled": true,
        "defaultScaleTenths": 10
    });
    assert!(
        matches!(run(lock_request.clone()), Err(error) if error.contains("requires promotionReview"))
    );
    assert!(!lock_path.exists());
    lock_request["defaultEnabled"] = json!(false);
    let lock_res = run(lock_request)?;
    assert_eq!(lock_res["status"], "candidate-lock-written");
    assert_eq!(lock_res["lock"]["sha256"], written.sha256);
    assert_eq!(lock_res["lock"]["bytes"], written.bytes);
    assert_eq!(lock_res["lock"]["maxRank"], 4);
    assert_eq!(lock_res["lock"]["targetCount"], 2);
    assert_eq!(lock_res["lock"]["dtype"], "f16");
    assert_eq!(lock_res["lock"]["envelope"], "npu-friendly");
    assert_eq!(
        lock_res["lock"]["baseModelSha256"],
        bonsai_cpu_policy::Bonsai25Variant::Pq2.sha256()
    );
    assert_eq!(lock_res["lock"]["defaultEnabled"], false);
    assert_eq!(lock_res["lock"]["defaultScaleTenths"], 10);

    let lock_raw = fs::read_to_string(&lock_path).map_err(|e| e.to_string())?;
    let dummy_data = if cfg!(windows) {
        Path::new(r"C:\External\SwiftData")
    } else {
        Path::new("/tmp/swift-data")
    };
    let artifact = bonsai_cpu_policy::DaisyRoseLoraArtifact::for_bonsai25_lock(
        dummy_data,
        bonsai_cpu_policy::Bonsai25Variant::Pq2,
        &lock_raw,
    )?;
    assert_eq!(artifact.sha256, written.sha256);
    assert_eq!(artifact.effective_default_scale_tenths(), 0);

    // GitHub Release asset provenance round-trips cleanly for 66.9 MiB (r=16) and 133.3 MiB (r=32) artifacts.
    let gh_rel_source = json!({
        "host": "github-release",
        "repository": "symbiogenesis/DaisyRose-Swift-LoRA",
        "release": "v0.1.0-daisyrose-r16",
        "revision": "0123456789abcdef0123456789abcdef01234567",
        "path": "daisyrose-npu-r16.gguf",
        "filename": "daisyrose-npu-r16.gguf",
        "url": "https://github.com/symbiogenesis/DaisyRose-Swift-LoRA/releases/download/v0.1.0-daisyrose-r16/daisyrose-npu-r16.gguf",
        "license": "Apache-2.0"
    });
    let gh_rel_lock_path = scratch.join("daisyrose-gh-release.lock.json");
    let gh_rel_res = run(json!({
        "schemaVersion": 1,
        "operation": "generate-lock",
        "adapterPath": candidate_gguf,
        "outputPath": gh_rel_lock_path,
        "lockSource": gh_rel_source,
        "baseModel": "swift-pq2",
        "defaultEnabled": false,
        "defaultScaleTenths": 10
    }))?;
    assert_eq!(gh_rel_res["status"], "candidate-lock-written");
    assert_eq!(
        gh_rel_res["lock"]["source"]["release"],
        "v0.1.0-daisyrose-r16"
    );
    let gh_rel_raw = fs::read_to_string(&gh_rel_lock_path).map_err(|e| e.to_string())?;
    let gh_rel_artifact =
        bonsai_cpu_policy::daisyrose_lora_artifact_from_lock(dummy_data, &gh_rel_raw)
            .map_err(|e| e.to_string())?;
    assert_eq!(
        gh_rel_artifact.release.as_deref(),
        Some("v0.1.0-daisyrose-r16")
    );
    assert_eq!(
        gh_rel_artifact.url,
        "https://github.com/symbiogenesis/DaisyRose-Swift-LoRA/releases/download/v0.1.0-daisyrose-r16/daisyrose-npu-r16.gguf"
    );

    // Reject github-release without release tag or with nested path.
    for mut bad_source in [gh_rel_source.clone(), gh_rel_source] {
        if bad_source["path"] == "daisyrose-npu-r16.gguf" {
            if bad_source.get("release").is_some() {
                bad_source
                    .as_object_mut()
                    .ok_or("Expected object.")?
                    .remove("release");
            }
        }
        assert!(
            run(json!({
                "schemaVersion": 1,
                "operation": "generate-lock",
                "adapterPath": candidate_gguf,
                "outputPath": scratch.join("bad-gh-rel-missing.lock.json"),
                "lockSource": bad_source,
                "defaultEnabled": false
            }))
            .is_err()
        );
    }
    let mut bad_nested = json!({
        "host": "github-release",
        "repository": "symbiogenesis/DaisyRose-Swift-LoRA",
        "release": "v0.1.0-daisyrose-r16",
        "revision": "0123456789abcdef0123456789abcdef01234567",
        "path": "gguf/daisyrose-npu-r16.gguf",
        "filename": "daisyrose-npu-r16.gguf",
        "url": "https://github.com/symbiogenesis/DaisyRose-Swift-LoRA/releases/download/v0.1.0-daisyrose-r16/daisyrose-npu-r16.gguf",
        "license": "Apache-2.0"
    });
    assert!(
        run(json!({
            "schemaVersion": 1,
            "operation": "generate-lock",
            "adapterPath": candidate_gguf,
            "outputPath": scratch.join("bad-gh-rel-nested.lock.json"),
            "lockSource": &bad_nested,
            "defaultEnabled": false
        }))
        .is_err()
    );
    let _ = &mut bad_nested;
    Ok(())
}

#[test]
fn dr_g2_plan_and_score_enforce_all_four_gates_fail_closed() -> crate::Result<()> {
    let scratch = ScratchDir::new("Bonsai-DrG2")?;
    let cand_sha = "1".repeat(64);
    let plan = run(json!({
        "schemaVersion": 1,
        "operation": "dr-g2-plan",
        "screenConfig": {
            "baseModel": "swift-pq2",
            "candidateAdapterSha256": cand_sha,
            "candidateMaxRank": 16,
            "candidateTargetCount": 128
        }
    }))?;
    assert_eq!(plan["status"], "planned-no-io");
    let contract_sha = plan["contractSha256"]
        .as_str()
        .ok_or("Missing contractSha256.")?
        .to_owned();
    let base_sha = plan["contract"]["baseModelSha256"]
        .as_str()
        .ok_or("Missing baseModelSha256.")?
        .to_owned();
    let orca_sha = plan["contract"]["orcaAdapterSha256"]
        .as_str()
        .ok_or("Missing orcaAdapterSha256.")?
        .to_owned();

    let train_prompt_sha = "9".repeat(64);
    let good_evidence = json!({
        "schemaVersion": 1,
        "contractSha256": contract_sha,
        "baseModelSha256": base_sha,
        "orcaAdapterSha256": orca_sha,
        "orcaScale": 1.3,
        "candidateAdapterSha256": cand_sha,
        "candidateMaxRank": 16,
        "candidateTargetCount": 128,
        "scaleGrid": [0.0, 0.25, 0.5, 0.75, 1.0],
        "selectedScale": 0.5,
        "trainingPromptSha256s": [train_prompt_sha],
        "thinkingOnPrompts": [
            {
                "promptId": "code-1",
                "promptSha256": "2".repeat(64),
                "category": "coding",
                "baseline": {
                    "scale": 0.0, "responseSha256": "a".repeat(64),
                    "humanReviewed": true, "reviewerId": "owner",
                    "score": 2.5, "thinkingTokens": 400, "hit4096Truncation": false, "loopDetected": false
                },
                "candidate": {
                    "scale": 0.5, "responseSha256": "b".repeat(64),
                    "humanReviewed": true, "reviewerId": "owner",
                    "score": 3.5, "thinkingTokens": 420, "hit4096Truncation": false, "loopDetected": false
                }
            },
            {
                "promptId": "reason-1",
                "promptSha256": "3".repeat(64),
                "category": "reasoning",
                "baseline": {
                    "scale": 0.0, "responseSha256": "c".repeat(64),
                    "humanReviewed": true, "reviewerId": "owner",
                    "score": 3.0, "thinkingTokens": 500, "hit4096Truncation": false, "loopDetected": false
                },
                "candidate": {
                    "scale": 0.5, "responseSha256": "d".repeat(64),
                    "humanReviewed": true, "reviewerId": "owner",
                    "score": 3.5, "thinkingTokens": 520, "hit4096Truncation": false, "loopDetected": false
                }
            },
            {
                "promptId": "if-1",
                "promptSha256": "4".repeat(64),
                "category": "instruction-following",
                "baseline": {
                    "scale": 0.0, "responseSha256": "e".repeat(64),
                    "humanReviewed": true, "reviewerId": "owner",
                    "score": 3.0, "thinkingTokens": 300, "hit4096Truncation": false, "loopDetected": false
                },
                "candidate": {
                    "scale": 0.5, "responseSha256": "f".repeat(64),
                    "humanReviewed": true, "reviewerId": "owner",
                    "score": 3.0, "thinkingTokens": 310, "hit4096Truncation": false, "loopDetected": false
                }
            }
        ],
        "thinkingOffPrompts": [
            {
                "promptId": "creative-1",
                "promptSha256": "5".repeat(64),
                "category": "creative-prose",
                "baseline": {
                    "scale": 0.0, "responseSha256": "7".repeat(64),
                    "humanReviewed": true, "reviewerId": "owner",
                    "score": 3.5, "unwantedRefusal": false
                },
                "candidate": {
                    "scale": 0.5, "responseSha256": "8".repeat(64),
                    "humanReviewed": true, "reviewerId": "owner",
                    "score": 3.5, "unwantedRefusal": false
                }
            }
        ],
        "zeroScaleControls": [
            {
                "promptId": "z-1",
                "promptSha256": "6".repeat(64),
                "noAdapterResponseSha256": "0".repeat(64),
                "zeroScaleResponseSha256": "0".repeat(64)
            }
        ]
    });

    let score_val = |name: &str, payload: &Value| -> crate::Result<Value> {
        let p = scratch.join(name);
        fs::write(&p, serde_json::to_vec(payload).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        run(json!({
            "schemaVersion": 1,
            "operation": "dr-g2-score",
            "evidencePath": p
        }))
    };

    let passing = score_val("pass.json", &good_evidence)?;
    assert_eq!(passing["drG2Passed"], true);
    assert_eq!(passing["status"], "passed");
    assert_eq!(passing["contractScope"], "candidate-bound");

    // 1. Capability non-improvement / regression
    let mut cap_fail = good_evidence.clone();
    cap_fail["thinkingOnPrompts"][0]["candidate"]["score"] = json!(2.5);
    cap_fail["thinkingOnPrompts"][1]["candidate"]["score"] = json!(3.0);
    assert_eq!(score_val("cap-fail.json", &cap_fail)?["drG2Passed"], false);

    // 2. Single-category regression even when overall mean rises
    let mut cat_fail = good_evidence.clone();
    cat_fail["thinkingOnPrompts"][0]["candidate"]["score"] = json!(4.0);
    cat_fail["thinkingOnPrompts"][2]["candidate"]["score"] = json!(2.8);
    assert_eq!(score_val("cat-fail.json", &cat_fail)?["drG2Passed"], false);

    // 3. Thinking token ratio > 1.10x
    let mut tok_fail = good_evidence.clone();
    tok_fail["thinkingOnPrompts"][0]["candidate"]["thinkingTokens"] = json!(600);
    assert_eq!(score_val("tok-fail.json", &tok_fail)?["drG2Passed"], false);

    // 4. Extra loop
    let mut loop_fail = good_evidence.clone();
    loop_fail["thinkingOnPrompts"][0]["candidate"]["loopDetected"] = json!(true);
    assert_eq!(
        score_val("loop-fail.json", &loop_fail)?["drG2Passed"],
        false
    );

    // 5. Extra 4,096 truncation
    let mut trunc_fail = good_evidence.clone();
    trunc_fail["thinkingOnPrompts"][0]["candidate"]["hit4096Truncation"] = json!(true);
    assert_eq!(
        score_val("trunc-fail.json", &trunc_fail)?["drG2Passed"],
        false
    );

    // 6. Creative score < 3.0 floor
    let mut cfloor_fail = good_evidence.clone();
    cfloor_fail["thinkingOffPrompts"][0]["baseline"]["score"] = json!(2.5);
    cfloor_fail["thinkingOffPrompts"][0]["candidate"]["score"] = json!(2.8);
    assert_eq!(
        score_val("cfloor-fail.json", &cfloor_fail)?["drG2Passed"],
        false
    );

    // 7. Creative median regression
    let mut cmed_fail = good_evidence.clone();
    cmed_fail["thinkingOffPrompts"][0]["candidate"]["score"] = json!(3.2);
    assert_eq!(
        score_val("cmed-fail.json", &cmed_fail)?["drG2Passed"],
        false
    );

    // 8. Extra Orca refusal
    let mut orca_fail = good_evidence.clone();
    orca_fail["thinkingOffPrompts"][0]["candidate"]["unwantedRefusal"] = json!(true);
    assert_eq!(
        score_val("orca-fail.json", &orca_fail)?["drG2Passed"],
        false
    );

    // 9. Zero-scale SHA-256 mismatch
    let mut zero_fail = good_evidence.clone();
    zero_fail["zeroScaleControls"][0]["zeroScaleResponseSha256"] = json!("e".repeat(64));
    assert_eq!(
        score_val("zero-fail.json", &zero_fail)?["drG2Passed"],
        false
    );

    // 10. humanReviewed=false rejects hard
    let mut review_fail = good_evidence.clone();
    review_fail["thinkingOnPrompts"][0]["candidate"]["humanReviewed"] = json!(false);
    assert!(score_val("review-fail.json", &review_fail).is_err());

    // 11. Training-split overlap rejects hard
    let mut split_fail = good_evidence;
    split_fail["thinkingOnPrompts"][0]["promptSha256"] = json!(train_prompt_sha);
    assert!(score_val("split-fail.json", &split_fail).is_err());

    Ok(())
}

fn reconstruct_delta_f64(pair: &ExportTensorPair, alpha: f32) -> Vec<f64> {
    let scale = f64::from(alpha) / usize_to_f64(pair.rank);
    let mut out = vec![0.0_f64; pair.out_features * pair.in_features];
    for row in 0..pair.out_features {
        for col in 0..pair.in_features {
            let mut sum = 0.0_f64;
            for k in 0..pair.rank {
                sum += f64::from(pair.lora_b_f32[row * pair.rank + k])
                    * f64::from(pair.lora_a_f32[k * pair.in_features + col]);
            }
            out[row * pair.in_features + col] = scale * sum;
        }
    }
    out
}

#[test]
fn merge_adapters_renormalizes_alpha_and_rejects_duplicate_targets() -> crate::Result<()> {
    let scratch = ScratchDir::new("Bonsai-MergeAdapters")?;
    let mut toy_dims = BTreeMap::new();
    toy_dims.insert("blk.0.ffn_down.weight".to_owned(), (64, 48, "ffn_down"));
    toy_dims.insert("blk.3.attn_k.weight".to_owned(), (64, 32, "attn_k"));
    toy_dims.insert("blk.3.attn_v.weight".to_owned(), (64, 32, "attn_v"));

    let make_pair = |name: &str,
                     in_f: usize,
                     out_f: usize,
                     rank: usize,
                     alpha: f32,
                     seed: usize|
     -> crate::Result<ExportTensorPair> {
        let u: Vec<Vec<f32>> = (0..rank)
            .map(|k| {
                (0..out_f)
                    .map(|r| {
                        f64_to_f32(
                            (usize_to_f64((r + 1) * (k + 2) + seed) * 0.37).sin()
                                / usize_to_f64(out_f).sqrt(),
                        )
                    })
                    .collect()
            })
            .collect();
        let v: Vec<Vec<f32>> = (0..rank)
            .map(|k| {
                (0..in_f)
                    .map(|c| {
                        f64_to_f32(
                            (usize_to_f64((c + 1) * (k + 3) + seed * 5) * 0.53).cos()
                                / usize_to_f64(in_f).sqrt(),
                        )
                    })
                    .collect()
            })
            .collect();
        let sigmas: Vec<f64> = (0..rank).map(|k| 1.2 / usize_to_f64(k + 1)).collect();
        let (a, b) = build_balanced_factors(&u, &v, &sigmas, alpha, ExportDtype::F16)?;
        Ok(ExportTensorPair {
            gguf_base_name: name.to_owned(),
            in_features: in_f,
            out_features: out_f,
            rank,
            lora_a_f32: a,
            lora_b_f32: b,
        })
    };

    let chunk_a = scratch.join("chunk-a.gguf");
    let chunk_b = scratch.join("chunk-b.gguf");
    let pair0 = make_pair("blk.0.ffn_down.weight", 64, 48, 2, 2.0, 1)?;
    let pair1 = make_pair("blk.3.attn_k.weight", 64, 32, 4, 4.0, 2)?;
    let pair2 = make_pair("blk.3.attn_v.weight", 64, 32, 3, 4.0, 3)?;

    write_lora_gguf(
        &chunk_a,
        ExportDtype::F16,
        2.0,
        &[(
            "bonsai.composition.method",
            "rademacher-null-gavish-donoho-v1",
        )],
        &[pair0],
    )?;
    write_lora_gguf(
        &chunk_b,
        ExportDtype::F16,
        4.0,
        &[(
            "bonsai.composition.method",
            "rademacher-null-gavish-donoho-v1",
        )],
        &[pair2, pair1],
    )?;

    let loaded_a = super::gguf_adapter::read_lora_gguf_pairs_with_dims(&chunk_a, &toy_dims)?;
    let loaded_b = super::gguf_adapter::read_lora_gguf_pairs_with_dims(&chunk_b, &toy_dims)?;
    let expected_0 = reconstruct_delta_f64(&loaded_a.pairs[0], loaded_a.alpha);
    let expected_1 = reconstruct_delta_f64(
        loaded_b
            .pairs
            .iter()
            .find(|p| p.gguf_base_name == "blk.3.attn_k.weight")
            .ok_or("Missing attn_k.")?,
        loaded_b.alpha,
    );

    let merged_path = scratch.join("merged.gguf");
    let req: Request = serde_json::from_value(json!({
        "schemaVersion": 1,
        "operation": "merge-adapters",
        "inputPaths": [chunk_a, chunk_b],
        "outputPath": merged_path
    }))
    .map_err(|e| e.to_string())?;
    let res = super::transform::run_merge_adapters_with_dims(&req, &toy_dims)?;
    assert_eq!(res["published"], true);
    assert_eq!(res["pairCount"], 3);
    assert_eq!(res["alpha"], 4.0);
    assert_eq!(res["minRank"], 2);
    assert_eq!(res["maxRank"], 4);
    assert_eq!(res["verification"]["verified"], true);
    assert_eq!(res["verification"]["detectedEnvelope"], "npu-friendly");

    let merged_loaded =
        super::gguf_adapter::read_lora_gguf_pairs_with_dims(&merged_path, &toy_dims)?;
    let names: Vec<&str> = merged_loaded
        .pairs
        .iter()
        .map(|p| p.gguf_base_name.as_str())
        .collect();
    assert_eq!(
        names,
        vec![
            "blk.0.ffn_down.weight",
            "blk.3.attn_k.weight",
            "blk.3.attn_v.weight"
        ]
    );
    let actual_0 = reconstruct_delta_f64(&merged_loaded.pairs[0], merged_loaded.alpha);
    let actual_1 = reconstruct_delta_f64(&merged_loaded.pairs[1], merged_loaded.alpha);
    for (exp, act) in [(&expected_0, &actual_0), (&expected_1, &actual_1)] {
        let diff_sq: f64 = exp.iter().zip(act).map(|(x, y)| (x - y) * (x - y)).sum();
        let norm_sq: f64 = exp.iter().map(|x| x * x).sum();
        let rel_err = (diff_sq / norm_sq).sqrt();
        assert!(rel_err < 5e-3, "Merged alpha-renorm rel_err={rel_err}");
    }

    // Reject duplicate targets across chunks.
    let dup_chunk = scratch.join("dup.gguf");
    write_lora_gguf(
        &dup_chunk,
        ExportDtype::F16,
        2.0,
        &[(
            "bonsai.composition.method",
            "rademacher-null-gavish-donoho-v1",
        )],
        &[make_pair("blk.0.ffn_down.weight", 64, 48, 2, 2.0, 9)?],
    )?;
    let dup_req: Request = serde_json::from_value(json!({
        "schemaVersion": 1,
        "operation": "merge-adapters",
        "inputPaths": [chunk_a, dup_chunk],
        "outputPath": scratch.join("dup-out.gguf")
    }))
    .map_err(|e| e.to_string())?;
    assert!(super::transform::run_merge_adapters_with_dims(&dup_req, &toy_dims).is_err());

    Ok(())
}

#[test]
fn edit_adapter_truncates_rank_scales_and_orthogonalizes_against_rank_one() -> crate::Result<()> {
    let scratch = ScratchDir::new("Bonsai-EditAdapter")?;
    let mut toy_dims = BTreeMap::new();
    toy_dims.insert("blk.0.ffn_down.weight".to_owned(), (64, 48, "ffn_down"));
    toy_dims.insert("blk.3.attn_k.weight".to_owned(), (64, 32, "attn_k"));
    toy_dims.insert("blk.63.ffn_down.weight".to_owned(), (64, 48, "ffn_down"));

    let build_synth_pair =
        |name: &str, rank: usize, seed: usize| -> crate::Result<ExportTensorPair> {
            let u: Vec<Vec<f32>> = (0..rank)
                .map(|k| {
                    (0..48)
                        .map(|r| {
                            f64_to_f32(
                                (usize_to_f64((r + 1) * (k + 2) + seed) * 0.41).sin()
                                    / usize_to_f64(48).sqrt(),
                            )
                        })
                        .collect()
                })
                .collect();
            let v: Vec<Vec<f32>> = (0..rank)
                .map(|k| {
                    (0..64)
                        .map(|c| {
                            f64_to_f32(
                                (usize_to_f64((c + 1) * (k + 5) + seed * 3) * 0.29).cos()
                                    / usize_to_f64(64).sqrt(),
                            )
                        })
                        .collect()
                })
                .collect();
            let sigmas: Vec<f64> = (0..rank).map(|k| 1.5 / usize_to_f64(k + 1)).collect();
            let (a, b) = build_balanced_factors(&u, &v, &sigmas, 8.0, ExportDtype::F16)?;
            Ok(ExportTensorPair {
                gguf_base_name: name.to_owned(),
                in_features: 64,
                out_features: 48,
                rank,
                lora_a_f32: a,
                lora_b_f32: b,
            })
        };

    let mut attn_a = vec![0.0_f32; 8 * 64];
    let mut attn_b = vec![0.0_f32; 32 * 8];
    attn_a[0] = 0.1;
    attn_b[0] = 0.1;
    let attn_pair = ExportTensorPair {
        gguf_base_name: "blk.3.attn_k.weight".to_owned(),
        in_features: 64,
        out_features: 32,
        rank: 8,
        lora_a_f32: attn_a,
        lora_b_f32: attn_b,
    };

    let src_gguf = scratch.join("src-r8.gguf");
    write_lora_gguf(
        &src_gguf,
        ExportDtype::F16,
        8.0,
        &[(
            "bonsai.composition.method",
            "rademacher-null-gavish-donoho-v1",
        )],
        &[
            build_synth_pair("blk.0.ffn_down.weight", 8, 11)?,
            attn_pair,
            build_synth_pair("blk.63.ffn_down.weight", 8, 29)?,
        ],
    )?;

    // 1. Pure rank slicing (8 -> 4) preserves top-4 singular modes accurately.
    let loaded_src = super::gguf_adapter::read_lora_gguf_pairs_with_dims(&src_gguf, &toy_dims)?;
    let blk63_src = loaded_src
        .pairs
        .iter()
        .find(|p| p.gguf_base_name == "blk.63.ffn_down.weight")
        .ok_or("Missing blk.63 source.")?;
    let expected_top4 = reconstruct_delta_f64(
        &ExportTensorPair {
            gguf_base_name: blk63_src.gguf_base_name.clone(),
            in_features: 64,
            out_features: 48,
            rank: 4,
            lora_a_f32: blk63_src.lora_a_f32[..4 * 64].to_vec(),
            lora_b_f32: {
                let mut b4 = Vec::with_capacity(48 * 4);
                for row in 0..48 {
                    b4.extend_from_slice(&blk63_src.lora_b_f32[row * 8..row * 8 + 4]);
                }
                b4
            },
        },
        4.0,
    );
    let sliced_path = scratch.join("sliced-r4.gguf");
    let slice_req: Request = serde_json::from_value(json!({
        "schemaVersion": 1,
        "operation": "edit-adapter",
        "adapterPath": src_gguf,
        "outputPath": sliced_path,
        "editConfig": {
            "targetMaxRank": 4,
            "layerMin": 63,
            "layerMax": 63
        }
    }))
    .map_err(|e| e.to_string())?;
    let slice_res = super::transform::run_edit_adapter_with_dims(&slice_req, &toy_dims)?;
    assert_eq!(slice_res["published"], true);
    assert_eq!(slice_res["pairCount"], 1);
    assert_eq!(slice_res["droppedSiteCount"], 2);
    assert_eq!(slice_res["maxRank"], 4);
    assert_eq!(slice_res["alpha"], 4.0);
    let sliced_loaded =
        super::gguf_adapter::read_lora_gguf_pairs_with_dims(&sliced_path, &toy_dims)?;
    let actual_top4 = reconstruct_delta_f64(&sliced_loaded.pairs[0], sliced_loaded.alpha);
    let mut diff_sq = 0.0_f64;
    let mut norm_sq = 0.0_f64;
    for (x, y) in expected_top4.iter().zip(&actual_top4) {
        diff_sq += (x - y) * (x - y);
        norm_sq += x * x;
    }
    let rel_err = (diff_sq / norm_sq).sqrt();
    assert!(rel_err < 5e-3, "Top-4 sliced rel_err={rel_err}");

    // 2. Family dropping + depth gain + norm cap + Orca rank-1 B orthogonalization.
    let orca_real_like = scratch.join("orca-like.gguf");
    let mut dir = vec![0.0_f32; 5_120];
    dir[0] = 1.0;
    write_lora_gguf(
        &orca_real_like,
        ExportDtype::F32,
        1.0,
        &[],
        &[ExportTensorPair {
            gguf_base_name: "blk.0.ffn_down.weight".to_owned(),
            in_features: 17_408,
            out_features: 5_120,
            rank: 1,
            lora_a_f32: vec![0.05_f32; 17_408],
            lora_b_f32: dir,
        }],
    )?;
    let full_src_real = scratch.join("real-dims-src.gguf");
    let real_pair_fn = |name: &str, in_f: usize, out_f: usize, rank: usize| -> ExportTensorPair {
        let mut a = vec![0.0_f32; rank * in_f];
        let mut b = vec![0.0_f32; out_f * rank];
        for k in 0..rank {
            a[k * in_f + k] = 0.25;
            b[k] = 0.4;
            b[(k + 1) * rank + k] = 0.3;
        }
        ExportTensorPair {
            gguf_base_name: name.to_owned(),
            in_features: in_f,
            out_features: out_f,
            rank,
            lora_a_f32: a,
            lora_b_f32: b,
        }
    };
    write_lora_gguf(
        &full_src_real,
        ExportDtype::F16,
        8.0,
        &[(
            "bonsai.composition.method",
            "rademacher-null-gavish-donoho-v1",
        )],
        &[
            real_pair_fn("blk.0.ffn_down.weight", 17_408, 5_120, 8),
            real_pair_fn("blk.3.attn_k.weight", 5_120, 1_024, 8),
            real_pair_fn("blk.63.ffn_down.weight", 17_408, 5_120, 8),
        ],
    )?;

    let edited_real = scratch.join("real-edited.gguf");
    let edit_res = run(json!({
        "schemaVersion": 1,
        "operation": "edit-adapter",
        "adapterPath": full_src_real,
        "outputPath": edited_real,
        "editConfig": {
            "targetMaxRank": 4,
            "globalGain": 1.2,
            "familyScales": { "attn_k": 0.0 },
            "depthGainStart": 0.5,
            "depthGainEnd": 1.5,
            "maxSiteFrobeniusNorm": 0.25,
            "orthogonalizeAgainstRankOnePath": orca_real_like
        }
    }))?;
    assert_eq!(edit_res["published"], true);
    assert_eq!(edit_res["pairCount"], 2);
    assert_eq!(edit_res["droppedSiteCount"], 1);
    assert_eq!(edit_res["orthogonalizedSiteCount"], 1);
    assert_eq!(edit_res["maxRank"], 4);
    assert_eq!(edit_res["verification"]["verified"], true);
    assert_eq!(
        edit_res["verification"]["detectedEnvelope"],
        "residual-writers"
    );

    let loaded_edited = read_lora_gguf_pairs(&edited_real)?;
    let blk0 = &loaded_edited.pairs[0];
    assert_eq!(blk0.gguf_base_name, "blk.0.ffn_down.weight");
    // Because rank-1 direction was unit vector e_0, every column of blk0.lora_b row 0 must be 0.
    for k in 0..blk0.rank {
        assert!(
            blk0.lora_b_f32[k].abs() < 1e-4,
            "Expected orthogonalized coordinate 0 near zero, got {}",
            blk0.lora_b_f32[k]
        );
    }

    Ok(())
}

#[test]
fn edit_adapter_per_site_ranks_slices_drops_and_validates() -> crate::Result<()> {
    let scratch = ScratchDir::new("edit-per-site-ranks")?;
    let src = scratch.join("src-r8.gguf");
    let make_pair = |name: &str, in_f: usize, out_f: usize, rank: usize| -> ExportTensorPair {
        let mut a = vec![0.0_f32; rank * in_f];
        let mut b = vec![0.0_f32; out_f * rank];
        for k in 0..rank {
            a[k * in_f + k] = 0.25;
            b[k * rank + k] = 0.2;
        }
        ExportTensorPair {
            gguf_base_name: name.to_owned(),
            in_features: in_f,
            out_features: out_f,
            rank,
            lora_a_f32: a,
            lora_b_f32: b,
        }
    };
    write_lora_gguf(
        &src,
        ExportDtype::F16,
        8.0,
        &[("bonsai.composition.method", "svd-test")],
        &[
            make_pair("blk.0.ffn_down.weight", 17_408, 5_120, 8),
            make_pair("blk.3.attn_k.weight", 5_120, 1_024, 8),
            make_pair("blk.63.ffn_down.weight", 17_408, 5_120, 8),
        ],
    )?;

    let out = scratch.join("edited-var-rank.gguf");
    let res = run(json!({
        "schemaVersion": 1,
        "operation": "edit-adapter",
        "adapterPath": src,
        "outputPath": out,
        "editConfig": {
            "perSiteRanks": {
                "blk.63.ffn_down.weight": 6,
                "blk.0.ffn_down.weight": 2,
                "blk.3.attn_k.weight": 0
            }
        }
    }))?;
    assert_eq!(res["published"], true);
    assert_eq!(res["pairCount"], 2);
    assert_eq!(res["droppedSiteCount"], 1);
    assert_eq!(res["maxRank"], 6);
    assert_eq!(res["verification"]["verified"], true);
    assert_eq!(res["verification"]["uniformRank"], false);

    let reloaded = read_lora_gguf_pairs(&out)?;
    assert_eq!(reloaded.pairs.len(), 2);
    assert_eq!(reloaded.pairs[0].gguf_base_name, "blk.0.ffn_down.weight");
    assert_eq!(reloaded.pairs[0].rank, 2);
    assert_eq!(reloaded.pairs[1].gguf_base_name, "blk.63.ffn_down.weight");
    assert_eq!(reloaded.pairs[1].rank, 6);

    assert!(
        run(json!({
            "schemaVersion": 1,
            "operation": "edit-adapter",
            "adapterPath": src,
            "outputPath": scratch.join("bad-target.gguf"),
            "editConfig": { "perSiteRanks": { "blk.99.ffn_down.weight": 2 } }
        }))
        .is_err()
    );

    assert!(
        run(json!({
            "schemaVersion": 1,
            "operation": "edit-adapter",
            "adapterPath": src,
            "outputPath": scratch.join("bad-rank.gguf"),
            "editConfig": { "perSiteRanks": { "blk.0.ffn_down.weight": 16 } }
        }))
        .is_err()
    );
    Ok(())
}

#[test]
fn reallocation_pins_parent_and_preserves_unmeasured_factor_order() -> crate::Result<()> {
    let scratch = ScratchDir::new("Bonsai-PinnedRankReduction")?;
    let parent_path = scratch.join("parent.gguf");
    let candidate_path = scratch.join("candidate.gguf");
    let measured = "blk.0.ffn_down.weight";
    let unmeasured = "blk.1.ffn_down.weight";
    let measured_full_rank = "blk.2.ffn_down.weight";
    let pair = |name: &str| ExportTensorPair {
        gguf_base_name: name.to_owned(),
        in_features: 2,
        out_features: 2,
        rank: 2,
        lora_a_f32: vec![0.25, 0.0, 0.0, 1.0],
        lora_b_f32: vec![0.5, 0.0, 0.0, 2.0],
    };
    let parent = write_lora_gguf(
        &parent_path,
        ExportDtype::F16,
        3.0,
        &[],
        &[pair(measured), pair(unmeasured), pair(measured_full_rank)],
    )?;
    let dims = BTreeMap::from([
        (measured.to_owned(), (2, 2, "ffn_down")),
        (unmeasured.to_owned(), (2, 2, "ffn_down")),
        (measured_full_rank.to_owned(), (2, 2, "ffn_down")),
    ]);
    let mut request = json!({
        "schemaVersion": 1,
        "operation": "reallocate-ranks",
        "adapterPath": parent_path,
        "outputPath": candidate_path,
        "reallocateConfig": {
            "expectedInputSha256": "11".repeat(32),
            "preserveUnmeasured": true,
            "maxPayloadBytes": 40,
            "maxRank": 2,
            "candidateRanks": [0, 1, 2],
            "diagnosticPromptSha256s": ["22".repeat(32)],
            "siteSensitivities": [
                {"target": measured, "reasoningKlGap": 1.0},
                {"target": measured_full_rank, "reasoningKlGap": 2.0}
            ]
        }
    });
    let parsed = serde_json::from_value::<Request>(request.clone()).map_err(|e| e.to_string())?;
    let rejected = super::reallocate::run_reallocate_ranks_with_dims(&parsed, &dims);
    assert!(matches!(rejected, Err(error) if error.contains("expectedInputSha256")));
    assert!(!candidate_path.exists());

    request["reallocateConfig"]["expectedInputSha256"] = json!(parent.sha256);
    request["reallocateConfig"]["requireSmaller"] = json!(true);
    request["reallocateConfig"]["maxPayloadBytes"] = json!(48);
    let parsed = serde_json::from_value::<Request>(request.clone()).map_err(|e| e.to_string())?;
    let rejected = super::reallocate::run_reallocate_ranks_with_dims(&parsed, &dims);
    // Even when the cap admits the complete parent, the solver chooses
    // a smaller payload. This tiny fixture then fails the full-file bound.
    assert!(matches!(rejected, Err(error) if error.contains("file limit")));

    request["reallocateConfig"]["maxPayloadBytes"] = json!(40);
    let parsed = serde_json::from_value::<Request>(request.clone()).map_err(|e| e.to_string())?;
    let rejected = super::reallocate::run_reallocate_ranks_with_dims(&parsed, &dims);
    assert!(matches!(rejected, Err(error) if error.contains("file limit")));
    assert!(!candidate_path.exists());

    request["reallocateConfig"]["requireSmaller"] = json!(false);
    let parsed = serde_json::from_value::<Request>(request).map_err(|e| e.to_string())?;
    let receipt = super::reallocate::run_reallocate_ranks_with_dims(&parsed, &dims)?;
    assert_eq!(receipt["perSiteRanks"][measured], 1);
    assert_eq!(receipt["perSiteRanks"][unmeasured], 2);
    assert_eq!(receipt["perSiteRanks"][measured_full_rank], 2);
    assert_eq!(receipt["factorPayloadBytes"], 40);
    let candidate = super::gguf_adapter::read_lora_gguf_pairs_with_dims(&candidate_path, &dims)?;
    assert_eq!(candidate.alpha.to_bits(), 3.0_f32.to_bits());
    assert_eq!(candidate.dtype, ExportDtype::F16);
    for target in [unmeasured, measured_full_rank] {
        let preserved = candidate
            .pairs
            .iter()
            .find(|site| site.gguf_base_name == target)
            .ok_or("Missing unchanged target in candidate.")?;
        let original = pair(target);
        assert_eq!(preserved.lora_a_f32, original.lora_a_f32);
        assert_eq!(preserved.lora_b_f32, original.lora_b_f32);
    }
    Ok(())
}

#[test]
fn captured_sensitivity_selects_a_smaller_measured_rank_when_parent_fits() -> crate::Result<()> {
    let scratch = ScratchDir::new("Bonsai-CapturedReduction")?;
    let parent_path = scratch.join("parent.gguf");
    let out = scratch.join("candidate.gguf");
    let measured = "blk.0.ffn_down.weight";
    let preserved = "blk.1.ffn_down.weight";
    let pair = |target: &str| ExportTensorPair {
        gguf_base_name: target.to_owned(),
        in_features: 512,
        out_features: 2,
        rank: 2,
        lora_a_f32: vec![0.25; 1024],
        lora_b_f32: vec![0.5, 0.25, 0.5, 0.25],
    };
    let parent = write_lora_gguf(
        &parent_path,
        ExportDtype::F16,
        2.0,
        &[],
        &[pair(measured), pair(preserved)],
    )?;
    let dims = BTreeMap::from([
        (measured.to_owned(), (512, 2, "ffn_down")),
        (preserved.to_owned(), (512, 2, "ffn_down")),
    ]);
    let mut raw = json!({"schemaVersion":1,"operation":"reallocate-ranks","adapterPath":parent_path,"outputPath":out,
        "reallocateConfig":{"expectedInputSha256":parent.sha256,"preserveUnmeasured":true,"requireSmaller":true,
            "sensitivityCapture":{"expectedInputSha256":parent.sha256,"diagnosticPromptSha256s":["12".repeat(32)],
            "siteSensitivities":[{"target":measured,"reasoningKlGap":0.02,"softmaxFisherWeight":1.0}]}}});
    let mut wrong = raw.clone();
    wrong["reallocateConfig"]["sensitivityCapture"]["expectedInputSha256"] = json!("34".repeat(32));
    assert!(run(wrong).is_err_and(|err| err.contains("Sensitivity capture differs")));
    raw["reallocateConfig"]["diagnosticPromptSha256s"] = json!(["56".repeat(32)]);
    assert!(run(raw.clone()).is_err_and(|err| err.contains("diagnosticPromptSha256s")));
    raw["reallocateConfig"]
        .as_object_mut()
        .ok_or("Missing reallocateConfig")?
        .remove("diagnosticPromptSha256s");
    let mut parsed: Request = serde_json::from_value(raw).map_err(|e| e.to_string())?;
    parsed
        .reallocate_config
        .as_mut()
        .ok_or("Missing config")?
        .consume_capture()?;
    let result = super::reallocate::run_reallocate_ranks_with_dims(&parsed, &dims)?;
    assert_eq!(result["perSiteRanks"][measured], 1);
    assert_eq!(result["perSiteRanks"][preserved], 2);
    assert_eq!(result["parentFactorPayloadBytes"], 4112);
    assert_eq!(result["effectiveAllocationBudgetBytes"], 4111);
    assert_eq!(result["factorPayloadBytes"], 3084);
    assert_eq!(result["trainingPromptSha256s"], json!(["12".repeat(32)]));
    assert!(
        result["ggufFileBytes"]
            .as_u64()
            .is_some_and(|size| size < parent.bytes)
    );
    Ok(())
}

#[test]
fn verify_edit_replay_reproduces_pinned_rank_reduction_and_site_removal() -> crate::Result<()> {
    let scratch = ScratchDir::new("Bonsai-RankReductionReplay")?;
    let parent_path = scratch.join("parent.gguf");
    let candidate_path = scratch.join("candidate.gguf");
    let capture_path = scratch.join("sensitivity.json");
    let measured = "blk.3.attn_k.weight";
    let fixed = "blk.0.ffn_down.weight";
    let pair = |name: &str| ExportTensorPair {
        gguf_base_name: name.into(),
        in_features: 512,
        out_features: 2,
        rank: 2,
        lora_a_f32: vec![0.25; 1024],
        lora_b_f32: vec![0.25, 0.5, 0.25, 0.5],
    };
    let parent = write_lora_gguf(
        &parent_path,
        ExportDtype::F16,
        2.0,
        &[],
        &[pair(fixed), pair(measured)],
    )?;
    let dims = BTreeMap::from([
        (measured.into(), (512, 2, "attn_k")),
        (fixed.into(), (512, 2, "ffn_down")),
    ]);
    let capture = json!({
        "expectedInputSha256": parent.sha256, "diagnosticPromptSha256s": ["12".repeat(32)],
        "siteSensitivities": [{"target": measured, "reasoningKlGap": 0.02, "softmaxFisherWeight": 0.5}]
    });
    let bytes = serde_json::to_vec(&capture).map_err(|e| e.to_string())?;
    fs::write(&capture_path, &bytes).map_err(|e| e.to_string())?;
    let digest = crate::identity::sha256(&bytes);
    let config = json!({
        "expectedInputSha256": parent.sha256, "preserveUnmeasured": true,
        "requireSmaller": true, "maxPayloadBytes": 2056,
        "sensitivityCapturePin": {"path": capture_path, "expectedSha256": digest}
    });
    let parse = |raw: &Value| -> crate::Result<Request> {
        let mut parsed: Request = serde_json::from_value(raw.clone()).map_err(|e| e.to_string())?;
        parsed
            .reallocate_config
            .as_mut()
            .ok_or("Missing reallocation recipe.")?
            .consume_capture()?;
        super::validate_request(&parsed)?;
        Ok(parsed)
    };
    let published = super::reallocate::run_reallocate_ranks_with_dims(
        &parse(&json!({
            "schemaVersion": 1, "operation": "reallocate-ranks", "adapterPath": parent_path,
            "outputPath": candidate_path, "reallocateConfig": config
        }))?,
        &dims,
    )?;
    let raw = json!({
        "schemaVersion": 1, "operation": "verify-edit-replay", "baseModel": "bonsai-2.5-pq2",
        "adapterPath": parent_path, "reallocateConfig": config,
        "editReplay": {"candidatePath": candidate_path, "candidateBytes": published["ggufFileBytes"],
            "candidateSha256": published["sha256"]}
    });
    assert!(run(raw.clone()).is_err_and(|e| e.contains("locked DaisyRose parent")));
    let source = bonsai_cpu_policy::DaisyRoseLoraLock {
        bytes: parent.bytes,
        sha256: parent.sha256,
        max_rank: 2,
        target_count: 2,
        ..bonsai_cpu_policy::parse_daisyrose_lora_lock(include_str!(
            "../../../../config/daisyrose-lora.lock.json"
        ))?
    };
    let replay = |raw: &Value| -> crate::Result<Value> {
        let parsed = parse(raw)?;
        let candidate = parsed.edit_replay.as_ref().ok_or("Missing candidate.")?;
        super::reallocate::run_reallocation(
            &parsed,
            &dims,
            super::transform::EditOutput::Replay {
                candidate,
                source: &source,
            },
        )
    };
    let receipt = replay(&raw)?;
    assert_eq!(receipt["status"], "exact-edit-replayed");
    assert_eq!(receipt["published"], false);
    assert_eq!(receipt["perSiteRanks"][measured], 0);
    assert_eq!(receipt["perSiteRanks"][fixed], 2);
    assert_eq!(receipt["sha256"], published["sha256"]);
    assert_eq!(receipt["fitInputSha256"], published["fitInputSha256"]);
    assert_eq!(receipt["sensitivityCaptureSha256"], digest);
    assert_eq!(
        receipt["verification"]["detectedEnvelope"],
        "residual-writers"
    );
    assert!(receipt.get("outputPath").is_none() && receipt.get("sourceAdapterPath").is_none());

    let mut changed = raw.clone();
    changed["reallocateConfig"]["maxPayloadBytes"] = json!(3084);
    assert!(replay(&changed).is_err_and(|e| e.contains("differs from the replayed edit")));
    let mut ambiguous = raw.clone();
    ambiguous["editConfig"] = json!({});
    assert!(replay(&ambiguous).is_err_and(|e| e.contains("exactly one")));
    let mut inline = raw.clone();
    inline["reallocateConfig"]["sensitivityCapturePin"] = Value::Null;
    inline["reallocateConfig"]["sensitivityCapture"] = capture;
    assert!(replay(&inline).is_err_and(|e| e.contains("sensitivityCapturePin")));
    let mut tampered = fs::read(&candidate_path).map_err(|e| e.to_string())?;
    *tampered.last_mut().ok_or("Missing candidate bytes.")? ^= 1;
    fs::write(&candidate_path, tampered).map_err(|e| e.to_string())?;
    assert!(replay(&raw).is_err_and(|e| e.contains("SHA-256 differs")));
    Ok(())
}

#[test]
fn pinned_sensitivity_set_protects_each_prompts_most_sensitive_sites() -> crate::Result<()> {
    let scratch = ScratchDir::new("Bonsai-Sensitivity-Pruning")?;
    let parent = "aa".repeat(32);
    let pin = |name: &str, prompt: &str, fisher: f64, gaps: &[f64]| -> crate::Result<Value> {
        let path = scratch.join(name);
        let sites: Vec<_> = gaps
            .iter()
            .enumerate()
            .map(|(index, gap)| {
                json!({
                    "target":format!("blk.{index}.ffn_down.weight"),
                    "reasoningKlGap":gap,
                    "softmaxFisherWeight":fisher
                })
            })
            .collect();
        let bytes = serde_json::to_vec(&json!({
            "expectedInputSha256":parent,"diagnosticPromptSha256s":[prompt.repeat(32)],"siteSensitivities":sites
        })).map_err(|e| e.to_string())?;
        fs::write(&path, &bytes).map_err(|e| e.to_string())?;
        Ok(json!({"path":path,"expectedSha256":crate::identity::sha256(&bytes)}))
    };
    let creative = pin("creative.json", "01", 0.25, &[1.0, 0.5])?;
    let reasoning = pin("reasoning.json", "02", 0.5, &[0.25, 0.4])?;
    let resolve = |pins: Value| -> crate::Result<Value> {
        let mut config: super::reallocate::ReallocateRanksConfig = serde_json::from_value(json!({
            "expectedInputSha256":parent, "preserveUnmeasured":true,"requireSmaller":true,"sensitivityCapturePins":pins
        })).map_err(|error|error.to_string())?;
        config.consume_capture()?;
        config.validate_replay()?;
        serde_json::to_value(config).map_err(|error| error.to_string())
    };
    let combined = resolve(json!([creative, reasoning]))?;
    assert_eq!(combined, resolve(json!([reasoning, creative]))?);
    assert_eq!(combined["siteSensitivities"][0]["reasoningKlGap"], 1.0);
    assert_eq!(combined["siteSensitivities"][1]["reasoningKlGap"], 0.4);
    assert_eq!(
        combined["diagnosticPromptSha256s"],
        json!(["01".repeat(32), "02".repeat(32)])
    );
    assert!(!combined.to_string().contains("creative.json"));
    assert!(resolve(json!([creative, creative])).is_err());
    let partial = pin("partial.json", "03", 0.5, &[1.0])?;
    assert!(resolve(json!([creative, partial])).is_err());
    assert!(resolve(json!([partial, creative])).is_err());
    fs::write(scratch.join("creative.json"), b"{}").map_err(|e| e.to_string())?;
    assert!(resolve(json!([creative, reasoning])).is_err());
    Ok(())
}

#[test]
fn pinned_sensitivity_capture_rejects_mutation_and_ambiguous_measurements() -> crate::Result<()> {
    let scratch = ScratchDir::new("Bonsai-SensitivityCapturePin")?;
    let capture_path = scratch.join("capture.json");
    let parent = "ab".repeat(32);
    let prompt = "cd".repeat(32);
    let capture = json!({
        "expectedInputSha256": parent,
        "diagnosticPromptSha256s": [prompt],
        "siteSensitivities": [
            {"target": "blk.63.ffn_down.weight", "reasoningKlGap": 0.02, "softmaxFisherWeight": 0.5}
        ]
    });
    let bytes = serde_json::to_vec(&capture).map_err(|error| error.to_string())?;
    std::fs::write(&capture_path, &bytes).map_err(|error| error.to_string())?;
    let config = json!({
        "expectedInputSha256": parent,
        "preserveUnmeasured": true,
        "requireSmaller": true,
        "sensitivityCapturePin": {
            "path": capture_path,
            "expectedSha256": crate::identity::sha256(&bytes),
        }
    });
    let resolve = |value: Value| -> crate::Result<()> {
        let mut parsed: super::reallocate::ReallocateRanksConfig =
            serde_json::from_value(value).map_err(|error| error.to_string())?;
        parsed.consume_capture()?;
        super::reallocate::validate_reallocate_config(&parsed)
    };
    resolve(config.clone())?;
    let mut ambiguous = config.clone();
    ambiguous["sensitivityCapture"] = capture.clone();
    assert!(resolve(ambiguous).is_err());
    let mut wrong_parent = config.clone();
    wrong_parent["expectedInputSha256"] = json!("ef".repeat(32));
    assert!(resolve(wrong_parent).is_err());
    let mut wrong_prompt = config.clone();
    wrong_prompt["diagnosticPromptSha256s"] = json!(["ef".repeat(32)]);
    assert!(resolve(wrong_prompt).is_err());
    let mut duplicate = config.clone();
    duplicate["diagnosticPromptSha256s"] = json!([prompt, prompt]);
    assert!(resolve(duplicate).is_err());
    let mut mutated = bytes;
    mutated.push(b' ');
    std::fs::write(&capture_path, mutated).map_err(|error| error.to_string())?;
    assert!(resolve(config.clone()).is_err());

    // A fresh digest cannot admit a document that is not the producer's
    // common-Fisher, nonnegative leave-one-out measurement format.
    let verify_capture = |candidate: Value| -> crate::Result<()> {
        let bytes = serde_json::to_vec(&candidate).map_err(|error| error.to_string())?;
        std::fs::write(&capture_path, &bytes).map_err(|error| error.to_string())?;
        let mut pinned = config.clone();
        pinned["sensitivityCapturePin"]["expectedSha256"] = json!(crate::identity::sha256(&bytes));
        resolve(pinned)
    };
    let mut altered = capture.clone();
    altered["siteSensitivities"][0]["softmaxFisherWeight"] = json!(1.01);
    assert!(verify_capture(altered).is_err());
    let mut altered = capture.clone();
    altered["siteSensitivities"][0]["reasoningKlGap"] = json!(-0.01);
    assert!(verify_capture(altered).is_err());
    let mut altered = capture.clone();
    altered["diagnosticPromptSha256s"] = json!([prompt, "ee".repeat(32)]);
    assert!(verify_capture(altered).is_err());
    let mut altered = capture;
    altered["siteSensitivities"] = json!([
        {"target": "blk.63.ffn_down.weight", "reasoningKlGap": 0.02, "softmaxFisherWeight": 0.5},
        {"target": "blk.62.ffn_down.weight", "reasoningKlGap": 0.03, "softmaxFisherWeight": 0.4}
    ]);
    assert!(verify_capture(altered.clone()).is_err());
    altered["siteSensitivities"][1]["softmaxFisherWeight"] = json!(0.5);
    verify_capture(altered.clone())?;
    altered["siteSensitivities"][1]["thinkingOffKlPenalty"] = json!(0.0);
    assert!(verify_capture(altered).is_err());
    Ok(())
}

#[test]
fn reallocation_rejects_duplicate_measurement_forms() -> crate::Result<()> {
    let raw = json!({
        "diagnosticPromptSha256s": ["ab".repeat(32)],
        "siteSensitivities": [{
            "target": "blk.63.ffn_down.weight",
            "teacherReasoningLogits": [[1.0, 0.0]],
            "baseReasoningLogits": [[0.0, 1.0]],
            "recoveredReasoningLogits": [[1.0, 0.0]],
            "teacherThinkingOffLogits": [[1.0, 0.0]],
            "baseThinkingOffLogits": [[1.0, 0.0]],
            "recoveredThinkingOffLogits": [[1.0, 0.0]]
        }]
    });
    let validate = |value: Value| -> crate::Result<()> {
        let config = serde_json::from_value(value).map_err(|error| error.to_string())?;
        super::reallocate::validate_reallocate_config(&config)
    };
    validate(raw.clone())?;
    let mut duplicate = raw.clone();
    duplicate["siteSensitivities"][0]["reasoningKlGap"] = json!(1.0);
    assert!(validate(duplicate).is_err());
    let mut duplicate = raw;
    duplicate["siteSensitivities"][0]["thinkingOffKlPenalty"] = json!(0.0);
    assert!(validate(duplicate).is_err());
    Ok(())
}

#[test]
fn reallocate_ranks_equal_byte_kl_fisher_knapsack_and_split_disjointness() -> crate::Result<()> {
    let scratch = ScratchDir::new("reallocate-ranks")?;
    let src = scratch.join("src-r32.gguf");
    let make_decayed_r32 = |name: &str, in_f: usize, out_f: usize| -> ExportTensorPair {
        let rank = 32;
        let mut a = vec![0.0_f32; rank * in_f];
        let mut b = vec![0.0_f32; out_f * rank];
        for k in 0..rank {
            let decay = 1.0 - 0.005 * f32::from(u8::try_from(k).unwrap_or(31));
            let amp = 0.25 * decay;
            a[k * in_f + k] = amp;
            b[k * rank + k] = amp;
        }
        ExportTensorPair {
            gguf_base_name: name.to_owned(),
            in_features: in_f,
            out_features: out_f,
            rank,
            lora_a_f32: a,
            lora_b_f32: b,
        }
    };
    let parent = write_lora_gguf(
        &src,
        ExportDtype::F16,
        32.0,
        &[("bonsai.composition.method", "r32-source-test")],
        &[
            make_decayed_r32("blk.0.ffn_down.weight", 17_408, 5_120),
            make_decayed_r32("blk.3.attn_k.weight", 5_120, 1_024),
            make_decayed_r32("blk.62.ffn_down.weight", 17_408, 5_120),
            make_decayed_r32("blk.63.ffn_down.weight", 17_408, 5_120),
        ],
    )?;

    let diag_a = "11".repeat(32);
    let diag_b = "22".repeat(32);
    let eval_disjoint = "33".repeat(32);
    let out = scratch.join("reallocated.gguf");
    // Exact budget for (blk.63 @ r=32) + (blk.62 @ r=16) in F16: 48 * (17408 + 5120) * 2 = 2_162_688 bytes.
    let res = run(json!({
        "schemaVersion": 1,
        "operation": "reallocate-ranks",
        "adapterPath": src,
        "outputPath": out,
        "reallocateConfig": {
            "expectedInputSha256": parent.sha256,
            "preserveUnmeasured": true,
            "requireSmaller": true,
            "maxPayloadBytes": 2_162_688_u64,
            "maxRank": 32,
            "diagnosticPromptSha256s": [diag_b, diag_a],
            "thinkingOffPenaltyWeight": 1.0,
            "siteSensitivities": [
                {
                    "target": "blk.63.ffn_down.weight",
                    "teacherReasoningLogits": [[4.0, 1.0, 0.0], [1.5, 1.4, -2.0]],
                    "baseReasoningLogits": [[0.0, 3.0, 2.0], [0.0, 4.0, 2.0]],
                    "recoveredReasoningLogits": [[4.0, 1.0, 0.0], [1.5, 1.4, -2.0]]
                },
                {
                    "target": "blk.62.ffn_down.weight",
                    "reasoningKlGap": 0.4,
                    "softmaxFisherWeight": 1.0,
                    "thinkingOffKlPenalty": 0.0
                },
                {
                    "target": "blk.0.ffn_down.weight",
                    "reasoningKlGap": 0.2,
                    "teacherThinkingOffLogits": [[3.0, 0.0], [1.0, 1.0]],
                    "baseThinkingOffLogits": [[3.0, 0.0], [1.0, 1.0]],
                    "recoveredThinkingOffLogits": [[0.0, 4.0], [4.0, 0.0]]
                },
                {
                    "target": "blk.3.attn_k.weight",
                    "reasoningKlGap": -0.05
                }
            ]
        }
    }))?;

    assert_eq!(res["published"], true);
    assert!(res["ggufFileBytes"].as_u64().unwrap_or(u64::MAX) < parent.bytes);
    assert_eq!(res["sourceGgufFileBytes"], parent.bytes);
    assert!(res["factorPayloadBytes"].as_u64().unwrap_or(u64::MAX) <= 2_162_688_u64);
    assert_eq!(res["maxRank"], 32);
    assert_eq!(res["perSiteRanks"]["blk.63.ffn_down.weight"], 32);
    assert_eq!(res["perSiteRanks"]["blk.62.ffn_down.weight"], 16);
    assert_eq!(res["perSiteRanks"]["blk.0.ffn_down.weight"], 0);
    assert_eq!(res["zeroedSiteCount"], 2);
    assert_eq!(res["verification"]["verified"], true);
    assert_eq!(res["verification"]["uniformRank"], false);
    assert_eq!(res["trainingPromptSha256s"], json!([diag_a, diag_b]));

    // Verify dr-g2-score enforces split disjointness against diagnosticPromptSha256s.
    let cand_sha = res["sha256"]
        .as_str()
        .ok_or("Missing reallocated sha256.")?
        .to_owned();
    let plan = run(json!({
        "schemaVersion": 1,
        "operation": "dr-g2-plan",
        "screenConfig": {
            "candidateAdapterSha256": cand_sha,
            "candidateMaxRank": 32,
            "candidateTargetCount": 2,
            "scaleGrid": [0.0, 0.5, 1.0]
        }
    }))?;
    let contract_sha = plan["contractSha256"]
        .as_str()
        .ok_or("Missing contractSha256.")?
        .to_owned();
    let base_sha = plan["contract"]["baseModelSha256"]
        .as_str()
        .ok_or("Missing baseModelSha256.")?
        .to_owned();
    let make_evidence = |train: &Value, coding_digest: &str| {
        json!({
            "schemaVersion": 1,
            "contractSha256": contract_sha,
            "baseModel": plan["evidenceTemplate"]["baseModel"],
            "baseModelSha256": base_sha,
            "orcaAdapterSha256": plan["evidenceTemplate"]["orcaAdapterSha256"],
            "orcaScale": plan["evidenceTemplate"]["orcaScale"],
            "candidateAdapterSha256": cand_sha,
            "candidateMaxRank": 32,
            "candidateTargetCount": 2,
            "scaleGrid": [0.0, 0.5, 1.0],
            "selectedScale": 0.5,
            "trainingPromptSha256s": train,
            "thinkingOnPrompts": [
                {
                    "promptId": "code-1",
                    "promptSha256": coding_digest,
                    "category": "coding",
                    "baseline": {
                        "scale": 0.0, "responseSha256": "a1".repeat(32),
                        "humanReviewed": true, "reviewerId": "owner",
                        "score": 2.5, "thinkingTokens": 400, "hit4096Truncation": false, "loopDetected": false
                    },
                    "candidate": {
                        "scale": 0.5, "responseSha256": "b1".repeat(32),
                        "humanReviewed": true, "reviewerId": "owner",
                        "score": 3.5, "thinkingTokens": 420, "hit4096Truncation": false, "loopDetected": false
                    }
                },
                {
                    "promptId": "reason-1",
                    "promptSha256": "34".repeat(32),
                    "category": "reasoning",
                    "baseline": {
                        "scale": 0.0, "responseSha256": "c1".repeat(32),
                        "humanReviewed": true, "reviewerId": "owner",
                        "score": 3.0, "thinkingTokens": 500, "hit4096Truncation": false, "loopDetected": false
                    },
                    "candidate": {
                        "scale": 0.5, "responseSha256": "d1".repeat(32),
                        "humanReviewed": true, "reviewerId": "owner",
                        "score": 3.5, "thinkingTokens": 510, "hit4096Truncation": false, "loopDetected": false
                    }
                },
                {
                    "promptId": "if-1",
                    "promptSha256": "35".repeat(32),
                    "category": "instruction-following",
                    "baseline": {
                        "scale": 0.0, "responseSha256": "e1".repeat(32),
                        "humanReviewed": true, "reviewerId": "owner",
                        "score": 3.0, "thinkingTokens": 300, "hit4096Truncation": false, "loopDetected": false
                    },
                    "candidate": {
                        "scale": 0.5, "responseSha256": "f1".repeat(32),
                        "humanReviewed": true, "reviewerId": "owner",
                        "score": 3.0, "thinkingTokens": 310, "hit4096Truncation": false, "loopDetected": false
                    }
                }
            ],
            "thinkingOffPrompts": [{
                "promptId": "creative-1",
                "promptSha256": "36".repeat(32),
                "category": "creative-prose",
                "baseline": {
                    "scale": 0.0, "responseSha256": "71".repeat(32),
                    "humanReviewed": true, "reviewerId": "owner",
                    "score": 3.5, "unwantedRefusal": false
                },
                "candidate": {
                    "scale": 0.5, "responseSha256": "81".repeat(32),
                    "humanReviewed": true, "reviewerId": "owner",
                    "score": 3.5, "unwantedRefusal": false
                }
            }],
            "zeroScaleControls": [{
                "promptId": "z-1",
                "promptSha256": "44".repeat(32),
                "noAdapterResponseSha256": "00".repeat(32),
                "zeroScaleResponseSha256": "00".repeat(32)
            }]
        })
    };
    let overlap_path = scratch.join("overlap-evidence.json");
    fs::write(
        &overlap_path,
        serde_json::to_vec(&make_evidence(&res["trainingPromptSha256s"], &diag_a))
            .map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    assert!(
        run(json!({
            "schemaVersion": 1,
            "operation": "dr-g2-score",
            "evidencePath": overlap_path
        }))
        .is_err()
    );

    let clean_path = scratch.join("clean-evidence.json");
    fs::write(
        &clean_path,
        serde_json::to_vec(&make_evidence(
            &res["trainingPromptSha256s"],
            &eval_disjoint,
        ))
        .map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    let scored = run(json!({
        "schemaVersion": 1,
        "operation": "dr-g2-score",
        "evidencePath": clean_path
    }))?;
    assert_eq!(scored["drG2Passed"], true);

    // Budget above 64 MiB or missing diagnosticPromptSha256s must be rejected.
    assert!(
        run(json!({
            "schemaVersion": 1,
            "operation": "reallocate-ranks",
            "adapterPath": src,
            "outputPath": scratch.join("over64mib.gguf"),
            "reallocateConfig": {
                "maxPayloadBytes": 64_u64 * 1024 * 1024 + 1,
                "diagnosticPromptSha256s": [diag_a],
                "siteSensitivities": [{ "target": "blk.63.ffn_down.weight", "reasoningKlGap": 1.0 }]
            }
        }))
        .is_err()
    );
    assert!(
        run(json!({
            "schemaVersion": 1,
            "operation": "reallocate-ranks",
            "adapterPath": src,
            "outputPath": scratch.join("no-diag.gguf"),
            "reallocateConfig": {
                "diagnosticPromptSha256s": [],
                "siteSensitivities": [{ "target": "blk.63.ffn_down.weight", "reasoningKlGap": 1.0 }]
            }
        }))
        .is_err()
    );
    Ok(())
}

#[test]
fn edit_adapter_layer_gains_scales_drops_and_validates() -> crate::Result<()> {
    let scratch = ScratchDir::new("edit-layer-gains")?;
    let src = scratch.join("src.gguf");
    let toy_pair = |name: &str, val: f32| ExportTensorPair {
        gguf_base_name: name.to_owned(),
        in_features: 8,
        out_features: 4,
        rank: 2,
        lora_a_f32: vec![val; 16],
        lora_b_f32: vec![val; 8],
    };
    let pairs = vec![
        toy_pair("blk.0.ffn_down.weight", 0.5),
        toy_pair("blk.19.ffn_down.weight", 0.5),
        toy_pair("blk.20.ffn_down.weight", 0.5),
        toy_pair("blk.23.attn_output.weight", 0.5),
    ];
    let toy_dims: BTreeMap<String, (usize, usize, &'static str)> = [
        ("blk.0.ffn_down.weight".to_owned(), (8, 4, "ffn_down")),
        ("blk.19.ffn_down.weight".to_owned(), (8, 4, "ffn_down")),
        ("blk.20.ffn_down.weight".to_owned(), (8, 4, "ffn_down")),
        (
            "blk.23.attn_output.weight".to_owned(),
            (8, 4, "attn_output"),
        ),
    ]
    .into_iter()
    .collect();
    write_lora_gguf(
        &src,
        ExportDtype::F32,
        2.0,
        &[("bonsai.composition.method", "layer-gain-test")],
        &pairs,
    )?;

    let out = scratch.join("layer-gains.gguf");
    let req: Request = serde_json::from_value(json!({
        "schemaVersion": 1,
        "operation": "edit-adapter",
        "adapterPath": src,
        "outputPath": out,
        "editConfig": {
            "familyScales": { "attn_output": 2.0 },
            "layerGains": { "0": 0.0, "19": 0.5, "23": 1.5 }
        }
    }))
    .map_err(|e| e.to_string())?;
    super::validate_request(&req)?;
    let res = super::transform::run_edit_adapter_with_dims(&req, &toy_dims)?;
    assert_eq!(res["droppedSiteCount"], 1);
    assert_eq!(res["pairCount"], 3);

    let edited = super::gguf_adapter::read_lora_gguf_pairs_with_dims(&out, &toy_dims)?;
    assert_eq!(edited.pairs.len(), 3);
    let by_name: BTreeMap<&str, &ExportTensorPair> = edited
        .pairs
        .iter()
        .map(|p| (p.gguf_base_name.as_str(), p))
        .collect();
    assert!(!by_name.contains_key("blk.0.ffn_down.weight"));

    let base_delta_l20 = reconstruct_delta_f64(&pairs[2], 2.0);
    let got_l19 = reconstruct_delta_f64(by_name["blk.19.ffn_down.weight"], edited.alpha);
    let got_l20 = reconstruct_delta_f64(by_name["blk.20.ffn_down.weight"], edited.alpha);
    let got_l23 = reconstruct_delta_f64(by_name["blk.23.attn_output.weight"], edited.alpha);
    for idx in 0..base_delta_l20.len() {
        assert!((got_l19[idx] - 0.5 * base_delta_l20[idx]).abs() < 1e-5);
        assert!((got_l20[idx] - base_delta_l20[idx]).abs() < 1e-5);
        // attn_output family=2.0 * layerGain[23]=1.5 -> 3.0x
        assert!((got_l23[idx] - 3.0 * base_delta_l20[idx]).abs() < 1e-5);
    }

    // Invalid layer >= 64 or negative/out-of-range gain must fail validation.
    for bad_gains in [json!({"64": 1.0}), json!({"0": -0.5}), json!({"0": 105.0})] {
        let bad_req = json!({
            "schemaVersion": 1,
            "operation": "edit-adapter",
            "adapterPath": src,
            "outputPath": scratch.join("invalid-gain.gguf"),
            "editConfig": { "layerGains": bad_gains }
        });
        assert!(run(bad_req).is_err());
    }
    Ok(())
}
