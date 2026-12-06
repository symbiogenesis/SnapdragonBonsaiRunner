//! Offline inspection, deterministic authoring, and magnitude pruning for speech `LoRA` JSON artifacts.
//!
//! Supports both dense `F32` and `u16`-indexed sparse `A` down-projections for TTS and ASR adapters,
//! computing exact Frobenius and spectral norm diagnostics and path-free publication receipts.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::{Read as _, Seek as _, SeekFrom},
    path::{Path, PathBuf},
};

use bonsai_artifacts::speech_lora::{
    ARTIFACT_KIND, MAX_ARTIFACT_BYTES, MAX_RANK, SCHEMA_VERSION as ARTIFACT_SCHEMA_VERSION,
    validate_scale, validate_site_name,
};
pub use bonsai_artifacts::speech_lora::{
    SparseRow, SpeechLoraA, SpeechLoraArtifact, SpeechLoraPatch, SpeechTarget,
};
use bonsai_gguf::{IndexPolicy, IndexValue, MetadataValue, ParsedIndex};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{
    Result,
    identity::{Hasher, hash_reader_checked, is_lower_hex},
};

mod asr_base;

const SCHEMA_VERSION: u32 = 1;
const MAX_GGUF_BYTES: u64 = 32 * 1024 * 1024 * 1024;
const MAX_GGUF_METADATA_BUDGET: usize = 128 * 1024 * 1024;
const MAX_DENOMINATOR: usize = 1024;

#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "kebab-case", deny_unknown_fields)]
enum Request {
    Inspect(Box<InspectRequest>),
    Build(Box<BuildRequest>),
    Prune(Box<PruneRequest>),
    InspectGguf(Box<InspectGgufRequest>),
    DiffExtract(Box<DiffExtractRequest>),
    PrepareAsrBase(Box<asr_base::PrepareRequest>),
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct InspectRequest {
    schema_version: u32,
    #[serde(default)]
    artifact: Option<SpeechLoraArtifact>,
    #[serde(default)]
    artifact_path: Option<PathBuf>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct BuildPatchInput {
    in_dim: usize,
    out_dim: usize,
    rank: usize,
    #[serde(default)]
    alpha_over_rank: Option<f32>,
    #[serde(default)]
    alpha: Option<f32>,
    #[serde(default = "default_scale")]
    scale: f32,
    lora_a: SpeechLoraA,
    lora_b: Vec<f32>,
}

const fn default_scale() -> f32 {
    1.0
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct BuildRequest {
    schema_version: u32,
    target: SpeechTarget,
    name: String,
    patches: BTreeMap<String, BuildPatchInput>,
    #[serde(default)]
    output_path: Option<PathBuf>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct PruneRequest {
    schema_version: u32,
    #[serde(default)]
    artifact: Option<SpeechLoraArtifact>,
    #[serde(default)]
    artifact_path: Option<PathBuf>,
    #[serde(default)]
    keep_numerator: Option<usize>,
    #[serde(default)]
    keep_denominator: Option<usize>,
    #[serde(default)]
    target_sparsity: Option<f64>,
    #[serde(default = "default_true")]
    sparse_a: bool,
    #[serde(default)]
    output_path: Option<PathBuf>,
}

const fn default_true() -> bool {
    true
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct InspectGgufRequest {
    schema_version: u32,
    gguf_path: PathBuf,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct DiffExtractRequest {
    schema_version: u32,
    target: SpeechTarget,
    name: String,
    tuned_gguf_path: PathBuf,
    base_gguf_path: PathBuf,
    #[serde(default)]
    source_binding: Option<SourceBinding>,
    rank: usize,
    #[serde(default)]
    alpha_over_rank: Option<f32>,
    #[serde(default)]
    alpha: Option<f32>,
    #[serde(default = "default_scale")]
    scale: f32,
    #[serde(default)]
    sites: Option<Vec<String>>,
    #[serde(default)]
    keep_numerator: Option<usize>,
    #[serde(default)]
    keep_denominator: Option<usize>,
    #[serde(default)]
    target_sparsity: Option<f64>,
    #[serde(default)]
    sparse_a: bool,
    #[serde(default)]
    output_path: Option<PathBuf>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SourceBinding {
    base_sha256: String,
    tuned_sha256: String,
}

fn asr_semantic_metadata(key: &str) -> bool {
    key == "general.architecture" || key.starts_with("stt.") || key.starts_with("tokenizer.")
}

fn check_asr_recovery_geometry(
    base: &ParsedIndex,
    base_len: u64,
    tuned: &ParsedIndex,
    tuned_len: u64,
) -> Result<()> {
    // Same tensor and runtime-metadata inventory, not just the selected
    // projection. Different token IDs or encoder topology cannot be recovered
    // by a decoder LoRA. Retain arrays instead of comparing skipped lengths.
    if base.version != 3
        || tuned.version != 3
        || base_len >= tuned_len
        || base.tensors.is_empty()
        || base.tensors.len() != tuned.tensors.len()
        || base.tensors.iter().any(|(name, tensor)| {
            tuned.tensors.get(name).is_none_or(|expected| {
                tensor.dimensions != expected.dimensions
                    || tensor.bytes > expected.bytes
                    || (tensor.type_id != expected.type_id
                        && !(is_asr_lora_eligible(name)
                            && tensor.dimensions.len() == 2
                            && tensor.dimensions[0].is_multiple_of(256)
                            && matches!(tensor.type_id, 12 | 14)
                            && expected.type_id == 8))
            })
        })
        || !base.tensors.iter().any(|(name, tensor)| {
            is_asr_lora_eligible(name)
                && matches!(tensor.type_id, 12 | 14)
                && tuned
                    .tensors
                    .get(name)
                    .is_some_and(|expected| expected.type_id == 8 && tensor.bytes < expected.bytes)
        })
        || base
            .metadata
            .iter()
            .filter(|(key, _)| asr_semantic_metadata(key))
            .any(|(key, value)| {
                matches!(value, IndexValue::SkippedArray { .. })
                    || tuned.metadata.get(key) != Some(value)
            })
        || tuned
            .metadata
            .keys()
            .filter(|key| asr_semantic_metadata(key))
            .any(|key| !base.metadata.contains_key(key))
    {
        return Err("ASR recovery requires a smaller Q4_K/Q6_K decoder representation of the same reference tensor geometry and runtime metadata.".into());
    }
    Ok(())
}

/// Compare every tensor not deliberately requantized, rather than assuming
/// unchanged dtype and dimensions imply unchanged weights. The caller holds
/// the source files throughout extraction. Offsets may differ across GGUFs.
fn check_asr_retained_payloads(
    base_file: &mut File,
    base: &ParsedIndex,
    tuned_file: &mut File,
    tuned: &ParsedIndex,
) -> Result<u64> {
    let mut retained = 0_u64;
    let mut left = vec![0_u8; 1024 * 1024];
    let mut right = vec![0_u8; left.len()];
    for (name, tensor) in &base.tensors {
        let expected = tuned.tensors.get(name).ok_or("Missing reference tensor.")?;
        if tensor.type_id != expected.type_id {
            continue;
        }
        if tensor.bytes != expected.bytes {
            return Err("Retained ASR tensor extents differ from the locked reference.".into());
        }
        base_file
            .seek(SeekFrom::Start(tensor.offset))
            .map_err(|error| error.to_string())?;
        tuned_file
            .seek(SeekFrom::Start(expected.offset))
            .map_err(|error| error.to_string())?;
        let mut remaining = tensor.bytes;
        while remaining != 0 {
            let amount =
                usize::try_from(remaining.min(1024 * 1024)).map_err(|error| error.to_string())?;
            base_file
                .read_exact(&mut left[..amount])
                .map_err(|error| error.to_string())?;
            tuned_file
                .read_exact(&mut right[..amount])
                .map_err(|error| error.to_string())?;
            if left[..amount] != right[..amount] {
                return Err("Retained ASR tensor bytes differ from the locked reference.".into());
            }
            remaining -= u64::try_from(amount).map_err(|error| error.to_string())?;
        }
        retained = retained
            .checked_add(tensor.bytes)
            .ok_or("ASR retained byte count overflow.")?;
    }
    Ok(retained)
}

fn check_source_binding(request: &DiffExtractRequest) -> Result<()> {
    match (request.schema_version, &request.source_binding) {
        (1, None) => Ok(()),
        (2, Some(binding))
            if is_lower_hex(&binding.base_sha256, 64)
                && is_lower_hex(&binding.tuned_sha256, 64)
                && binding.base_sha256 != binding.tuned_sha256 =>
        {
            if request.target == SpeechTarget::Asr {
                let lock: Value = serde_json::from_str(include_str!(
                    "../../../src/speech-asr/model.lock.json"
                ))
                .map_err(|error| error.to_string())?;
                if lock["sha256"].as_str() != Some(binding.tuned_sha256.as_str()) {
                    return Err("ASR recovery donor must be the repository's locked Q8_0 reference.".into());
                }
            }
            Ok(())
        }
        _ => Err("Speech diff-extract schema 1 is exploratory; schema 2 requires distinct lowercase source SHA-256 pins.".into()),
    }
}

fn sha256_hex(bytes: &[u8]) -> Result<String> {
    let mut hasher = Hasher::new()?;
    hasher.update(bytes)?;
    hasher.finalize_hex()
}

fn count_as_f64(count: usize) -> Result<f64> {
    u32::try_from(count)
        .map(f64::from)
        .map_err(|_| "Coefficient count exceeds u32 bounds.".into())
}

fn read_artifact_file(path: &Path) -> Result<(SpeechLoraArtifact, Vec<u8>)> {
    if !path.is_absolute() {
        return Err("artifactPath must be expanded and absolute.".into());
    }
    bonsai_artifacts::validate_external_path(path).map_err(|err| err.to_string())?;
    let mut file = crate::bounded_input::open_regular_file(path)?;
    let len = file.metadata().map_err(|err| err.to_string())?.len();
    if len > MAX_ARTIFACT_BYTES {
        return Err(format!(
            "Speech LoRA artifact exceeds {MAX_ARTIFACT_BYTES} bytes."
        ));
    }
    let capacity = usize::try_from(len).map_err(|_| "Artifact length overflowed usize.")?;
    let mut bytes = Vec::with_capacity(capacity);
    file.by_ref()
        .take(MAX_ARTIFACT_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|err| err.to_string())?;
    if u64::try_from(bytes.len()).is_ok_and(|n| n > MAX_ARTIFACT_BYTES) {
        return Err(format!(
            "Speech LoRA artifact exceeds {MAX_ARTIFACT_BYTES} bytes."
        ));
    }
    let val = crate::strict_json::decode(&bytes).map_err(|err| err.to_string())?;
    let artifact: SpeechLoraArtifact =
        serde_json::from_value(val).map_err(|err| err.to_string())?;
    artifact.validate().map_err(|error| error.to_string())?;
    Ok((artifact, bytes))
}

fn resolve_artifact_source(
    inline: Option<SpeechLoraArtifact>,
    path: Option<&PathBuf>,
) -> Result<(SpeechLoraArtifact, Vec<u8>)> {
    match (inline, path) {
        (Some(artifact), None) => {
            artifact.validate().map_err(|error| error.to_string())?;
            let bytes = encode_artifact(&artifact)?;
            Ok((artifact, bytes))
        }
        (None, Some(file_path)) => read_artifact_file(file_path),
        _ => Err("Specify exactly one of 'artifact' or 'artifactPath'.".into()),
    }
}

fn publish_artifact(path: &Path, bytes: &[u8]) -> Result<()> {
    if !path.is_absolute() {
        return Err("outputPath must be expanded and absolute.".into());
    }
    bonsai_artifacts::validate_external_path(path).map_err(|err| err.to_string())?;
    if path.symlink_metadata().is_ok() {
        return Err("Refusing to overwrite an existing speech LoRA output artifact.".into());
    }
    crate::fs_guard::write_new_atomic_bytes(path, bytes).map_err(|err| err.to_string())
}

fn encode_artifact(artifact: &SpeechLoraArtifact) -> Result<Vec<u8>> {
    let bytes = serde_json::to_vec(artifact).map_err(|err| err.to_string())?;
    if !u64::try_from(bytes.len()).is_ok_and(|len| len <= MAX_ARTIFACT_BYTES) {
        return Err(format!(
            "Speech LoRA artifact exceeds {MAX_ARTIFACT_BYTES} bytes."
        ));
    }
    Ok(bytes)
}

fn scaled_f32_frobenius_norm(values: &[f32]) -> Result<f64> {
    let mut max_abs = 0.0_f64;
    for &v in values {
        max_abs = max_abs.max(f64::from(v).abs());
    }
    if max_abs == 0.0 {
        return Ok(0.0);
    }
    let mut sum_sq = 0.0_f64;
    for &v in values {
        let ratio = f64::from(v) / max_abs;
        sum_sq += ratio * ratio;
    }
    let norm = max_abs * sum_sq.sqrt();
    if !norm.is_finite() {
        return Err("Frobenius norm overflowed f64.".into());
    }
    Ok(norm)
}

fn a_frobenius_norm(lora_a: &SpeechLoraA) -> Result<f64> {
    match lora_a {
        SpeechLoraA::Dense { values } => scaled_f32_frobenius_norm(values),
        SpeechLoraA::Sparse { rows } => {
            let mut max_abs = 0.0_f64;
            for row in rows {
                for &v in &row.values {
                    max_abs = max_abs.max(f64::from(v).abs());
                }
            }
            if max_abs == 0.0 {
                return Ok(0.0);
            }
            let mut sum_sq = 0.0_f64;
            for row in rows {
                for &v in &row.values {
                    let ratio = f64::from(v) / max_abs;
                    sum_sq += ratio * ratio;
                }
            }
            let norm = max_abs * sum_sq.sqrt();
            if !norm.is_finite() {
                return Err("Sparse A Frobenius norm overflowed f64.".into());
            }
            Ok(norm)
        }
    }
}

fn sparse_row_dot(left: &SparseRow, right: &SparseRow) -> f64 {
    let mut i = 0_usize;
    let mut j = 0_usize;
    let mut sum = 0.0_f64;
    while i < left.indices.len() && j < right.indices.len() {
        match left.indices[i].cmp(&right.indices[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                sum += f64::from(left.values[i]) * f64::from(right.values[j]);
                i += 1;
                j += 1;
            }
        }
    }
    sum
}

fn effective_norms(patch: &SpeechLoraPatch, a_frob: f64, b_frob: f64) -> Result<(f64, f64)> {
    let eff_scale = (f64::from(patch.scale) * f64::from(patch.alpha_over_rank)).abs();
    if eff_scale == 0.0 || a_frob == 0.0 || b_frob == 0.0 {
        return Ok((0.0, 0.0));
    }
    if patch.rank == 1 {
        let norm = eff_scale * a_frob * b_frob;
        return Ok((norm, norm));
    }

    let r = patch.rank;
    // Normalized Gram matrices scaled by 1/a_frob^2 and 1/b_frob^2 for numerical stability.
    let mut g_a = vec![0.0_f64; r * r];
    match &patch.lora_a {
        SpeechLoraA::Dense { values } => {
            for i in 0..r {
                let row_i = &values[i * patch.in_dim..(i + 1) * patch.in_dim];
                for j in i..r {
                    let row_j = &values[j * patch.in_dim..(j + 1) * patch.in_dim];
                    let mut dot = 0.0_f64;
                    for (&x, &y) in row_i.iter().zip(row_j) {
                        dot += (f64::from(x) / a_frob) * (f64::from(y) / a_frob);
                    }
                    g_a[i * r + j] = dot;
                    g_a[j * r + i] = dot;
                }
            }
        }
        SpeechLoraA::Sparse { rows } => {
            let a_inv_sq = 1.0 / (a_frob * a_frob);
            for i in 0..r {
                for j in i..r {
                    let dot = sparse_row_dot(&rows[i], &rows[j]) * a_inv_sq;
                    g_a[i * r + j] = dot;
                    g_a[j * r + i] = dot;
                }
            }
        }
    }

    let mut g_b = vec![0.0_f64; r * r];
    for row in patch.lora_b.chunks_exact(r) {
        for i in 0..r {
            let bi = f64::from(row[i]) / b_frob;
            for j in i..r {
                let bj = f64::from(row[j]) / b_frob;
                g_b[i * r + j] += bi * bj;
            }
        }
    }
    for i in 0..r {
        for j in (i + 1)..r {
            g_b[j * r + i] = g_b[i * r + j];
        }
    }

    // trace(G_B * G_A) gives squared Frobenius norm of (B * A) / (a_frob * b_frob).
    let mut trace_ba = 0.0_f64;
    for i in 0..r {
        for j in 0..r {
            trace_ba += g_b[i * r + j] * g_a[j * r + i];
        }
    }
    let eff_frob = eff_scale * a_frob * b_frob * trace_ba.max(0.0).sqrt();

    // Spectral norm via eigenvalues of G_A^{1/2} G_B G_A^{1/2}.
    let (evals_a, vecs_a) = crate::dense_linalg::symmetric_eigen_psd_f64(&g_a, r)?;
    let mut sqrt_ga = vec![0.0_f64; r * r];
    for i in 0..r {
        for j in i..r {
            let mut sum = 0.0_f64;
            for (lam, col) in evals_a.iter().zip(&vecs_a) {
                sum += lam.sqrt() * col[i] * col[j];
            }
            sqrt_ga[i * r + j] = sum;
            sqrt_ga[j * r + i] = sum;
        }
    }
    let tmp = crate::dense_linalg::matmul_row_major_f64(&sqrt_ga, r, r, &g_b, r)?;
    let sym = crate::dense_linalg::matmul_row_major_f64(&tmp, r, r, &sqrt_ga, r)?;
    let (evals_sym, _) = crate::dense_linalg::symmetric_eigen_psd_f64(&sym, r)?;
    let max_lambda = evals_sym.into_iter().fold(0.0_f64, f64::max);
    let spectral = eff_scale * a_frob * b_frob * max_lambda.sqrt();
    if !eff_frob.is_finite() || !spectral.is_finite() {
        return Err("Effective LoRA norms overflowed f64.".into());
    }
    Ok((spectral, eff_frob))
}

fn patch_storage_bytes(patch: &SpeechLoraPatch) -> (usize, usize, usize, usize, usize) {
    let total_a = patch.rank * patch.in_dim;
    let (stored_a, nonzero_a, a_bytes) = match &patch.lora_a {
        SpeechLoraA::Dense { values } => (
            values.len(),
            values.iter().filter(|&&v| v != 0.0_f32).count(),
            values.len() * 4,
        ),
        SpeechLoraA::Sparse { rows } => {
            let stored: usize = rows.iter().map(|r| r.indices.len()).sum();
            let nonzero: usize = rows
                .iter()
                .map(|r| r.values.iter().filter(|&&v| v != 0.0_f32).count())
                .sum();
            (stored, nonzero, stored * 6)
        }
    };
    let b_bytes = patch.lora_b.len() * 4;
    let dense_bytes = (total_a + patch.lora_b.len()) * 4;
    (total_a, stored_a, nonzero_a, a_bytes + b_bytes, dense_bytes)
}

fn inspect_artifact_summary(artifact: &SpeechLoraArtifact) -> Result<(Value, Value)> {
    let mut sites = Vec::with_capacity(artifact.patches.len());
    let mut ranks = Vec::new();
    let mut total_a_coeffs = 0_usize;
    let mut total_nonzero_a = 0_usize;
    let mut total_actual_bytes = 0_usize;
    let mut total_dense_bytes = 0_usize;
    let mut max_spectral_norm = 0.0_f64;
    let mut sum_eff_frob_sq = 0.0_f64;

    for (site, patch) in &artifact.patches {
        if !ranks.contains(&patch.rank) {
            ranks.push(patch.rank);
        }
        let a_frob = a_frobenius_norm(&patch.lora_a)?;
        let b_frob = scaled_f32_frobenius_norm(&patch.lora_b)?;
        let (spectral_norm, eff_frob) = effective_norms(patch, a_frob, b_frob)?;
        let (total_a, stored_a, nonzero_a, actual_bytes, dense_bytes) = patch_storage_bytes(patch);
        let sparsity = 1.0 - (count_as_f64(nonzero_a)? / count_as_f64(total_a)?);
        let savings = i64::try_from(dense_bytes).unwrap_or(i64::MAX)
            - i64::try_from(actual_bytes).unwrap_or(i64::MAX);
        let a_format = match &patch.lora_a {
            SpeechLoraA::Dense { .. } => "dense",
            SpeechLoraA::Sparse { .. } => "sparse",
        };

        total_a_coeffs += total_a;
        total_nonzero_a += nonzero_a;
        total_actual_bytes += actual_bytes;
        total_dense_bytes += dense_bytes;
        max_spectral_norm = max_spectral_norm.max(spectral_norm);
        sum_eff_frob_sq += eff_frob * eff_frob;

        sites.push(json!({
            "site": site,
            "inDim": patch.in_dim,
            "outDim": patch.out_dim,
            "rank": patch.rank,
            "alphaOverRank": patch.alpha_over_rank,
            "scale": patch.scale,
            "aFormat": a_format,
            "totalACoefficients": total_a,
            "storedACoefficients": stored_a,
            "nonzeroACoefficients": nonzero_a,
            "aSparsity": sparsity,
            "aFrobeniusNorm": a_frob,
            "bFrobeniusNorm": b_frob,
            "effectiveSpectralNorm": spectral_norm,
            "effectiveFrobeniusNorm": eff_frob,
            "denseStorageBytes": dense_bytes,
            "actualStorageBytes": actual_bytes,
            "storageSavingsBytes": savings,
            "finite": true,
        }));
    }

    ranks.sort_unstable();
    let overall_sparsity = 1.0 - (count_as_f64(total_nonzero_a)? / count_as_f64(total_a_coeffs)?);
    let total_savings = i64::try_from(total_dense_bytes).unwrap_or(i64::MAX)
        - i64::try_from(total_actual_bytes).unwrap_or(i64::MAX);
    let summary = json!({
        "siteCount": artifact.patches.len(),
        "ranks": ranks,
        "totalACoefficients": total_a_coeffs,
        "totalNonzeroACoefficients": total_nonzero_a,
        "overallASparsity": overall_sparsity,
        "denseStorageBytes": total_dense_bytes,
        "actualStorageBytes": total_actual_bytes,
        "storageSavingsBytes": total_savings,
        "maxEffectiveSpectralNorm": max_spectral_norm,
        "totalEffectiveFrobeniusNorm": sum_eff_frob_sq.sqrt(),
        "allFinite": true,
    });
    Ok((summary, Value::Array(sites)))
}

fn run_inspect(request: InspectRequest) -> Result<Value> {
    if request.schema_version != SCHEMA_VERSION {
        return Err("speech-lora inspect requires schemaVersion 1.".into());
    }
    let (artifact, bytes) =
        resolve_artifact_source(request.artifact, request.artifact_path.as_ref())?;
    let sha256 = sha256_hex(&bytes)?;
    let (summary, sites) = inspect_artifact_summary(&artifact)?;
    Ok(json!({
        "schemaVersion": SCHEMA_VERSION,
        "kind": "bonsai-speech-lora-inspect",
        "target": artifact.target,
        "name": artifact.name,
        "artifactSha256": sha256,
        "artifactBytes": bytes.len(),
        "summary": summary,
        "sites": sites,
        "pathFree": true,
    }))
}

fn run_build(request: BuildRequest) -> Result<Value> {
    if request.schema_version != SCHEMA_VERSION {
        return Err("speech-lora build requires schemaVersion 1.".into());
    }
    let mut patches = BTreeMap::new();
    for (site, input) in request.patches {
        if !eligible_site(request.target, &site) {
            return Err(format!(
                "Site '{site}' is unsupported by the requested speech runtime."
            ));
        }
        let rank_f32 = u16::try_from(input.rank)
            .map(f32::from)
            .map_err(|_| "Rank exceeds u16 bounds for alphaOverRank conversion.")?;
        let alpha_over_rank = match (input.alpha_over_rank, input.alpha) {
            (Some(aor), None) => aor,
            (None, Some(alpha)) => alpha / rank_f32,
            (Some(_), Some(_)) => {
                return Err(format!(
                    "Site '{site}' cannot specify both alphaOverRank and alpha."
                ));
            }
            (None, None) => 1.0,
        };
        patches.insert(
            site,
            SpeechLoraPatch {
                in_dim: input.in_dim,
                out_dim: input.out_dim,
                rank: input.rank,
                alpha_over_rank,
                scale: input.scale,
                lora_a: input.lora_a,
                lora_b: input.lora_b,
            },
        );
    }

    let artifact = SpeechLoraArtifact {
        schema_version: ARTIFACT_SCHEMA_VERSION,
        kind: ARTIFACT_KIND.into(),
        target: request.target,
        name: request.name,
        patches,
    };
    artifact.validate().map_err(|error| error.to_string())?;
    let bytes = encode_artifact(&artifact)?;
    let sha256 = sha256_hex(&bytes)?;
    let (summary, _sites) = inspect_artifact_summary(&artifact)?;

    let published = if let Some(output) = &request.output_path {
        publish_artifact(output, &bytes)?;
        true
    } else {
        false
    };

    let mut receipt = json!({
        "schemaVersion": SCHEMA_VERSION,
        "kind": "bonsai-speech-lora-build",
        "target": artifact.target,
        "name": artifact.name,
        "published": published,
        "artifactSha256": sha256,
        "artifactBytes": bytes.len(),
        "summary": summary,
        "pathFree": true,
    });
    if !published && let Some(obj) = receipt.as_object_mut() {
        obj.insert(
            "artifact".into(),
            serde_json::to_value(&artifact).map_err(|err| err.to_string())?,
        );
    }
    Ok(receipt)
}

#[expect(
    clippy::as_conversions,
    reason = "Checked positive keep count from bounded floor/round on finite f64 fraction."
)]
fn f64_to_usize_checked(value: f64) -> Result<usize> {
    if !value.is_finite() || value < 0.0 {
        return Err("Keep count must be finite and non-negative.".into());
    }
    let rounded = value.round();
    if rounded > f64::from(u32::MAX) {
        return Err("Keep count exceeds u32 bounds.".into());
    }
    Ok(rounded as usize)
}

enum KeepRule {
    Fraction {
        numerator: usize,
        denominator: usize,
    },
    TargetSparsity(f64),
}

fn parse_keep_rule(request: &PruneRequest) -> Result<KeepRule> {
    match (
        request.keep_numerator,
        request.keep_denominator,
        request.target_sparsity,
    ) {
        (Some(num), Some(den), None) => {
            if num == 0 || num > den || den > MAX_DENOMINATOR {
                return Err(format!(
                    "keepNumerator/keepDenominator must satisfy 1 <= num <= den <= {MAX_DENOMINATOR}."
                ));
            }
            Ok(KeepRule::Fraction {
                numerator: num,
                denominator: den,
            })
        }
        (None, None, Some(sparsity)) => {
            if !sparsity.is_finite() || !(0.0..1.0).contains(&sparsity) {
                return Err("targetSparsity must be finite and in [0.0, 1.0).".into());
            }
            Ok(KeepRule::TargetSparsity(sparsity))
        }
        _ => Err(
            "Specify either (keepNumerator, keepDenominator) or targetSparsity, not both.".into(),
        ),
    }
}

fn dense_a_rows(patch: &SpeechLoraPatch) -> Vec<Vec<f32>> {
    match &patch.lora_a {
        SpeechLoraA::Dense { values } => values
            .chunks_exact(patch.in_dim)
            .map(<[f32]>::to_vec)
            .collect(),
        SpeechLoraA::Sparse { rows } => rows
            .iter()
            .map(|row| {
                let mut dense = vec![0.0_f32; patch.in_dim];
                for (&idx, &val) in row.indices.iter().zip(&row.values) {
                    dense[usize::from(idx)] = val;
                }
                dense
            })
            .collect(),
    }
}

fn keep_count_for(total: usize, rule: &KeepRule) -> Result<usize> {
    match rule {
        KeepRule::Fraction {
            numerator,
            denominator,
        } => {
            let scaled = total
                .checked_mul(*numerator)
                .ok_or("Coefficient count overflowed during keep-count calculation.")?;
            Ok((scaled / *denominator).max(usize::from(total > 0)))
        }
        KeepRule::TargetSparsity(sparsity) => {
            let total_f = count_as_f64(total)?;
            let keep_f = total_f * (1.0 - *sparsity);
            let keep = f64_to_usize_checked(keep_f)?;
            Ok(keep.clamp(usize::from(total > 0), total))
        }
    }
}

fn prune_patch(
    site: &str,
    patch: &SpeechLoraPatch,
    rule: &KeepRule,
    sparse_a: bool,
) -> Result<(SpeechLoraPatch, Value)> {
    if sparse_a && patch.in_dim > usize::from(u16::MAX) + 1 {
        return Err(format!(
            "Site '{site}' inDim {} exceeds u16 sparse index capacity (65536).",
            patch.in_dim
        ));
    }

    let rows = dense_a_rows(patch);
    let total = patch.rank * patch.in_dim;
    let keep = keep_count_for(total, rule)?;

    let mut ranked: Vec<(f32, usize, usize, f32)> = Vec::new();
    let mut original_nonzero = 0_usize;
    let mut original_energy = 0.0_f64;
    for (r, row) in rows.iter().enumerate() {
        for (c, &val) in row.iter().enumerate() {
            if val != 0.0_f32 {
                original_nonzero += 1;
                let v = f64::from(val);
                original_energy += v * v;
                ranked.push((val.abs(), r, c, val));
            }
        }
    }
    // Descending magnitude, tie-broken deterministically by ascending (row, col).
    ranked.sort_by(|left, right| {
        right
            .0
            .total_cmp(&left.0)
            .then_with(|| left.1.cmp(&right.1))
            .then_with(|| left.2.cmp(&right.2))
    });

    let mut kept_rows = vec![vec![0.0_f32; patch.in_dim]; patch.rank];
    let mut retained_nonzero = 0_usize;
    let mut retained_energy = 0.0_f64;
    for &(_, r, c, val) in ranked.iter().take(keep) {
        kept_rows[r][c] = val;
        retained_nonzero += 1;
        let v = f64::from(val);
        retained_energy += v * v;
    }

    let removed_energy = (original_energy - retained_energy).max(0.0);
    let retained_fraction = if original_energy == 0.0 {
        1.0
    } else {
        (retained_energy / original_energy).clamp(0.0, 1.0)
    };
    let rel_l2_error = if original_energy == 0.0 {
        0.0
    } else {
        (removed_energy / original_energy).sqrt()
    };

    let pruned_a = if sparse_a {
        let mut sparse_rows = Vec::with_capacity(patch.rank);
        for row in &kept_rows {
            let mut indices = Vec::new();
            let mut values = Vec::new();
            for (c, &val) in row.iter().enumerate() {
                if val != 0.0_f32 {
                    let idx = u16::try_from(c).map_err(|_| "Sparse index overflowed u16.")?;
                    indices.push(idx);
                    values.push(val);
                }
            }
            sparse_rows.push(SparseRow { indices, values });
        }
        SpeechLoraA::Sparse { rows: sparse_rows }
    } else {
        let flat: Vec<f32> = kept_rows.into_iter().flatten().collect();
        SpeechLoraA::Dense { values: flat }
    };

    let pruned_patch = SpeechLoraPatch {
        in_dim: patch.in_dim,
        out_dim: patch.out_dim,
        rank: patch.rank,
        alpha_over_rank: patch.alpha_over_rank,
        scale: patch.scale,
        lora_a: pruned_a,
        lora_b: patch.lora_b.clone(),
    };
    pruned_patch
        .validate(site)
        .map_err(|error| error.to_string())?;
    let (_, _, _, actual_bytes, dense_bytes) = patch_storage_bytes(&pruned_patch);
    let savings = i64::try_from(dense_bytes).unwrap_or(i64::MAX)
        - i64::try_from(actual_bytes).unwrap_or(i64::MAX);

    let diag = json!({
        "site": site,
        "totalACoefficients": total,
        "originalNonzero": original_nonzero,
        "retainedNonzero": retained_nonzero,
        "retainedSquaredL2Fraction": retained_fraction,
        "relativeAFactorL2Error": rel_l2_error,
        "denseStorageBytes": dense_bytes,
        "prunedStorageBytes": actual_bytes,
        "storageSavingsBytes": savings,
    });
    Ok((pruned_patch, diag))
}

fn run_prune(request: PruneRequest) -> Result<Value> {
    if request.schema_version != SCHEMA_VERSION {
        return Err("speech-lora prune requires schemaVersion 1.".into());
    }
    let rule = parse_keep_rule(&request)?;
    let (source_artifact, source_bytes) =
        resolve_artifact_source(request.artifact, request.artifact_path.as_ref())?;
    let source_sha256 = sha256_hex(&source_bytes)?;

    let mut pruned_patches = BTreeMap::new();
    let mut site_diags = Vec::with_capacity(source_artifact.patches.len());
    let mut total_original_nonzero = 0_usize;
    let mut total_retained_nonzero = 0_usize;
    let mut total_original_energy = 0.0_f64;
    let mut total_retained_energy = 0.0_f64;
    let mut total_dense_bytes = 0_usize;
    let mut total_pruned_bytes = 0_usize;

    for (site, patch) in &source_artifact.patches {
        // Track exact energies via patch rows for aggregate energy ratio.
        for row in dense_a_rows(patch) {
            for val in row {
                let v = f64::from(val);
                total_original_energy += v * v;
            }
        }
        let (pruned, diag) = prune_patch(site, patch, &rule, request.sparse_a)?;
        for row in dense_a_rows(&pruned) {
            for val in row {
                let v = f64::from(val);
                total_retained_energy += v * v;
            }
        }
        let (_, _, orig_nz, _, dense_b) = patch_storage_bytes(patch);
        let (_, _, ret_nz, pruned_b, _) = patch_storage_bytes(&pruned);
        total_original_nonzero += orig_nz;
        total_retained_nonzero += ret_nz;
        total_dense_bytes += dense_b;
        total_pruned_bytes += pruned_b;
        pruned_patches.insert(site.clone(), pruned);
        site_diags.push(diag);
    }

    let candidate_artifact = SpeechLoraArtifact {
        schema_version: ARTIFACT_SCHEMA_VERSION,
        kind: ARTIFACT_KIND.into(),
        target: source_artifact.target,
        name: source_artifact.name.clone(),
        patches: pruned_patches,
    };
    candidate_artifact
        .validate()
        .map_err(|error| error.to_string())?;
    let candidate_bytes = encode_artifact(&candidate_artifact)?;
    let candidate_sha256 = sha256_hex(&candidate_bytes)?;
    let _ = is_lower_hex(&candidate_sha256, 64);

    let published = if let Some(output) = &request.output_path {
        publish_artifact(output, &candidate_bytes)?;
        true
    } else {
        false
    };

    let agg_retained_fraction = if total_original_energy == 0.0 {
        1.0
    } else {
        (total_retained_energy / total_original_energy).clamp(0.0, 1.0)
    };
    let agg_rel_err = if total_original_energy == 0.0 {
        0.0
    } else {
        ((total_original_energy - total_retained_energy).max(0.0) / total_original_energy).sqrt()
    };
    let total_savings = i64::try_from(total_dense_bytes).unwrap_or(i64::MAX)
        - i64::try_from(total_pruned_bytes).unwrap_or(i64::MAX);

    let mut receipt = json!({
        "schemaVersion": SCHEMA_VERSION,
        "kind": "bonsai-speech-lora-prune",
        "target": candidate_artifact.target,
        "name": candidate_artifact.name,
        "sourceSha256": source_sha256,
        "sourceBytes": source_bytes.len(),
        "candidateSha256": candidate_sha256,
        "candidateBytes": candidate_bytes.len(),
        "published": published,
        "sparseA": request.sparse_a,
        "summary": {
            "siteCount": candidate_artifact.patches.len(),
            "originalNonzero": total_original_nonzero,
            "retainedNonzero": total_retained_nonzero,
            "retainedSquaredL2Fraction": agg_retained_fraction,
            "relativeAggregateAFactorL2Error": agg_rel_err,
            "denseStorageBytes": total_dense_bytes,
            "prunedStorageBytes": total_pruned_bytes,
            "storageSavingsBytes": total_savings,
        },
        "sites": site_diags,
        "pathFree": true,
    });
    if !published && let Some(obj) = receipt.as_object_mut() {
        obj.insert(
            "artifact".into(),
            serde_json::to_value(&candidate_artifact).map_err(|err| err.to_string())?,
        );
    }
    Ok(receipt)
}

/// Inspects, builds, magnitude-prunes, or extracts validated TTS or ASR speech `LoRA` JSON artifacts,
/// and inspects stock GGUF tensor inventories.
///
/// # Errors
/// Rejects malformed requests, invalid factor dimensions/rank, nonfinite coefficients,
/// unsorted/out-of-bounds sparse indices, unsupported GGUF tensor formats, and unsafe or colliding output paths.
pub fn run(request: Value) -> Result<Value> {
    let parsed: Request = serde_json::from_value(request).map_err(|err| err.to_string())?;
    match parsed {
        Request::PrepareAsrBase(req) => asr_base::prepare(&req),
        Request::Inspect(req) => run_inspect(*req),
        Request::Build(req) => run_build(*req),
        Request::Prune(req) => run_prune(*req),
        Request::InspectGguf(req) => run_inspect_gguf(*req),
        Request::DiffExtract(req) => run_diff_extract(*req),
    }
}

const fn ggml_type_name(type_id: u32) -> &'static str {
    match type_id {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        24 => "I8",
        25 => "I16",
        26 => "I32",
        27 => "I64",
        28 => "F64",
        29 => "IQ1_M",
        30 => "BF16",
        _ => "UNKNOWN",
    }
}

fn is_talker_lora_eligible(name: &str) -> bool {
    if matches!(
        name,
        "talker.text_proj.fc1.weight" | "talker.text_proj.fc2.weight" | "talker.codec_head.weight"
    ) {
        return true;
    }
    let Some(rest) = name.strip_prefix("talker.blk.") else {
        return false;
    };
    let Some((layer_str, suffix)) = rest.split_once('.') else {
        return false;
    };
    if !canonical_layer_index(layer_str) {
        return false;
    }
    matches!(
        suffix,
        "attn_q.weight"
            | "attn_k.weight"
            | "attn_v.weight"
            | "attn_output.weight"
            | "ffn_gate.weight"
            | "ffn_up.weight"
            | "ffn_down.weight"
    )
}

fn is_asr_lora_eligible(name: &str) -> bool {
    if name == "dec.token_embd.weight" {
        return true;
    }
    let Some(rest) = name.strip_prefix("dec.blocks.") else {
        return false;
    };
    let Some((layer_str, suffix)) = rest.split_once('.') else {
        return false;
    };
    if !canonical_layer_index(layer_str) {
        return false;
    }
    matches!(
        suffix,
        "attn.q.weight"
            | "attn.k.weight"
            | "attn.v.weight"
            | "attn.o.weight"
            | "ffn.gate.weight"
            | "ffn.up.weight"
            | "ffn.down.weight"
    )
}

fn canonical_layer_index(layer: &str) -> bool {
    !layer.is_empty()
        && (layer == "0" || !layer.starts_with('0'))
        && layer.bytes().all(|byte| byte.is_ascii_digit())
        && layer.parse::<usize>().is_ok()
}

fn eligible_site(target: SpeechTarget, site: &str) -> bool {
    match target {
        SpeechTarget::Tts => is_talker_lora_eligible(site),
        SpeechTarget::Asr => is_asr_lora_eligible(site),
    }
}

const fn stock_gguf_policy() -> IndexPolicy<'static> {
    IndexPolicy {
        allow_v2: true,
        allow_zero_tensors: true,
        allow_zero_metadata: true,
        max_file_bytes: MAX_GGUF_BYTES,
        max_tensors: 131_072,
        max_metadata: 131_072,
        metadata_budget: MAX_GGUF_METADATA_BUDGET,
        max_key_bytes: 65_536,
        max_string_bytes: 16 * 1024 * 1024,
        max_array_string_bytes: 16 * 1024 * 1024,
        max_retained_string_array_bytes: Some(64 * 1024 * 1024),
        max_array_items: 1_000_000,
        max_alignment: 1_048_576,
        allow_positive_i32_alignment: true,
        reject_nonfinite_floats: false,
        reject_interior_nul_keys: true,
        reject_interior_nul_strings: false,
        kv_overhead_bytes: 0,
        string_overhead_bytes: 0,
        tensor_overhead_bytes: 0,
        charge_string_array_slots: false,
        charge_skipped_scalar_arrays: false,
        prism_dialect: false,
        allowed_tensor_types: None,
        retain_string_array: |_| false,
        retain_scalar_array: |_, _| false,
    }
}

fn open_gguf_and_index(
    path: &Path,
    label: &str,
    retain_asr_metadata: bool,
) -> Result<(File, u64, ParsedIndex)> {
    if !path.is_absolute() {
        return Err(format!("{label} must be expanded and absolute."));
    }
    bonsai_artifacts::validate_external_path(path).map_err(|err| err.to_string())?;
    let mut file = crate::bounded_input::open_sequential_file(path)?;
    let len = file.metadata().map_err(|err| err.to_string())?.len();
    if len > MAX_GGUF_BYTES {
        return Err(format!("{label} exceeds {MAX_GGUF_BYTES} bytes."));
    }
    let mut policy = stock_gguf_policy();
    if retain_asr_metadata {
        policy.retain_string_array = asr_semantic_metadata;
        policy.retain_scalar_array = |key, _| asr_semantic_metadata(key);
    }
    let index = bonsai_gguf::read_index(&mut file, len, &policy).map_err(|err| err.to_string())?;
    Ok((file, len, index))
}

fn metadata_architecture(index: &ParsedIndex) -> Option<String> {
    match index.metadata.get("general.architecture") {
        Some(IndexValue::Metadata(MetadataValue::String(arch))) => Some(arch.clone()),
        _ => None,
    }
}

fn run_inspect_gguf(request: InspectGgufRequest) -> Result<Value> {
    if request.schema_version != SCHEMA_VERSION {
        return Err("speech-lora inspect-gguf requires schemaVersion 1.".into());
    }
    let (mut file, len, index) = open_gguf_and_index(&request.gguf_path, "ggufPath", false)?;
    file.seek(SeekFrom::Start(0))
        .map_err(|err| err.to_string())?;
    let (_, sha256) = hash_reader_checked(&mut file, Some(len), None, &mut || Ok(()))?;

    let mut talker_eligible = 0_usize;
    let mut asr_eligible = 0_usize;
    let mut tensors = Vec::with_capacity(index.tensors.len());
    for (name, tensor) in &index.tensors {
        let is_talker = is_talker_lora_eligible(name);
        let is_asr = is_asr_lora_eligible(name);
        if is_talker {
            talker_eligible += 1;
        }
        if is_asr {
            asr_eligible += 1;
        }
        tensors.push(json!({
            "name": name,
            "dimensions": tensor.dimensions,
            "ggmlType": tensor.type_id,
            "ggmlTypeName": ggml_type_name(tensor.type_id),
            "byteLength": tensor.bytes,
            "talkerLoraEligible": is_talker,
            "asrLoraEligible": is_asr,
        }));
    }

    Ok(json!({
        "schemaVersion": SCHEMA_VERSION,
        "kind": "bonsai-speech-lora-inspect-gguf",
        "ggufSha256": sha256,
        "ggufBytes": len,
        "architecture": metadata_architecture(&index),
        "tensorCount": tensors.len(),
        "talkerLoraEligibleCount": talker_eligible,
        "asrLoraEligibleCount": asr_eligible,
        "loraEligibleSiteCount": talker_eligible + asr_eligible,
        "tensors": tensors,
        "pathFree": true,
    }))
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127_u32 - 14_u32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    }
    if exp == 31 {
        let nan_payload = if mant == 0 {
            0
        } else {
            (mant << 13) | 0x0040_0000
        };
        return f32::from_bits(sign | 0x7F80_0000 | nan_payload);
    }
    let e32 = exp + (127 - 15);
    f32::from_bits(sign | (e32 << 23) | (mant << 13))
}

fn row_byte_len(type_id: u32, in_dim: usize) -> Result<usize> {
    let (width, bytes) = match type_id {
        0 => (1, 4),
        1 => (1, 2),
        8 => (32, 34),
        12 => (256, 144),
        14 => (256, 210),
        _ => return Err(format!("Unsupported speech tensor ggmlType {type_id}.")),
    };
    if !in_dim.is_multiple_of(width) {
        return Err(format!(
            "{} row dimension {in_dim} is not a multiple of {width}.",
            ggml_type_name(type_id)
        ));
    }
    (in_dim / width)
        .checked_mul(bytes)
        .ok_or_else(|| "Speech tensor row byte length overflowed.".into())
}

fn dequantize_row_into(
    type_id: u32,
    row_bytes: &[u8],
    in_dim: usize,
    dst: &mut [f32],
    site: &str,
) -> Result<()> {
    if dst.len() != in_dim || row_bytes.len() != row_byte_len(type_id, in_dim)? {
        return Err("Speech tensor row length mismatch.".into());
    }
    match type_id {
        0 => {
            for (slot, chunk) in dst.iter_mut().zip(row_bytes.chunks_exact(4)) {
                let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if !val.is_finite() {
                    return Err(format!(
                        "Site '{site}' F32 weight contains nonfinite value."
                    ));
                }
                *slot = val;
            }
        }
        1 => {
            for (slot, chunk) in dst.iter_mut().zip(row_bytes.chunks_exact(2)) {
                let val = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                if !val.is_finite() {
                    return Err(format!(
                        "Site '{site}' F16 weight contains nonfinite value."
                    ));
                }
                *slot = val;
            }
        }
        8 => {
            for (blk_idx, block) in row_bytes.chunks_exact(34).enumerate() {
                let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                if !scale.is_finite() {
                    return Err(format!(
                        "Site '{site}' Q8_0 block {blk_idx} scale is nonfinite."
                    ));
                }
                let out_blk = &mut dst[blk_idx * 32..(blk_idx + 1) * 32];
                for (slot, &raw_q) in out_blk.iter_mut().zip(&block[2..34]) {
                    let q = i8::from_le_bytes([raw_q]);
                    let val = scale * f32::from(q);
                    if !val.is_finite() {
                        return Err(format!("Site '{site}' Q8_0 weight overflowed f32."));
                    }
                    *slot = val;
                }
            }
        }
        12 => {
            for (block, output) in row_bytes
                .as_chunks::<144>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<256>().0)
            {
                bonsai_artifacts::speech_quant::decode_q4_k_block(block, output);
            }
        }
        14 => {
            for (block, output) in row_bytes
                .as_chunks::<210>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<256>().0)
            {
                bonsai_artifacts::speech_quant::decode_q6_k_block(block, output);
            }
        }
        _ => return Err(format!("Unsupported speech tensor ggmlType {type_id}.")),
    }
    if matches!(type_id, 12 | 14) && dst.iter().any(|value| !value.is_finite()) {
        return Err(format!("Site '{site}' contains nonfinite K-quant weights."));
    }
    Ok(())
}

struct GgufTensorRef<'a> {
    dimensions: &'a [u64],
    type_id: u32,
    offset: u64,
    bytes: u64,
}

fn read_tensor_delta(
    site: &str,
    tuned_file: &mut File,
    tuned_info: GgufTensorRef<'_>,
    base_file: &mut File,
    base_info: GgufTensorRef<'_>,
) -> Result<(usize, usize, Vec<f32>)> {
    if tuned_info.dimensions.len() != 2 || base_info.dimensions.len() != 2 {
        return Err(format!(
            "Site '{site}' must be a 2D matrix tensor in both GGUFs."
        ));
    }
    if tuned_info.dimensions != base_info.dimensions {
        return Err(format!(
            "Site '{site}' dimensions differ between tuned and base GGUFs."
        ));
    }
    let in_dim = usize::try_from(tuned_info.dimensions[0])
        .map_err(|_| format!("Site '{site}' inDim exceeds usize bounds."))?;
    let out_dim = usize::try_from(tuned_info.dimensions[1])
        .map_err(|_| format!("Site '{site}' outDim exceeds usize bounds."))?;
    if in_dim == 0 || out_dim == 0 {
        return Err(format!("Site '{site}' dimensions must be positive."));
    }

    let tuned_row_bytes = row_byte_len(tuned_info.type_id, in_dim)?;
    let base_row_bytes = row_byte_len(base_info.type_id, in_dim)?;
    let expected_tuned_bytes = u64::try_from(tuned_row_bytes)
        .ok()
        .and_then(|rb| rb.checked_mul(u64::try_from(out_dim).ok()?))
        .ok_or("Tuned tensor byte size overflowed.")?;
    let expected_base_bytes = u64::try_from(base_row_bytes)
        .ok()
        .and_then(|rb| rb.checked_mul(u64::try_from(out_dim).ok()?))
        .ok_or("Base tensor byte size overflowed.")?;
    if tuned_info.bytes != expected_tuned_bytes || base_info.bytes != expected_base_bytes {
        return Err(format!(
            "Site '{site}' declared byte length does not match shape/type layout."
        ));
    }

    let total_elems = out_dim
        .checked_mul(in_dim)
        .ok_or("Matrix element count overflowed.")?;
    let mut delta = Vec::new();
    delta
        .try_reserve_exact(total_elems)
        .map_err(|err| format!("Cannot allocate delta matrix for '{site}': {err}"))?;
    delta.resize(total_elems, 0.0_f32);

    let mut tuned_raw = vec![0_u8; tuned_row_bytes];
    let mut base_raw = vec![0_u8; base_row_bytes];
    let mut tuned_row = vec![0.0_f32; in_dim];
    let mut base_row = vec![0.0_f32; in_dim];

    tuned_file
        .seek(SeekFrom::Start(tuned_info.offset))
        .map_err(|err| err.to_string())?;
    base_file
        .seek(SeekFrom::Start(base_info.offset))
        .map_err(|err| err.to_string())?;

    for r in 0..out_dim {
        tuned_file
            .read_exact(&mut tuned_raw)
            .map_err(|err| err.to_string())?;
        base_file
            .read_exact(&mut base_raw)
            .map_err(|err| err.to_string())?;
        dequantize_row_into(tuned_info.type_id, &tuned_raw, in_dim, &mut tuned_row, site)?;
        dequantize_row_into(base_info.type_id, &base_raw, in_dim, &mut base_row, site)?;
        let dst = &mut delta[r * in_dim..(r + 1) * in_dim];
        for ((slot, &t), &b) in dst.iter_mut().zip(&tuned_row).zip(&base_row) {
            let diff = t - b;
            if !diff.is_finite() {
                return Err(format!("Site '{site}' delta weight overflowed f32."));
            }
            *slot = diff;
        }
    }
    Ok((in_dim, out_dim, delta))
}

#[expect(
    clippy::as_conversions,
    reason = "Checked finite f64 SVD factor narrows cleanly to finite f32."
)]
fn f64_to_f32_checked(value: f64, label: &str) -> Result<f32> {
    if !value.is_finite() {
        return Err(format!("{label} is nonfinite."));
    }
    let narrowed = value as f32;
    if !narrowed.is_finite() {
        return Err(format!("{label} overflowed f32."));
    }
    Ok(narrowed)
}

fn normalize_vec_f64(values: &[f64]) -> Option<Vec<f64>> {
    let mut max_abs = 0.0_f64;
    for &v in values {
        max_abs = max_abs.max(v.abs());
    }
    if max_abs == 0.0 || !max_abs.is_finite() {
        return None;
    }
    let mut sum_sq = 0.0_f64;
    for &v in values {
        let s = v / max_abs;
        sum_sq += s * s;
    }
    let norm = max_abs * sum_sq.sqrt();
    if norm == 0.0 || !norm.is_finite() {
        return None;
    }
    let inv = 1.0 / norm;
    Some(values.iter().map(|&v| v * inv).collect())
}

fn site_seed(site: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &b in site.as_bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash ^ 0x9e37_79b9_7f4a_7c15
}

fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn extract_rank_r_factors(
    site: &str,
    delta: &[f32],
    out_dim: usize,
    in_dim: usize,
    rank: usize,
    alpha_over_rank: f32,
    scale: f32,
    sparse_a: bool,
) -> Result<(SpeechLoraPatch, f64, f64)> {
    let m = out_dim;
    let n = in_dim;
    let total_energy: f64 = delta.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    if !total_energy.is_finite() {
        return Err(format!("Site '{site}' delta energy overflowed f64."));
    }
    let delta_frob = total_energy.sqrt();
    let k_target = rank.min(m).min(n);

    let mut lora_a_dense = vec![0.0_f32; rank * in_dim];
    let mut lora_b = vec![0.0_f32; out_dim * rank];
    let mut explained_energy = 0.0_f64;

    if total_energy > 0.0 && k_target > 0 {
        let mut triplets: Vec<(f64, Vec<f64>, Vec<f64>)> = Vec::with_capacity(k_target);

        if m.min(n) <= 256 {
            if m <= n {
                let mut gram = vec![0.0_f64; m * m];
                for i in 0..m {
                    let row_i = &delta[i * n..(i + 1) * n];
                    for j in i..m {
                        let row_j = &delta[j * n..(j + 1) * n];
                        let dot: f64 = row_i
                            .iter()
                            .zip(row_j)
                            .map(|(&a, &b)| f64::from(a) * f64::from(b))
                            .sum();
                        gram[i * m + j] = dot;
                        gram[j * m + i] = dot;
                    }
                }
                let (evals, u_vecs) = crate::dense_linalg::symmetric_eigen_psd_f64(&gram, m)?;
                for (lambda, u_vec) in evals.into_iter().zip(u_vecs).take(k_target) {
                    let sigma = lambda.sqrt();
                    if sigma <= 0.0 {
                        continue;
                    }
                    let mut v_raw = vec![0.0_f64; n];
                    for r in 0..m {
                        let ur = u_vec[r];
                        if ur == 0.0 {
                            continue;
                        }
                        let row = &delta[r * n..(r + 1) * n];
                        for (dst, &dv) in v_raw.iter_mut().zip(row) {
                            *dst += f64::from(dv) * ur;
                        }
                    }
                    if let (Some(u_norm), Some(v_norm)) =
                        (normalize_vec_f64(&u_vec), normalize_vec_f64(&v_raw))
                    {
                        triplets.push((sigma, u_norm, v_norm));
                    }
                }
            } else {
                let mut gram = vec![0.0_f64; n * n];
                for r in 0..m {
                    let row = &delta[r * n..(r + 1) * n];
                    for i in 0..n {
                        let a = f64::from(row[i]);
                        if a == 0.0 {
                            continue;
                        }
                        for j in i..n {
                            gram[i * n + j] += a * f64::from(row[j]);
                        }
                    }
                }
                for i in 0..n {
                    for j in (i + 1)..n {
                        gram[j * n + i] = gram[i * n + j];
                    }
                }
                let (evals, v_vecs) = crate::dense_linalg::symmetric_eigen_psd_f64(&gram, n)?;
                for (lambda, v_vec) in evals.into_iter().zip(v_vecs).take(k_target) {
                    let sigma = lambda.sqrt();
                    if sigma <= 0.0 {
                        continue;
                    }
                    let mut u_raw = vec![0.0_f64; m];
                    for r in 0..m {
                        let row = &delta[r * n..(r + 1) * n];
                        u_raw[r] = row
                            .iter()
                            .zip(&v_vec)
                            .map(|(&dv, &vc)| f64::from(dv) * vc)
                            .sum();
                    }
                    if let (Some(u_norm), Some(v_norm)) =
                        (normalize_vec_f64(&u_raw), normalize_vec_f64(&v_vec))
                    {
                        triplets.push((sigma, u_norm, v_norm));
                    }
                }
            }
        } else {
            let k_sketch = (k_target + 16).min(m).min(n).min(MAX_RANK + 16);
            let mut rng = site_seed(site);
            let inv_sqrt_k = 1.0_f64 / count_as_f64(k_sketch)?.sqrt();
            let mut omega = vec![vec![0.0_f64; n]; k_sketch];
            for col in &mut omega {
                for entry in col {
                    *entry = if (splitmix64_next(&mut rng) & 1) == 0 {
                        inv_sqrt_k
                    } else {
                        -inv_sqrt_k
                    };
                }
            }

            let mul_d_cols = |cols: &[Vec<f64>]| -> Vec<Vec<f64>> {
                let k_c = cols.len();
                let mut out = vec![vec![0.0_f64; m]; k_c];
                for r in 0..m {
                    let row = &delta[r * n..(r + 1) * n];
                    for (j, col) in cols.iter().enumerate() {
                        out[j][r] = row
                            .iter()
                            .zip(col)
                            .map(|(&dv, &cv)| f64::from(dv) * cv)
                            .sum();
                    }
                }
                out
            };
            let mul_dt_cols = |cols: &[Vec<f64>]| -> Vec<Vec<f64>> {
                let k_c = cols.len();
                let mut out = vec![vec![0.0_f64; n]; k_c];
                for r in 0..m {
                    let row = &delta[r * n..(r + 1) * n];
                    for (j, col) in cols.iter().enumerate() {
                        let q_r = col[r];
                        if q_r == 0.0 {
                            continue;
                        }
                        for (dst, &dv) in out[j].iter_mut().zip(row) {
                            *dst += f64::from(dv) * q_r;
                        }
                    }
                }
                out
            };

            let mut basis_q =
                crate::dense_linalg::orthonormalize_columns_f64(&mul_d_cols(&omega), 1e-12)?;
            for _ in 0..2 {
                if basis_q.is_empty() {
                    break;
                }
                let z =
                    crate::dense_linalg::orthonormalize_columns_f64(&mul_dt_cols(&basis_q), 1e-12)?;
                if z.is_empty() {
                    break;
                }
                basis_q = crate::dense_linalg::orthonormalize_columns_f64(&mul_d_cols(&z), 1e-12)?;
            }

            let k_eff = basis_q.len();
            if k_eff > 0 {
                let b_cols = mul_dt_cols(&basis_q);
                let mut gram = vec![0.0_f64; k_eff * k_eff];
                for i in 0..k_eff {
                    for j in i..k_eff {
                        let dot: f64 = b_cols[i].iter().zip(&b_cols[j]).map(|(&a, &b)| a * b).sum();
                        gram[i * k_eff + j] = dot;
                        gram[j * k_eff + i] = dot;
                    }
                }
                let (evals, w_vecs) = crate::dense_linalg::symmetric_eigen_psd_f64(&gram, k_eff)?;
                for (lambda, w_vec) in evals.into_iter().zip(w_vecs).take(k_target) {
                    let sigma = lambda.sqrt();
                    if sigma <= 0.0 {
                        continue;
                    }
                    let mut u_raw = vec![0.0_f64; m];
                    for (j, &wj) in w_vec.iter().enumerate() {
                        if wj == 0.0 {
                            continue;
                        }
                        for (dst, &qv) in u_raw.iter_mut().zip(&basis_q[j]) {
                            *dst += qv * wj;
                        }
                    }
                    let mut v_raw = vec![0.0_f64; n];
                    for (j, &wj) in w_vec.iter().enumerate() {
                        if wj == 0.0 {
                            continue;
                        }
                        for (dst, &bv) in v_raw.iter_mut().zip(&b_cols[j]) {
                            *dst += bv * wj;
                        }
                    }
                    if let (Some(u_norm), Some(v_norm)) =
                        (normalize_vec_f64(&u_raw), normalize_vec_f64(&v_raw))
                    {
                        triplets.push((sigma, u_norm, v_norm));
                    }
                }
            }
        }

        let alpha_abs = f64::from(alpha_over_rank).abs();
        let b_sign = if alpha_over_rank < 0.0 {
            -1.0_f64
        } else {
            1.0_f64
        };
        for (k, (sigma, u_col, v_col)) in triplets.into_iter().enumerate() {
            explained_energy += sigma * sigma;
            let s_sqrt = (sigma / alpha_abs).sqrt();
            for (c, &vc) in v_col.iter().enumerate() {
                lora_a_dense[k * in_dim + c] = f64_to_f32_checked(s_sqrt * vc, "extracted loraA")?;
            }
            for (r, &ur) in u_col.iter().enumerate() {
                lora_b[r * rank + k] = f64_to_f32_checked(b_sign * s_sqrt * ur, "extracted loraB")?;
            }
        }
    }

    let lora_a = if sparse_a {
        let mut rows = Vec::with_capacity(rank);
        for r in 0..rank {
            let slice = &lora_a_dense[r * in_dim..(r + 1) * in_dim];
            let mut indices = Vec::new();
            let mut values = Vec::new();
            for (c, &val) in slice.iter().enumerate() {
                if val != 0.0_f32 {
                    let idx = u16::try_from(c).map_err(|_| "Sparse index overflowed u16.")?;
                    indices.push(idx);
                    values.push(val);
                }
            }
            rows.push(SparseRow { indices, values });
        }
        SpeechLoraA::Sparse { rows }
    } else {
        SpeechLoraA::Dense {
            values: lora_a_dense,
        }
    };

    let patch = SpeechLoraPatch {
        in_dim,
        out_dim,
        rank,
        alpha_over_rank,
        scale,
        lora_a,
        lora_b,
    };
    patch.validate(site).map_err(|error| error.to_string())?;

    let residual_energy = (total_energy - explained_energy).max(0.0);
    let rel_err = if delta_frob > 0.0 {
        (residual_energy / total_energy).sqrt()
    } else {
        0.0
    };
    Ok((patch, delta_frob, rel_err))
}

fn run_diff_extract(request: DiffExtractRequest) -> Result<Value> {
    check_source_binding(&request)?;
    if !(1..=MAX_RANK).contains(&request.rank) {
        return Err(format!("rank must be in 1..={MAX_RANK}."));
    }
    let rank_f32 = u16::try_from(request.rank)
        .map(f32::from)
        .map_err(|_| "Rank exceeds u16 bounds.")?;
    let alpha_over_rank = match (request.alpha_over_rank, request.alpha) {
        (Some(aor), None) => aor,
        (None, Some(alpha)) => alpha / rank_f32,
        (Some(_), Some(_)) => return Err("Specify either alphaOverRank or alpha, not both.".into()),
        (None, None) => 1.0,
    };
    if !alpha_over_rank.is_finite() || alpha_over_rank == 0.0_f32 {
        return Err("alphaOverRank must be finite and nonzero for diff-extract.".into());
    }
    validate_scale(request.scale).map_err(|error| error.to_string())?;
    let prune_rule = if request.keep_numerator.is_some()
        || request.keep_denominator.is_some()
        || request.target_sparsity.is_some()
    {
        let rule = parse_keep_rule(&PruneRequest {
            schema_version: SCHEMA_VERSION,
            artifact: None,
            artifact_path: None,
            keep_numerator: request.keep_numerator,
            keep_denominator: request.keep_denominator,
            target_sparsity: request.target_sparsity,
            sparse_a: request.sparse_a,
            output_path: None,
        })?;
        Some(rule)
    } else {
        None
    };

    let asr_recovery = request.schema_version == 2 && request.target == SpeechTarget::Asr;
    let (mut tuned_file, tuned_len, tuned_index) =
        open_gguf_and_index(&request.tuned_gguf_path, "tunedGgufPath", asr_recovery)?;
    let (mut base_file, base_len, base_index) =
        open_gguf_and_index(&request.base_gguf_path, "baseGgufPath", asr_recovery)?;

    let expected_arch = match request.target {
        SpeechTarget::Tts => "qwen3-tts",
        SpeechTarget::Asr => "qwen3_asr",
    };
    for index in [&base_index, &tuned_index] {
        if metadata_architecture(index).as_deref() != Some(expected_arch) {
            return Err(format!(
                "Both GGUF architectures must match the requested target ({expected_arch})."
            ));
        }
    }

    if asr_recovery {
        check_asr_recovery_geometry(&base_index, base_len, &tuned_index, tuned_len)?;
    }
    let binding = request.source_binding.as_ref();
    tuned_file
        .seek(SeekFrom::Start(0))
        .map_err(|err| err.to_string())?;
    let (_, tuned_sha256) = hash_reader_checked(
        &mut tuned_file,
        Some(tuned_len),
        binding.map(|pin| pin.tuned_sha256.as_str()),
        &mut || Ok(()),
    )?;
    base_file
        .seek(SeekFrom::Start(0))
        .map_err(|err| err.to_string())?;
    let (_, base_sha256) = hash_reader_checked(
        &mut base_file,
        Some(base_len),
        binding.map(|pin| pin.base_sha256.as_str()),
        &mut || Ok(()),
    )?;

    let retained_asr_bytes = if asr_recovery {
        if request.sites.is_none() {
            return Err(
                "ASR recovery requires explicit selection of changed decoder projections.".into(),
            );
        }
        Some(check_asr_retained_payloads(
            &mut base_file,
            &base_index,
            &mut tuned_file,
            &tuned_index,
        )?)
    } else {
        None
    };

    let selected_sites: Vec<String> = if let Some(explicit) = &request.sites {
        if explicit.is_empty() {
            return Err("Explicit sites list must not be empty.".into());
        }
        let mut unique = BTreeSet::new();
        for site in explicit {
            validate_site_name(site).map_err(|error| error.to_string())?;
            if !eligible_site(request.target, site) {
                return Err(format!(
                    "Site '{site}' is unsupported by the requested speech runtime."
                ));
            }
            if !unique.insert(site.clone()) {
                return Err(format!("Duplicate speech LoRA site '{site}'."));
            }
        }
        unique.into_iter().collect()
    } else {
        let mut auto = Vec::new();
        for name in tuned_index.tensors.keys() {
            if eligible_site(request.target, name) && base_index.tensors.contains_key(name) {
                auto.push(name.clone());
            }
        }
        auto
    };
    if selected_sites.is_empty() {
        return Err("No matching LoRA-eligible tensor sites found in both GGUFs.".into());
    }
    if asr_recovery
        && selected_sites.iter().any(|site| {
            base_index
                .tensors
                .get(site)
                .zip(tuned_index.tensors.get(site))
                .is_none_or(|(base, tuned)| !matches!(base.type_id, 12 | 14) || tuned.type_id != 8)
        })
    {
        return Err("ASR recovery must select lower-precision Q4_K/Q6_K projections with Q8_0 reference counterparts.".into());
    }

    let mut patches = BTreeMap::new();
    let mut extract_diags = Vec::with_capacity(selected_sites.len());

    for site in &selected_sites {
        let tuned_info = tuned_index
            .tensors
            .get(site)
            .ok_or_else(|| format!("Site '{site}' not found in tuned GGUF."))?;
        let base_info = base_index
            .tensors
            .get(site)
            .ok_or_else(|| format!("Site '{site}' not found in base GGUF."))?;
        let (in_dim, out_dim, delta) = read_tensor_delta(
            site,
            &mut tuned_file,
            GgufTensorRef {
                dimensions: &tuned_info.dimensions,
                type_id: tuned_info.type_id,
                offset: tuned_info.offset,
                bytes: tuned_info.bytes,
            },
            &mut base_file,
            GgufTensorRef {
                dimensions: &base_info.dimensions,
                type_id: base_info.type_id,
                offset: base_info.offset,
                bytes: base_info.bytes,
            },
        )?;
        let (extracted, delta_frob, subspace_error) = extract_rank_r_factors(
            site,
            &delta,
            out_dim,
            in_dim,
            request.rank,
            alpha_over_rank,
            request.scale,
            request.sparse_a && prune_rule.is_none(),
        )?;
        let (final_patch, prune_diag) = if let Some(rule) = &prune_rule {
            let (pruned, diag) = prune_patch(site, &extracted, rule, request.sparse_a)?;
            (pruned, Some(diag))
        } else {
            (extracted, None)
        };
        let final_error = exported_relative_error(&final_patch, &delta, delta_frob);
        patches.insert(site.clone(), final_patch);
        extract_diags.push(json!({
            "site": site,
            "inDim": in_dim,
            "outDim": out_dim,
            "rank": request.rank,
            "tunedGgmlType": ggml_type_name(tuned_info.type_id),
            "baseGgmlType": ggml_type_name(base_info.type_id),
            "deltaFrobeniusNorm": delta_frob,
            "subspaceRelativeReconstructionError": subspace_error,
            "relativeReconstructionError": final_error,
            "pruning": prune_diag,
        }));
    }

    let artifact = SpeechLoraArtifact {
        schema_version: ARTIFACT_SCHEMA_VERSION,
        kind: ARTIFACT_KIND.into(),
        target: request.target,
        name: request.name,
        patches,
    };
    artifact.validate().map_err(|error| error.to_string())?;
    let bytes = encode_artifact(&artifact)?;
    let sha256 = sha256_hex(&bytes)?;
    let (summary, _sites) = inspect_artifact_summary(&artifact)?;

    let published = if let Some(output) = &request.output_path {
        publish_artifact(output, &bytes)?;
        true
    } else {
        false
    };

    let mut receipt = json!({
        "schemaVersion": request.schema_version,
        "kind": "bonsai-speech-lora-diff-extract",
        "target": artifact.target,
        "name": artifact.name,
        "tunedGgufSha256": tuned_sha256,
        "baseGgufSha256": base_sha256,
        "tunedGgufBytes": tuned_len,
        "baseGgufBytes": base_len,
        "sourcePinsVerified": binding.is_some(),
        "asrRecoveryGeometryCompared": asr_recovery,
        "asrRecoveryRetainedTensorBytes": retained_asr_bytes,
        "published": published,
        "artifactSha256": sha256,
        "artifactBytes": bytes.len(),
        "summary": summary,
        "sites": extract_diags,
        "pathFree": true,
    });
    if !published && let Some(obj) = receipt.as_object_mut() {
        obj.insert(
            "artifact".into(),
            serde_json::to_value(&artifact).map_err(|err| err.to_string())?,
        );
    }
    Ok(receipt)
}

// Reconstruct one row at a time from the actual exported coefficients, including pruning and scale.
fn exported_relative_error(patch: &SpeechLoraPatch, delta: &[f32], delta_norm: f64) -> f64 {
    if delta_norm == 0.0 {
        // The extractor emits zero factors for a zero difference.
        return 0.0;
    }
    let gain = f64::from(patch.alpha_over_rank) * f64::from(patch.scale);
    let mut residual = vec![0.0_f64; patch.in_dim];
    let mut error_energy = 0.0;
    for (target, b_row) in delta
        .chunks_exact(patch.in_dim)
        .zip(patch.lora_b.chunks_exact(patch.rank))
    {
        for (value, &weight) in residual.iter_mut().zip(target) {
            *value = f64::from(weight);
        }
        match &patch.lora_a {
            SpeechLoraA::Dense { values } => {
                for (&b, a_row) in b_row.iter().zip(values.chunks_exact(patch.in_dim)) {
                    let multiplier = gain * f64::from(b);
                    for (value, &a) in residual.iter_mut().zip(a_row) {
                        *value -= multiplier * f64::from(a);
                    }
                }
            }
            SpeechLoraA::Sparse { rows } => {
                for (&b, row) in b_row.iter().zip(rows) {
                    let multiplier = gain * f64::from(b);
                    for (&index, &a) in row.indices.iter().zip(&row.values) {
                        residual[usize::from(index)] -= multiplier * f64::from(a);
                    }
                }
            }
        }
        error_energy += residual.iter().map(|value| value * value).sum::<f64>();
    }
    error_energy.sqrt() / delta_norm
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "bonsai-speech-lora-{tag}-{}-{nanos}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&dir);
        dir
    }

    #[test]
    fn build_inspect_and_prune_sparse_asr_lora_round_trip() -> Result<()> {
        let build_req = json!({
            "operation": "build",
            "schemaVersion": 1,
            "target": "asr",
            "name": "asr-accent-r2",
            "patches": {
                "dec.blocks.0.attn.q.weight": {
                    "inDim": 4,
                    "outDim": 3,
                    "rank": 2,
                    "alpha": 4.0,
                    "scale": 1.0,
                    "loraA": {
                        "format": "dense",
                        "values": [
                            3.0, 0.1, -4.0, 0.05,
                            0.2, 5.0, -0.1, 2.0
                        ]
                    },
                    "loraB": [
                        1.0, 0.0,
                        0.0, 1.0,
                        0.5, -0.5
                    ]
                }
            }
        });
        let mut invalid_build = build_req.clone();
        invalid_build["patches"]["dec.blocks.0.attn.q.weight"]["scale"] = json!(3.0);
        assert!(run(invalid_build).is_err_and(|error| error.contains("0.0..=2.0")));

        let built = run(build_req)?;
        assert_eq!(built["published"], false);
        assert_eq!(built["target"], "asr");
        assert!(is_lower_hex(
            built["artifactSha256"].as_str().unwrap_or(""),
            64
        ));
        let runtime_artifact = bonsai_artifacts::speech_lora::from_json_str(
            &built["artifact"].to_string(),
            SpeechTarget::Asr,
        )
        .map_err(|error| error.to_string())?;
        assert_eq!(runtime_artifact.target, SpeechTarget::Asr);

        let inspected = run(json!({
            "operation": "inspect",
            "schemaVersion": 1,
            "artifact": built["artifact"]
        }))?;
        assert_eq!(inspected["summary"]["siteCount"], 1);
        assert_eq!(inspected["summary"]["allFinite"], true);
        assert_eq!(inspected["summary"]["denseStorageBytes"], 56);
        let site = &inspected["sites"][0];
        assert!(site["effectiveSpectralNorm"].as_f64().unwrap_or(0.0) > 0.0);
        assert!(site["effectiveFrobeniusNorm"].as_f64().unwrap_or(0.0) > 0.0);

        // Prune to 50% (keep 4 of 8 coefficients) in sparse u16+f32 representation.
        let pruned = run(json!({
            "operation": "prune",
            "schemaVersion": 1,
            "artifact": built["artifact"],
            "keepNumerator": 1,
            "keepDenominator": 2,
            "sparseA": true
        }))?;
        assert_eq!(pruned["published"], false);
        assert_eq!(pruned["sparseA"], true);
        assert_eq!(pruned["summary"]["retainedNonzero"], 4);
        assert_eq!(pruned["summary"]["denseStorageBytes"], 56);
        // 4 sparse entries * 6 bytes + 6 B entries * 4 bytes = 48 bytes (< 56 dense).
        assert_eq!(pruned["summary"]["prunedStorageBytes"], 48);
        assert_eq!(pruned["summary"]["storageSavingsBytes"], 8);
        assert!(
            pruned["summary"]["retainedSquaredL2Fraction"]
                .as_f64()
                .unwrap_or(0.0)
                > 0.99
        );

        let inspected_sparse = run(json!({
            "operation": "inspect",
            "schemaVersion": 1,
            "artifact": pruned["artifact"]
        }))?;
        assert_eq!(inspected_sparse["sites"][0]["aFormat"], "sparse");
        assert_eq!(inspected_sparse["sites"][0]["actualStorageBytes"], 48);
        Ok(())
    }

    #[test]
    fn build_and_prune_atomic_publish_emit_path_free_receipts() -> Result<()> {
        let dir = temp_dir("publish");
        let built_path = dir.join("tts-lora.json");
        let pruned_path = dir.join("tts-lora-pruned.json");

        let built = run(json!({
            "operation": "build",
            "schemaVersion": 1,
            "target": "tts",
            "name": "tts-indic-r1",
            "outputPath": built_path,
            "patches": {
                "talker.blk.0.attn_q.weight": {
                    "inDim": 4,
                    "outDim": 2,
                    "rank": 1,
                    "alphaOverRank": 2.0,
                    "scale": 1.0,
                    "loraA": {"format": "dense", "values": [0.1, -3.0, 4.0, 0.05]},
                    "loraB": [0.5, -0.5]
                }
            }
        }))?;
        assert_eq!(built["published"], true);
        assert!(built.get("artifact").is_none());
        let built_json = serde_json::to_string(&built).map_err(|e| e.to_string())?;
        assert!(!built_json.contains(&dir.to_string_lossy().to_string()));

        let pruned = run(json!({
            "operation": "prune",
            "schemaVersion": 1,
            "artifactPath": built_path,
            "targetSparsity": 0.5,
            "sparseA": true,
            "outputPath": pruned_path
        }))?;
        assert_eq!(pruned["published"], true);
        assert_eq!(pruned["summary"]["retainedNonzero"], 2);
        let pruned_json = serde_json::to_string(&pruned).map_err(|e| e.to_string())?;
        assert!(!pruned_json.contains(&dir.to_string_lossy().to_string()));

        // Existing output cannot be silently overwritten.
        assert!(
            run(json!({
                "operation": "prune",
                "schemaVersion": 1,
                "artifactPath": built_path,
                "targetSparsity": 0.5,
                "sparseA": false,
                "outputPath": pruned_path
            }))
            .is_err()
        );

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    fn write_gguf_string(out: &mut Vec<u8>, s: &str) {
        let len = u64::try_from(s.len()).unwrap_or(0);
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    pub(super) fn build_synthetic_gguf(
        arch: &str,
        tensors: &[(&str, &[u64], u32, &[u8])],
    ) -> Vec<u8> {
        let mut out = b"GGUF\x03\0\0\0".to_vec();
        let tensor_count = u64::try_from(tensors.len()).unwrap_or(0);
        out.extend_from_slice(&tensor_count.to_le_bytes());
        out.extend_from_slice(&1_u64.to_le_bytes()); // 1 metadata KV

        write_gguf_string(&mut out, "general.architecture");
        out.extend_from_slice(&8_u32.to_le_bytes()); // string type
        write_gguf_string(&mut out, arch);

        let mut offset = 0_usize;
        let mut offsets = Vec::with_capacity(tensors.len());
        for (name, dims, kind, payload) in tensors {
            write_gguf_string(&mut out, name);
            let ndims = u32::try_from(dims.len()).unwrap_or(0);
            out.extend_from_slice(&ndims.to_le_bytes());
            for &d in *dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&kind.to_le_bytes());
            let off_u64 = u64::try_from(offset).unwrap_or(0);
            out.extend_from_slice(&off_u64.to_le_bytes());
            offsets.push(offset);
            offset = (offset + payload.len()).next_multiple_of(32);
        }

        let data_start = out.len().next_multiple_of(32);
        out.resize(data_start + offset, 0);
        for ((_, _, _, payload), off) in tensors.iter().zip(offsets) {
            out[data_start + off..data_start + off + payload.len()].copy_from_slice(payload);
        }
        out
    }

    fn encode_f16(value: f32) -> u16 {
        // Exact encoder for simple normal/zero values used in unit fixtures.
        if value == 0.0 {
            return 0;
        }
        let bits = value.to_bits();
        let sign = u16::try_from((bits >> 16) & 0x8000).unwrap_or(0);
        let exp = i32::try_from((bits >> 23) & 0xFF).unwrap_or(0) - 127 + 15;
        let mant = u16::try_from((bits >> 13) & 0x03FF).unwrap_or(0);
        let exp_u16 = u16::try_from(exp.clamp(0, 30)).unwrap_or(0);
        sign | (exp_u16 << 10) | mant
    }

    fn encode_q8_0_row(row: &[f32]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity((row.len() / 32) * 34);
        for chunk in row.chunks_exact(32) {
            let max_abs = chunk.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
            let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
            let scale_f16 = encode_f16(scale);
            let actual_scale = f16_to_f32(scale_f16);
            bytes.extend_from_slice(&scale_f16.to_le_bytes());
            for &v in chunk {
                let q = (v / actual_scale).round().clamp(-127.0, 127.0);
                #[expect(
                    clippy::as_conversions,
                    reason = "Clamped finite integer in -127..=127 converts to i8."
                )]
                let q_i8 = q as i8;
                bytes.push(q_i8.to_le_bytes()[0]);
            }
        }
        bytes
    }

    #[test]
    fn mixed_asr_quantization_reconstructs_the_tuned_minus_base_residual() -> Result<()> {
        let dir = temp_dir("asr-mixed-quant");
        let site = "dec.blocks.0.attn.q.weight";
        let base = dir.join("lower.gguf");
        let tuned = dir.join("reference.gguf");
        // Q4_K d=1, min=0 and unit group scales. Every nibble is 5.
        let mut q4 = [0_u8; 144];
        q4[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        q4[4..8].fill(1);
        q4[12..16].fill(1);
        q4[16..].fill(0x55);
        // Q6_K (code=34, bias=32, scale=3, d=1) represents 6.
        let mut q6 = [0x22_u8; 210];
        q6[128..192].fill(0xaa);
        q6[192..208].fill(3);
        q6[208..].copy_from_slice(&0x3c00_u16.to_le_bytes());
        for (path, ty, data) in [(&base, 12, q4.as_slice()), (&tuned, 14, q6.as_slice())] {
            fs::write(
                path,
                build_synthetic_gguf("qwen3_asr", &[(site, &[256, 1], ty, data)]),
            )
            .map_err(|error| error.to_string())?;
        }
        let result = run(json!({
            "operation":"diff-extract", "schemaVersion":1, "target":"asr", "name":"k-quant",
            "baseGgufPath":base, "tunedGgufPath":tuned, "sites":[site], "rank":1
        }))?;
        assert_eq!(result["sites"][0]["deltaFrobeniusNorm"], 16.0);
        assert!(
            result["sites"][0]["relativeReconstructionError"]
                .as_f64()
                .unwrap_or(1.0)
                < 1e-6
        );
        assert!(row_byte_len(12, 255).is_err());
        let mut out = [0.0; 256];
        assert!(dequantize_row_into(14, &q6[..209], 256, &mut out, site).is_err());
        q6[208..].copy_from_slice(&0x7c00_u16.to_le_bytes());
        assert!(dequantize_row_into(14, &q6, 256, &mut out, site).is_err());
        fs::remove_dir_all(dir).map_err(|error| error.to_string())?;
        Ok(())
    }

    #[test]
    fn asr_recovery_geometry_checks_whole_inventory_and_retained_metadata() -> Result<()> {
        let dir = temp_dir("asr-recovery-geometry");
        let base = dir.join("smaller.gguf");
        let reference = dir.join("reference.gguf");
        let site = "dec.blocks.0.attn.q.weight";
        let q4 = [0_u8; 144];
        let q8 = [0_u8; 272];
        for (path, ty, payload) in [(&base, 12, q4.as_slice()), (&reference, 8, q8.as_slice())] {
            fs::write(
                path,
                build_synthetic_gguf("qwen3_asr", &[(site, &[256, 1], ty, payload)]),
            )
            .map_err(|error| error.to_string())?;
        }
        let (_, base_len, mut base_index) = open_gguf_and_index(&base, "base", true)?;
        let (_, reference_len, reference_index) =
            open_gguf_and_index(&reference, "reference", true)?;
        check_asr_recovery_geometry(&base_index, base_len, &reference_index, reference_len)?;
        assert!(
            check_asr_recovery_geometry(
                &base_index,
                reference_len,
                &reference_index,
                reference_len
            )
            .is_err()
        );
        base_index.metadata.insert(
            "tokenizer.ggml.tokens".into(),
            IndexValue::Metadata(MetadataValue::String("not the reference tokenizer".into())),
        );
        assert!(
            check_asr_recovery_geometry(&base_index, base_len, &reference_index, reference_len)
                .is_err()
        );
        base_index.metadata.remove("tokenizer.ggml.tokens");
        base_index
            .tensors
            .get_mut(site)
            .ok_or("Missing fixture tensor.")?
            .dimensions = vec![128, 2];
        assert!(
            check_asr_recovery_geometry(&base_index, base_len, &reference_index, reference_len)
                .is_err()
        );

        let lock: Value =
            serde_json::from_str(include_str!("../../../src/speech-asr/model.lock.json"))
                .map_err(|error| error.to_string())?;
        let mut request = json!({
            "operation":"diff-extract", "schemaVersion":2, "target":"asr",
            "name":"asr-recovery", "baseGgufPath":base, "tunedGgufPath":reference,
            "rank":1, "sourceBinding":{
                "baseSha256": "1".repeat(64), "tunedSha256":"2".repeat(64)
            }
        });
        assert!(run(request.clone()).is_err_and(|error| error.contains("locked Q8_0")));
        request["sourceBinding"]["tunedSha256"] = lock["sha256"].clone();
        // Structurally compatible synthetic data still cannot impersonate the locked reference.
        assert!(run(request).is_err_and(|error| error.contains("SHA-256")));
        fs::remove_dir_all(dir).map_err(|error| error.to_string())?;
        Ok(())
    }

    #[test]
    fn asr_recovery_keeps_identical_retained_tensor_bytes_and_decoder_only_changes() -> Result<()> {
        let dir = crate::bounded_input::ScratchDir::new("asr-recovery-payloads")?;
        let base = dir.join("smaller.gguf");
        let reference = dir.join("reference.gguf");
        let selected = "dec.blocks.0.ffn.up.weight";
        let norm = "dec.blocks.0.attn_norm.weight";
        let encoder = "enc.blocks.0.attn.q.weight";
        let q4 = [0_u8; 144];
        let q8 = [0_u8; 272];
        let norm_bytes = [0_u8; 4];
        let changed_norm = [1_u8, 0, 0, 0];
        fs::write(
            &reference,
            build_synthetic_gguf(
                "qwen3_asr",
                &[
                    (selected, &[256, 1], 8, &q8),
                    (encoder, &[256, 1], 8, &q8),
                    (norm, &[1], 0, &norm_bytes),
                ],
            ),
        )
        .map_err(|error| error.to_string())?;
        // Different physical order is legitimate; match payloads by tensor identity.
        let write_base = |norm_bytes: &[u8], encoder_type, encoder_payload: &[u8]| -> Result<()> {
            fs::write(
                &base,
                build_synthetic_gguf(
                    "qwen3_asr",
                    &[
                        (norm, &[1], 0, norm_bytes),
                        (encoder, &[256, 1], encoder_type, encoder_payload),
                        (selected, &[256, 1], 12, &q4),
                    ],
                ),
            )
            .map_err(|error| error.to_string())
        };
        write_base(&norm_bytes, 8, &q8)?;
        let (mut reference_file, reference_len, reference_index) =
            open_gguf_and_index(&reference, "reference", true)?;
        {
            let (mut base_file, base_len, base_index) = open_gguf_and_index(&base, "base", true)?;
            check_asr_recovery_geometry(&base_index, base_len, &reference_index, reference_len)?;
            assert_eq!(
                check_asr_retained_payloads(
                    &mut base_file,
                    &base_index,
                    &mut reference_file,
                    &reference_index
                )?,
                276
            );
        }
        write_base(&changed_norm, 8, &q8)?;
        {
            let (mut base_file, base_len, base_index) = open_gguf_and_index(&base, "base", true)?;
            check_asr_recovery_geometry(&base_index, base_len, &reference_index, reference_len)?;
            assert!(
                check_asr_retained_payloads(
                    &mut base_file,
                    &base_index,
                    &mut reference_file,
                    &reference_index
                )
                .is_err()
            );
        }
        write_base(&norm_bytes, 12, &q4)?;
        let (_, base_len, base_index) = open_gguf_and_index(&base, "base", true)?;
        assert!(
            check_asr_recovery_geometry(&base_index, base_len, &reference_index, reference_len)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn inspect_gguf_and_diff_extract_round_trip_with_synthetic_ggufs() -> Result<()> {
        let dir = temp_dir("gguf-diff");
        let base_path = dir.join("base.gguf");
        let tuned_path = dir.join("tuned.gguf");
        let out_lora_path = dir.join("extracted-tts-lora.json");

        // Site 1: Q8_0 [32, 4] (in_dim = 32, out_dim = 4) with rank-1 difference.
        // Choose exact power-of-two values within [-2.0, 2.0] and fixed scale 1/32 (0x3000 in f16)
        // or let encode_q8_0_row quantize cleanly and check < 0.01 (plus exact < 1e-6 on F32 below).
        let mut base_q8 = Vec::new();
        let mut tuned_q8 = Vec::new();
        let u_true = [2.0_f32, -1.0, 0.5, 1.5];
        for r in 0..4 {
            let mut b_row = vec![0.25_f32; 32];
            b_row[r] = -0.5;
            let mut t_row = b_row.clone();
            for c in 0..32 {
                let v_c = if c % 2 == 0 { 1.0_f32 } else { -0.5_f32 };
                t_row[c] += u_true[r] * v_c;
            }
            base_q8.extend(encode_q8_0_row(&b_row));
            tuned_q8.extend(encode_q8_0_row(&t_row));
        }

        // Site 2: F16 [4, 2] (non-eligible metadata/norm tensor to test inventory counts).
        let norm_f32: Vec<u8> = [1.0_f32, 1.0, 1.0, 1.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();

        // Site 3: F16 [4, 3] eligible Talker site.
        let mut base_f16 = Vec::new();
        let mut tuned_f16 = Vec::new();
        for r in 0..3 {
            for c in 0..4 {
                let b_val = 0.5_f32;
                let t_val = b_val + if r == c { 1.0 } else { 0.0 };
                base_f16.extend_from_slice(&encode_f16(b_val).to_le_bytes());
                tuned_f16.extend_from_slice(&encode_f16(t_val).to_le_bytes());
            }
        }

        let base_bytes = build_synthetic_gguf(
            "qwen3-tts",
            &[
                ("talker.blk.0.attn_q.weight", &[32, 4], 8, &base_q8),
                ("talker.blk.0.attn_k.weight", &[4, 3], 1, &base_f16),
                ("talker.blk.0.attn_norm.weight", &[4], 0, &norm_f32),
            ],
        );
        let tuned_bytes = build_synthetic_gguf(
            "qwen3-tts",
            &[
                ("talker.blk.0.attn_q.weight", &[32, 4], 8, &tuned_q8),
                ("talker.blk.0.attn_k.weight", &[4, 3], 1, &tuned_f16),
                ("talker.blk.0.attn_norm.weight", &[4], 0, &norm_f32),
            ],
        );
        fs::write(&base_path, &base_bytes).map_err(|e| e.to_string())?;
        fs::write(&tuned_path, &tuned_bytes).map_err(|e| e.to_string())?;

        // 1) inspect-gguf
        let inspected = run(json!({
            "operation": "inspect-gguf",
            "schemaVersion": 1,
            "ggufPath": tuned_path,
        }))?;
        assert_eq!(inspected["kind"], "bonsai-speech-lora-inspect-gguf");
        assert_eq!(inspected["architecture"], "qwen3-tts");
        assert_eq!(inspected["tensorCount"], 3);
        assert_eq!(inspected["talkerLoraEligibleCount"], 2);
        assert_eq!(inspected["asrLoraEligibleCount"], 0);
        assert_eq!(inspected["loraEligibleSiteCount"], 2);
        assert_eq!(inspected["pathFree"], true);
        let inv_json = serde_json::to_string(&inspected).map_err(|e| e.to_string())?;
        assert!(!inv_json.contains(&dir.to_string_lossy().to_string()));

        // 2) diff-extract with rank 2, alpha 4.0, and sparse pruning
        let extracted = run(json!({
            "operation": "diff-extract",
            "schemaVersion": 1,
            "target": "tts",
            "name": "tts-voicedesign-diff-r2",
            "tunedGgufPath": tuned_path,
            "baseGgufPath": base_path,
            "rank": 2,
            "alpha": 4.0,
            "scale": 1.0,
            "keepNumerator": 3,
            "keepDenominator": 4,
            "sparseA": true,
            "outputPath": out_lora_path,
        }))?;
        assert_eq!(extracted["kind"], "bonsai-speech-lora-diff-extract");
        assert_eq!(extracted["published"], true);
        assert_eq!(extracted["summary"]["siteCount"], 2);
        assert_eq!(extracted["pathFree"], true);
        let ext_json = serde_json::to_string(&extracted).map_err(|e| e.to_string())?;
        assert!(!ext_json.contains(&dir.to_string_lossy().to_string()));
        let mut bound = json!({
            "operation":"diff-extract", "schemaVersion":2, "target":"tts", "name":"bound-tts",
            "baseGgufPath":base_path, "tunedGgufPath":tuned_path,
            "sites":["talker.blk.0.attn_q.weight"], "rank":1,
            "sourceBinding":{"baseSha256":sha256_hex(&base_bytes)?,"tunedSha256":sha256_hex(&tuned_bytes)?}
        });
        assert_eq!(run(bound.clone())?["sourcePinsVerified"], true);
        bound["sourceBinding"]["tunedSha256"] = json!("f".repeat(64));
        assert!(run(bound).is_err_and(|error| error.contains("SHA-256")));

        // Rank-1 Q8_0 diff (with independent per-row Q8 quantization noise) should have very small error at rank 2.
        let sites = extracted["sites"].as_array().ok_or("sites array")?;
        let q_site = sites
            .iter()
            .find(|s| s["site"] == "talker.blk.0.attn_q.weight")
            .ok_or("missing q site")?;
        assert!(
            q_site["subspaceRelativeReconstructionError"]
                .as_f64()
                .unwrap_or(1.0)
                < 0.01
        );

        // Verify written artifact passes `inspect` cleanly.
        let reinspected = run(json!({
            "operation": "inspect",
            "schemaVersion": 1,
            "artifactPath": out_lora_path,
        }))?;
        assert_eq!(reinspected["summary"]["siteCount"], 2);
        assert_eq!(reinspected["sites"][0]["aFormat"], "sparse");
        assert_eq!(reinspected["artifactSha256"], extracted["artifactSha256"]);

        // Also verify inline (unpublished) dense diff-extract on explicit ASR site with F32.
        let asr_base = dir.join("asr-base.gguf");
        let asr_tuned = dir.join("asr-tuned.gguf");
        let f32_b: Vec<u8> = [0.0_f32; 6]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let f32_t: Vec<u8> = [1.0_f32, 2.0, 0.0, 2.0, 4.0, 0.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        fs::write(
            &asr_base,
            build_synthetic_gguf(
                "qwen3_asr",
                &[("dec.blocks.0.attn.q.weight", &[3, 2], 0, &f32_b)],
            ),
        )
        .map_err(|e| e.to_string())?;
        fs::write(
            &asr_tuned,
            build_synthetic_gguf(
                "qwen3_asr",
                &[("dec.blocks.0.attn.q.weight", &[3, 2], 0, &f32_t)],
            ),
        )
        .map_err(|e| e.to_string())?;
        let asr_extracted = run(json!({
            "operation": "diff-extract",
            "schemaVersion": 1,
            "target": "asr",
            "name": "asr-f32-r1",
            "tunedGgufPath": asr_tuned,
            "baseGgufPath": asr_base,
            "rank": 1,
            "alphaOverRank": 2.0,
            "sparseA": false,
        }))?;
        assert_eq!(asr_extracted["published"], false);
        assert!(asr_extracted.get("artifact").is_some());
        assert!(
            asr_extracted["sites"][0]["relativeReconstructionError"]
                .as_f64()
                .unwrap_or(1.0)
                < 1e-6
        );
        let asr_request = json!({
            "operation": "diff-extract", "schemaVersion": 1, "target": "asr",
            "name": "asr-f32-pruned", "tunedGgufPath": asr_tuned, "baseGgufPath": asr_base,
            "sites": ["dec.blocks.0.attn.q.weight"], "rank": 1, "scale": 0.5,
            "keepNumerator": 1, "keepDenominator": 3, "sparseA": true
        });
        // Only column 1 survives, scaled by 0.5. The residual rows are [1,1,0], [2,2,0].
        let pruned = run(asr_request.clone())?;
        let measured = pruned["sites"][0]["relativeReconstructionError"]
            .as_f64()
            .ok_or("error")?;
        assert!((measured - (10.0_f64 / 25.0).sqrt()).abs() < 1e-6);
        let mut invalid = asr_request.clone();
        invalid["target"] = json!("tts");
        assert!(run(invalid).is_err_and(|error| error.contains("architectures")));
        for (sites, message) in [
            (json!(["talker.text_proj.fc1.weight"]), "unsupported"),
            (json!(["dec.blocks.00.attn.q.weight"]), "unsupported"),
            (
                json!(["dec.blocks.0.attn.q.weight", "dec.blocks.0.attn.q.weight"]),
                "Duplicate",
            ),
        ] {
            let mut invalid = asr_request.clone();
            invalid["sites"] = sites;
            assert!(run(invalid).is_err_and(|error| error.contains(message)));
        }

        // Verify deterministic subspace Jacobi SVD branch (min(m, n) > 256) on rank-2 F32 delta.
        let mut large_delta = vec![0.0_f32; 260 * 260];
        for r in 0..260 {
            let u0 = if r % 2 == 0 { 1.0_f32 } else { -0.5_f32 };
            let u1 = if r % 3 == 0 { 0.75_f32 } else { 0.25_f32 };
            for c in 0..260 {
                let v0 = if c % 5 == 0 { 0.5_f32 } else { -0.25_f32 };
                let v1 = if c % 7 == 0 { -1.0_f32 } else { 0.125_f32 };
                large_delta[r * 260 + c] = u0 * v0 + u1 * v1;
            }
        }
        let (large_patch, _, large_rel_err) = extract_rank_r_factors(
            "talker.blk.0.attn_output.weight",
            &large_delta,
            260,
            260,
            2,
            1.0,
            1.0,
            false,
        )?;
        assert_eq!(large_patch.rank, 2);
        assert!(large_rel_err < 1e-5, "large_rel_err={large_rel_err}");

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }
}
