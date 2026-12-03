//! Offline inspection, deterministic authoring, and magnitude pruning for speech `LoRA` JSON artifacts.
//!
//! Supports both dense `F32` and `u16`-indexed sparse `A` down-projections for TTS and ASR adapters,
//! computing exact Frobenius and spectral norm diagnostics and path-free publication receipts.

use std::{
    collections::BTreeMap,
    io::Read as _,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    Result,
    identity::{Hasher, is_lower_hex},
};

const SCHEMA_VERSION: u32 = 1;
const ARTIFACT_KIND: &str = "bonsai-speech-lora-v1";
const MAX_ARTIFACT_BYTES: u64 = 64 * 1024 * 1024;
const MAX_RANK: usize = 256;
const MAX_DENOMINATOR: usize = 1024;

#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "kebab-case", deny_unknown_fields)]
enum Request {
    Inspect(Box<InspectRequest>),
    Build(Box<BuildRequest>),
    Prune(Box<PruneRequest>),
}

/// Target speech runtime family for a `LoRA` artifact.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum SpeechTarget {
    /// Qwen3-TTS Talker `LoRA` adapter (`talker.blk.*`).
    Tts,
    /// Qwen3-ASR decoder `LoRA` adapter (`dec.blocks.*`).
    Asr,
}

/// One row of a coefficient-sparse down-projection `A` (`[in_dim]`).
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SparseRow {
    /// Strictly ascending `u16` column indices (`< in_dim`).
    pub indices: Vec<u16>,
    /// Finite `f32` coefficient values matching `indices`.
    pub values: Vec<f32>,
}

/// Down-projection storage layout for a speech `LoRA` patch.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(tag = "format", rename_all = "kebab-case")]
pub enum SpeechLoraA {
    /// Dense row-major `F32` matrix `[rank * in_dim]`.
    Dense {
        /// Row-major `F32` coefficients `[rank * in_dim]`.
        values: Vec<f32>,
    },
    /// Coefficient-sparse rows (`rank` rows of ascending `u16` indices and `f32` values).
    Sparse {
        /// `rank` sparse rows.
        rows: Vec<SparseRow>,
    },
}

/// Validated speech `LoRA` patch for a single linear projection site.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SpeechLoraPatch {
    /// Input feature width.
    pub in_dim: usize,
    /// Output feature width.
    pub out_dim: usize,
    /// Adapter rank (`1..=256`).
    pub rank: usize,
    /// Scaling factor `alpha / rank`.
    pub alpha_over_rank: f32,
    /// Runtime adapter strength (`0.0` guarantees bit-exact base identity).
    pub scale: f32,
    /// Down-projection `A` (`[rank, in_dim]`).
    pub lora_a: SpeechLoraA,
    /// Dense row-major `F32` up-projection `B` (`[out_dim * rank]`).
    pub lora_b: Vec<f32>,
}

/// Canonical serialized speech `LoRA` JSON artifact.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SpeechLoraArtifact {
    /// Artifact schema version (`1`).
    pub schema_version: u32,
    /// Artifact kind (`"bonsai-speech-lora-v1"`).
    pub kind: String,
    /// Target speech family (`"tts"` or `"asr"`).
    pub target: SpeechTarget,
    /// Profile identifier.
    pub name: String,
    /// Sorted map from tensor site name to validated patch.
    pub patches: BTreeMap<String, SpeechLoraPatch>,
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

fn sha256_hex(bytes: &[u8]) -> Result<String> {
    let mut hasher = Hasher::new()?;
    hasher.update(bytes)?;
    hasher.finalize_hex()
}

fn validate_site_name(site: &str) -> Result<()> {
    if site.trim().is_empty()
        || site.len() > 256
        || site.chars().any(|ch| ch.is_control() || ch.is_whitespace())
    {
        return Err(format!("Invalid speech LoRA site name: '{site}'."));
    }
    Ok(())
}

fn ensure_f32_slice_finite(values: &[f32], label: &str) -> Result<()> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(format!("{label} contains nonfinite f32 value."));
    }
    Ok(())
}

fn count_as_f64(count: usize) -> Result<f64> {
    u32::try_from(count)
        .map(f64::from)
        .map_err(|_| "Coefficient count exceeds u32 bounds.".into())
}

fn validate_patch(site: &str, patch: &SpeechLoraPatch) -> Result<()> {
    validate_site_name(site)?;
    if patch.in_dim == 0 || patch.out_dim == 0 || !(1..=MAX_RANK).contains(&patch.rank) {
        return Err(format!(
            "Site '{site}' must have positive dimensions and rank in 1..={MAX_RANK}."
        ));
    }
    if !patch.alpha_over_rank.is_finite() || !patch.scale.is_finite() {
        return Err(format!(
            "Site '{site}' alphaOverRank and scale must be finite."
        ));
    }
    let expected_b = patch
        .out_dim
        .checked_mul(patch.rank)
        .ok_or("LoRA B dimension overflowed.")?;
    if patch.lora_b.len() != expected_b {
        return Err(format!(
            "Site '{site}' loraB length {} does not match outDim * rank ({expected_b}).",
            patch.lora_b.len()
        ));
    }
    ensure_f32_slice_finite(&patch.lora_b, &format!("Site '{site}' loraB"))?;

    match &patch.lora_a {
        SpeechLoraA::Dense { values } => {
            let expected_a = patch
                .rank
                .checked_mul(patch.in_dim)
                .ok_or("LoRA A dimension overflowed.")?;
            if values.len() != expected_a {
                return Err(format!(
                    "Site '{site}' dense loraA length {} does not match rank * inDim ({expected_a}).",
                    values.len()
                ));
            }
            ensure_f32_slice_finite(values, &format!("Site '{site}' loraA"))?;
        }
        SpeechLoraA::Sparse { rows } => {
            if patch.in_dim > usize::from(u16::MAX) + 1 {
                return Err(format!(
                    "Site '{site}' inDim {} exceeds sparse u16 index limit (65536).",
                    patch.in_dim
                ));
            }
            if rows.len() != patch.rank {
                return Err(format!(
                    "Site '{site}' sparse loraA row count {} does not match rank {}.",
                    rows.len(),
                    patch.rank
                ));
            }
            for (r, row) in rows.iter().enumerate() {
                if row.indices.len() != row.values.len() {
                    return Err(format!(
                        "Site '{site}' sparse row {r} indices and values lengths differ."
                    ));
                }
                let mut prev: Option<u16> = None;
                for (&idx, &val) in row.indices.iter().zip(&row.values) {
                    if usize::from(idx) >= patch.in_dim {
                        return Err(format!(
                            "Site '{site}' sparse row {r} index {idx} >= inDim {}.",
                            patch.in_dim
                        ));
                    }
                    if let Some(last) = prev
                        && idx <= last
                    {
                        return Err(format!(
                            "Site '{site}' sparse row {r} indices must be strictly ascending."
                        ));
                    }
                    prev = Some(idx);
                    if !val.is_finite() {
                        return Err(format!(
                            "Site '{site}' sparse row {r} contains nonfinite value."
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

fn validate_artifact(artifact: &SpeechLoraArtifact) -> Result<()> {
    if artifact.schema_version != SCHEMA_VERSION {
        return Err("Speech LoRA artifact requires schemaVersion 1.".into());
    }
    if artifact.kind != ARTIFACT_KIND {
        return Err(format!(
            "Speech LoRA artifact kind must be '{ARTIFACT_KIND}'."
        ));
    }
    if artifact.name.trim().is_empty()
        || artifact.name.len() > 128
        || artifact.name.chars().any(char::is_control)
    {
        return Err("Speech LoRA artifact name must be a concise non-empty string.".into());
    }
    if artifact.patches.is_empty() {
        return Err("Speech LoRA artifact must contain at least one patch.".into());
    }
    for (site, patch) in &artifact.patches {
        validate_patch(site, patch)?;
    }
    Ok(())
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
    validate_artifact(&artifact)?;
    Ok((artifact, bytes))
}

fn resolve_artifact_source(
    inline: Option<SpeechLoraArtifact>,
    path: Option<&PathBuf>,
) -> Result<(SpeechLoraArtifact, Vec<u8>)> {
    match (inline, path) {
        (Some(artifact), None) => {
            validate_artifact(&artifact)?;
            let bytes = serde_json::to_vec(&artifact).map_err(|err| err.to_string())?;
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
    crate::fs_guard::write_atomic_bytes(path, bytes).map_err(|err| err.to_string())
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

/// Jacobi eigendecomposition of an `n x n` symmetric matrix (`row-major`).
/// Returns `(eigenvalues, eigenvectors_row_major_by_col)` where column `k` of `vecs`
/// is the unit eigenvector for `eigenvalues[k]`.
fn jacobi_symmetric_eigen(matrix: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = matrix.to_vec();
    let mut v = vec![0.0_f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _sweep in 0..64 {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                max_off = max_off.max(a[p * n + q].abs());
            }
        }
        if max_off <= 1e-15 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() <= 1e-15 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let h = t * apq;
                a[p * n + p] = app - h;
                a[q * n + q] = aqq + h;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[r * n + p];
                        let arq = a[r * n + q];
                        let np = c * arp - s * arq;
                        let nq = s * arp + c * arq;
                        a[r * n + p] = np;
                        a[p * n + r] = np;
                        a[r * n + q] = nq;
                        a[q * n + r] = nq;
                    }
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    let evals = (0..n).map(|i| a[i * n + i].max(0.0)).collect();
    (evals, v)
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
    let (evals_a, vecs_a) = jacobi_symmetric_eigen(&g_a, r);
    let mut sqrt_ga = vec![0.0_f64; r * r];
    for i in 0..r {
        for j in i..r {
            let mut sum = 0.0_f64;
            for (k, &lam) in evals_a.iter().enumerate() {
                sum += lam.sqrt() * vecs_a[i * r + k] * vecs_a[j * r + k];
            }
            sqrt_ga[i * r + j] = sum;
            sqrt_ga[j * r + i] = sum;
        }
    }
    let mut tmp = vec![0.0_f64; r * r];
    for i in 0..r {
        for j in 0..r {
            let mut sum = 0.0_f64;
            for k in 0..r {
                sum += sqrt_ga[i * r + k] * g_b[k * r + j];
            }
            tmp[i * r + j] = sum;
        }
    }
    let mut sym = vec![0.0_f64; r * r];
    for i in 0..r {
        for j in i..r {
            let mut sum = 0.0_f64;
            for k in 0..r {
                sum += tmp[i * r + k] * sqrt_ga[k * r + j];
            }
            sym[i * r + j] = sum;
            sym[j * r + i] = sum;
        }
    }
    let (evals_sym, _) = jacobi_symmetric_eigen(&sym, r);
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
    (
        total_a,
        stored_a,
        nonzero_a,
        a_bytes + b_bytes,
        dense_bytes,
    )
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
        schema_version: SCHEMA_VERSION,
        kind: ARTIFACT_KIND.into(),
        target: request.target,
        name: request.name,
        patches,
    };
    validate_artifact(&artifact)?;
    let bytes = serde_json::to_vec(&artifact).map_err(|err| err.to_string())?;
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
    Fraction { numerator: usize, denominator: usize },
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
    validate_patch(site, &pruned_patch)?;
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
        schema_version: SCHEMA_VERSION,
        kind: ARTIFACT_KIND.into(),
        target: source_artifact.target,
        name: source_artifact.name.clone(),
        patches: pruned_patches,
    };
    validate_artifact(&candidate_artifact)?;
    let candidate_bytes = serde_json::to_vec(&candidate_artifact).map_err(|err| err.to_string())?;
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

/// Inspects, builds, or magnitude-prunes a validated TTS or ASR speech `LoRA` JSON artifact.
///
/// # Errors
/// Rejects malformed requests, invalid factor dimensions/rank, nonfinite coefficients,
/// unsorted/out-of-bounds sparse indices, and unsafe or colliding output paths.
pub fn run(request: Value) -> Result<Value> {
    let parsed: Request = serde_json::from_value(request).map_err(|err| err.to_string())?;
    match parsed {
        Request::Inspect(req) => run_inspect(*req),
        Request::Build(req) => run_build(*req),
        Request::Prune(req) => run_prune(*req),
    }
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
        let built = run(build_req)?;
        assert_eq!(built["published"], false);
        assert_eq!(built["target"], "asr");
        assert!(is_lower_hex(
            built["artifactSha256"].as_str().unwrap_or(""),
            64
        ));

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
}
