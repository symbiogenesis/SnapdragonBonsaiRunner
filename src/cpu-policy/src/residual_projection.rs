//! Pinned schema, provenance, and path resolution for Orca residual-projection directions.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::{hex, require, unexpanded_variable};

/// Locked byte length for a 5,120-dimensional `F32` residual direction vector.
pub const RESIDUAL_DIRECTION_BYTES: u64 = 20_480;
/// Expected hidden vector width (`5,120`) for Bonsai 2.5 `SB2STR02` bundles.
pub const RESIDUAL_HIDDEN_DIM: u32 = 5_120;
/// Total transformer/SSM layer count (`0..64`) for the pinned Bonsai/Qwen3.5 architecture.
pub const RESIDUAL_LAYER_COUNT: u8 = 64;
/// Canonical 8-byte binary magic header for `v2` multi-direction steering bundles.
pub const SB2STR02_MAGIC: &[u8; 8] = b"SB2STR02";
/// Supported binary format version for `SB2STR02` steering bundles.
pub const SB2STR02_VERSION: u32 = 2;
/// Fixed byte size of the `SB2STR02` bundle header.
pub const SB2STR02_HEADER_BYTES: usize = 32;
const SB2STR02_MAX_RANK_USIZE: usize = 4;
/// Maximum basis rank (`1..=4`) permitted per layer entry in `SB2STR02`.
pub const MAX_SB2STR02_RANK: u8 = 4;
/// Bounded file size ceiling (`64 MiB`) for `SB2STR02` bundle validation.
pub const MAX_SB2STR02_BYTES: u64 = 64 * 1024 * 1024;
const SB2STR02_UNIT_NORM_TOLERANCE: f64 = 1e-5;
const SB2STR02_ORTHO_TOLERANCE: f64 = 1e-4;
const SB2STR02_FLAG_DEFAULT_NORM_PRESERVING: u32 = 1 << 0;
const SB2STR02_FLAG_HAS_WITHDRAWAL_WINDOW: u32 = 1 << 1;
const SB2STR02_MODE_FLAG_RECTIFIED_HALF_SPACE: u8 = 1 << 0;

/// Kind of residual steering artifact selected for a native launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidualArtifactKind {
    /// Raw `20,480`-byte (`5,120` `f32`) v1 single-direction projection vector.
    V1SingleVector,
    /// Multi-direction, CAST-gated, half-space `SB2STR02` v2 steering bundle.
    V2Bundle,
}

/// Validated metadata summary for an `SB2STR02` v2 residual steering bundle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sb2Str02Summary {
    /// Hidden vector width declared in the header (`5,120`).
    pub dim: u32,
    /// Total decoder layer count declared in the header (`1..=64`).
    pub num_layers: u32,
    /// Number of strictly layer-ascending steering entries (`1..=num_layers`).
    pub entry_count: u32,
    /// Default exact L2 norm-preservation hint from the header flags.
    pub default_norm_preserving: bool,
    /// Adaptive decode-step withdrawal threshold (`0` means disabled).
    pub withdrawal_tokens: u32,
    /// Maximum basis rank observed across entries (`1..=4`).
    pub max_rank: u8,
    /// Whether at least one entry enables a CAST activation gate detector.
    pub has_cast_gate: bool,
    /// Exact validated byte length of the `SB2STR02` payload.
    pub total_bytes: u64,
}

/// Classify raw residual steering bytes as either v1 single vector (`20,480` B) or `SB2STR02` v2 bundle.
///
/// # Errors
/// Rejects payloads that neither start with `SB2STR02` nor match `20,480` bytes.
pub fn detect_residual_artifact_kind(bytes: &[u8]) -> Result<ResidualArtifactKind, String> {
    if bytes.starts_with(SB2STR02_MAGIC) {
        Ok(ResidualArtifactKind::V2Bundle)
    } else if u64::try_from(bytes.len()).ok() == Some(RESIDUAL_DIRECTION_BYTES) {
        Ok(ResidualArtifactKind::V1SingleVector)
    } else {
        Err(format!(
            "Residual steering artifact must be {RESIDUAL_DIRECTION_BYTES} bytes (v1) or begin with SB2STR02 (v2)."
        ))
    }
}

fn take_sb2_slice<'a>(bytes: &'a [u8], cursor: &mut usize, len: usize) -> Result<&'a [u8], String> {
    let end = cursor
        .checked_add(len)
        .ok_or_else(|| "SB2STR02 byte offset overflow.".to_owned())?;
    let slice = bytes
        .get(*cursor..end)
        .ok_or_else(|| "SB2STR02 payload is truncated.".to_owned())?;
    *cursor = end;
    Ok(slice)
}

fn read_sb2_u8(bytes: &[u8], cursor: &mut usize) -> Result<u8, String> {
    let slice = take_sb2_slice(bytes, cursor, 1)?;
    Ok(slice[0])
}

fn read_sb2_u32(bytes: &[u8], cursor: &mut usize) -> Result<u32, String> {
    let slice = take_sb2_slice(bytes, cursor, 4)?;
    let array: [u8; 4] = slice
        .try_into()
        .map_err(|_| "SB2STR02 failed to decode u32.".to_owned())?;
    Ok(u32::from_le_bytes(array))
}

fn read_sb2_f32(bytes: &[u8], cursor: &mut usize) -> Result<f32, String> {
    let slice = take_sb2_slice(bytes, cursor, 4)?;
    let array: [u8; 4] = slice
        .try_into()
        .map_err(|_| "SB2STR02 failed to decode f32.".to_owned())?;
    Ok(f32::from_le_bytes(array))
}

fn validate_sb2_unit_vector_bytes<'a>(
    bytes: &'a [u8],
    cursor: &mut usize,
    dim: usize,
    label: &str,
) -> Result<&'a [u8], String> {
    let byte_len = dim
        .checked_mul(4)
        .ok_or_else(|| format!("SB2STR02 {label} byte count overflow."))?;
    let slice = take_sb2_slice(bytes, cursor, byte_len)?;
    let (chunks, remainder) = slice.as_chunks::<4>();
    if !remainder.is_empty() || chunks.len() != dim {
        return Err(format!("SB2STR02 {label} vector alignment mismatch."));
    }
    let mut norm_sq = 0.0_f64;
    for &word in chunks {
        let val = f32::from_le_bytes(word);
        if !val.is_finite() {
            return Err(format!("SB2STR02 {label} contains nonfinite float."));
        }
        let v64 = f64::from(val);
        norm_sq = f64::mul_add(v64, v64, norm_sq);
    }
    let norm = norm_sq.sqrt();
    if !norm.is_finite() || (norm - 1.0).abs() > SB2STR02_UNIT_NORM_TOLERANCE {
        return Err(format!(
            "SB2STR02 {label} L2 norm deviates more than 1e-5 from 1.0."
        ));
    }
    Ok(slice)
}

fn dot_sb2_vector_bytes(left: &[u8], right: &[u8]) -> Result<f64, String> {
    let (left_chunks, left_rem) = left.as_chunks::<4>();
    let (right_chunks, right_rem) = right.as_chunks::<4>();
    if !left_rem.is_empty() || !right_rem.is_empty() || left_chunks.len() != right_chunks.len() {
        return Err("SB2STR02 basis vector length mismatch.".to_owned());
    }
    let mut dot = 0.0_f64;
    for (&lw, &rw) in left_chunks.iter().zip(right_chunks.iter()) {
        let a = f64::from(f32::from_le_bytes(lw));
        let b = f64::from(f32::from_le_bytes(rw));
        dot = f64::mul_add(a, b, dot);
    }
    Ok(dot)
}

fn validate_sb2str02_bytes_with_limit(
    bytes: &[u8],
    max_bytes: u64,
) -> Result<Sb2Str02Summary, String> {
    let total_bytes =
        u64::try_from(bytes.len()).map_err(|_| "SB2STR02 length exceeds u64.".to_owned())?;
    if total_bytes > max_bytes {
        return Err(format!(
            "SB2STR02 bundle exceeds {max_bytes}-byte ceiling ({total_bytes} bytes)."
        ));
    }
    if bytes.len() < SB2STR02_HEADER_BYTES {
        return Err("SB2STR02 header is truncated.".to_owned());
    }
    let mut cursor = 0_usize;
    let magic = take_sb2_slice(bytes, &mut cursor, 8)?;
    if magic != SB2STR02_MAGIC {
        return Err("Invalid SB2STR02 magic header.".to_owned());
    }
    let version = read_sb2_u32(bytes, &mut cursor)?;
    if version != SB2STR02_VERSION {
        return Err(format!("Unsupported SB2STR02 version {version}."));
    }
    let dim = read_sb2_u32(bytes, &mut cursor)?;
    if dim != RESIDUAL_HIDDEN_DIM {
        return Err(format!(
            "SB2STR02 hidden dimension {dim} != {RESIDUAL_HIDDEN_DIM}."
        ));
    }
    let num_layers = read_sb2_u32(bytes, &mut cursor)?;
    if !(1..=u32::from(RESIDUAL_LAYER_COUNT)).contains(&num_layers) {
        return Err(format!(
            "SB2STR02 num_layers {num_layers} must be in 1..={RESIDUAL_LAYER_COUNT}."
        ));
    }
    let entry_count = read_sb2_u32(bytes, &mut cursor)?;
    if entry_count == 0 || entry_count > num_layers {
        return Err("SB2STR02 entry_count must be in 1..=num_layers.".to_owned());
    }
    let flags = read_sb2_u32(bytes, &mut cursor)?;
    let withdrawal_tokens = read_sb2_u32(bytes, &mut cursor)?;
    if (flags & !(SB2STR02_FLAG_DEFAULT_NORM_PRESERVING | SB2STR02_FLAG_HAS_WITHDRAWAL_WINDOW)) != 0
    {
        return Err("SB2STR02 contains reserved header flags.".to_owned());
    }
    let default_norm_preserving = (flags & SB2STR02_FLAG_DEFAULT_NORM_PRESERVING) != 0;
    let has_withdrawal_window = (flags & SB2STR02_FLAG_HAS_WITHDRAWAL_WINDOW) != 0;
    if (!has_withdrawal_window && withdrawal_tokens != 0)
        || (has_withdrawal_window && withdrawal_tokens == 0)
    {
        return Err(
            "SB2STR02 withdrawal_tokens disagrees with has_withdrawal_window flag.".to_owned(),
        );
    }

    let dim_usize = usize::try_from(dim).map_err(|_| "SB2STR02 dim exceeds usize.".to_owned())?;
    let mut prev_layer: Option<u32> = None;
    let mut max_rank = 0_u8;
    let mut has_any_cast_gate = false;

    for _ in 0..entry_count {
        let layer_idx = read_sb2_u32(bytes, &mut cursor)?;
        if layer_idx >= num_layers {
            return Err("SB2STR02 entry layer_idx >= num_layers.".to_owned());
        }
        if prev_layer.is_some_and(|prev| layer_idx <= prev) {
            return Err("SB2STR02 entry layer_idx must be strictly ascending.".to_owned());
        }
        prev_layer = Some(layer_idx);

        let site_mask = read_sb2_u8(bytes, &mut cursor)?;
        if !(1..=15).contains(&site_mask) {
            return Err("SB2STR02 entry site_mask must be in 1..=15.".to_owned());
        }
        let rank = read_sb2_u8(bytes, &mut cursor)?;
        if !(1..=MAX_SB2STR02_RANK).contains(&rank) {
            return Err("SB2STR02 entry rank must be in 1..=4.".to_owned());
        }
        max_rank = max_rank.max(rank);
        let has_cast_gate = read_sb2_u8(bytes, &mut cursor)?;
        if has_cast_gate > 1 {
            return Err("SB2STR02 entry has_cast_gate must be 0 or 1.".to_owned());
        }
        let mode_flags = read_sb2_u8(bytes, &mut cursor)?;
        if (mode_flags & !SB2STR02_MODE_FLAG_RECTIFIED_HALF_SPACE) != 0 {
            return Err("SB2STR02 entry contains reserved mode_flags.".to_owned());
        }
        let rectified_half_space = (mode_flags & SB2STR02_MODE_FLAG_RECTIFIED_HALF_SPACE) != 0;
        let cast_threshold = read_sb2_f32(bytes, &mut cursor)?;
        if !cast_threshold.is_finite() {
            return Err("SB2STR02 entry cast_threshold must be finite.".to_owned());
        }
        if has_cast_gate == 0 && cast_threshold.to_bits() != 0 {
            return Err(
                "SB2STR02 entry cast_threshold must be +0.0 when has_cast_gate == 0.".to_owned(),
            );
        }

        for _ in 0..rank {
            let alpha = read_sb2_f32(bytes, &mut cursor)?;
            if !alpha.is_finite() || !(0.0..=2.0).contains(&alpha) {
                return Err("SB2STR02 entry alpha must be finite and within 0..=2.".to_owned());
            }
        }
        for _ in 0..rank {
            let threshold = read_sb2_f32(bytes, &mut cursor)?;
            if !threshold.is_finite() {
                return Err("SB2STR02 entry threshold must be finite.".to_owned());
            }
            if rectified_half_space && threshold < 0.0 {
                return Err(
                    "SB2STR02 entry rectified half-space threshold must be >= 0.0.".to_owned(),
                );
            }
        }

        let rank_usize = usize::from(rank);
        let mut basis_slices: [&[u8]; SB2STR02_MAX_RANK_USIZE] = [&[]; SB2STR02_MAX_RANK_USIZE];
        for slot in &mut basis_slices[..rank_usize] {
            *slot = validate_sb2_unit_vector_bytes(bytes, &mut cursor, dim_usize, "basis")?;
        }
        for i in 0..rank_usize {
            for j in (i + 1)..rank_usize {
                let dot = dot_sb2_vector_bytes(basis_slices[i], basis_slices[j])?;
                if !dot.is_finite() || dot.abs() > SB2STR02_ORTHO_TOLERANCE {
                    return Err(
                        "SB2STR02 basis vectors must be pairwise orthogonal (|d_i . d_j| <= 1e-4)."
                            .to_owned(),
                    );
                }
            }
        }
        if has_cast_gate == 1 {
            has_any_cast_gate = true;
            validate_sb2_unit_vector_bytes(bytes, &mut cursor, dim_usize, "cast_detector")?;
        }
    }

    if cursor != bytes.len() {
        return Err("SB2STR02 contains trailing bytes.".to_owned());
    }

    Ok(Sb2Str02Summary {
        dim,
        num_layers,
        entry_count,
        default_norm_preserving,
        withdrawal_tokens,
        max_rank,
        has_cast_gate: has_any_cast_gate,
        total_bytes,
    })
}

/// Validate a pure-Rust `SB2STR02` v2 multi-direction steering bundle payload.
///
/// Enforces magic `SB2STR02`, version `2`, hidden dim `5120`, layer count `1..=64`,
/// strictly ascending unique layer indices `0..64`, rank `1..=4`, `site_mask` `1..=15`,
/// finite unit-norm directions (`<= 1e-5`), pairwise orthogonality (`<= 1e-4`),
/// optional CAST vector/threshold, exact payload byte length, and the `64 MiB` ceiling.
///
/// # Errors
/// Rejects any header, entry, numeric, orthogonality, alignment, or byte-length violation.
pub fn validate_sb2str02_bytes(bytes: &[u8]) -> Result<Sb2Str02Summary, String> {
    validate_sb2str02_bytes_with_limit(bytes, MAX_SB2STR02_BYTES)
}
/// Inclusive lower layer index for the mid-late surgical steering band (`24..=47`).
pub const SURGICAL_LAYER_MIN: u8 = 24;
/// Inclusive upper layer index for the mid-late surgical steering band (`24..=47`).
pub const SURGICAL_LAYER_MAX: u8 = 47;
/// Inclusive lower layer index for the late peak steering band (`40..=63`).
pub const LATE_PEAK_LAYER_MIN: u8 = 40;
/// Inclusive upper layer index for the late peak steering band (`40..=63`).
pub const LATE_PEAK_LAYER_MAX: u8 = 63;
/// Maximum admitted half-space activation threshold (`0.0..=1000.0`).
pub const MAX_RESIDUAL_THRESHOLD: f32 = 1000.0;

/// Validate optional inclusive `[layer_min, layer_max]` bounds against `0..RESIDUAL_LAYER_COUNT`.
#[must_use]
pub const fn valid_residual_layer_band(layer_min: Option<u8>, layer_max: Option<u8>) -> bool {
    match (layer_min, layer_max) {
        (Some(lo), Some(hi)) => lo < RESIDUAL_LAYER_COUNT && hi < RESIDUAL_LAYER_COUNT && lo <= hi,
        (Some(lo), None) => lo < RESIDUAL_LAYER_COUNT,
        (None, Some(hi)) => hi < RESIDUAL_LAYER_COUNT,
        (None, None) => true,
    }
}

/// Validate an optional half-space steering activation threshold (`0.0..=1000.0`), rejecting `-0.0` and non-finite values.
#[must_use]
pub fn valid_residual_threshold(threshold: f32) -> bool {
    threshold.is_finite()
        && (0.0..=MAX_RESIDUAL_THRESHOLD).contains(&threshold)
        && !(threshold == 0.0 && threshold.is_sign_negative())
}

const PINNED_DIRECTION_LOCK: &str = include_str!("../../../config/swift-lora.direction.json");

/// Immutable remote source provenance for the pinned Orca `refusal_dir_fp32.bin` direction.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ResidualProjectionDirection {
    /// Immutable `owner/name` repository identifier.
    pub repository: String,
    /// Lowercase 40-character hexadecimal Git revision hash.
    pub revision: String,
    /// Repository-relative POSIX path to the direction binary.
    pub path: String,
    /// Plain `.bin` filename matching the final segment of `path`.
    pub filename: String,
    /// Exact locked byte length (`20_480`).
    pub bytes: u64,
    /// Lowercase 64-hex `SHA-256` digest of the direction binary.
    pub sha256: String,
    /// Exact immutable HTTPS download URL matching `repository`, `revision`, and `path`.
    pub url: String,
    /// Short ASCII license identifier (for example `"Apache-2.0"`).
    pub license: String,
    /// Human-readable element format description.
    pub format: String,
}

/// Offline comparison metadata preserved from the original adapter lock audit contract.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ResidualProjectionComparison {
    /// Related LoRA adapter lock path.
    pub adapter_lock: String,
    /// Comparison operation label.
    pub operation: String,
    /// Basis-equivalence summary string.
    pub equation: String,
    /// Whether raw authoring inputs were independently qualified.
    pub authoring_provenance_qualified: bool,
    /// Whether native writer ordering was independently qualified.
    pub writer_basis_qualified: bool,
    /// Whether defaults may change from audit comparison alone.
    pub default_may_change: bool,
    /// Audit qualification scope note.
    pub scope: String,
}

/// Runtime projection defaults and scale bounds layered onto verified native Swift sessions.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ResidualProjectionRuntimePolicy {
    /// Whether Bonsai 2.5 native launches enable non-zero projection by default.
    pub default_enabled: bool,
    /// Whether NariQ native launches enable non-zero projection by default (kept `false` until vetted).
    pub default_enabled_nariq: bool,
    /// Recommended inference strength in tenths (`0..=20`, where `10` = `1.0`).
    pub default_scale_tenths: u8,
    /// Whether exact L2 norm preservation is enabled by default when projection is active.
    pub default_norm_preserving: bool,
    /// Admitted integer scale bounds `[min, max]` (`[0, 2]`).
    pub scale_range: [u8; 2],
    /// Concise empirical status note.
    pub notes: String,
}

/// Parsed schema of `config/swift-lora.direction.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ResidualProjectionLock {
    /// Lock schema version (`1`).
    pub schema_version: u32,
    /// Pinned remote direction binary identity.
    pub direction: ResidualProjectionDirection,
    /// Preserved offline comparison metadata.
    pub comparison: ResidualProjectionComparison,
    /// Runtime projection toggle and default scaling policy.
    pub runtime_projection: ResidualProjectionRuntimePolicy,
}

/// Resolved external storage path and immutable identity for the pinned Orca direction binary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidualProjectionArtifact {
    /// Lexical target file path inside `data/directions/<sha256>/<filename>`.
    pub path: PathBuf,
    /// Exact locked byte length (`20_480`).
    pub bytes: u64,
    /// Lowercase 64-hex `SHA-256` digest of the direction file.
    pub sha256: String,
    /// Immutable HTTPS download URL.
    pub url: String,
    /// Pinned `.bin` filename.
    pub filename: String,
    /// Short ASCII license identifier.
    pub license: String,
    /// Whether Bonsai 2.5 launches default residual projection ON.
    pub default_enabled: bool,
    /// Whether NariQ launches default residual projection ON (kept `false` until vetted).
    pub default_enabled_nariq: bool,
    /// Default inference scale in tenths (`0..=20`) when enabled.
    pub default_scale_tenths: u8,
    /// Whether exact L2 norm preservation is enabled by default.
    pub default_norm_preserving: bool,
    /// Validated integer scale range `[min, max]` (`[0, 2]`).
    pub scale_range: [u8; 2],
}

impl ResidualProjectionArtifact {
    /// Whether NariQ native launches enable residual projection by default (`false` until vetted).
    #[must_use]
    pub const fn default_enabled_for_nariq(&self) -> bool {
        self.default_enabled_nariq
    }

    /// Effective default inference scale in tenths (`0..=20`), gated by `enabled`.
    #[must_use]
    pub const fn effective_default_scale_tenths(&self, enabled: bool) -> u8 {
        if !enabled {
            0
        } else if self.default_scale_tenths <= 20 {
            self.default_scale_tenths
        } else {
            0
        }
    }

    /// Effective default inference scale as `f64`, gated by `enabled`.
    #[must_use]
    pub fn effective_default_scale_f64(&self, enabled: bool) -> f64 {
        f64::from(self.effective_default_scale_tenths(enabled)) / 10.0
    }

    /// Effective default inference scale as `f32`, gated by `enabled`.
    #[must_use]
    pub fn effective_default_scale_f32(&self, enabled: bool) -> f32 {
        f32::from(self.effective_default_scale_tenths(enabled)) / 10.0
    }
}

fn atom(value: &str) -> bool {
    !value.is_empty()
        && value != "."
        && value != ".."
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"_.-".contains(&byte))
}

fn validate_data_dir(data: &Path) -> Result<(), String> {
    let data_text = data.to_str().ok_or("Invalid data directory.")?;
    require(
        data.is_absolute() && !data_text.contains('\0') && !unexpanded_variable(data_text),
        "An expanded absolute data directory is required.",
    )
}

/// Parse and validate a [`ResidualProjectionLock`] JSON document.
///
/// # Errors
/// Rejects malformed JSON, unsupported schema versions, invalid direction byte
/// lengths or `SHA-256` digests, drifted GitHub raw URLs, invalid scale bounds,
/// or `defaultScaleTenths > 20`.
pub fn parse_residual_projection_lock(json: &str) -> Result<ResidualProjectionLock, String> {
    let lock: ResidualProjectionLock = serde_json::from_str(json)
        .map_err(|_| "Invalid Orca residual projection lock JSON.".to_owned())?;
    require(
        lock.schema_version == 1,
        "Unsupported residual projection lock schema version.",
    )?;
    let dir = &lock.direction;
    let valid_repo = dir
        .repository
        .split_once('/')
        .is_some_and(|(owner, name)| atom(owner) && atom(name));
    require(
        valid_repo,
        "Residual direction repository must be owner/name using safe ASCII atoms.",
    )?;
    require(
        hex(&dir.revision, 40),
        "Residual direction revision must be a lowercase 40-hex commit hash.",
    )?;
    require(
        atom(&dir.filename) && dir.filename.ends_with(".bin"),
        "Residual direction filename must be a plain .bin filename.",
    )?;
    let valid_path = !dir.path.is_empty()
        && !dir.path.contains('\\')
        && !dir.path.starts_with('/')
        && !dir.path.ends_with('/')
        && dir.path.split('/').all(atom)
        && dir.path.rsplit('/').next() == Some(dir.filename.as_str());
    require(
        valid_path,
        "Residual direction path must be a relative POSIX path ending in filename.",
    )?;
    require(
        dir.bytes == RESIDUAL_DIRECTION_BYTES,
        "Residual direction bytes must equal 20480 (5120 F32 values).",
    )?;
    require(
        hex(&dir.sha256, 64),
        "Residual direction sha256 must be a lowercase 64-hex digest.",
    )?;
    let expected_url = format!(
        "https://raw.githubusercontent.com/{}/{}/{}",
        dir.repository, dir.revision, dir.path
    );
    require(
        dir.url == expected_url,
        "Residual direction URL disagrees with repository, revision, and path.",
    )?;
    require(
        !dir.license.trim().is_empty()
            && dir.license.len() <= 64
            && dir
                .license
                .bytes()
                .all(|byte| (0x20..=0x7e).contains(&byte)),
        "Residual direction license must be non-empty printable ASCII (<= 64 bytes).",
    )?;

    let policy = &lock.runtime_projection;
    require(
        policy.scale_range == [0, 2],
        "Residual projection scaleRange must equal [0, 2].",
    )?;
    require(
        policy.default_scale_tenths <= 20,
        "Residual projection defaultScaleTenths must be within 0..=20.",
    )?;
    if policy.default_enabled || policy.default_enabled_nariq {
        require(
            (1..=20).contains(&policy.default_scale_tenths),
            "Default-enabled residual projection requires defaultScaleTenths within 1..=20.",
        )?;
    }
    Ok(lock)
}

/// Resolve and validate the compiled pinned Orca residual projection artifact against `data`.
///
/// Maps storage lexically to `data/directions/<sha256>/refusal_dir_fp32.bin`. This performs
/// no filesystem I/O, network access, or model loading.
///
/// # Errors
/// Rejects relative, NUL-containing, or unexpanded `data` paths or an invalid compiled lock.
pub fn pinned_residual_projection_artifact(
    data: &Path,
) -> Result<ResidualProjectionArtifact, String> {
    validate_data_dir(data)?;
    let lock = parse_residual_projection_lock(PINNED_DIRECTION_LOCK)?;
    let path: PathBuf = data
        .join("directions")
        .join(&lock.direction.sha256)
        .join(&lock.direction.filename);
    Ok(ResidualProjectionArtifact {
        path,
        bytes: lock.direction.bytes,
        sha256: lock.direction.sha256,
        url: lock.direction.url,
        filename: lock.direction.filename,
        license: lock.direction.license,
        default_enabled: lock.runtime_projection.default_enabled,
        default_enabled_nariq: lock.runtime_projection.default_enabled_nariq,
        default_scale_tenths: lock.runtime_projection.default_scale_tenths,
        default_norm_preserving: lock.runtime_projection.default_norm_preserving,
        scale_range: lock.runtime_projection.scale_range,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_pinned_residual_projection_artifact_and_nariq_opt_in() -> Result<(), String> {
        let data = if cfg!(windows) {
            Path::new(r"C:\SnapdragonBonsai")
        } else {
            Path::new("/tmp/SnapdragonBonsai")
        };
        let artifact = pinned_residual_projection_artifact(data)?;
        assert_eq!(artifact.bytes, 20_480);
        assert_eq!(
            artifact.sha256,
            "06ab5afef2529d9302748507c85913d55dff53b7b739ccc98d8db7716ebd36b2"
        );
        assert_eq!(artifact.filename, "refusal_dir_fp32.bin");
        assert_eq!(
            artifact.path,
            data.join("directions")
                .join(&artifact.sha256)
                .join("refusal_dir_fp32.bin")
        );
        assert!(!artifact.default_enabled);
        assert!(!artifact.default_enabled_for_nariq());
        assert_eq!(artifact.default_scale_tenths, 10);
        assert!(artifact.default_norm_preserving);
        assert_eq!(artifact.scale_range, [0, 2]);
        assert_eq!(artifact.effective_default_scale_tenths(false), 0);
        assert_eq!(artifact.effective_default_scale_tenths(true), 10);
        assert!((artifact.effective_default_scale_f64(true) - 1.0).abs() < f64::EPSILON);
        Ok(())
    }

    #[test]
    fn rejects_relative_unexpanded_data_dirs_and_lock_drift() {
        assert!(pinned_residual_projection_artifact(Path::new("relative-data")).is_err());
        assert!(
            pinned_residual_projection_artifact(Path::new(r"%LOCALAPPDATA%\SnapdragonBonsai"))
                .is_err()
        );

        let sha = "06ab5afef2529d9302748507c85913d55dff53b7b739ccc98d8db7716ebd36b2";
        let drifted = [
            PINNED_DIRECTION_LOCK.replace("20480", "20484"),
            PINNED_DIRECTION_LOCK.replace(sha, &"A".repeat(64)),
            PINNED_DIRECTION_LOCK.replace("raw.githubusercontent.com", "example.com"),
            PINNED_DIRECTION_LOCK.replace("[0, 2]", "[0, 4]"),
            PINNED_DIRECTION_LOCK
                .replace(r#""defaultScaleTenths": 10"#, r#""defaultScaleTenths": 21"#),
            PINNED_DIRECTION_LOCK
                .replace(r#""defaultEnabled": false"#, r#""defaultEnabled": true"#)
                .replace(r#""defaultScaleTenths": 10"#, r#""defaultScaleTenths": 0"#),
        ];
        for candidate in drifted {
            assert!(
                parse_residual_projection_lock(&candidate).is_err(),
                "expected lock drift failure for: {candidate}"
            );
        }
    }

    #[test]
    fn validates_residual_layer_bands_and_thresholds() {
        assert_eq!(RESIDUAL_LAYER_COUNT, 64);
        assert_eq!((SURGICAL_LAYER_MIN, SURGICAL_LAYER_MAX), (24, 47));
        assert_eq!((LATE_PEAK_LAYER_MIN, LATE_PEAK_LAYER_MAX), (40, 63));
        assert!((MAX_RESIDUAL_THRESHOLD - 1000.0).abs() < f32::EPSILON);

        for (min, max) in [
            (None, None),
            (Some(0), Some(63)),
            (Some(SURGICAL_LAYER_MIN), Some(SURGICAL_LAYER_MAX)),
            (Some(LATE_PEAK_LAYER_MIN), Some(LATE_PEAK_LAYER_MAX)),
            (Some(32), Some(32)),
            (Some(0), None),
            (None, Some(63)),
        ] {
            assert!(
                valid_residual_layer_band(min, max),
                "expected valid band ({min:?}, {max:?})"
            );
        }
        for (min, max) in [
            (Some(64), None),
            (None, Some(64)),
            (Some(24), Some(64)),
            (Some(48), Some(47)),
            (Some(63), Some(0)),
        ] {
            assert!(
                !valid_residual_layer_band(min, max),
                "expected invalid band ({min:?}, {max:?})"
            );
        }

        for threshold in [0.0_f32, 0.05, 1.0, 1000.0] {
            assert!(
                valid_residual_threshold(threshold),
                "expected valid threshold {threshold}"
            );
        }
        for threshold in [
            -0.0_f32,
            -0.001,
            1000.001,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            assert!(
                !valid_residual_threshold(threshold),
                "expected invalid threshold {threshold}"
            );
        }
    }

    struct TestEntrySpec {
        layer_idx: u32,
        site_mask: u8,
        rank: u8,
        has_cast_gate: u8,
        mode_flags: u8,
        cast_threshold: f32,
        alphas: Vec<f32>,
        thresholds: Vec<f32>,
        basis_axes: Vec<usize>,
        cast_axis: Option<usize>,
    }

    fn unit_axis(dim: usize, axis: usize) -> Vec<f32> {
        let mut out = vec![0.0_f32; dim];
        out[axis] = 1.0;
        out
    }

    fn build_test_sb2str02(
        dim: u32,
        num_layers: u32,
        entry_count: u32,
        flags: u32,
        withdrawal_tokens: u32,
        entries: &[TestEntrySpec],
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(SB2STR02_MAGIC);
        out.extend_from_slice(&SB2STR02_VERSION.to_le_bytes());
        out.extend_from_slice(&dim.to_le_bytes());
        out.extend_from_slice(&num_layers.to_le_bytes());
        out.extend_from_slice(&entry_count.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&withdrawal_tokens.to_le_bytes());

        let dim_usize = usize::try_from(dim).unwrap_or(0);
        for entry in entries {
            out.extend_from_slice(&entry.layer_idx.to_le_bytes());
            out.push(entry.site_mask);
            out.push(entry.rank);
            out.push(entry.has_cast_gate);
            out.push(entry.mode_flags);
            out.extend_from_slice(&entry.cast_threshold.to_le_bytes());
            for &alpha in &entry.alphas {
                out.extend_from_slice(&alpha.to_le_bytes());
            }
            for &threshold in &entry.thresholds {
                out.extend_from_slice(&threshold.to_le_bytes());
            }
            for &axis in &entry.basis_axes {
                for val in unit_axis(dim_usize, axis) {
                    out.extend_from_slice(&val.to_le_bytes());
                }
            }
            if let Some(cast_axis) = entry.cast_axis {
                for val in unit_axis(dim_usize, cast_axis) {
                    out.extend_from_slice(&val.to_le_bytes());
                }
            }
        }
        out
    }

    #[test]
    fn validates_sb2str02_bundles_and_classifies_v1_vs_v2() -> Result<(), String> {
        let v1_bytes = vec![0_u8; 20_480];
        assert_eq!(
            detect_residual_artifact_kind(&v1_bytes)?,
            ResidualArtifactKind::V1SingleVector
        );
        assert!(detect_residual_artifact_kind(&[0_u8; 20_484]).is_err());

        let valid = build_test_sb2str02(
            5_120,
            64,
            2,
            SB2STR02_FLAG_DEFAULT_NORM_PRESERVING | SB2STR02_FLAG_HAS_WITHDRAWAL_WINDOW,
            12,
            &[
                TestEntrySpec {
                    layer_idx: 24,
                    site_mask: 14,
                    rank: 2,
                    has_cast_gate: 1,
                    mode_flags: SB2STR02_MODE_FLAG_RECTIFIED_HALF_SPACE,
                    cast_threshold: 0.35,
                    alphas: vec![1.0, 0.75],
                    thresholds: vec![0.0, 0.15],
                    basis_axes: vec![0, 1],
                    cast_axis: Some(2),
                },
                TestEntrySpec {
                    layer_idx: 63,
                    site_mask: 15,
                    rank: 4,
                    has_cast_gate: 0,
                    mode_flags: 0,
                    cast_threshold: 0.0,
                    alphas: vec![0.0, 0.5, 1.0, 2.0],
                    thresholds: vec![-0.25, 0.0, 0.1, 1.0],
                    basis_axes: vec![10, 11, 12, 13],
                    cast_axis: None,
                },
            ],
        );

        assert_eq!(
            detect_residual_artifact_kind(&valid)?,
            ResidualArtifactKind::V2Bundle
        );
        let summary = validate_sb2str02_bytes(&valid)?;
        assert_eq!(
            summary,
            Sb2Str02Summary {
                dim: 5_120,
                num_layers: 64,
                entry_count: 2,
                default_norm_preserving: true,
                withdrawal_tokens: 12,
                max_rank: 4,
                has_cast_gate: true,
                total_bytes: u64::try_from(valid.len()).map_err(|_| "len".to_owned())?,
            }
        );

        // Size ceiling check rejects payloads larger than the configured maximum.
        let ceiling = u64::try_from(valid.len() - 1).map_err(|_| "len".to_owned())?;
        assert!(validate_sb2str02_bytes_with_limit(&valid, ceiling).is_err());
        Ok(())
    }

    #[test]
    fn rejects_malformed_sb2str02_headers_entries_norms_and_orthogonality() {
        let base_entry = || TestEntrySpec {
            layer_idx: 10,
            site_mask: 14,
            rank: 2,
            has_cast_gate: 0,
            mode_flags: SB2STR02_MODE_FLAG_RECTIFIED_HALF_SPACE,
            cast_threshold: 0.0,
            alphas: vec![1.0, 0.8],
            thresholds: vec![0.0, 0.25],
            basis_axes: vec![0, 1],
            cast_axis: None,
        };
        let valid_single = build_test_sb2str02(5_120, 64, 1, 0, 0, &[base_entry()]);
        assert!(validate_sb2str02_bytes(&valid_single).is_ok());

        // Truncated header, truncated payload, trailing byte.
        assert!(validate_sb2str02_bytes(&valid_single[..16]).is_err());
        assert!(validate_sb2str02_bytes(&valid_single[..valid_single.len() - 4]).is_err());
        let mut with_trailing = valid_single.clone();
        with_trailing.push(0);
        assert!(validate_sb2str02_bytes(&with_trailing).is_err());

        // Wrong magic and version.
        let mut bad_magic = valid_single.clone();
        bad_magic[7] = b'1';
        assert!(validate_sb2str02_bytes(&bad_magic).is_err());
        let mut bad_version = valid_single.clone();
        bad_version[8..12].copy_from_slice(&1_u32.to_le_bytes());
        assert!(validate_sb2str02_bytes(&bad_version).is_err());

        // Hidden dim != 5120, num_layers == 0 or > 64, entry_count == 0 or > num_layers.
        for candidate in [
            build_test_sb2str02(4_096, 64, 1, 0, 0, &[base_entry()]),
            build_test_sb2str02(5_120, 0, 1, 0, 0, &[base_entry()]),
            build_test_sb2str02(5_120, 65, 1, 0, 0, &[base_entry()]),
            build_test_sb2str02(5_120, 64, 0, 0, 0, &[]),
            build_test_sb2str02(
                5_120,
                1,
                2,
                0,
                0,
                &[
                    TestEntrySpec {
                        layer_idx: 0,
                        ..base_entry()
                    },
                    TestEntrySpec {
                        layer_idx: 1,
                        ..base_entry()
                    },
                ],
            ),
        ] {
            assert!(validate_sb2str02_bytes(&candidate).is_err());
        }

        // Reserved header flags & withdrawal mismatch.
        for (flags, withdrawal) in [(0b100, 0), (0b10, 0), (0, 5)] {
            let candidate = build_test_sb2str02(5_120, 64, 1, flags, withdrawal, &[base_entry()]);
            assert!(validate_sb2str02_bytes(&candidate).is_err());
        }

        // Duplicate/descending layers, out-of-range layer, invalid site_mask, rank, cast gate, mode_flags.
        for bad_entries in [
            vec![
                TestEntrySpec {
                    layer_idx: 10,
                    ..base_entry()
                },
                TestEntrySpec {
                    layer_idx: 10,
                    ..base_entry()
                },
            ],
            vec![
                TestEntrySpec {
                    layer_idx: 20,
                    ..base_entry()
                },
                TestEntrySpec {
                    layer_idx: 10,
                    ..base_entry()
                },
            ],
            vec![TestEntrySpec {
                layer_idx: 64,
                ..base_entry()
            }],
            vec![TestEntrySpec {
                site_mask: 0,
                ..base_entry()
            }],
            vec![TestEntrySpec {
                site_mask: 16,
                ..base_entry()
            }],
            vec![TestEntrySpec {
                rank: 0,
                alphas: vec![],
                thresholds: vec![],
                basis_axes: vec![],
                ..base_entry()
            }],
            vec![TestEntrySpec {
                rank: 5,
                alphas: vec![1.0; 5],
                thresholds: vec![0.0; 5],
                basis_axes: vec![0, 1, 2, 3, 4],
                ..base_entry()
            }],
            vec![TestEntrySpec {
                has_cast_gate: 2,
                ..base_entry()
            }],
            vec![TestEntrySpec {
                mode_flags: 2,
                ..base_entry()
            }],
            vec![TestEntrySpec {
                cast_threshold: -0.0,
                ..base_entry()
            }],
            vec![TestEntrySpec {
                cast_threshold: 0.1,
                ..base_entry()
            }],
            vec![TestEntrySpec {
                has_cast_gate: 1,
                cast_threshold: f32::NAN,
                cast_axis: Some(2),
                ..base_entry()
            }],
            vec![TestEntrySpec {
                alphas: vec![2.01, 1.0],
                ..base_entry()
            }],
            vec![TestEntrySpec {
                alphas: vec![-0.01, 1.0],
                ..base_entry()
            }],
            vec![TestEntrySpec {
                thresholds: vec![-0.01, 0.0],
                ..base_entry()
            }],
            vec![TestEntrySpec {
                thresholds: vec![f32::INFINITY, 0.0],
                ..base_entry()
            }],
        ] {
            let count = u32::try_from(bad_entries.len()).unwrap_or(0);
            let candidate = build_test_sb2str02(5_120, 64, count, 0, 0, &bad_entries);
            assert!(validate_sb2str02_bytes(&candidate).is_err());
        }

        // Non-orthogonal basis vectors (same axis 0 and 0 -> dot = 1.0 > 1e-4).
        let non_ortho = build_test_sb2str02(
            5_120,
            64,
            1,
            0,
            0,
            &[TestEntrySpec {
                basis_axes: vec![0, 0],
                ..base_entry()
            }],
        );
        assert!(validate_sb2str02_bytes(&non_ortho).is_err());

        // Non-unit basis vector (deviates > 1e-5).
        let mut non_unit = valid_single.clone();
        // First float of basis[0]: offset = 32 (header) + 12 (entry hdr) + 2*4 (alphas) + 2*4 (thresholds) = 60.
        non_unit[60..64].copy_from_slice(&1.0001_f32.to_le_bytes());
        assert!(validate_sb2str02_bytes(&non_unit).is_err());

        // Nonfinite basis float.
        let mut nonfinite = valid_single;
        nonfinite[60..64].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(validate_sb2str02_bytes(&nonfinite).is_err());

        // Non-unit cast detector.
        let mut bad_cast = build_test_sb2str02(
            5_120,
            64,
            1,
            0,
            0,
            &[TestEntrySpec {
                has_cast_gate: 1,
                cast_threshold: 0.25,
                cast_axis: Some(2),
                ..base_entry()
            }],
        );
        // cast_detector starts at end - 5120*4; element 2 is at + 8.
        let cast_start = bad_cast.len() - 5_120 * 4;
        bad_cast[cast_start + 8..cast_start + 12].copy_from_slice(&0.5_f32.to_le_bytes());
        assert!(validate_sb2str02_bytes(&bad_cast).is_err());
    }
}
