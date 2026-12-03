//! Pinned schema, provenance, and path resolution for Orca residual-projection directions.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::{hex, require, unexpanded_variable};

/// Locked byte length for a 5,120-dimensional `F32` residual direction vector.
pub const RESIDUAL_DIRECTION_BYTES: u64 = 20_480;
/// Total transformer/SSM layer count (`0..64`) for the pinned Bonsai/Qwen3.5 architecture.
pub const RESIDUAL_LAYER_COUNT: u8 = 64;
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
            Path::new(r"C:\SwiftBonsai2")
        } else {
            Path::new("/tmp/SwiftBonsai2")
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
            pinned_residual_projection_artifact(Path::new(r"%LOCALAPPDATA%\SwiftBonsai2")).is_err()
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
}
