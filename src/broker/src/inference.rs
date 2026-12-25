//! Compiled release identity for the independently built inference server.
#![expect(
    clippy::redundant_pub_crate,
    reason = "Explicit parent scope keeps these implementation helpers private."
)]

use std::{
    path::{Path, PathBuf},
    sync::LazyLock,
};

use bonsai_artifacts::VerifiedFile;
use serde::Deserialize;

use crate::{Object, launcher::LaunchError};

const LOCK: &str = include_str!("../../../config/prism-inference.lock.json");
pub(super) const TEMPLATE_SHA256: &str =
    "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041";
pub(super) const MMPROJ_SHA256: &str =
    "6807ede61d570bb86ba34b756a0fa109edc33668604de867c6ea6d8f1d631903";

fn parse_enum<T: Copy>(
    value: Option<&std::ffi::OsStr>,
    variants: &[(&str, T)],
) -> Result<T, LaunchError> {
    let raw = value.and_then(std::ffi::OsStr::to_str);
    variants
        .iter()
        .find_map(|(name, variant)| (raw == Some(*name)).then_some(*variant))
        .ok_or(LaunchError::Arguments)
}

pub(super) use bonsai_cpu_policy::chat_startup::{
    CpuFamily, CpuPrefillGdn, KvCache, Placement, PromptReuse as PromptReuseMode, SpeculationType,
};
pub(super) use bonsai_cpu_policy::hardware::{AcceleratorTrialOptions, SpeculativeMode};

pub(super) fn parse_startup_choice<T>(
    value: Option<&std::ffi::OsStr>,
    parse: impl FnOnce(&str) -> Option<T>,
) -> Result<T, LaunchError> {
    value
        .and_then(std::ffi::OsStr::to_str)
        .and_then(parse)
        .ok_or(LaunchError::Arguments)
}

pub(super) fn select_placement(
    native: bool,
    requested: Option<Placement>,
) -> Result<Placement, LaunchError> {
    if !native {
        return requested.map_or(Ok(Placement::Auto), |_| Err(LaunchError::Arguments));
    }
    Ok(requested.unwrap_or_default())
}

pub(super) fn select_kv_cache(
    native: bool,
    requested: Option<KvCache>,
    placement: Placement,
) -> Result<Option<KvCache>, LaunchError> {
    if !native {
        return if requested.is_some() {
            Err(LaunchError::Arguments)
        } else {
            Ok(None)
        };
    }
    if placement == Placement::Vulkan {
        return match requested {
            None | Some(KvCache::F16) => Ok(Some(KvCache::F16)),
            Some(_) => Err(LaunchError::Arguments),
        };
    }
    if requested == Some(KvCache::Rsq4K3v) {
        Err(LaunchError::NativeRuntime)
    } else {
        Ok(Some(requested.unwrap_or(KvCache::Rsq4Kvf)))
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ReleasePin {
    schema_version: u8,
    package: String,
    version: String,
    repository: String,
    commit: String,
    target: String,
    release: String,
    asset: Object<Asset>,
    files: Vec<Object<File>>,
    #[serde(rename = "Source")]
    source: Object<Source>,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase", deny_unknown_fields)]
struct Source {
    repository: String,
    commit: String,
    url: String,
    bytes: u64,
    sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Asset {
    filename: String,
    url: String,
    bytes: u64,
    sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    name: String,
    bytes: u64,
    sha256: String,
}

fn is_lower_hex(value: &str, length: usize) -> bool {
    crate::configuration::is_lower_hex(value.as_bytes(), length)
}

fn parse_release_pin(input: &str) -> Result<ReleasePin, LaunchError> {
    let Object(release): Object<ReleasePin> =
        serde_json::from_str(input).map_err(|_| LaunchError::Artifacts)?;
    let filename = format!("prism-inference-{}-{}.zip", release.version, release.target);
    if release.schema_version != 1
        || release.package != "prism-inference"
        || release.repository != "https://github.com/symbiogenesis/prism-inference"
        || release.target != "aarch64-pc-windows-msvc"
        || release.version.is_empty()
        || !release
            .version
            .bytes()
            .all(|byte| byte.is_ascii_digit() || byte == b'.')
        || release.release.strip_prefix('v') != Some(release.version.as_str())
        || !is_lower_hex(&release.commit, 40)
        || release.asset.filename != filename
        || release.asset.url
            != format!(
                "{}/releases/download/{}/{}",
                release.repository, release.release, filename
            )
        || release.asset.bytes == 0
        || !is_lower_hex(&release.asset.sha256, 64)
        || release.source.repository != release.repository
        || release.source.commit != release.commit
        || release.source.url != format!("{}/archive/{}.zip", release.repository, release.commit)
        || release.source.bytes == 0
        || release.source.bytes > 256 * 1024 * 1024
        || !is_lower_hex(&release.source.sha256, 64)
        || release.files.is_empty()
    {
        return Err(LaunchError::Artifacts);
    }
    let mut names = std::collections::HashSet::new();
    for Object(file) in &release.files {
        if file.bytes == 0
            || !is_lower_hex(&file.sha256, 64)
            || !names.insert(file.name.as_str())
            || ![
                "prism-inference.exe",
                "bonsai-token-worker.exe",
                "bonsai-swift-worker.exe",
                "prism-inference-server.exe",
                "bonsai-gguf.exe",
                "LICENSE",
                "NOTICE",
                "PRISM-LICENSE.txt",
                "CAMELID-LICENSE.txt",
            ]
            .contains(&file.name.as_str())
        {
            return Err(LaunchError::Artifacts);
        }
    }
    if !names.contains("prism-inference-server.exe") {
        return Err(LaunchError::Artifacts);
    }
    Ok(release)
}

static PINNED_RELEASE: LazyLock<Result<ReleasePin, LaunchError>> =
    LazyLock::new(|| parse_release_pin(LOCK));

fn pinned_release() -> Result<&'static ReleasePin, LaunchError> {
    PINNED_RELEASE.as_ref().map_err(|_| LaunchError::Artifacts)
}

fn version_at_least(version: &str, min: (u32, u32, u32)) -> bool {
    let mut parts = version.split('.');
    let Some(major) = parts.next().and_then(|s| s.parse::<u32>().ok()) else {
        return false;
    };
    let Some(minor) = parts.next().and_then(|s| s.parse::<u32>().ok()) else {
        return false;
    };
    let Some(patch) = parts.next().and_then(|s| s.parse::<u32>().ok()) else {
        return false;
    };
    parts.next().is_none() && (major, minor, patch) >= min
}

pub(super) fn version_supports_residual_projection_cli(version: &str) -> bool {
    version_at_least(version, (0, 1, 42))
}

/// Reports whether the compiled pinned `prism-inference` runtime (`>= 0.1.42`) accepts
/// `--residual-direction*` child flags.
pub(super) fn supports_residual_projection_cli() -> bool {
    pinned_release()
        .ok()
        .is_some_and(|release| version_supports_residual_projection_cli(&release.version))
}

pub(super) fn version_supports_residual_steering_v2(version: &str) -> bool {
    version_at_least(version, (0, 1, 49))
}

/// Reports whether the compiled pinned `prism-inference` runtime (`>= 0.1.49`) supports
/// v2 residual steering fields (`threshold`).
pub(super) fn supports_residual_steering_v2() -> bool {
    pinned_release()
        .ok()
        .is_some_and(|release| version_supports_residual_steering_v2(&release.version))
}

pub(super) fn version_supports_hexagon_poll_ms_cli(version: &str) -> bool {
    version_at_least(version, (0, 1, 49))
}

/// Reports whether the compiled pinned `prism-inference` runtime (`>= 0.1.49`) accepts
/// `--hexagon-poll-ms` child flags.
pub(super) fn supports_hexagon_poll_ms_cli() -> bool {
    pinned_release()
        .ok()
        .is_some_and(|release| version_supports_hexagon_poll_ms_cli(&release.version))
}

/// Reports whether `version` (`>= 0.1.50`) supports `wy-f32` + `suffix` + `mmproj`
/// coexistence, `--extra-lora`, `--compacted-ffn-plan` / `--ffn-compensation`, and
/// Vulkan `v2` / `threshold` residual steering.
pub(super) fn version_supports_v0_1_50_features(version: &str) -> bool {
    version_at_least(version, (0, 1, 50))
}

/// Reports whether the compiled pinned `prism-inference` runtime (`>= 0.1.50`) supports
/// `wy-f32` + `suffix` + `mmproj` coexistence, `--extra-lora`, `--compacted-ffn-plan` /
/// `--ffn-compensation`, and Vulkan `v2` / `threshold` residual steering.
pub(super) fn supports_v0_1_50_features() -> bool {
    pinned_release()
        .ok()
        .is_some_and(|release| version_supports_v0_1_50_features(&release.version))
}

/// Reports whether `version` (`>= 0.1.55`) supports the ZwZ2 Q8_0 vision projector (`mmproj`).
pub(super) fn version_supports_zwz2_mmproj(version: &str) -> bool {
    version_at_least(version, (0, 1, 55))
}

/// Reports whether the compiled pinned `prism-inference` runtime (`>= 0.1.55`) supports
/// the ZwZ2 Q8_0 vision projector (`mmproj`).
pub(super) fn supports_zwz2_mmproj() -> bool {
    pinned_release()
        .ok()
        .is_some_and(|release| version_supports_zwz2_mmproj(&release.version))
}

/// Post-0.1.52 experimental accelerator options require a separately reviewed
/// released source pin with effective model-thread readiness facts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AcceleratorTrial {
    SerialHybridPrefill,
    VulkanCompactSampledTopK,
}

impl AcceleratorTrial {
    pub(super) const fn flag(self) -> &'static str {
        match self {
            Self::SerialHybridPrefill => "--serial-hybrid-prefill",
            Self::VulkanCompactSampledTopK => "--vulkan-compact-sampled-top-k",
        }
    }
}

// The coordinated Prism v0.1.53 publication verified this exact source and
// its Windows ARM64 runtime bundle. A version number or an unreleased local
// Prism commit is not sufficient. Physical trial acceptance remains separate.
const ACCELERATOR_TRIAL_RELEASE_COMMITS: &[&str] = &["31d60fab05d9806b117878c33920a5f99c8629cf"];

fn accelerator_trial_release_supported(commit: &str) -> bool {
    ACCELERATOR_TRIAL_RELEASE_COMMITS.contains(&commit)
}

pub(super) fn supports_accelerator_trial_cli() -> bool {
    pinned_release()
        .ok()
        .is_some_and(|release| accelerator_trial_release_supported(&release.commit))
}

pub(super) fn parse_cpu_prefill_tokens(value: Option<&std::ffi::OsStr>) -> Result<u8, LaunchError> {
    parse_enum(value, &[("8", 8), ("16", 16), ("32", 32), ("64", 64)])
}

pub(super) fn select_cpu_prefill_tokens(
    native: bool,
    requested: Option<u8>,
) -> Result<Option<u8>, LaunchError> {
    let Some(tokens) = requested else {
        return Ok(None);
    };
    if !native || !matches!(tokens, 8 | 16 | 32 | 64) {
        return Err(LaunchError::Arguments);
    }
    Ok(Some(tokens))
}

pub(super) fn parse_prefill_row_workers(
    value: Option<&std::ffi::OsStr>,
) -> Result<u8, LaunchError> {
    parse_enum(
        value,
        &[("1", 1), ("4", 4), ("8", 8), ("12", 12), ("16", 16)],
    )
}

pub(super) fn select_prefill_row_workers(
    native: bool,
    requested: Option<u8>,
    family: Option<bonsai_cpu_policy::hardware::SnapdragonFamily>,
    explicit_family: Option<CpuFamily>,
) -> Result<Option<u8>, LaunchError> {
    if !native {
        return if requested.is_some() {
            Err(LaunchError::Arguments)
        } else {
            Ok(None)
        };
    }
    if let Some(workers) = requested {
        if !matches!(workers, 1 | 4 | 8 | 12 | 16) {
            return Err(LaunchError::Arguments);
        }
        return Ok(Some(workers));
    }
    let effective_family = explicit_family.map(CpuFamily::into_snapdragon).or(family);
    let (_, prefill) =
        bonsai_cpu_policy::hardware::SnapdragonFamily::default_native_row_worker_budget(
            effective_family,
        );
    Ok(Some(prefill))
}

pub(super) fn verify(data: &Path, row_workers: u8) -> Result<(PathBuf, VerifiedFile), LaunchError> {
    if !matches!(row_workers, 1 | 4 | 8 | 12) {
        return Err(LaunchError::Artifacts);
    }
    let release = pinned_release()?;
    let file = release
        .files
        .iter()
        .find(|Object(file)| file.name == "prism-inference-server.exe")
        .ok_or(LaunchError::Artifacts)?;
    let executable = data
        .join("inference")
        .join(&release.commit)
        .join(&release.target)
        .join(&file.name);
    let guard = VerifiedFile::verify(&executable, file.bytes, &file.sha256)
        .map_err(|_| LaunchError::Artifacts)?;
    Ok((executable, guard))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_placement_selection_validates_native_and_non_native() -> Result<(), LaunchError> {
        assert_eq!(select_placement(true, None)?, Placement::Auto);
        for placement in [
            Placement::Auto,
            Placement::Cpu,
            Placement::Vulkan,
            Placement::Composite,
        ] {
            assert_eq!(select_placement(true, Some(placement))?, placement);
            assert_eq!(
                select_placement(false, Some(placement)),
                Err(LaunchError::Arguments)
            );
        }
        assert_eq!(select_placement(false, None)?, Placement::Auto);
        Ok(())
    }

    #[test]
    fn bundled_kv_cache_selection_defaults_to_rsq4kvf_and_rejects_rsq4k3v()
    -> Result<(), LaunchError> {
        assert_eq!(
            select_kv_cache(true, None, Placement::Auto)?,
            Some(KvCache::Rsq4Kvf)
        );
        assert_eq!(
            select_kv_cache(true, None, Placement::Vulkan)?,
            Some(KvCache::F16)
        );
        assert_eq!(
            select_kv_cache(true, Some(KvCache::F16), Placement::Auto)?,
            Some(KvCache::F16)
        );
        assert_eq!(
            select_kv_cache(true, Some(KvCache::Rsq4), Placement::Auto)?,
            Some(KvCache::Rsq4)
        );
        assert_eq!(
            select_kv_cache(true, Some(KvCache::Rsq4Kvf), Placement::Auto)?,
            Some(KvCache::Rsq4Kvf)
        );
        assert_eq!(
            select_kv_cache(true, Some(KvCache::Rsq4K3v), Placement::Auto),
            Err(LaunchError::NativeRuntime)
        );
        assert_eq!(
            parse_startup_choice(Some(std::ffi::OsStr::new("rsq4k3v")), KvCache::from_cli)?,
            KvCache::Rsq4K3v
        );
        assert_eq!(select_kv_cache(false, None, Placement::Auto)?, None);
        for cache in [
            KvCache::F16,
            KvCache::Rsq4,
            KvCache::Rsq4Kvf,
            KvCache::Rsq4K3v,
        ] {
            assert_eq!(
                select_kv_cache(false, Some(cache), Placement::Auto),
                Err(LaunchError::Arguments)
            );
        }
        Ok(())
    }

    #[test]
    fn compiled_server_release_is_pinned_and_rejects_path_or_identity_drift()
    -> Result<(), serde_json::Error> {
        assert!(parse_release_pin(LOCK).is_ok());
        let value: serde_json::Value = serde_json::from_str(LOCK)?;
        for (field, replacement) in [
            ("schemaVersion", serde_json::json!(2)),
            ("package", serde_json::json!("other")),
            ("target", serde_json::json!("../escape")),
            ("commit", serde_json::json!("../escape")),
            ("release", serde_json::json!("latest")),
            ("files", serde_json::json!([])),
        ] {
            let mut changed = value.clone();
            changed[field] = replacement;
            assert!(
                parse_release_pin(&serde_json::to_string(&changed)?).is_err(),
                "{field}"
            );
        }
        let mut changed = value.clone();
        changed["files"][0]["name"] = serde_json::json!("../prism-inference-server.exe");
        assert!(parse_release_pin(&serde_json::to_string(&changed)?).is_err());
        for (field, replacement) in [
            ("Repository", serde_json::json!("https://example.com/prism")),
            ("Commit", serde_json::json!("../escape")),
            ("Url", serde_json::json!("https://example.com/source.zip")),
            ("Bytes", serde_json::json!(0)),
            ("Bytes", serde_json::json!(268_435_457_u64)),
            ("Sha256", serde_json::json!("not-a-hash")),
        ] {
            let mut changed = value.clone();
            changed["Source"][field] = replacement;
            assert!(
                parse_release_pin(&serde_json::to_string(&changed)?).is_err(),
                "Source.{field}"
            );
        }
        let mut changed = value.clone();
        changed["Source"] = serde_json::json!([]);
        assert!(parse_release_pin(&serde_json::to_string(&changed)?).is_err());
        let mut changed = value.clone();
        changed["Source"]["unexpected"] = serde_json::json!(true);
        assert!(parse_release_pin(&serde_json::to_string(&changed)?).is_err());
        let mut changed = value;
        changed["asset"]["url"] = serde_json::json!("https://example.com/runtime.zip");
        assert!(parse_release_pin(&serde_json::to_string(&changed)?).is_err());
        Ok(())
    }

    #[test]
    fn verify_rejects_invalid_row_workers_before_artifact_lookup() {
        let missing_dir = std::env::temp_dir().join("Bonsai-inference-verify-nonexistent");
        for workers in [0, 2, 3, 5, 16, 255] {
            assert_eq!(
                verify(&missing_dir, workers).err(),
                Some(LaunchError::Artifacts)
            );
        }
        for workers in [1, 4, 8, 12] {
            assert_eq!(
                verify(&missing_dir, workers).err(),
                Some(LaunchError::Artifacts)
            );
        }
    }

    #[test]
    fn compiled_mmproj_digest_matches_policy_locks() -> Result<(), String> {
        let data = std::env::temp_dir();
        let mmproj = bonsai_cpu_policy::bonsai25_mmproj_artifact(&data)?;
        assert_eq!(MMPROJ_SHA256, mmproj.sha256);
        Ok(())
    }

    #[test]
    fn session_enums_validate_exact_tokens_and_reject_aliases() -> Result<(), LaunchError> {
        use std::ffi::OsStr;

        assert_eq!(
            parse_startup_choice(Some(OsStr::new("disabled")), PromptReuseMode::from_cli)?,
            PromptReuseMode::Disabled
        );
        assert!(!PromptReuseMode::Disabled.enabled());
        assert_eq!(
            parse_startup_choice(Some(OsStr::new("latest")), PromptReuseMode::from_cli)?,
            PromptReuseMode::Latest
        );
        assert!(PromptReuseMode::Latest.enabled());
        assert_eq!(
            parse_startup_choice(
                Some(OsStr::new("prompt-end-and-latest")),
                PromptReuseMode::from_cli
            )?,
            PromptReuseMode::PromptEndAndLatest
        );
        assert!(PromptReuseMode::PromptEndAndLatest.enabled());
        assert!(
            parse_startup_choice(Some(OsStr::new("prompt_end")), PromptReuseMode::from_cli)
                .is_err()
        );

        assert_eq!(
            parse_startup_choice(Some(OsStr::new("sequential")), CpuPrefillGdn::from_cli)?,
            CpuPrefillGdn::Sequential
        );
        assert!(!CpuPrefillGdn::Sequential.is_wy_f32());
        assert_eq!(
            parse_startup_choice(Some(OsStr::new("wy-f32")), CpuPrefillGdn::from_cli)?,
            CpuPrefillGdn::WyF32
        );
        assert!(CpuPrefillGdn::WyF32.is_wy_f32());
        assert!(parse_startup_choice(Some(OsStr::new("wy")), CpuPrefillGdn::from_cli).is_err());

        assert_eq!(
            parse_startup_choice(Some(OsStr::new("none")), SpeculationType::from_cli)?,
            SpeculationType::None
        );
        assert_eq!(
            parse_startup_choice(Some(OsStr::new("suffix")), SpeculationType::from_cli)?,
            SpeculationType::Suffix
        );
        assert!(
            parse_startup_choice(Some(OsStr::new("ngram")), SpeculationType::from_cli).is_err()
        );

        assert_eq!(SpeculativeMode::default(), SpeculativeMode::None);
        assert_eq!(
            parse_startup_choice(Some(OsStr::new("none")), SpeculativeMode::from_cli)?,
            SpeculativeMode::None
        );
        assert_eq!(
            parse_startup_choice(Some(OsStr::new("suffix")), SpeculativeMode::from_cli)?,
            SpeculativeMode::Suffix
        );
        assert_eq!(
            parse_startup_choice(Some(OsStr::new("mtp")), SpeculativeMode::from_cli)?,
            SpeculativeMode::Mtp
        );
        assert!(
            parse_startup_choice(Some(OsStr::new("ngram")), SpeculativeMode::from_cli).is_err()
        );
        assert!(!AcceleratorTrialOptions::default().any_enabled());

        let x1 = parse_startup_choice(Some(OsStr::new("x1")), CpuFamily::from_cli)?;
        let x2 = parse_startup_choice(Some(OsStr::new("x2")), CpuFamily::from_cli)?;
        assert_eq!(x1.as_str(), "x1");
        assert_eq!(x2.as_str(), "x2");
        assert_eq!(x1.default_native_row_workers(), 8);
        assert_eq!(x2.default_native_row_workers(), 8);
        assert!(parse_startup_choice(Some(OsStr::new("x3")), CpuFamily::from_cli).is_err());

        let vulkan = parse_startup_choice(Some(OsStr::new("vulkan")), Placement::from_cli)?;
        let composite = parse_startup_choice(Some(OsStr::new("composite")), Placement::from_cli)?;
        assert_eq!(vulkan, Placement::Vulkan);
        assert_eq!(composite, Placement::Composite);
        assert_eq!(Placement::Auto.as_str(), "auto");
        assert_eq!(Placement::Cpu.as_str(), "cpu");
        assert_eq!(vulkan.as_str(), "vulkan");
        assert_eq!(composite.as_str(), "composite");
        assert!(parse_startup_choice(Some(OsStr::new("npu")), Placement::from_cli).is_err());
        Ok(())
    }

    #[test]
    fn cpu_prefill_tokens_and_prefill_row_workers_validate_bundled_budgets()
    -> Result<(), LaunchError> {
        use bonsai_cpu_policy::hardware::SnapdragonFamily;
        use std::ffi::OsStr;

        for (raw, expected) in [("8", 8_u8), ("16", 16), ("32", 32), ("64", 64)] {
            assert_eq!(
                parse_cpu_prefill_tokens(Some(OsStr::new(raw))),
                Ok(expected)
            );
            assert_eq!(
                select_cpu_prefill_tokens(true, Some(expected)),
                Ok(Some(expected))
            );
            assert_eq!(
                select_cpu_prefill_tokens(false, Some(expected)),
                Err(LaunchError::Arguments)
            );
        }
        assert_eq!(select_cpu_prefill_tokens(true, None), Ok(None));
        assert_eq!(select_cpu_prefill_tokens(false, None), Ok(None));
        assert_eq!(
            select_cpu_prefill_tokens(true, Some(12)),
            Err(LaunchError::Arguments)
        );
        assert!(parse_cpu_prefill_tokens(Some(OsStr::new("128"))).is_err());

        for (raw, expected) in [("1", 1_u8), ("4", 4), ("8", 8), ("12", 12), ("16", 16)] {
            assert_eq!(
                parse_prefill_row_workers(Some(OsStr::new(raw))),
                Ok(expected)
            );
            assert_eq!(
                select_prefill_row_workers(true, Some(expected), None, None),
                Ok(Some(expected))
            );
            assert_eq!(
                select_prefill_row_workers(false, Some(expected), None, None),
                Err(LaunchError::Arguments)
            );
        }
        assert_eq!(
            select_prefill_row_workers(true, None, Some(SnapdragonFamily::XElite), None),
            Ok(Some(12))
        );
        assert_eq!(
            select_prefill_row_workers(true, None, Some(SnapdragonFamily::X2EliteExtreme), None),
            Ok(Some(16))
        );
        assert_eq!(
            select_prefill_row_workers(
                true,
                None,
                Some(SnapdragonFamily::XElite),
                Some(CpuFamily::X2),
            ),
            Ok(Some(16))
        );
        assert_eq!(
            select_prefill_row_workers(true, None, None, None),
            Ok(Some(4))
        );
        assert_eq!(
            select_prefill_row_workers(false, None, Some(SnapdragonFamily::XElite), None),
            Ok(None)
        );
        assert_eq!(
            select_prefill_row_workers(true, Some(2), None, None),
            Err(LaunchError::Arguments)
        );
        Ok(())
    }

    #[test]
    fn residual_projection_cli_support_gates_at_v0_1_42() {
        assert!(!version_supports_residual_projection_cli("0.1.41"));
        assert!(!version_supports_residual_projection_cli("0.1.41-rc1"));
        assert!(version_supports_residual_projection_cli("0.1.42"));
        assert!(version_supports_residual_projection_cli("0.2.0"));
        assert!(version_supports_residual_projection_cli("1.0.0"));
    }

    #[test]
    fn residual_steering_v2_support_gates_at_v0_1_49() {
        assert!(!version_supports_residual_steering_v2("0.1.48"));
        assert!(!version_supports_residual_steering_v2("0.1.48-rc1"));
        assert!(!version_supports_residual_steering_v2("0.1.49-rc1"));
        assert!(version_supports_residual_steering_v2("0.1.49"));
        assert!(version_supports_residual_steering_v2("0.2.0"));
        assert!(version_supports_residual_steering_v2("1.0.0"));
    }

    #[test]
    fn hexagon_poll_ms_cli_support_gates_at_v0_1_49() {
        assert!(!version_supports_hexagon_poll_ms_cli("0.1.48"));
        assert!(!version_supports_hexagon_poll_ms_cli("0.1.48-rc1"));
        assert!(!version_supports_hexagon_poll_ms_cli("0.1.49-rc1"));
        assert!(version_supports_hexagon_poll_ms_cli("0.1.49"));
        assert!(version_supports_hexagon_poll_ms_cli("0.2.0"));
        assert!(version_supports_hexagon_poll_ms_cli("1.0.0"));
    }

    #[test]
    fn v0_1_50_features_gate_at_v0_1_50() {
        assert!(!version_supports_v0_1_50_features("0.1.49"));
        assert!(!version_supports_v0_1_50_features("0.1.49-rc1"));
        assert!(!version_supports_v0_1_50_features("0.1.50-rc1"));
        assert!(version_supports_v0_1_50_features("0.1.50"));
        assert!(version_supports_v0_1_50_features("0.2.0"));
        assert!(version_supports_v0_1_50_features("1.0.0"));
    }

    #[test]
    fn zwz2_mmproj_support_gates_at_v0_1_55() {
        assert!(!version_supports_zwz2_mmproj("0.1.54"));
        assert!(!version_supports_zwz2_mmproj("0.1.54-rc1"));
        assert!(!version_supports_zwz2_mmproj("0.1.55-rc1"));
        assert!(version_supports_zwz2_mmproj("0.1.55"));
        assert!(version_supports_zwz2_mmproj("0.2.0"));
        assert!(version_supports_zwz2_mmproj("1.0.0"));
        let expected_pinned = pinned_release()
            .ok()
            .is_some_and(|release| version_supports_zwz2_mmproj(&release.version));
        assert_eq!(supports_zwz2_mmproj(), expected_pinned);
    }

    #[test]
    fn accelerator_trials_gate_on_the_verified_release_commit() -> Result<(), LaunchError> {
        let reviewed = "31d60fab05d9806b117878c33920a5f99c8629cf";
        let pin = pinned_release()?;
        assert_eq!(supports_accelerator_trial_cli(), pin.commit == reviewed);
        assert!(accelerator_trial_release_supported(reviewed));
        for unreviewed in [
            "9628b2a2b42fdfef56bebb6ad8484d90bab56c6c", // v0.1.56
            "2028bc15a37e559b1f67fc8f2a4a891906cb66c0",
            "ea5500b6b1257ec52221889abb85f95cdf598bf2",
            "31d60fab05d9806b117878c33920a5f99c8629ce",
            "0.1.53",
        ] {
            assert!(!accelerator_trial_release_supported(unreviewed));
        }
        Ok(())
    }
}
