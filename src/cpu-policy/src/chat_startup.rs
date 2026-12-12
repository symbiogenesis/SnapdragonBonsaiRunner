//! Private native launcher response after model or speech preparation.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::{Bonsai25Variant, NariqVariant, hardware::SnapdragonFamily};

pub mod weight_edits;

// Keep CLI parsing, child arguments, and request JSON on the same exact spellings.
macro_rules! startup_choice {
    ($(#[$ty_attr:meta])* pub enum $name:ident {
        $($(#[$variant_attr:meta])* $variant:ident => $text:literal),+ $(,)?
    }) => {
        $(#[$ty_attr])*
        #[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
        pub enum $name {
            $($(#[$variant_attr])* #[serde(rename = $text)] $variant),+
        }

        impl $name {
            /// Returns the canonical CLI and JSON spelling.
            #[must_use]
            pub const fn as_str(self) -> &'static str {
                match self {
                    $(Self::$variant => $text),+
                }
            }

            /// Accepts only the exact canonical spelling.
            #[must_use]
            pub fn from_cli(value: &str) -> Option<Self> {
                match value {
                    $($text => Some(Self::$variant)),+,
                    _ => None,
                }
            }
        }
    };
}

startup_choice! {
    /// Requested KV cache layout before broker-specific admission.
    pub enum KvCache {
        /// Full half-precision keys and values.
        F16 => "f16",
        /// RSQ4 keys and values.
        Rsq4 => "rsq4",
        /// RSQ4 with the KVF value layout.
        Rsq4Kvf => "rsq4kvf",
        /// RSQ4K3V mixed precision.
        Rsq4K3v => "rsq4k3v",
    }
}

startup_choice! {
    /// Requested placement before broker-specific admission.
    #[derive(Default)]
    pub enum Placement {
        /// Select placement automatically.
        #[default]
        Auto => "auto",
        /// CPU placement.
        Cpu => "cpu",
        /// Vulkan placement.
        Vulkan => "vulkan",
        /// Composite placement.
        Composite => "composite",
    }
}

startup_choice! {
    /// Prompt reuse checkpoint policy.
    #[derive(Default)]
    pub enum PromptReuse {
        /// Do not retain prompt reuse checkpoints.
        #[default]
        Disabled => "disabled",
        /// Retain the latest checkpoint.
        Latest => "latest",
        /// Keep the prompt-end and latest checkpoints.
        PromptEndAndLatest => "prompt-end-and-latest",
    }
}

impl PromptReuse {
    /// Whether this mode retains any prompt reuse checkpoints.
    #[must_use]
    pub const fn enabled(self) -> bool {
        !matches!(self, Self::Disabled)
    }

    /// Whether explicit checkpoint settings are permitted.
    #[must_use]
    pub const fn permits_checkpoints(self, count: Option<u8>, bytes: Option<usize>) -> bool {
        self.enabled() || (count.is_none() && bytes.is_none())
    }
}

startup_choice! {
    /// Gated delta network mode for native CPU prefill.
    pub enum CpuPrefillGdn {
        /// Sequential GDN.
        Sequential => "sequential",
        /// Chunkwise WY solve in F32.
        WyF32 => "wy-f32",
    }
}

impl CpuPrefillGdn {
    /// Whether this mode uses the chunkwise WY solve.
    #[must_use]
    pub const fn is_wy_f32(self) -> bool {
        matches!(self, Self::WyF32)
    }
}

startup_choice! {
    /// Requested native draft selection.
    pub enum SpeculationType {
        /// Disable speculative decoding.
        None => "none",
        /// Use suffix speculation.
        Suffix => "suffix",
    }
}

startup_choice! {
    /// Explicit native CPU family override.
    pub enum CpuFamily {
        /// Snapdragon X Elite.
        X1 => "x1",
        /// Snapdragon X2 Elite Extreme.
        X2 => "x2",
    }
}

impl CpuFamily {
    /// Default native decode worker count for this explicit family.
    #[must_use]
    pub const fn default_native_row_workers(self) -> u8 {
        SnapdragonFamily::default_native_row_workers(Some(self.into_snapdragon()))
    }

    /// The hardware family named by this explicit override.
    #[must_use]
    pub const fn into_snapdragon(self) -> SnapdragonFamily {
        match self {
            Self::X1 => SnapdragonFamily::XElite,
            Self::X2 => SnapdragonFamily::X2EliteExtreme,
        }
    }
}

/// Invalid relationships among the requested prefill and speculation options.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PrefillOptionError {
    /// A GDN mode requires a prefill tile length.
    GdnRequiresPrefill,
    /// An explicit draft length requires suffix speculation.
    DraftRequiresSuffix,
    /// Suffix speculation requires a prefill tile length.
    SuffixRequiresPrefill,
    /// The current WY F32 and suffix paths cannot run together.
    WyWithSuffix,
}

/// Maximum number of extra stacked `MultiRankLora` adapters allowed alongside the optional
/// primary `DaisyRose` adapter.
pub const MAX_EXTRA_LORAS: usize = 3;

/// An explicit edited graph must choose its primary adapter (including explicit
/// absence) instead of depending on automatic cache attachment or shedding.
#[must_use]
pub const fn edited_graph_primary_is_explicit(
    extra_loras: &[PathBuf],
    compacted_ffn_plan: Option<&Path>,
    daisyrose_lora: Option<&Path>,
    no_daisyrose_lora: bool,
) -> bool {
    (extra_loras.is_empty() && compacted_ffn_plan.is_none())
        || daisyrose_lora.is_some()
        || no_daisyrose_lora
}

const PRISM_INFERENCE_LOCK_JSON: &str = include_str!("../../../config/prism-inference.lock.json");

#[derive(Deserialize)]
struct PrismLockVersion {
    version: String,
}

/// Reports whether a strict `MAJOR.MINOR.PATCH` version string satisfies `>= min`.
#[must_use]
pub fn version_at_least(version: &str, min: (u32, u32, u32)) -> bool {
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

/// Returns the compiled pinned `prism-inference` semantic version string when valid.
#[must_use]
pub fn pinned_prism_version() -> Option<String> {
    serde_json::from_str::<PrismLockVersion>(PRISM_INFERENCE_LOCK_JSON)
        .ok()
        .map(|pin| pin.version)
}

/// Reports whether the compiled pinned `prism-inference` runtime (`>= 0.1.49`) supports
/// `--hexagon-poll-ms`.
#[must_use]
pub fn pinned_prism_version_supports_hexagon_poll_ms() -> bool {
    pinned_prism_version().is_some_and(|version| version_at_least(&version, (0, 1, 49)))
}

/// Reports whether the compiled pinned `prism-inference` runtime (`>= 0.1.50`) supports
/// `v0.1.50` coexistence, multi-LoRA stacking, compacted FFN, and Vulkan residual v2 features.
#[must_use]
pub fn pinned_prism_version_supports_v0_1_50() -> bool {
    pinned_prism_version().is_some_and(|version| version_at_least(&version, (0, 1, 50)))
}

/// Reports whether the compiled Prism lock version is `>= 0.1.55` (no prerelease)
/// and supports the ZwZ2 Q8_0 vision projector (`mmproj`).
#[must_use]
pub fn pinned_prism_version_supports_v0_1_55() -> bool {
    pinned_prism_version().is_some_and(|version| version_at_least(&version, (0, 1, 55)))
}

/// Resolves the effective default vision projector from the compiled ZwZ2 lock.
///
/// # Errors
/// Rejects lockfile drift or when `defaultEnabled: true` while `zwz2_supported` is `false`.
pub fn effective_default_vision_projector(
    zwz2_supported: bool,
) -> Result<crate::VisionProjector, String> {
    resolve_effective_default_vision_projector(crate::default_vision_projector(), zwz2_supported)
}

fn resolve_effective_default_vision_projector(
    default_projector: Result<crate::VisionProjector, String>,
    zwz2_supported: bool,
) -> Result<crate::VisionProjector, String> {
    let default_projector = default_projector?;
    if default_projector == crate::VisionProjector::Zwz2 && !zwz2_supported {
        return Err("Default ZwZ2 vision projector requires prism-inference >= 0.1.55.".into());
    }
    Ok(default_projector)
}

/// Checks the prefill and speculation rules common to each startup boundary.
///
/// # Errors
///
/// Returns the first conflicting option pair in CLI diagnostic order.
pub const fn validate_prefill_options(
    tokens: Option<u8>,
    gdn: Option<CpuPrefillGdn>,
    speculation: Option<SpeculationType>,
    draft_max: Option<u8>,
) -> Result<(), PrefillOptionError> {
    validate_prefill_options_with_coexistence(tokens, gdn, speculation, draft_max, false)
}

/// Checks prefill and speculation rules while optionally permitting `wy-f32` + `suffix` coexistence.
///
/// # Errors
///
/// Returns the first conflicting option pair in CLI diagnostic order.
pub const fn validate_prefill_options_with_coexistence(
    tokens: Option<u8>,
    gdn: Option<CpuPrefillGdn>,
    speculation: Option<SpeculationType>,
    draft_max: Option<u8>,
    allow_wy_with_suffix: bool,
) -> Result<(), PrefillOptionError> {
    let suffix = matches!(speculation, Some(SpeculationType::Suffix));
    if gdn.is_some() && tokens.is_none() {
        return Err(PrefillOptionError::GdnRequiresPrefill);
    }
    if draft_max.is_some() && !suffix {
        return Err(PrefillOptionError::DraftRequiresSuffix);
    }
    if suffix && tokens.is_none() {
        return Err(PrefillOptionError::SuffixRequiresPrefill);
    }
    if !allow_wy_with_suffix && suffix && matches!(gdn, Some(CpuPrefillGdn::WyF32)) {
        return Err(PrefillOptionError::WyWithSuffix);
    }
    Ok(())
}

/// Negotiates the private response while preserving mixed-version startup.
#[derive(Clone, Copy, Deserialize, Eq, PartialEq, Serialize)]
pub enum PreparedOutput {
    /// The launcher can return a typed response if the UI requests it.
    #[serde(rename = "prepared-v1")]
    AdvertisedV1,
    /// The UI understands this response and requests it for this stage.
    #[serde(rename = "use-prepared-v1")]
    SelectedV1,
    /// An unknown response version leaves the legacy response in use.
    #[serde(other)]
    Unknown,
}

/// Typed output envelope with an explicit, private response version.
#[derive(Deserialize, Serialize)]
#[serde(rename_all = "PascalCase", deny_unknown_fields)]
pub struct PreparedResponse {
    /// Current completed preparation stages return this configuration.
    pub configuration_v1: PreparedChat,
}

/// Fixed response selected by both the launcher and the UI.
#[derive(Deserialize, Serialize)]
#[serde(rename_all = "PascalCase", deny_unknown_fields)]
pub struct PreparedChat {
    /// Prepared broker image.
    pub broker: PathBuf,
    /// Provisioned user data directory.
    pub data: PathBuf,
    /// Current owned preparation directory.
    pub evidence: PathBuf,
    /// Local broker frontend port.
    pub frontend_port: u16,
    /// Local backend port.
    pub backend_port: u16,
    /// Require the broker's private pipe.
    pub require_broker_pipe: bool,
    /// Explicit DaisyRose adapter.
    pub daisyrose_lora: Option<PathBuf>,
    /// Disable DaisyRose discovery and application.
    pub no_daisyrose_lora: bool,
    /// Explicit residual direction.
    pub residual_direction: Option<PathBuf>,
    /// Disable residual direction use.
    pub no_residual_direction: bool,
    /// Disable the vision projector.
    pub no_mmproj: bool,
    /// Optional pinned vision projector selection (`bonsai` or `zwz2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision_projector: Option<crate::VisionProjector>,
    /// Selected Bonsai 2.5 representation.
    pub bonsai25_variant: Option<Bonsai25Variant>,
    /// Explicit NariQ representation.
    pub nariq_variant: Option<NariqVariant>,
    /// Effective native decode row workers.
    pub native_row_workers: u8,
    /// Canonical prompt reuse policy spelling.
    pub prompt_reuse: Option<String>,
    /// Explicit prompt reuse checkpoint count.
    pub prompt_reuse_checkpoints: Option<u8>,
    /// Explicit prompt reuse checkpoint byte budget.
    pub prompt_reuse_checkpoint_bytes: Option<usize>,
    /// Canonical KV cache policy spelling.
    pub kv_cache: Option<String>,
    /// Explicit CPU prefill tile length.
    pub cpu_prefill_tokens: Option<u8>,
    /// Canonical CPU prefill GDN mode spelling.
    pub cpu_prefill_gdn: Option<String>,
    /// Canonical speculation mode spelling.
    pub spec_type: Option<String>,
    /// Explicit maximum draft tokens.
    pub draft_max: Option<u8>,
    /// Canonical CPU family spelling.
    pub cpu_family: Option<String>,
    /// Canonical placement spelling.
    pub placement: Option<String>,
    /// Optional Hexagon FastRPC completion poll timeout in milliseconds (`0..=500`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hexagon_poll_ms: Option<u32>,
    /// Optional extra stacked `MultiRankLora` `GGUF` adapter paths (`0..=3`), in slot order starting at ID `1`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_loras: Vec<PathBuf>,
    /// Optional compacted FFN pruning plan JSON path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compacted_ffn_plan: Option<PathBuf>,
    /// Optional compacted FFN compensation JSON path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ffn_compensation: Option<PathBuf>,
    /// Optional authenticated recognition service.
    pub canary: Option<Speech<Recognition>>,
    /// Optional authenticated synthesis service.
    pub tts: Option<Speech<Synthesis>>,
}

/// Maximum allowed Hexagon FastRPC completion poll timeout in milliseconds.
pub const MAX_HEXAGON_POLL_MS: u32 = 500;

/// Reports whether `ms` is within the supported Hexagon poll range (`0..=500`).
#[must_use]
pub const fn valid_hexagon_poll_ms(ms: u32) -> bool {
    ms <= MAX_HEXAGON_POLL_MS
}

/// Authenticated speech service with optional owned process settings.
#[derive(Deserialize, Serialize)]
#[serde(rename_all = "PascalCase", deny_unknown_fields)]
pub struct Speech<T> {
    /// Local service port.
    pub port: u16,
    /// Private frontend credential path.
    pub key_file: PathBuf,
    /// Native process settings for a launcher-owned service.
    pub owned: Option<T>,
}

/// Owned recognition service inputs.
#[derive(Deserialize, Serialize)]
#[serde(rename_all = "PascalCase", deny_unknown_fields)]
pub struct Recognition {
    /// Prepared recognizer image.
    pub executable: PathBuf,
    /// Prepared recognizer model.
    pub model: PathBuf,
}

/// Owned speech synthesis service inputs.
#[derive(Deserialize, Serialize)]
#[serde(rename_all = "PascalCase", deny_unknown_fields)]
pub struct Synthesis {
    /// Prepared synthesis image.
    pub executable: PathBuf,
    /// Prepared synthesis model.
    pub model: PathBuf,
    /// Prepared codec model.
    pub codec: PathBuf,
    /// Prepared voice model.
    pub voice_model: PathBuf,
    /// Canonical synthesis model quantization.
    pub quantization: String,
    /// Restore the adapter-free Base talker for an owned Q8 speech launch.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub no_weight_edit: bool,
    /// Optional override of synthesis threads.
    pub threads: Option<usize>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_prepared_chat(vision_projector: Option<crate::VisionProjector>) -> PreparedChat {
        PreparedChat {
            broker: PathBuf::from(r"C:\bin\bonsai-broker.exe"),
            data: PathBuf::from(r"C:\data"),
            evidence: PathBuf::from(r"C:\evidence"),
            frontend_port: 8080,
            backend_port: 8081,
            require_broker_pipe: true,
            daisyrose_lora: None,
            no_daisyrose_lora: false,
            residual_direction: None,
            no_residual_direction: false,
            no_mmproj: false,
            vision_projector,
            bonsai25_variant: Some(Bonsai25Variant::Pq2),
            nariq_variant: None,
            native_row_workers: 4,
            prompt_reuse: Some("latest".to_owned()),
            prompt_reuse_checkpoints: Some(1),
            prompt_reuse_checkpoint_bytes: None,
            kv_cache: Some("rsq4kvf".to_owned()),
            cpu_prefill_tokens: Some(16),
            cpu_prefill_gdn: Some("wy-f32".to_owned()),
            spec_type: None,
            draft_max: None,
            cpu_family: None,
            placement: Some("composite".to_owned()),
            hexagon_poll_ms: None,
            extra_loras: Vec::new(),
            compacted_ffn_plan: None,
            ffn_compensation: None,
            canary: None,
            tts: None,
        }
    }

    #[test]
    fn prepared_chat_vision_projector_round_trips_and_omits_none() -> Result<(), String> {
        let omitted = sample_prepared_chat(None);
        let omitted_json = serde_json::to_string(&omitted).map_err(|error| error.to_string())?;
        assert!(!omitted_json.contains("VisionProjector"));
        let decoded_omitted: PreparedChat =
            serde_json::from_str(&omitted_json).map_err(|error| error.to_string())?;
        assert_eq!(decoded_omitted.vision_projector, None);

        for projector in [crate::VisionProjector::Bonsai, crate::VisionProjector::Zwz2] {
            let prepared = sample_prepared_chat(Some(projector));
            let json_text = serde_json::to_string(&prepared).map_err(|error| error.to_string())?;
            let expected_field = format!("\"VisionProjector\":\"{}\"", projector.as_str());
            assert!(json_text.contains(&expected_field), "{json_text}");
            let decoded: PreparedChat =
                serde_json::from_str(&json_text).map_err(|error| error.to_string())?;
            assert_eq!(decoded.vision_projector, Some(projector));
        }

        let mut invalid: serde_json::Value =
            serde_json::from_str(&omitted_json).map_err(|error| error.to_string())?;
        invalid["VisionProjector"] = serde_json::json!("unknown");
        assert!(serde_json::from_value::<PreparedChat>(invalid).is_err());
        Ok(())
    }

    #[test]
    fn pinned_prism_version_and_effective_default_vision_projector_gate_v0_1_55()
    -> Result<(), String> {
        assert!(!version_at_least("0.1.54", (0, 1, 55)));
        assert!(!version_at_least("0.1.55-rc1", (0, 1, 55)));
        assert!(version_at_least("0.1.55", (0, 1, 55)));
        assert!(version_at_least("0.2.0", (0, 1, 55)));

        let expected_v0_1_55 =
            pinned_prism_version().is_some_and(|version| version_at_least(&version, (0, 1, 55)));
        assert_eq!(pinned_prism_version_supports_v0_1_55(), expected_v0_1_55);

        assert_eq!(
            effective_default_vision_projector(false)?,
            crate::VisionProjector::Bonsai
        );
        assert_eq!(
            effective_default_vision_projector(true)?,
            crate::VisionProjector::Bonsai
        );

        let mut enabled_lock: serde_json::Value =
            serde_json::from_str(crate::ZWZ2_MMPROJ_LOCK).map_err(|error| error.to_string())?;
        enabled_lock["defaultEnabled"] = serde_json::json!(true);
        let enabled_default =
            crate::bonsai25::default_vision_projector_from_lock(&enabled_lock.to_string());
        assert_eq!(enabled_default, Ok(crate::VisionProjector::Zwz2));
        assert!(
            resolve_effective_default_vision_projector(enabled_default.clone(), false).is_err()
        );
        assert_eq!(
            resolve_effective_default_vision_projector(enabled_default, true)?,
            crate::VisionProjector::Zwz2
        );
        assert!(resolve_effective_default_vision_projector(Err("drift".into()), true).is_err());
        Ok(())
    }
}
