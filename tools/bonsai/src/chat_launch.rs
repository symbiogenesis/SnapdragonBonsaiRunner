//! Native chat startup policy and orchestration for the direct Rust launcher.

mod instance;
mod setup;

pub(crate) const PUBLISHER_ENGINE_RETIRED: &str = "Swift Bonsai 2 publisher-engine launch has been retired. Use the native Bonsai 2.5 launch or a verified previous release.";

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use bonsai_artifacts::validate_external_path;
use bonsai_cpu_policy::VisionProjector;
use bonsai_cpu_policy::chat_startup::{
    CpuFamily, CpuPrefillGdn, KvCache, MAX_EXTRA_LORAS, Placement, PrefillOptionError,
    PreparedChat, PreparedOutput, PreparedResponse, PromptReuse, Recognition, SpeculationType,
    Speech, Synthesis, effective_default_vision_projector,
    pinned_prism_version_supports_hexagon_poll_ms, pinned_prism_version_supports_v0_1_50,
    pinned_prism_version_supports_v0_1_55, validate_prefill_options_with_coexistence,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
enum GraphicsBackend {
    Dx12,
    Vulkan,
    Gl,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
enum PreparationStage {
    #[default]
    All,
    Model,
    Speech,
}

fn graphics_environment(backend: Option<GraphicsBackend>) -> BTreeMap<String, String> {
    let mut environment = BTreeMap::new();
    if let Some(backend) = backend {
        let value = match backend {
            GraphicsBackend::Dx12 => "dx12",
            GraphicsBackend::Vulkan => "vulkan",
            GraphicsBackend::Gl => "gl",
        };
        environment.insert("WGPU_BACKEND".into(), value.into());
    }
    environment
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "PascalCase", deny_unknown_fields)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "The launch boundary preserves independent user options."
)]
struct Request {
    data_directory: PathBuf,
    repository_root: PathBuf,
    #[serde(default)]
    working_directory: Option<PathBuf>,
    #[serde(default)]
    chat_path: Option<PathBuf>,
    #[serde(default)]
    broker_path: Option<PathBuf>,
    // Retain the checkout's runtime lock after the early formatter handoff.
    #[serde(default)]
    source_built_broker: bool,
    #[serde(default)]
    asr_path: Option<PathBuf>,
    #[serde(default)]
    tts_path: Option<PathBuf>,
    #[serde(default = "default_quantization")]
    tts_quantization: String,
    #[serde(default)]
    tts_threads: u16,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    no_tts_weight_edit: bool,
    #[serde(
        default,
        deserialize_with = "requested_choice",
        skip_serializing_if = "Option::is_none"
    )]
    tts_weight_edit: Option<bool>,
    #[serde(
        default,
        deserialize_with = "requested_choice",
        skip_serializing_if = "Option::is_none"
    )]
    asr_weight_edit: Option<bool>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    no_asr_weight_edit: bool,
    #[serde(default, rename = "DaisyRoseLora")]
    daisyrose_lora: Option<PathBuf>,
    #[serde(default, rename = "NoDaisyRoseLora")]
    no_daisyrose_lora: bool,
    #[serde(default, rename = "ResidualDirection")]
    residual_direction: Option<PathBuf>,
    #[serde(default, rename = "NoResidualDirection")]
    no_residual_direction: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    extra_loras: Vec<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    compacted_ffn_plan: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ffn_compensation: Option<PathBuf>,
    #[serde(default)]
    no_mmproj: bool,
    #[serde(
        default,
        rename = "VisionProjector",
        skip_serializing_if = "Option::is_none"
    )]
    vision_projector: Option<VisionProjector>,
    #[serde(default, rename = "NariqVariant")]
    nariq_variant: Option<bonsai_cpu_policy::NariqVariant>,
    #[serde(default, rename = "Bonsai25Variant")]
    bonsai25_variant: Option<bonsai_cpu_policy::Bonsai25Variant>,
    #[serde(default = "default_native_engine")]
    native_engine: bool,
    #[serde(default)]
    require_broker_pipe: bool,
    #[serde(default, deserialize_with = "requested_native_row_workers")]
    native_row_workers: Option<u8>,
    #[serde(
        default,
        deserialize_with = "requested_choice",
        skip_serializing_if = "Option::is_none"
    )]
    prompt_reuse: Option<PromptReuse>,
    #[serde(
        default,
        deserialize_with = "requested_prompt_reuse_checkpoints",
        skip_serializing_if = "Option::is_none"
    )]
    prompt_reuse_checkpoints: Option<u8>,
    #[serde(
        default,
        deserialize_with = "requested_prompt_reuse_checkpoint_bytes",
        skip_serializing_if = "Option::is_none"
    )]
    prompt_reuse_checkpoint_bytes: Option<usize>,
    #[serde(
        default,
        deserialize_with = "requested_choice",
        skip_serializing_if = "Option::is_none"
    )]
    kv_cache: Option<KvCache>,
    #[serde(
        default,
        deserialize_with = "requested_cpu_prefill_tokens",
        skip_serializing_if = "Option::is_none"
    )]
    cpu_prefill_tokens: Option<u8>,
    #[serde(
        default,
        deserialize_with = "requested_choice",
        skip_serializing_if = "Option::is_none"
    )]
    cpu_prefill_gdn: Option<CpuPrefillGdn>,
    #[serde(
        default,
        deserialize_with = "requested_choice",
        skip_serializing_if = "Option::is_none"
    )]
    spec_type: Option<SpeculationType>,
    #[serde(
        default,
        deserialize_with = "requested_draft_max",
        skip_serializing_if = "Option::is_none"
    )]
    draft_max: Option<u8>,
    #[serde(
        default,
        deserialize_with = "requested_choice",
        skip_serializing_if = "Option::is_none"
    )]
    cpu_family: Option<CpuFamily>,
    #[serde(
        default,
        deserialize_with = "requested_choice",
        skip_serializing_if = "Option::is_none"
    )]
    placement: Option<Placement>,
    #[serde(
        default,
        deserialize_with = "requested_hexagon_poll_ms",
        skip_serializing_if = "Option::is_none"
    )]
    hexagon_poll_ms: Option<u32>,
    #[serde(default)]
    graphics_backend: Option<GraphicsBackend>,
    #[serde(default = "default_frontend_port")]
    frontend_port: u16,
    #[serde(default = "default_backend_port")]
    backend_port: u16,
    #[serde(default)]
    canary_key_file: Option<PathBuf>,
    #[serde(default = "default_canary_port")]
    canary_port: u16,
    #[serde(default)]
    tts_key_file: Option<PathBuf>,
    #[serde(default = "default_tts_port")]
    tts_port: u16,
    #[serde(default)]
    no_tts: bool,
    #[serde(default)]
    no_speech_models: bool,
    #[serde(default)]
    speech_models_only: bool,
    #[serde(default)]
    force_build: bool,
    #[serde(default)]
    preparation_stage: PreparationStage,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    portable_executable: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prepared_output: Option<PreparedOutput>,
}

fn default_quantization() -> String {
    "Q8_0".into()
}

const fn default_native_engine() -> bool {
    true
}

fn requested_native_row_workers<'de, D>(deserializer: D) -> Result<Option<u8>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    // Omission selects the engine's default; an explicit null remains invalid.
    u8::deserialize(deserializer).map(Some)
}

fn requested_choice<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    // An omitted field uses its default. An explicit null is not a choice.
    T::deserialize(deserializer).map(Some)
}

fn requested_cpu_prefill_tokens<'de, D>(deserializer: D) -> Result<Option<u8>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let tokens = u8::deserialize(deserializer)?;
    if matches!(tokens, 8 | 16 | 32 | 64) {
        Ok(Some(tokens))
    } else {
        Err(serde::de::Error::custom(
            "CpuPrefillTokens must be 8, 16, 32 or 64.",
        ))
    }
}

fn requested_prompt_reuse_checkpoints<'de, D>(deserializer: D) -> Result<Option<u8>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let count = u8::deserialize(deserializer)?;
    if (1..=8).contains(&count) {
        Ok(Some(count))
    } else {
        Err(serde::de::Error::custom(
            "PromptReuseCheckpoints must be between 1 and 8.",
        ))
    }
}

fn requested_prompt_reuse_checkpoint_bytes<'de, D>(
    deserializer: D,
) -> Result<Option<usize>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let bytes = usize::deserialize(deserializer)?;
    if bytes > 0 {
        Ok(Some(bytes))
    } else {
        Err(serde::de::Error::custom(
            "PromptReuseCheckpointBytes must be greater than zero.",
        ))
    }
}

fn requested_draft_max<'de, D>(deserializer: D) -> Result<Option<u8>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let count = u8::deserialize(deserializer)?;
    if (1..=8).contains(&count) {
        Ok(Some(count))
    } else {
        Err(serde::de::Error::custom(
            "DraftMax must be between 1 and 8.",
        ))
    }
}

fn requested_hexagon_poll_ms<'de, D>(deserializer: D) -> Result<Option<u32>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let ms = u32::deserialize(deserializer)?;
    if bonsai_cpu_policy::chat_startup::valid_hexagon_poll_ms(ms) {
        Ok(Some(ms))
    } else {
        Err(serde::de::Error::custom(
            "HexagonPollMs must be between 0 and 500.",
        ))
    }
}

impl Request {
    // Keep omission distinct from an explicit choice through the early UI
    // handoff. Only an omitted choice can follow a saved device preference.
    const fn use_asr_weight_edit(&self) -> bool {
        !self.no_asr_weight_edit && !matches!(self.asr_weight_edit, Some(false))
    }

    const fn effective_bonsai25_variant(&self) -> Option<bonsai_cpu_policy::Bonsai25Variant> {
        if let Some(variant) = self.bonsai25_variant {
            Some(variant)
        } else if self.nariq_variant.is_none() {
            Some(bonsai_cpu_policy::Bonsai25Variant::Pq2)
        } else {
            None
        }
    }

    fn calibrated_pq2_profile_and_options_with_coexistence(
        &self,
        allow_coexistence: bool,
    ) -> (
        bonsai_cpu_policy::context::BonsaiContextProfile,
        bonsai_cpu_policy::context::BonsaiCalibratedOptions,
    ) {
        use bonsai_cpu_policy::context::{
            BonsaiCalibratedOptions, BonsaiCalibratedReuse, BonsaiContextProfile,
            BonsaiWeightPacking,
        };

        let profile = match self.kv_cache {
            None | Some(KvCache::Rsq4 | KvCache::Rsq4Kvf) => BonsaiContextProfile::NativeRsq4Full,
            Some(KvCache::Rsq4K3v) => BonsaiContextProfile::NativeRsq4K3v,
            Some(KvCache::F16) => BonsaiContextProfile::NativeF16,
        };
        let checkpoints = self.prompt_reuse_checkpoints.unwrap_or(1);
        let prompt_reuse = match self.prompt_reuse {
            None | Some(PromptReuse::Disabled) => BonsaiCalibratedReuse::Disabled,
            Some(PromptReuse::Latest) => BonsaiCalibratedReuse::Latest {
                checkpoints,
                checkpoint_bytes: self.prompt_reuse_checkpoint_bytes,
            },
            Some(PromptReuse::PromptEndAndLatest) => BonsaiCalibratedReuse::PromptEndAndLatest {
                checkpoints,
                checkpoint_bytes: self.prompt_reuse_checkpoint_bytes,
            },
        };
        let speculation_tokens = (self.spec_type == Some(SpeculationType::Suffix))
            .then_some(self.draft_max.unwrap_or(4));
        (
            profile,
            BonsaiCalibratedOptions {
                weight_packing: BonsaiWeightPacking::Bonsai25Pq2,
                request_vision: self.requests_vision_with_coexistence(allow_coexistence),
                prefill_tokens: self.cpu_prefill_tokens.map(usize::from),
                chunkwise_gdn_wy_f32: self.cpu_prefill_gdn == Some(CpuPrefillGdn::WyF32),
                speculation_tokens,
                prompt_reuse,
            },
        )
    }

    fn requests_vision_with_coexistence(&self, allow_coexistence: bool) -> bool {
        !self.no_mmproj
            && self.nariq_variant.is_none()
            && (allow_coexistence || self.spec_type != Some(SpeculationType::Suffix))
    }

    fn requests_vision(&self) -> bool {
        self.requests_vision_with_coexistence(pinned_prism_version_supports_v0_1_50())
    }

    fn resolved_vision_projector_with(
        &self,
        zwz2_supported: bool,
    ) -> crate::Result<VisionProjector> {
        if self.vision_projector.is_some() {
            if self.no_mmproj {
                return Err("VisionProjector cannot be combined with NoMmproj.".into());
            }
            if self.nariq_variant.is_some() {
                return Err("VisionProjector cannot be combined with NariqVariant.".into());
            }
            if self.placement == Some(Placement::Vulkan) {
                return Err("VisionProjector cannot be combined with Vulkan placement.".into());
            }
        }
        if self.vision_projector == Some(VisionProjector::Zwz2) && !zwz2_supported {
            return Err("VisionProjector zwz2 requires prism-inference >= 0.1.55.".into());
        }
        if let Some(projector) = self.vision_projector {
            return Ok(projector);
        }
        if !self.requests_vision() || self.placement == Some(Placement::Vulkan) {
            return Ok(VisionProjector::Bonsai);
        }
        effective_default_vision_projector(zwz2_supported)
    }

    fn resolved_vision_projector(&self) -> crate::Result<VisionProjector> {
        self.resolved_vision_projector_with(pinned_prism_version_supports_v0_1_55())
    }

    fn calibrated_cow_admits(
        &self,
        memory: bonsai_cpu_policy::Bonsai25MemorySnapshot,
        allow_coexistence: bool,
    ) -> bool {
        use bonsai_cpu_policy::context::{BonsaiContextPlan, BonsaiWeightPacking};
        let (profile, mut options) =
            self.calibrated_pq2_profile_and_options_with_coexistence(allow_coexistence);
        if let Some(variant) = self.nariq_variant {
            options.weight_packing = BonsaiWeightPacking::from_nariq(variant);
            return BonsaiContextPlan::for_calibrated_execution_with_coexistence(
                memory.available_physical_bytes,
                profile,
                options,
                allow_coexistence,
            )
            .is_ok();
        }
        if let Some(variant) = self.bonsai25_variant {
            options.weight_packing = BonsaiWeightPacking::from_bonsai25(variant);
            return BonsaiContextPlan::for_calibrated_execution_with_coexistence(
                memory.available_physical_bytes,
                profile,
                options,
                allow_coexistence,
            )
            .is_ok();
        }
        if BonsaiContextPlan::for_calibrated_execution_with_coexistence(
            memory.available_physical_bytes,
            profile,
            options,
            allow_coexistence,
        )
        .is_ok()
        {
            return true;
        }
        options.weight_packing = BonsaiWeightPacking::Bonsai25Ptq1;
        BonsaiContextPlan::for_calibrated_execution_with_coexistence(
            memory.available_physical_bytes,
            profile,
            options,
            allow_coexistence,
        )
        .is_ok()
    }

    const fn native_row_workers(&self) -> u8 {
        self.native_row_workers_for_family(None)
    }

    const fn native_row_workers_for_family(
        &self,
        family: Option<bonsai_cpu_policy::hardware::SnapdragonFamily>,
    ) -> u8 {
        match self.native_row_workers {
            Some(workers) => workers,
            None => match self.cpu_family {
                Some(explicit) => explicit.default_native_row_workers(),
                None => bonsai_cpu_policy::hardware::SnapdragonFamily::default_native_row_workers(
                    family,
                ),
            },
        }
    }

    #[cfg(test)]
    fn validate_native_runtime(
        &mut self,
        family: Option<bonsai_cpu_policy::hardware::SnapdragonFamily>,
    ) -> crate::Result<()> {
        self.validate_native_runtime_with_capabilities(
            family,
            None,
            pinned_prism_version_supports_hexagon_poll_ms(),
            pinned_prism_version_supports_v0_1_50(),
            pinned_prism_version_supports_v0_1_55(),
        )
    }

    fn validate_native_runtime_with_capabilities(
        &mut self,
        family: Option<bonsai_cpu_policy::hardware::SnapdragonFamily>,
        memory: Option<bonsai_cpu_policy::Bonsai25MemorySnapshot>,
        hexagon_poll_supported: bool,
        v0_1_50_supported: bool,
        v0_1_55_supported: bool,
    ) -> crate::Result<()> {
        if !self.native_engine {
            return Err(PUBLISHER_ENGINE_RETIRED.into());
        }
        let workers = self.native_row_workers_for_family(family);
        if !matches!(workers, 1 | 4 | 8 | 12) {
            return Err("NativeRowWorkers must be 1, 4, 8 or 12.".into());
        }
        if !self.prompt_reuse.unwrap_or_default().permits_checkpoints(
            self.prompt_reuse_checkpoints,
            self.prompt_reuse_checkpoint_bytes,
        ) {
            return Err(
                "PromptReuseCheckpoints and PromptReuseCheckpointBytes require enabled PromptReuse."
                    .into(),
            );
        }
        if let Some(tokens) = self.cpu_prefill_tokens
            && !matches!(tokens, 8 | 16 | 32 | 64)
        {
            return Err("CpuPrefillTokens must be 8, 16, 32 or 64.".into());
        }
        validate_prefill_options_with_coexistence(
            self.cpu_prefill_tokens,
            self.cpu_prefill_gdn,
            self.spec_type,
            self.draft_max,
            v0_1_50_supported,
        )
        .map_err(|error| match error {
            PrefillOptionError::GdnRequiresPrefill => "CpuPrefillGdn requires CpuPrefillTokens.",
            PrefillOptionError::DraftRequiresSuffix => "DraftMax requires SpecType suffix.",
            PrefillOptionError::SuffixRequiresPrefill => {
                "SpecType suffix requires CpuPrefillTokens."
            }
            PrefillOptionError::WyWithSuffix => {
                "CpuPrefillGdn wy-f32 cannot be combined with SpecType suffix."
            }
        })?;
        if self.no_daisyrose_lora && self.daisyrose_lora.is_some() {
            return Err("NoDaisyRoseLora cannot be combined with DaisyRoseLora.".into());
        }
        if let Some(path) = &self.daisyrose_lora {
            external(path)?;
        }
        if self.extra_loras.len() > MAX_EXTRA_LORAS {
            return Err("At most 3 ExtraLoras are supported.".into());
        }
        for path in &self.extra_loras {
            external(path)?;
        }
        if self.ffn_compensation.is_some() && self.compacted_ffn_plan.is_none() {
            return Err("FfnCompensation requires CompactedFfnPlan.".into());
        }
        if let Some(path) = &self.compacted_ffn_plan {
            external(path)?;
        }
        if let Some(path) = &self.ffn_compensation {
            external(path)?;
        }
        if (!self.extra_loras.is_empty()
            || self.compacted_ffn_plan.is_some()
            || self.ffn_compensation.is_some())
            && !v0_1_50_supported
        {
            return Err(
                "ExtraLoras, CompactedFfnPlan, and FfnCompensation require prism-inference >= 0.1.50."
                    .into(),
            );
        }
        if !bonsai_cpu_policy::chat_startup::edited_graph_primary_is_explicit(
            &self.extra_loras,
            self.compacted_ffn_plan.as_deref(),
            self.daisyrose_lora.as_deref(),
            self.no_daisyrose_lora,
        ) {
            return Err(
                "ExtraLoras and CompactedFfnPlan require explicit DaisyRoseLora or NoDaisyRoseLora."
                    .into(),
            );
        }
        if self.no_residual_direction && self.residual_direction.is_some() {
            return Err("NoResidualDirection cannot be combined with ResidualDirection.".into());
        }
        if let Some(path) = &self.residual_direction {
            external(path)?;
        }
        if self.nariq_variant.is_some() {
            if self.bonsai25_variant.is_some() {
                return Err("NariqVariant cannot be combined with Bonsai25Variant.".into());
            }
            if self.hexagon_poll_ms.is_some() {
                return Err("HexagonPollMs cannot be combined with NariqVariant.".into());
            }
            if matches!(
                self.placement,
                Some(Placement::Vulkan | Placement::Composite)
            ) {
                return Err(
                    "NariqVariant cannot be combined with Vulkan or Composite placement.".into(),
                );
            }
        }
        if self.hexagon_poll_ms.is_some()
            && matches!(self.placement, Some(Placement::Cpu | Placement::Vulkan))
        {
            return Err("HexagonPollMs requires auto or composite placement.".into());
        }
        self.resolved_vision_projector_with(v0_1_55_supported)?;
        let vulkan = self.placement == Some(Placement::Vulkan);
        if vulkan {
            if !matches!(self.kv_cache, None | Some(KvCache::F16)) {
                return Err("Vulkan placement requires f16 KvCache.".into());
            }
            if self.cpu_prefill_tokens.is_some() || self.spec_type == Some(SpeculationType::Suffix)
            {
                return Err("Vulkan placement uses its own prefill and decode.".into());
            }
            self.kv_cache = Some(KvCache::F16);
            self.no_mmproj = true;
        } else if self.kv_cache.is_none() {
            self.kv_cache = Some(KvCache::Rsq4Kvf);
        }
        if self.hexagon_poll_ms.is_none()
            && hexagon_poll_supported
            && self.nariq_variant.is_none()
            && matches!(
                self.placement,
                None | Some(Placement::Auto | Placement::Composite)
            )
        {
            self.hexagon_poll_ms = Some(2);
        }
        if self.spec_type != Some(SpeculationType::Suffix) {
            if self.prompt_reuse.is_none() {
                self.prompt_reuse = Some(PromptReuse::PromptEndAndLatest);
            }
            if !vulkan {
                self.cpu_prefill_tokens.get_or_insert(16);
                self.cpu_prefill_gdn.get_or_insert(CpuPrefillGdn::WyF32);
            }
        }
        if self
            .prompt_reuse
            .is_some_and(|mode| mode != PromptReuse::Disabled)
            && self.prompt_reuse_checkpoints.is_none()
        {
            self.prompt_reuse_checkpoints = Some(2);
            if let Some(mem) = memory
                && !self.calibrated_cow_admits(mem, v0_1_50_supported)
            {
                self.prompt_reuse_checkpoints = Some(1);
            }
        }
        if v0_1_50_supported && !vulkan && self.spec_type.is_none() {
            self.spec_type = Some(SpeculationType::Suffix);
            self.draft_max = Some(4);
            if !memory.is_some_and(|mem| self.calibrated_cow_admits(mem, true)) {
                self.spec_type = None;
                self.draft_max = None;
            }
        }
        self.native_row_workers = Some(workers);
        Ok(())
    }
}

const fn default_frontend_port() -> u16 {
    5173
}

const fn default_backend_port() -> u16 {
    8081
}

const fn default_canary_port() -> u16 {
    8766
}

const fn default_tts_port() -> u16 {
    8767
}

struct Plan {
    request: Request,
    own_canary: bool,
    own_tts: bool,
    speech_model_selection: Option<&'static str>,
    speech_service_selection: Option<&'static str>,
    app_packages: Vec<&'static str>,
}

fn empty_path(path: &mut Option<PathBuf>) {
    if path
        .as_ref()
        .is_some_and(|value| value.as_os_str().is_empty())
    {
        *path = None;
    }
}

fn external(path: &Path) -> crate::Result<()> {
    validate_external_path(path).map_err(|error| error.to_string())
}

fn executable(path: &Path, name: &str) -> crate::Result<()> {
    external(path)?;
    if !path.is_file()
        || !path
            .extension()
            .and_then(std::ffi::OsStr::to_str)
            .is_some_and(|extension| extension.eq_ignore_ascii_case("exe"))
    {
        return Err(format!(
            "{name} must name an existing executable outside Git."
        ));
    }
    Ok(())
}

fn repository(path: &Path) -> crate::Result<()> {
    if !path.is_absolute()
        || path.to_str().is_none_or(|text| text.contains(['%', '\0']))
        || path
            .components()
            .any(|part| matches!(part, Component::CurDir | Component::ParentDir))
    {
        return Err("RepositoryRoot must be an expanded absolute path.".into());
    }
    Ok(())
}

const fn selection(canary: bool, tts: bool) -> Option<&'static str> {
    match (canary, tts) {
        (true, true) => Some("All"),
        (true, false) => Some("QwenAsr"),
        (false, true) => Some("QwenTts"),
        (false, false) => None,
    }
}

fn validate_paths(request: &Request) -> crate::Result<()> {
    repository(&request.repository_root)?;
    external(&request.data_directory)?;
    if request.data_directory.exists() && !request.data_directory.is_dir() {
        return Err("The selected data location is not a directory. Choose a writable local folder for Bonsai.".into());
    }
    if let Some(working) = &request.working_directory {
        external(working)?;
    }
    for (name, path) in [
        ("ChatPath", &request.chat_path),
        ("BrokerPath", &request.broker_path),
        ("AsrPath", &request.asr_path),
        ("TtsPath", &request.tts_path),
    ] {
        if let Some(path) = path {
            executable(path, name)?;
        }
    }
    for (name, key) in [
        ("CanaryKeyFile", &request.canary_key_file),
        ("TtsKeyFile", &request.tts_key_file),
    ] {
        if let Some(path) = key {
            external(path)?;
            if !path.is_file() {
                return Err(format!("{name} must name an existing external key file."));
            }
        }
    }
    Ok(())
}

fn observed_host_family() -> Option<bonsai_cpu_policy::hardware::SnapdragonFamily> {
    #[cfg(windows)]
    {
        std::thread::available_parallelism()
            .ok()
            .is_some_and(|cores| cores.get() >= 8)
            .then(|| bonsai_windows_process::native_build_host().ok())
            .flatten()
            .and_then(|host| {
                bonsai_cpu_policy::hardware::SnapdragonFamily::from_processor_name(
                    &host.processor_name,
                )
            })
    }
    #[cfg(not(windows))]
    {
        None
    }
}

fn observed_host_memory() -> Option<bonsai_cpu_policy::Bonsai25MemorySnapshot> {
    #[cfg(windows)]
    {
        bonsai_windows_process::memory_status().ok().map(|status| {
            bonsai_cpu_policy::Bonsai25MemorySnapshot {
                total_physical_bytes: status.total_physical_bytes,
                available_physical_bytes: status.available_physical_bytes,
            }
        })
    }
    #[cfg(not(windows))]
    {
        None
    }
}

fn is_ordinary_file(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .ok()
        .is_some_and(|metadata| metadata.is_file() && !bonsai_artifacts::is_redirect(&metadata))
}

fn cached_bonsai25_variants(data_directory: &Path) -> bonsai_cpu_policy::Bonsai25CachedVariants {
    let has_variant = |variant| {
        bonsai_cpu_policy::bonsai25_model_artifact(data_directory, variant)
            .ok()
            .is_some_and(|artifact| {
                is_ordinary_file(&artifact.path)
                    || is_ordinary_file(&artifact.path.with_added_extension("partial"))
            })
    };
    bonsai_cpu_policy::Bonsai25CachedVariants {
        pq2_present: has_variant(bonsai_cpu_policy::Bonsai25Variant::Pq2),
        ptq1_present: has_variant(bonsai_cpu_policy::Bonsai25Variant::Ptq1),
    }
}

#[cfg(test)]
fn prepare(request: Request, native_host: bool) -> crate::Result<Plan> {
    prepare_for_family(request, native_host, None)
}

#[cfg(test)]
fn prepare_for_family(
    request: Request,
    native_host: bool,
    family: Option<bonsai_cpu_policy::hardware::SnapdragonFamily>,
) -> crate::Result<Plan> {
    prepare_for_host(request, native_host, family, None)
}

fn prepare_for_host(
    request: Request,
    native_host: bool,
    family: Option<bonsai_cpu_policy::hardware::SnapdragonFamily>,
    memory: Option<bonsai_cpu_policy::Bonsai25MemorySnapshot>,
) -> crate::Result<Plan> {
    prepare_for_host_with_capabilities(
        request,
        native_host,
        family,
        memory,
        pinned_prism_version_supports_hexagon_poll_ms(),
        pinned_prism_version_supports_v0_1_50(),
        pinned_prism_version_supports_v0_1_55(),
    )
}

fn prepare_for_host_with_capabilities(
    mut request: Request,
    native_host: bool,
    family: Option<bonsai_cpu_policy::hardware::SnapdragonFamily>,
    memory: Option<bonsai_cpu_policy::Bonsai25MemorySnapshot>,
    hexagon_poll_supported: bool,
    v0_1_50_supported: bool,
    v0_1_55_supported: bool,
) -> crate::Result<Plan> {
    request.validate_native_runtime_with_capabilities(
        family,
        memory,
        hexagon_poll_supported,
        v0_1_50_supported,
        v0_1_55_supported,
    )?;
    if !request.speech_models_only && !native_host {
        return Err("Run chat in the native ARM64 executable on Windows ARM64.".into());
    }
    for path in [
        &mut request.chat_path,
        &mut request.broker_path,
        &mut request.asr_path,
        &mut request.tts_path,
        &mut request.daisyrose_lora,
        &mut request.compacted_ffn_plan,
        &mut request.ffn_compensation,
        &mut request.residual_direction,
        &mut request.canary_key_file,
        &mut request.tts_key_file,
    ] {
        empty_path(path);
    }
    request.tts_quantization = match request.tts_quantization.to_ascii_uppercase().as_str() {
        "Q8_0" => "Q8_0".into(),
        "Q4_K_M" => "Q4_K_M".into(),
        _ => return Err("TtsQuantization must be Q8_0 or Q4_K_M.".into()),
    };
    if request.tts_threads > 256 {
        return Err("TtsThreads must be between zero and 256.".into());
    }
    if request.asr_weight_edit == Some(true) && request.no_asr_weight_edit {
        return Err("AsrWeightEdit cannot be combined with NoAsrWeightEdit.".into());
    }
    if request.tts_weight_edit == Some(true) && request.no_tts_weight_edit {
        return Err("TtsWeightEdit cannot be combined with NoTtsWeightEdit.".into());
    }
    if [
        request.frontend_port,
        request.backend_port,
        request.canary_port,
        request.tts_port,
    ]
    .iter()
    .any(|port| *port < 1024)
    {
        return Err("Chat and speech ports must be between 1024 and 65535.".into());
    }
    if request.frontend_port == request.backend_port {
        return Err("FrontendPort and BackendPort must differ.".into());
    }
    if request.no_speech_models && request.speech_models_only {
        return Err("SpeechModelsOnly cannot be combined with NoSpeechModels.".into());
    }
    if request.speech_models_only && request.preparation_stage != PreparationStage::All {
        return Err("SpeechModelsOnly cannot select a chat preparation stage.".into());
    }
    if request.no_tts && request.tts_key_file.is_some() {
        return Err("NoTts cannot be combined with TtsKeyFile.".into());
    }
    validate_paths(&request)?;
    if request.nariq_variant.is_none() && request.bonsai25_variant.is_none() {
        let (profile, options) =
            request.calibrated_pq2_profile_and_options_with_coexistence(v0_1_50_supported);
        let cached = cached_bonsai25_variants(&request.data_directory);
        request.bonsai25_variant = Some(
            bonsai_cpu_policy::select_default_bonsai25_variant_with_coexistence(
                memory,
                cached,
                profile,
                options,
                v0_1_50_supported,
            ),
        );
    }
    let own_canary = request.canary_key_file.is_none() && !request.no_speech_models;
    let own_tts = request.tts_key_file.is_none() && !request.no_tts && !request.no_speech_models;
    if request.tts_weight_edit == Some(true) && (!own_tts || request.tts_quantization != "Q8_0") {
        return Err("TtsWeightEdit requires app-owned Q8_0 speech synthesis.".into());
    }
    if !own_tts && (request.tts_quantization != "Q8_0" || request.tts_threads != 0) {
        return Err("TtsQuantization and TtsThreads require automatically owned TTS.".into());
    }
    let canary = own_canary || request.canary_key_file.is_some();
    let tts = own_tts || request.tts_key_file.is_some();
    let chat_ports = [request.frontend_port, request.backend_port];
    if (canary && chat_ports.contains(&request.canary_port))
        || (tts && chat_ports.contains(&request.tts_port))
        || (canary && tts && request.canary_port == request.tts_port)
    {
        return Err("Every configured speech service needs a distinct local port.".into());
    }
    if (request.asr_path.is_some() && !own_canary) || (request.tts_path.is_some() && !own_tts) {
        return Err(
            "A prebuilt speech executable requires automatic setup for that service.".into(),
        );
    }
    let speech_model_selection = if request.speech_models_only {
        Some("All")
    } else {
        selection(own_canary, own_tts)
    };
    let speech_service_selection = selection(
        own_canary && request.asr_path.is_none(),
        own_tts && request.tts_path.is_none(),
    );
    let mut app_packages = Vec::with_capacity(2);
    if request.chat_path.is_none() {
        app_packages.push("bonsai-chat");
    }
    if request.broker_path.is_none() {
        app_packages.push("bonsai-broker");
    }
    Ok(Plan {
        request,
        own_canary,
        own_tts,
        speech_model_selection,
        speech_service_selection,
        app_packages,
    })
}

trait LaunchOperations {
    fn check_sandbox(&mut self, _request: &Request) -> crate::Result<()> {
        Ok(())
    }
    fn prepare_model_artifacts(&mut self, request: &Request, working: &Path) -> crate::Result<()>;
    fn prepare_inference_runtime(&mut self, request: &Request, working: &Path)
    -> crate::Result<()>;
    fn prepare_runtime_and_model_artifacts(
        &mut self,
        request: &Request,
        working: &Path,
        prepare_runtime: bool,
        prepare_artifacts: bool,
    ) -> crate::Result<()> {
        if prepare_runtime {
            self.prepare_inference_runtime(request, working)?;
        }
        if prepare_artifacts {
            self.prepare_model_artifacts(request, working)?;
        }
        Ok(())
    }
    fn prepare_runtime_and_build_apps(
        &mut self,
        request: &Request,
        packages: &[&str],
        working: &Path,
    ) -> crate::Result<Option<Value>> {
        self.prepare_inference_runtime(request, working)?;
        if packages.is_empty() {
            Ok(None)
        } else {
            self.build_chat_apps(request, packages, working).map(Some)
        }
    }
    fn prepare_speech_models(
        &mut self,
        request: &Request,
        model: &str,
        working: &Path,
    ) -> crate::Result<Value>;
    fn build_chat_apps(
        &mut self,
        request: &Request,
        packages: &[&str],
        working: &Path,
    ) -> crate::Result<Value>;
    fn build_speech_services(
        &mut self,
        request: &Request,
        model: &str,
        working: &Path,
    ) -> crate::Result<Value>;
    fn create_frontend_key(&mut self, parent: &Path) -> crate::Result<PathBuf>;
    fn launch(
        &mut self,
        executable: &Path,
        arguments: &[OsString],
        working: &Path,
        environment: &BTreeMap<String, String>,
    ) -> crate::Result<u32>;
}

struct NativeLaunchOperations;

fn field<'a>(value: &'a Value, key: &str) -> crate::Result<&'a str> {
    value[key]
        .as_str()
        .ok_or_else(|| format!("Startup operation omitted {key}."))
}

fn path_field(value: &Value, key: &str) -> crate::Result<PathBuf> {
    field(value, key).map(PathBuf::from)
}

#[cfg(any(windows, test))]
fn sandbox_preflight_error(error: &std::io::Error, reboot_pending: bool) -> String {
    if error.kind() == std::io::ErrorKind::InvalidInput {
        "The required native Windows sandbox rejected inherited service credentials in the parent environment. Close Bonsai and reopen it from a clean app or terminal session without service credentials."
            .to_owned()
    } else if reboot_pending {
        format!(
            "Required Windows sandbox (PSEC 1.1) is unavailable because a Windows Update restart is pending. Restart Windows to finish installing updates, then reopen Bonsai. No model files were downloaded. ({error})"
        )
    } else {
        format!(
            "Required Windows sandbox (PSEC 1.1) is unavailable on this Windows build. Open Settings > Windows Update, install the latest Windows updates, restart Windows, and reopen Bonsai. No model files were downloaded. ({error})"
        )
    }
}

impl LaunchOperations for NativeLaunchOperations {
    fn check_sandbox(&mut self, request: &Request) -> crate::Result<()> {
        if request.speech_models_only {
            return Ok(());
        }
        #[cfg(windows)]
        {
            if request.preparation_stage == PreparationStage::Speech {
                // Reject inherited credentials before downloading speech assets
                // without creating a throwaway PSEC container on cached launches.
                bonsai_windows_process::validate_sandbox_environment().map_err(|error| {
                    sandbox_preflight_error(
                        &error,
                        bonsai_windows_process::windows_reboot_pending(),
                    )
                })?;
                return Ok(());
            }
            // Only probe a throwaway PSEC container on first-run setup before
            // downloading multi-gigabyte model/runtime artifacts. Cached launches
            // admit the real broker policy once without extra preflight overhead.
            if setup::model_setup_kind(request)? == "first-run" {
                bonsai_windows_process::native_sandbox_offline_available().map_err(|error| {
                    sandbox_preflight_error(
                        &error,
                        bonsai_windows_process::windows_reboot_pending(),
                    )
                })?;
            }
        }
        #[cfg(not(windows))]
        let _ = request;
        Ok(())
    }

    fn prepare_model_artifacts(&mut self, request: &Request, working: &Path) -> crate::Result<()> {
        setup::prepare_model_artifacts(request, working)
    }

    fn prepare_inference_runtime(
        &mut self,
        request: &Request,
        working: &Path,
    ) -> crate::Result<()> {
        let kind = setup::model_setup_kind(request)?;
        setup::write_runtime_progress(
            working,
            kind,
            crate::startup_download::RepairActivity::Publishing,
            None,
        )?;
        crate::provision::prepare_chat_runtime_observed(runtime_provision_request(request, working),
            &mut |phase, artifact| setup::write_runtime_progress(working, kind, phase, artifact))
            .map(|_| ())
            .map_err(|error| format!("The selected Rust runtime could not be prepared in {}: {error}. Check available disk space and folder permissions, then select Retry setup.", request.data_directory.display()))
    }

    fn prepare_runtime_and_model_artifacts(
        &mut self,
        request: &Request,
        working: &Path,
        prepare_runtime: bool,
        prepare_artifacts: bool,
    ) -> crate::Result<()> {
        if prepare_runtime && prepare_artifacts && setup::model_setup_kind(request)? == "existing" {
            // Cached verification checks independent runtime and model artifacts.
            // Suppress routine runtime progress writes while `setup::prepare_model_artifacts` owns
            // `chat-setup-progress.json` so concurrent status renames cannot race.
            parallel_model_preparation(
                || {
                    crate::provision::prepare_chat_runtime_observed(
                        runtime_provision_request(request, working),
                        &mut |phase, artifact| {
                            if matches!(
                                phase,
                                crate::startup_download::RepairActivity::Downloading { .. }
                                    | crate::startup_download::RepairActivity::VerifyingDownloaded
                            ) {
                                setup::write_runtime_progress(working, "existing", phase, artifact)
                            } else {
                                Ok(())
                            }
                        },
                    )
                    .map(|_| ())
                    .map_err(|error| {
                        format!(
                            "The selected Rust runtime could not be prepared in {}: {error}. Check available disk space and folder permissions, then select Retry setup.",
                            request.data_directory.display()
                        )
                    })
                },
                || {
                    Self.prepare_model_artifacts(request, working)
                        .map(|()| Value::Null)
                },
            )?;
            return setup::write_setup_progress(
                working,
                "ready",
                "Starting your local model\u{2026}",
                "existing",
                "ready",
                None,
            );
        }
        if prepare_runtime {
            self.prepare_inference_runtime(request, working)?;
        }
        if prepare_artifacts {
            self.prepare_model_artifacts(request, working)?;
        }
        Ok(())
    }

    fn prepare_runtime_and_build_apps(
        &mut self,
        request: &Request,
        packages: &[&str],
        working: &Path,
    ) -> crate::Result<Option<Value>> {
        if packages.is_empty() {
            self.prepare_inference_runtime(request, working)?;
            Ok(None)
        } else {
            // The broker build consumes the release lock, not the installed
            // runtime. Neither operation needs the other's output. Join both
            // before handing the broker to the UI; a failure cancels its peer.
            parallel_model_preparation(
                || Self.prepare_inference_runtime(request, working),
                || Self.build_chat_apps(request, packages, working),
            )
            .map(Some)
        }
    }

    fn prepare_speech_models(
        &mut self,
        request: &Request,
        model: &str,
        working: &Path,
    ) -> crate::Result<Value> {
        crate::native_startup::prepare_chat_speech_models(
            &request.data_directory,
            model,
            &request.tts_quantization,
            request.use_asr_weight_edit(),
            working,
        )
    }

    fn build_chat_apps(
        &mut self,
        request: &Request,
        packages: &[&str],
        working: &Path,
    ) -> crate::Result<Value> {
        crate::source_build::run(json!({
            "operation": "chat", "repositoryRoot": request.repository_root,
            "dataDirectory": request.data_directory, "workingDirectory": working,
            "packages": packages, "forceBuild": request.force_build,
        }))
    }

    fn build_speech_services(
        &mut self,
        request: &Request,
        model: &str,
        working: &Path,
    ) -> crate::Result<Value> {
        crate::native_startup::build_speech_services(
            &request.repository_root,
            &request.data_directory,
            working,
            model,
            request.force_build,
        )
    }

    fn create_frontend_key(&mut self, parent: &Path) -> crate::Result<PathBuf> {
        path_field(
            &crate::credentials::run(json!({"parentDirectory": parent}))?,
            "FrontendKeyFile",
        )
    }

    fn launch(
        &mut self,
        executable: &Path,
        arguments: &[OsString],
        working: &Path,
        environment: &BTreeMap<String, String>,
    ) -> crate::Result<u32> {
        let result = crate::startup_process::run(
            executable.as_os_str(),
            arguments,
            working,
            environment,
            Duration::ZERO,
            &working.join("chat.log"),
        )?;
        Ok(result.code)
    }
}

#[derive(Default)]
struct ModelPreparation {
    cancelled: Arc<AtomicBool>,
    failure: Mutex<Option<String>>,
}

impl ModelPreparation {
    fn fail(&self, error: String) {
        if let Ok(mut failure) = self.failure.lock()
            && failure.is_none()
        {
            *failure = Some(error);
        }
        self.cancelled.store(true, Ordering::Release);
    }

    fn run<T>(&self, operation: impl FnOnce() -> crate::Result<T>) -> crate::Result<T> {
        let mut guard = PreparationArm {
            group: self,
            finished: false,
        };
        let result = crate::startup_cancel::with_peer_cancellation(&self.cancelled, || {
            crate::startup_cancel::checkpoint().and_then(|()| operation())
        });
        if let Err(error) = &result {
            self.fail(error.clone());
        }
        guard.finished = true;
        result
    }
}

struct PreparationArm<'a> {
    group: &'a ModelPreparation,
    finished: bool,
}

impl Drop for PreparationArm<'_> {
    fn drop(&mut self) {
        if !self.finished {
            self.group.fail("Model preparation worker panicked.".into());
        }
    }
}

fn parallel_model_preparation(
    inference: impl FnOnce() -> crate::Result<()> + Send,
    apps: impl FnOnce() -> crate::Result<Value>,
) -> crate::Result<Value> {
    let group = ModelPreparation::default();
    let built = std::thread::scope(|scope| {
        let runtime = std::thread::Builder::new()
            .name("chat-runtime-prepare".into())
            .spawn_scoped(scope, || group.run(inference))
            .map_err(|error| format!("Cannot start runtime preparation: {error}"))?;
        let built = group.run(apps);
        match runtime.join() {
            Ok(Ok(())) => {}
            Ok(Err(error)) => group.fail(error),
            Err(_) => group.fail("Model preparation worker panicked.".into()),
        }
        built
    });
    if let Some(error) = group
        .failure
        .into_inner()
        .map_err(|_| "Model preparation result was poisoned.")?
    {
        return Err(error);
    }
    built
}

fn runtime_provision_request(request: &Request, working: &Path) -> Value {
    let mut provision = json!({
        "operation": "inference", "dataDirectory": request.data_directory,
        "workingDirectory": working,
    });
    // A source-built broker embeds this checkout's lock. Explicit prebuilt
    // brokers retain the maintenance executable's compiled package lock instead.
    if request.broker_path.is_none() || request.source_built_broker {
        provision["lockPath"] = json!(
            request
                .repository_root
                .join("config")
                .join("prism-inference.lock.json")
        );
    }
    provision
}

fn argument(arguments: &mut Vec<OsString>, name: &str, value: impl Into<OsString>) {
    arguments.push(name.into());
    arguments.push(value.into());
}

fn legacy_arguments(prepared: &PreparedChat) -> crate::Result<Vec<String>> {
    let mut arguments = Vec::with_capacity(36);
    argument(&mut arguments, "--broker-path", &prepared.broker);
    argument(&mut arguments, "--data-directory", &prepared.data);
    argument(&mut arguments, "--evidence-directory", &prepared.evidence);
    argument(
        &mut arguments,
        "--frontend-port",
        prepared.frontend_port.to_string(),
    );
    argument(
        &mut arguments,
        "--backend-port",
        prepared.backend_port.to_string(),
    );
    // The broker discovers the adapter and residual direction against the selected base.
    if prepared.no_daisyrose_lora {
        arguments.push("--no-daisyrose-lora".into());
    } else if let Some(path) = &prepared.daisyrose_lora {
        argument(&mut arguments, "--daisyrose-lora", path);
    }
    for path in &prepared.extra_loras {
        argument(&mut arguments, "--extra-lora", path);
    }
    if let Some(path) = &prepared.compacted_ffn_plan {
        argument(&mut arguments, "--compacted-ffn-plan", path);
    }
    if let Some(path) = &prepared.ffn_compensation {
        argument(&mut arguments, "--ffn-compensation", path);
    }
    if prepared.no_residual_direction {
        arguments.push("--no-residual-direction".into());
    } else if let Some(path) = &prepared.residual_direction {
        argument(&mut arguments, "--residual-direction", path);
    }
    if prepared.no_mmproj {
        arguments.push("--no-mmproj".into());
    } else if let Some(projector) = prepared.vision_projector {
        argument(&mut arguments, "--vision-projector", projector.as_str());
    }
    if let Some(variant) = prepared.nariq_variant {
        argument(&mut arguments, "--nariq", variant.as_str());
    } else if let Some(variant) = prepared.bonsai25_variant {
        argument(&mut arguments, "--bonsai-2-5", variant.as_str());
    }
    arguments.push("--native-engine".into());
    if prepared.require_broker_pipe {
        arguments.push("--require-broker-pipe".into());
    }
    argument(
        &mut arguments,
        "--native-row-workers",
        prepared.native_row_workers.to_string(),
    );
    for (name, value) in [
        ("--cpu-family", prepared.cpu_family.clone()),
        (
            "--prompt-reuse",
            prepared
                .prompt_reuse
                .clone()
                .filter(|value| value != "disabled"),
        ),
        (
            "--prompt-reuse-checkpoints",
            prepared
                .prompt_reuse_checkpoints
                .map(|value| value.to_string()),
        ),
        (
            "--prompt-reuse-checkpoint-bytes",
            prepared
                .prompt_reuse_checkpoint_bytes
                .map(|value| value.to_string()),
        ),
        ("--kv-cache", prepared.kv_cache.clone()),
        (
            "--cpu-prefill-tokens",
            prepared.cpu_prefill_tokens.map(|value| value.to_string()),
        ),
        ("--cpu-prefill-gdn", prepared.cpu_prefill_gdn.clone()),
        ("--spec-type", prepared.spec_type.clone()),
        (
            "--draft-max",
            prepared.draft_max.map(|value| value.to_string()),
        ),
        ("--placement", prepared.placement.clone()),
        (
            "--hexagon-poll-ms",
            prepared.hexagon_poll_ms.map(|value| value.to_string()),
        ),
    ] {
        if let Some(value) = value {
            argument(&mut arguments, name, value);
        }
    }
    if let Some(service) = &prepared.canary {
        argument(&mut arguments, "--canary-key-file", &service.key_file);
        argument(&mut arguments, "--canary-port", service.port.to_string());
    }
    if let Some(service) = &prepared.tts {
        argument(&mut arguments, "--tts-key-file", &service.key_file);
        argument(&mut arguments, "--tts-port", service.port.to_string());
    }
    if let Some(owned) = prepared
        .canary
        .as_ref()
        .and_then(|service| service.owned.as_ref())
    {
        argument(&mut arguments, "--canary-executable", &owned.executable);
        argument(&mut arguments, "--canary-model", &owned.model);
    }
    if let Some(owned) = prepared
        .tts
        .as_ref()
        .and_then(|service| service.owned.as_ref())
    {
        argument(&mut arguments, "--tts-executable", &owned.executable);
        argument(&mut arguments, "--tts-model", &owned.model);
        argument(&mut arguments, "--tts-codec", &owned.codec);
        argument(&mut arguments, "--tts-voice-model", &owned.voice_model);
        argument(&mut arguments, "--tts-quantization", &owned.quantization);
        if owned.no_weight_edit {
            arguments.push("--no-tts-weight-edit".into());
        }
        if let Some(threads) = owned.threads {
            argument(&mut arguments, "--tts-threads", threads.to_string());
        }
    }
    arguments
        .into_iter()
        .map(|argument| {
            argument
                .into_string()
                .map_err(|_| "Chat arguments must be Unicode.".to_owned())
        })
        .collect()
}

fn prepared_configuration(
    request: &Request,
    models: Option<&Value>,
    own_canary: bool,
    own_tts: bool,
    working: &Path,
) -> crate::Result<PreparedResponse> {
    let broker = request
        .broker_path
        .clone()
        .ok_or("Missing chat broker executable.")?;
    let canary_owned = if own_canary {
        let models = models.ok_or("Missing owned speech model paths.")?;
        Some(Recognition {
            executable: request
                .asr_path
                .clone()
                .ok_or("Missing Qwen3-ASR executable.")?,
            model: path_field(models, "CanaryModelPath")?,
        })
    } else {
        None
    };
    let tts_owned = if own_tts {
        let models = models.ok_or("Missing owned speech model paths.")?;
        Some(Synthesis {
            executable: request.tts_path.clone().ok_or("Missing TTS executable.")?,
            model: path_field(models, "TtsModelPath")?,
            codec: path_field(models, "TtsCodecPath")?,
            voice_model: path_field(models, "TtsVoiceModelPath")?,
            quantization: request.tts_quantization.clone(),
            no_weight_edit: request.no_tts_weight_edit || request.tts_weight_edit == Some(false),
            threads: (request.tts_threads != 0).then(|| usize::from(request.tts_threads)),
        })
    } else {
        None
    };
    if (own_canary && request.canary_key_file.is_none())
        || (own_tts && request.tts_key_file.is_none())
    {
        return Err("Missing owned speech credentials.".into());
    }
    Ok(PreparedResponse {
        configuration_v1: PreparedChat {
            broker,
            data: request.data_directory.clone(),
            evidence: working.into(),
            frontend_port: request.frontend_port,
            backend_port: request.backend_port,
            require_broker_pipe: request.require_broker_pipe,
            daisyrose_lora: request.daisyrose_lora.clone(),
            no_daisyrose_lora: request.no_daisyrose_lora,
            residual_direction: request.residual_direction.clone(),
            no_residual_direction: request.no_residual_direction,
            no_mmproj: request.no_mmproj || request.nariq_variant.is_some(),
            vision_projector: request.vision_projector,
            bonsai25_variant: request.effective_bonsai25_variant(),
            nariq_variant: request.nariq_variant,
            native_row_workers: request.native_row_workers(),
            prompt_reuse: request.prompt_reuse.map(|value| value.as_str().into()),
            prompt_reuse_checkpoints: request.prompt_reuse_checkpoints,
            prompt_reuse_checkpoint_bytes: request.prompt_reuse_checkpoint_bytes,
            kv_cache: request.kv_cache.map(|value| value.as_str().into()),
            cpu_prefill_tokens: request.cpu_prefill_tokens,
            cpu_prefill_gdn: request.cpu_prefill_gdn.map(|value| value.as_str().into()),
            spec_type: request.spec_type.map(|value| value.as_str().into()),
            draft_max: request.draft_max,
            cpu_family: request.cpu_family.map(|value| value.as_str().into()),
            placement: request.placement.map(|value| value.as_str().into()),
            hexagon_poll_ms: request.hexagon_poll_ms,
            extra_loras: request.extra_loras.clone(),
            compacted_ffn_plan: request.compacted_ffn_plan.clone(),
            ffn_compensation: request.ffn_compensation.clone(),
            canary: request.canary_key_file.clone().map(|key_file| Speech {
                port: request.canary_port,
                key_file,
                owned: canary_owned,
            }),
            tts: request.tts_key_file.clone().map(|key_file| Speech {
                port: request.tts_port,
                key_file,
                owned: tts_owned,
            }),
        },
    })
}

fn prepare_backend(
    plan: Plan,
    operations: &mut (impl LaunchOperations + ?Sized),
    working: &Path,
) -> crate::Result<Value> {
    let Plan {
        mut request,
        mut own_canary,
        mut own_tts,
        mut speech_model_selection,
        mut speech_service_selection,
        app_packages,
    } = plan;
    let stage = request.preparation_stage;
    if stage == PreparationStage::Model {
        // Chat must not wait for unrelated speech downloads or native builds.
        // External speech configurations also attach only with the speech stage.
        own_canary = false;
        own_tts = false;
        speech_model_selection = None;
        speech_service_selection = None;
        request.canary_key_file = None;
        request.tts_key_file = None;
    }
    if stage == PreparationStage::Speech && request.broker_path.is_none() {
        return Err("Speech preparation requires the prepared broker executable.".into());
    }
    fs::create_dir_all(&request.data_directory).map_err(|error| {
        format!("Bonsai cannot create its data folder {}: {error}. Choose a writable local folder and launch again.", request.data_directory.display())
    })?;
    external(&request.data_directory)?;
    operations.check_sandbox(&request)?;
    let early_app_build = if stage == PreparationStage::Model
        && !request.speech_models_only
        && !app_packages.is_empty()
    {
        operations.prepare_runtime_and_build_apps(&request, &app_packages, working)?
    } else {
        None
    };
    let prepare_runtime = !request.speech_models_only
        && (stage == PreparationStage::All
            || (stage == PreparationStage::Model && app_packages.is_empty()));
    let prepare_artifacts = stage != PreparationStage::Speech && !request.speech_models_only;
    if prepare_runtime || prepare_artifacts {
        // Run only in the owned preparation worker after the first UI frame.
        // Setup checks the exact release inventory and hashes and restores only
        // the selected pinned runtime before any model handoff.
        operations.prepare_runtime_and_model_artifacts(
            &request,
            working,
            prepare_runtime,
            prepare_artifacts,
        )?;
    }
    let models = if let Some(model) = speech_model_selection {
        Some(operations.prepare_speech_models(&request, model, working)?)
    } else {
        None
    };
    if request.speech_models_only {
        return models.ok_or_else(|| "Missing explicit speech provisioning result.".into());
    }
    if stage != PreparationStage::Speech && !app_packages.is_empty() {
        let built = if let Some(built) = early_app_build {
            built
        } else {
            operations.build_chat_apps(&request, &app_packages, working)?
        };
        if request.chat_path.is_none() {
            request.chat_path = Some(path_field(&built, "ChatPath")?);
        }
        if request.broker_path.is_none() {
            request.broker_path = Some(path_field(&built, "BrokerPath")?);
        }
    }
    if let Some(model) = speech_service_selection {
        let built = operations.build_speech_services(&request, model, working)?;
        if own_canary && request.asr_path.is_none() {
            request.asr_path = Some(path_field(&built, "AsrPath")?);
        }
        if own_tts && request.tts_path.is_none() {
            request.tts_path = Some(path_field(&built, "TtsPath")?);
        }
    }
    for (owned, name, key) in [
        (own_canary, "canary", &mut request.canary_key_file),
        (own_tts, "tts", &mut request.tts_key_file),
    ] {
        if owned {
            let parent = working.join(format!("{name}-credentials"));
            fs::create_dir_all(&parent).map_err(|error| error.to_string())?;
            *key = Some(operations.create_frontend_key(&parent)?);
        }
    }
    let prepared = prepared_configuration(&request, models.as_ref(), own_canary, own_tts, working)?;
    if request.prepared_output == Some(PreparedOutput::SelectedV1) {
        return serde_json::to_value(prepared).map_err(|error| error.to_string());
    }
    Ok(json!({"Arguments": legacy_arguments(&prepared.configuration_v1)?}))
}

fn launch_pending(
    mut request: Request,
    operations: &mut (impl LaunchOperations + ?Sized),
    working: &Path,
    tool: &Path,
) -> crate::Result<Value> {
    // Both images are needed before opening the window: the headless broker
    // also formats recovered answers while model setup is pending or fails.
    // Downloads, model preparation and speech stay in the owned UI worker.
    let mut packages = Vec::with_capacity(2);
    if request.chat_path.is_none() {
        packages.push("bonsai-chat");
    }
    if request.broker_path.is_none() {
        packages.push("bonsai-broker");
    }
    if !packages.is_empty() {
        let built = operations.build_chat_apps(&request, &packages, working)?;
        if request.chat_path.is_none() {
            request.chat_path = Some(path_field(&built, "ChatPath")?);
        }
        if request.broker_path.is_none() {
            request.broker_path = Some(path_field(&built, "BrokerPath")?);
            request.source_built_broker = true;
        }
    }
    request.working_directory = Some(working.into());
    let path = working.join(format!(
        "chat-startup-{}.json",
        crate::startup_process::unique()
    ));
    external(&path)?;
    let file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .map_err(|error| error.to_string())?;
    serde_json::to_writer(file, &request).map_err(|error| error.to_string())?;
    let chat = request
        .chat_path
        .as_ref()
        .ok_or("Missing chat executable.")?;
    let mut arguments = Vec::with_capacity(6);
    argument(&mut arguments, "--startup-tool", tool);
    argument(&mut arguments, "--startup-request", &path);
    argument(
        &mut arguments,
        "--startup-data-directory",
        &request.data_directory,
    );
    let environment = graphics_environment(request.graphics_backend);
    let code = operations.launch(chat, &arguments, working, &environment)?;
    if code != 0 && code != crate::app_update::UPDATE_EXIT_CODE {
        return Err(launch_failure(code, working));
    }
    let mut result =
        json!({"Status": "chat-stopped", "ExitCode": code, "EvidenceDirectory": working});
    if code == crate::app_update::UPDATE_EXIT_CODE {
        let handoff = path.with_extension("update.json");
        if !fs::exists(&handoff).map_err(|error| error.to_string())? {
            return Err(
                "The native application requested an update without a verified handoff.".into(),
            );
        }
        result["UpdateHandoff"] = json!(handoff);
    }
    Ok(result)
}

fn launch_failure(code: u32, working: &Path) -> String {
    use std::io::Read as _;
    let mut log = String::new();
    if let Ok(file) = fs::File::open(working.join("chat.log")) {
        let _read = file.take(32 * 1024).read_to_string(&mut log);
    }
    let guidance = graphics_failure_guidance(code, &log).unwrap_or_default();
    format!(
        "Chat stopped with exit code {code}.{guidance} Evidence is retained under {}.",
        working.display()
    )
}

fn graphics_failure_guidance(code: u32, log: &str) -> Option<String> {
    let staging_failure = code == 101
        && log.contains("egui-wgpu-")
        && log.contains("renderer.rs:")
        && [
            "Failed to create staging buffer for index data.",
            "Failed to create staging buffer for vertex data.",
        ]
        .iter()
        .any(|marker| log.contains(marker));
    if !staging_failure {
        return None;
    }
    let backend = log.lines().rev().find_map(|line| {
        let entry: Value = serde_json::from_str(line).ok()?;
        if entry["kind"] == "bonsai-chat-graphics" && entry["stage"] == "adapter-selected" {
            entry["backend"].as_str().map(str::to_owned)
        } else {
            None
        }
    });
    let selection = match backend.as_deref() {
        Some("Vulkan") => {
            " Vulkan was selected. For an explicit DX12 attempt, set $env:WGPU_BACKEND='dx12'"
        }
        Some("Dx12") => {
            " DX12 was selected. For an explicit Vulkan attempt, set $env:WGPU_BACKEND='vulkan'"
        }
        _ => " For an explicit graphics backend attempt, set $env:WGPU_BACKEND='dx12' or 'vulkan'",
    };
    Some(format!(
        " The native window renderer failed to upload GUI geometry. The retained error does not diagnose inference.{selection} before rerunning the same command; restore your previous setting afterwards. See docs/development-guide.md#native-renderer-failures."
    ))
}

fn working_directory(requested: Option<&Path>) -> crate::Result<PathBuf> {
    if let Some(path) = requested {
        external(path)?;
        fs::create_dir_all(path).map_err(|error| error.to_string())?;
        return Ok(path.into());
    }
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| error.to_string())?
        .as_nanos();
    for attempt in 0..100 {
        let path = std::env::temp_dir().join(format!(
            "Bonsai-Chat-{}-{nonce}-{attempt}",
            std::process::id()
        ));
        external(&path)?;
        match fs::create_dir(&path) {
            Ok(()) => return Ok(path),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error.to_string()),
        }
    }
    Err("Cannot create a fresh external chat session directory.".into())
}

/// Opens native chat with offline formatting before preparing model and speech files.
///
/// Speech-only provisioning returns model paths without compiling or starting an
/// application. Ordinary startup checks cached speech lengths; native services
/// retain full compiled SHA-256 verification before their first model use.
///
/// # Errors
/// Rejects unsupported hosts, malformed or conflicting options, unsafe paths,
/// failed provisioning/builds, and a nonzero chat exit. Evidence remains external.
pub fn run(value: Value) -> crate::Result<Value> {
    run_with_preparation(value, false)
}

pub(crate) fn run_packaged(value: Value) -> crate::Result<Value> {
    run_with_preparation(value, true)
}

fn run_with_preparation(value: Value, packaged: bool) -> crate::Result<Value> {
    crate::startup_cancel::checkpoint()?;
    let mut request: Request = serde_json::from_value(value).map_err(|error| error.to_string())?;
    if request.source_built_broker {
        return Err("SourceBuiltBroker is reserved for the owned chat preparation worker.".into());
    }
    // Only the running, recognized bundle can advertise portable updating.
    request.portable_executable = if crate::chat_package::bundle::current_is_bundled()? {
        Some(std::env::current_exe().map_err(|error| error.to_string())?)
    } else {
        None
    };
    if request.preparation_stage != PreparationStage::All {
        return Err("PreparationStage is reserved for the owned chat preparation worker.".into());
    }
    if request.prepared_output.is_some() {
        return Err("PreparedOutput is reserved for the owned chat preparation worker.".into());
    }
    request.prepared_output = packaged.then_some(PreparedOutput::AdvertisedV1);
    if !request.speech_models_only && !cfg!(all(windows, target_arch = "aarch64")) {
        return Err("Run chat in the native ARM64 executable on Windows ARM64.".into());
    }
    let _instance = if request.speech_models_only {
        None
    } else {
        let default_directory = crate::data_dir::default_data_directory()
            .map_err(|_| "LOCALAPPDATA is required for native chat admission.".to_owned())?;
        let Some(guard) = instance::acquire(&default_directory)? else {
            return Ok(json!({
                "Status": "already-running",
                "Message": "Snapdragon Bonsai is already starting or running. No second instance was opened."
            }));
        };
        Some(guard)
    };
    let plan = prepare_for_host(
        request,
        cfg!(all(windows, target_arch = "aarch64")),
        observed_host_family(),
        observed_host_memory(),
    )?;
    let working = working_directory(plan.request.working_directory.as_deref())?;
    if plan.request.speech_models_only {
        return prepare_backend(plan, &mut NativeLaunchOperations, &working);
    }
    let tool = std::env::current_exe().map_err(|error| error.to_string())?;
    let mut result = launch_pending(plan.request, &mut NativeLaunchOperations, &working, &tool)?;
    let handoff = result
        .as_object_mut()
        .and_then(|object| object.remove("UpdateHandoff"))
        .and_then(|value| value.as_str().map(PathBuf::from));
    // The native UI and its complete owned Job have already stopped. Retain
    // launch admission through installer revalidation and process creation.
    // Installer startup returns immediately; returning releases admission and
    // lets this maintenance image exit before Windows replaces its files.
    if let Some(handoff) = handoff {
        return crate::app_update::apply_after_exit(&handoff);
    }
    Ok(result)
}

/// Prepares the backend off the native UI thread and returns its validated configuration.
///
/// # Errors
/// Retains the launcher's option, artifact, build, path and credential checks.
/// The caller must own this process and its descendants until preparation stops.
pub fn prepare_run(value: Value) -> crate::Result<Value> {
    crate::startup_cancel::checkpoint()?;
    let request: Request = serde_json::from_value(value).map_err(|error| error.to_string())?;
    let plan = prepare_for_host(
        request,
        cfg!(all(windows, target_arch = "aarch64")),
        observed_host_family(),
        observed_host_memory(),
    )?;
    if plan.request.speech_models_only {
        return Err("Use chat-launch for SpeechModelsOnly provisioning.".into());
    }
    if plan.request.chat_path.is_none() {
        return Err("Chat preparation requires the already launched chat executable.".into());
    }
    let working = working_directory(plan.request.working_directory.as_deref())?;
    prepare_backend(plan, &mut NativeLaunchOperations, &working)
}

#[cfg(test)]
mod tests;
