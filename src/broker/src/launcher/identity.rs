//! Exact readiness for the explicitly selected native representation and adapter.

use serde::{Deserialize, Deserializer};
use std::{borrow::Cow, ops::Deref};

/// Value-free reason why a native child's `/v1/models` readiness failed verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum NativeIdentityError {
    Framing,
    Schema,
    Model,
    ContextTokens,
    RowWorkers,
    PromptReuse,
    KvCacheGraph,
    Placement,
    StartupProjection,
    Adapter,
    Vision,
    CpuPrefill,
    CpuSpeculation,
}

impl NativeIdentityError {
    pub(super) const fn reason(self) -> &'static str {
        match self {
            Self::Framing => "framing",
            Self::Schema => "schema",
            Self::Model => "model",
            Self::ContextTokens => "context-tokens",
            Self::RowWorkers => "row-workers",
            Self::PromptReuse => "prompt-reuse",
            Self::KvCacheGraph => "kv-cache-graph",
            Self::Placement => "placement",
            Self::StartupProjection => "startup-projection",
            Self::Adapter => "adapter",
            Self::Vision => "vision",
            Self::CpuPrefill => "cpu-prefill",
            Self::CpuSpeculation => "cpu-speculation",
        }
    }
}

/// The selected private projection-worker budget, separate from execution evidence.
#[derive(Clone, Copy)]
pub(super) struct WorkerReadiness<'a> {
    pub(super) expected: u8,
    pub(super) prefill_row_workers: u8,
    pub(super) context_tokens: usize,
    pub(super) prompt_reuse: crate::inference::PromptReuseMode,
    pub(super) prompt_reuse_checkpoints: u8,
    pub(super) vision: bool,
    pub(super) mmproj_sha256: Option<&'a str>,
    pub(super) kv_cache: Option<crate::inference::KvCache>,
    pub(super) cpu_prefill: Option<(u8, usize)>,
    pub(super) cpu_prefill_gdn_wy_f32: bool,
    pub(super) cpu_speculation: Option<(u8, usize, usize)>,
    pub(super) cpu_speculative_mode: crate::inference::SpeculativeMode,
    pub(super) cpu_speculative_pre_head_bytes: Option<usize>,
    pub(super) placement: crate::inference::Placement,
    pub(super) accelerator_trial: Option<crate::inference::AcceleratorTrial>,
    pub(super) accelerator_trial_options: crate::inference::AcceleratorTrialOptions,
    pub(super) daisyrose: Option<(&'a str, u16)>,
    pub(super) extra_loras: &'a [(&'a str, u16)],
    pub(super) compacted_ffn: bool,
    pub(super) residual_projection: Option<&'a str>,
    pub(super) residual_projection_is_v2: bool,
    pub(super) allow_vulkan_residual_v2: bool,
}

impl<'a> WorkerReadiness<'a> {
    pub(super) fn new(expected: u8) -> Self {
        Self {
            expected,
            prefill_row_workers: expected,
            context_tokens: crate::CONTEXT_TOKENS,
            prompt_reuse: crate::inference::PromptReuseMode::Disabled,
            prompt_reuse_checkpoints: 1,
            vision: false,
            mmproj_sha256: None,
            kv_cache: None,
            cpu_prefill: None,
            cpu_prefill_gdn_wy_f32: false,
            cpu_speculation: None,
            cpu_speculative_mode: crate::inference::SpeculativeMode::None,
            cpu_speculative_pre_head_bytes: None,
            placement: crate::inference::Placement::Auto,
            accelerator_trial: None,
            accelerator_trial_options: crate::inference::AcceleratorTrialOptions::default(),
            daisyrose: None,
            extra_loras: &[],
            compacted_ffn: false,
            residual_projection: None,
            residual_projection_is_v2: false,
            allow_vulkan_residual_v2: false,
        }
    }

    fn accepts(self, observed: Option<u8>) -> bool {
        matches!(self.expected, 1 | 4 | 8 | 12) && observed == Some(self.expected)
    }

    fn accepts_prefill_row_workers(self, observed: Option<u8>) -> bool {
        matches!(self.prefill_row_workers, 1 | 4 | 8 | 12 | 16)
            && observed == Some(self.prefill_row_workers)
    }
}

#[derive(Deserialize)]
#[serde(transparent)]
struct Text<'a>(#[serde(borrow)] Cow<'a, str>);

impl Deref for Text<'_> {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Models<'a> {
    #[serde(borrow)]
    data: [crate::Object<NativeModel<'a>>; 1],
}

fn nullable<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    input: D,
) -> Result<Option<T>, D::Error> {
    Option::<T>::deserialize(input)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExtraLoraAdapterEntry<'a> {
    id: u32,
    #[serde(borrow)]
    sha256: Text<'a>,
    max_rank: u16,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NativeModel<'a> {
    #[serde(borrow)]
    id: Text<'a>,
    #[serde(borrow)]
    object: Text<'a>,
    #[serde(borrow)]
    model_sha256: Text<'a>,
    #[serde(borrow)]
    template_sha256: Text<'a>,
    #[serde(borrow)]
    runtime: Text<'a>,
    context_tokens: usize,
    seed: u32,
    #[serde(default, deserialize_with = "crate::deserialize_present")]
    row_workers: Option<u8>,
    #[serde(default, deserialize_with = "crate::deserialize_present")]
    prefill_row_workers: Option<u8>,
    #[serde(default, borrow, deserialize_with = "crate::deserialize_present")]
    weight_representation: Option<Text<'a>>,
    #[serde(default, deserialize_with = "crate::deserialize_present")]
    supports_daisyrose_scale: Option<bool>,
    #[serde(default, deserialize_with = "crate::deserialize_present")]
    daisyrose_scale_range: Option<[u8; 2]>,
    #[serde(default, borrow, deserialize_with = "crate::deserialize_present")]
    daisyrose_adapter_sha256: Option<Text<'a>>,
    #[serde(default, deserialize_with = "crate::deserialize_present")]
    daisyrose_adapter_max_rank: Option<u16>,
    #[serde(default, borrow, deserialize_with = "crate::deserialize_present")]
    extra_lora_adapters: Option<Vec<crate::Object<ExtraLoraAdapterEntry<'a>>>>,
    #[serde(default, deserialize_with = "crate::deserialize_present")]
    compacted_ffn_active: Option<bool>,
    #[serde(default, deserialize_with = "crate::deserialize_present")]
    supports_residual_projection: Option<bool>,
    #[serde(default, deserialize_with = "crate::deserialize_present")]
    residual_projection_scale_range: Option<[u8; 2]>,
    #[serde(default, borrow, deserialize_with = "crate::deserialize_present")]
    residual_projection_sha256: Option<Text<'a>>,
    #[serde(default, deserialize_with = "crate::deserialize_present")]
    residual_projection_is_v2: Option<bool>,
    #[serde(default, borrow, deserialize_with = "crate::deserialize_present")]
    prompt_reuse: Option<Text<'a>>,
    #[serde(default, deserialize_with = "crate::deserialize_present")]
    prompt_reuse_checkpoints: Option<u8>,
    #[serde(default, borrow, deserialize_with = "crate::deserialize_present")]
    kv_cache: Option<Text<'a>>,
    #[serde(default, borrow, deserialize_with = "crate::deserialize_present")]
    startup_graph_identity: Option<Text<'a>>,
    #[serde(default, borrow, deserialize_with = "crate::deserialize_present")]
    placement: Option<Text<'a>>,
    #[serde(default, borrow, deserialize_with = "crate::deserialize_present")]
    projection_backend: Option<Text<'a>>,
    #[serde(default, borrow, deserialize_with = "crate::deserialize_present")]
    startup_projection: Option<crate::Object<StartupProjection<'a>>>,
    #[serde(default, deserialize_with = "crate::deserialize_present")]
    vision: Option<bool>,
    #[serde(default, borrow, deserialize_with = "crate::deserialize_present")]
    mmproj_sha256: Option<Text<'a>>,
    #[serde(default, deserialize_with = "crate::deserialize_present")]
    image_max_tokens: Option<usize>,
    #[serde(default, deserialize_with = "crate::deserialize_present")]
    cpu_prefill_tokens: Option<u8>,
    #[serde(default, deserialize_with = "crate::deserialize_present")]
    cpu_prefill_scratch_bytes: Option<usize>,
    #[serde(default, borrow, deserialize_with = "crate::deserialize_present")]
    cpu_prefill_gdn: Option<Text<'a>>,
    #[serde(default, borrow, deserialize_with = "crate::deserialize_present")]
    cpu_speculative_mode: Option<Text<'a>>,
    #[serde(default, deserialize_with = "crate::deserialize_present")]
    cpu_speculative_tokens: Option<u8>,
    #[serde(default, deserialize_with = "crate::deserialize_present")]
    cpu_verification_scratch_bytes: Option<usize>,
    #[serde(default, deserialize_with = "crate::deserialize_present")]
    cpu_speculative_checkpoint_bytes: Option<usize>,
    #[serde(default, deserialize_with = "crate::deserialize_present")]
    cpu_speculative_pre_head_bytes: Option<usize>,
    #[serde(default, deserialize_with = "crate::deserialize_present")]
    supports_cognitive_controls: Option<bool>,
    #[serde(default, deserialize_with = "crate::deserialize_present")]
    supports_compact_top_k_one: Option<bool>,
    #[serde(default, deserialize_with = "crate::deserialize_present")]
    vulkan_compact_sampled_top_k: Option<bool>,
    #[serde(default, deserialize_with = "crate::deserialize_present")]
    serial_hybrid_prefill: Option<bool>,
    #[serde(default, deserialize_with = "crate::deserialize_present")]
    hexagon_full_residency: Option<bool>,
    #[serde(default, deserialize_with = "crate::deserialize_present")]
    hexagon_arena_count: Option<u8>,
    #[serde(default, deserialize_with = "crate::deserialize_present")]
    hexagon_prefill_n_gt_1: Option<bool>,
    #[serde(default, deserialize_with = "crate::deserialize_present")]
    vulkan_coopmat_prefill: Option<bool>,
    #[serde(default, deserialize_with = "crate::deserialize_present")]
    vulkan_chunkwise_gdn: Option<bool>,
}

/// Returns the request controls advertised by a verified native `/v1/models` payload.
pub(super) fn native_cognitive_controls(bytes: &[u8]) -> crate::CognitiveControls {
    use crate::CognitiveControls;

    let Ok(body) = super::validate_response(bytes, 200) else {
        return CognitiveControls::Fixed;
    };
    let Ok(crate::Object(models)) = serde_json::from_slice::<crate::Object<Models<'_>>>(body)
    else {
        return CognitiveControls::Fixed;
    };
    let [crate::Object(model)] = models.data;
    match model.placement.as_deref() {
        Some("vulkan") if model.vulkan_compact_sampled_top_k == Some(true) => {
            CognitiveControls::CompactSampledTopK
        }
        Some("vulkan") if model.supports_compact_top_k_one == Some(true) => {
            CognitiveControls::CompactTopKOne
        }
        Some("vulkan") => CognitiveControls::Fixed,
        _ if model.supports_cognitive_controls == Some(true) => CognitiveControls::Full,
        _ => CognitiveControls::Fixed,
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StartupProjection<'a> {
    schema_version: u8,
    #[serde(borrow)]
    requested: Text<'a>,
    #[serde(borrow)]
    effective: Text<'a>,
    #[serde(borrow, deserialize_with = "nullable")]
    identity: Option<Text<'a>>,
    resident_tensors: u64,
    resident_weight_bytes: u64,
    host_metadata_bytes: u64,
    #[serde(default, borrow, deserialize_with = "nullable")]
    htp_abi_version: Option<Text<'a>>,
    #[serde(default, deserialize_with = "nullable")]
    cooperative_matrix: Option<bool>,
}

fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn startup_projection_matches(
    model: &NativeModel<'_>,
    workers: WorkerReadiness<'_>,
    is_nariq: bool,
) -> bool {
    let Some(startup) = &model.startup_projection else {
        return false;
    };
    let requested = match workers.placement {
        crate::inference::Placement::Auto => "auto",
        crate::inference::Placement::Cpu => "cpu",
        crate::inference::Placement::Vulkan => "vulkan",
        crate::inference::Placement::Composite => "composite",
    };
    if startup.schema_version != 1 || &*startup.requested != requested {
        return false;
    }
    if is_nariq && &*startup.effective != "cpu" {
        return false;
    }
    if startup.htp_abi_version.as_deref().is_some_and(|version| {
        version.is_empty()
            || version.len() > 64
            || !version.bytes().all(|byte| byte.is_ascii_graphic())
    }) {
        return false;
    }
    if startup.cooperative_matrix == Some(true)
        && !matches!(
            &*startup.effective,
            "adreno-vulkan" | "composite-hexagon-vulkan"
        )
    {
        return false;
    }
    let no_residency = startup.resident_tensors == 0
        && startup.resident_weight_bytes == 0
        && startup.host_metadata_bytes == 0;
    let valid_graphic_identity = startup.identity.as_deref().is_some_and(|identity| {
        !identity.trim().is_empty()
            && identity.len() <= 256
            && identity.bytes().all(|byte| byte.is_ascii_graphic())
    });
    match &*startup.effective {
        "cpu" => matches!(requested, "auto" | "cpu") && startup.identity.is_none() && no_residency,
        "hexagon-native-q2" => {
            requested == "auto"
                && workers.cpu_speculation.is_none()
                && !workers.cpu_speculative_mode.is_enabled()
                && startup.identity.as_deref()
                    == Some("hexagon-hvx-native-q2-resident-v1-experimental")
                && startup.resident_tensors == 168
                && startup.resident_weight_bytes == 2_888_663_040
                && (1..=524_288).contains(&startup.host_metadata_bytes)
        }
        "hexagon-native-q2-partial" => {
            requested == "auto"
                && workers.cpu_speculation.is_none()
                && !workers.cpu_speculative_mode.is_enabled()
                && matches!(
                    startup.identity.as_deref(),
                    Some(
                        "hexagon-v73-hvx-native-q2-partial-v1-experimental"
                            | "hexagon-v81-hvx-native-q2-partial-v1-experimental"
                    )
                )
                && (1..168).contains(&startup.resident_tensors)
                && (1..2_888_663_040).contains(&startup.resident_weight_bytes)
                && (1..=524_288).contains(&startup.host_metadata_bytes)
        }
        "hexagon-v81-full-residency" => {
            workers.accelerator_trial_options.hexagon_full_residency
                && requested == "auto"
                && workers.cpu_speculation.is_none()
                && !workers.cpu_speculative_mode.is_enabled()
                && startup.identity.as_deref()
                    == Some("hexagon-v81-hvx-full-residency-v1-experimental")
                && startup.resident_tensors >= 169
                && startup.resident_weight_bytes > 2_888_663_040
                && (1..=524_288).contains(&startup.host_metadata_bytes)
        }
        "external" => {
            requested == "auto"
                && workers.cpu_prefill.is_none()
                && workers.cpu_speculation.is_none()
                && !workers.cpu_speculative_mode.is_enabled()
                && no_residency
                && valid_graphic_identity
        }
        "adreno-vulkan" => {
            requested == "vulkan"
                && startup
                    .identity
                    .as_deref()
                    .and_then(|identity| identity.strip_prefix("adreno-vulkan-batched-v1:"))
                    .is_some_and(is_sha256_hex)
                && startup.resident_tensors >= 1
                && startup.resident_weight_bytes >= 1
                && startup.host_metadata_bytes == 0
        }
        "composite-hexagon-vulkan" => {
            requested == "composite"
                && startup
                    .identity
                    .as_deref()
                    .and_then(|identity| identity.strip_prefix("composite-projection-v1:"))
                    .is_some_and(is_sha256_hex)
                && startup.resident_tensors >= 2
                && startup.resident_weight_bytes >= 1
                && (1..=524_288).contains(&startup.host_metadata_bytes)
        }
        _ => false,
    }
}

fn cache_identity_matches(
    model: &NativeModel<'_>,
    workers: WorkerReadiness<'_>,
    is_nariq: bool,
) -> bool {
    let Some(policy) = workers.kv_cache else {
        return workers.cpu_prefill.is_none()
            && !workers.cpu_prefill_gdn_wy_f32
            && workers.cpu_speculation.is_none()
            && model.kv_cache.is_none()
            && model.startup_graph_identity.is_none();
    };
    if workers.cpu_prefill.is_none() && policy == crate::inference::KvCache::F16 {
        return !workers.cpu_prefill_gdn_wy_f32
            && workers.cpu_speculation.is_none()
            && model.kv_cache.is_none()
            && model.startup_graph_identity.is_none();
    }
    let expected_kv = (policy != crate::inference::KvCache::F16).then_some(policy.as_str());
    let cache = if policy == crate::inference::KvCache::F16 {
        "kv-f16".to_owned()
    } else {
        format!("kv-{}-d256-rht3-v1", policy.as_str())
    };
    let prefix = format!(
        "{}:qwen35-text-v1:nonflash-f16:{cache}:gdn-f32:prism-arm64-fused-v1{}",
        &*model.model_sha256,
        if is_nariq { ":trellis-v1" } else { "" }
    );
    let mut suffix = String::new();
    if let Some((tokens, _)) = workers.cpu_prefill {
        use std::fmt::Write as _;
        if write!(suffix, ":cpu-tiled-ffn-v1:{tokens}").is_err() {
            return false;
        }
        if workers.cpu_prefill_gdn_wy_f32 {
            suffix.push_str(":gdn-wy-f32-v1");
        }
        if workers.cpu_speculative_mode == crate::inference::SpeculativeMode::Mtp {
            suffix.push_str(":cpu-mtp-verify-v1");
        } else if workers.cpu_speculation.is_some() {
            suffix.push_str(":cpu-tiled-verify-v1");
        }
    } else if workers.cpu_prefill_gdn_wy_f32
        || workers.cpu_speculation.is_some()
        || workers.cpu_speculative_mode.is_enabled()
    {
        return false;
    }
    if model.kv_cache.as_deref() != expected_kv {
        return false;
    }
    let Some(observed) = model.startup_graph_identity.as_deref() else {
        return false;
    };
    let Some(mut remaining) = observed.strip_prefix(&prefix) else {
        return false;
    };
    if workers.daisyrose.is_some() {
        let Some(after_tag) = remaining.strip_prefix(":multi-rank-lora-v1:") else {
            return false;
        };
        let Some((hex_part, after_hex)) = after_tag.split_at_checked(64) else {
            return false;
        };
        if !is_sha256_hex(hex_part) {
            return false;
        }
        let Some(after_scale) = after_hex.strip_prefix(":00000000") else {
            return false;
        };
        remaining = after_scale;
    }
    if workers.residual_projection.is_some() {
        let expected_tag = if workers.residual_projection_is_v2 {
            ":residual-proj-v2:"
        } else {
            ":residual-proj-v1:"
        };
        let Some(after_tag) = remaining.strip_prefix(expected_tag) else {
            return false;
        };
        let Some((hex_part, after_hex)) = after_tag.split_at_checked(64) else {
            return false;
        };
        if !is_sha256_hex(hex_part) {
            return false;
        }
        let Some(after_cfg) = after_hex.strip_prefix(":00000000:0f:all:all") else {
            return false;
        };
        remaining = after_cfg;
    }
    remaining == suffix.as_str()
}

pub(super) fn validate_native_identity_for_representation(
    bytes: &[u8],
    representation_kind: super::WeightRepresentation,
    workers: WorkerReadiness<'_>,
) -> Result<(), NativeIdentityError> {
    let body = super::validate_response(bytes, 200).map_err(|_| NativeIdentityError::Framing)?;
    let crate::Object(models): crate::Object<Models<'_>> =
        serde_json::from_slice(body).map_err(|_| NativeIdentityError::Schema)?;
    let [crate::Object(model)] = &models.data;
    let is_nariq = matches!(representation_kind, super::WeightRepresentation::NariQ(_));
    let (id, hash, representation) = match representation_kind {
        super::WeightRepresentation::Source => return Err(NativeIdentityError::Model),
        super::WeightRepresentation::NariQ(variant) => (
            variant.model_id(),
            variant.sha256(),
            variant.representation_name(),
        ),
        super::WeightRepresentation::Bonsai25(variant) => (
            variant.model_id(),
            variant.sha256(),
            variant.representation_name(),
        ),
    };
    if &*model.id != id
        || &*model.object != "model"
        || &*model.model_sha256 != hash
        || &*model.template_sha256 != crate::inference::TEMPLATE_SHA256
        || &*model.runtime != "prism-inference"
        || model.seed != 42
        || model.weight_representation.as_deref() != Some(representation)
    {
        return Err(NativeIdentityError::Model);
    }
    if model.context_tokens != workers.context_tokens {
        return Err(NativeIdentityError::ContextTokens);
    }
    if !workers.accepts(model.row_workers)
        || !workers.accepts_prefill_row_workers(model.prefill_row_workers)
    {
        return Err(NativeIdentityError::RowWorkers);
    }
    let expected_checkpoints =
        (workers.prompt_reuse_checkpoints > 1).then_some(workers.prompt_reuse_checkpoints);
    let expected_reuse = workers
        .prompt_reuse
        .enabled()
        .then_some(workers.prompt_reuse.as_str());
    if model.prompt_reuse.as_deref() != expected_reuse
        || model.prompt_reuse_checkpoints != expected_checkpoints
    {
        return Err(NativeIdentityError::PromptReuse);
    }
    let daisyrose_matches = match workers.daisyrose {
        Some((expected_sha, expected_max_rank)) => {
            model.supports_daisyrose_scale == Some(true)
                && model.daisyrose_scale_range == Some([0, 2])
                && model.daisyrose_adapter_sha256.as_deref() == Some(expected_sha)
                && model.daisyrose_adapter_max_rank == Some(expected_max_rank)
        }
        None => {
            model.supports_daisyrose_scale.is_none()
                && model.daisyrose_scale_range.is_none()
                && model.daisyrose_adapter_sha256.is_none()
                && model.daisyrose_adapter_max_rank.is_none()
        }
    };
    if !daisyrose_matches {
        return Err(NativeIdentityError::Adapter);
    }
    let extra_loras_match = if workers.extra_loras.is_empty() {
        model.extra_lora_adapters.is_none()
    } else if let Some(observed) = model.extra_lora_adapters.as_deref()
        && observed.len() == workers.extra_loras.len()
    {
        observed
            .iter()
            .zip(workers.extra_loras.iter())
            .enumerate()
            .all(
                |(index, (crate::Object(entry), (expected_sha, expected_rank)))| {
                    u32::try_from(index + 1).is_ok_and(|expected_id| {
                        entry.id == expected_id
                            && &*entry.sha256 == *expected_sha
                            && entry.max_rank == *expected_rank
                    })
                },
            )
    } else {
        false
    };
    if !extra_loras_match {
        return Err(NativeIdentityError::Adapter);
    }
    let compacted_ffn_matches = if workers.compacted_ffn {
        model.compacted_ffn_active == Some(true)
    } else {
        matches!(model.compacted_ffn_active, None | Some(false))
    };
    if !compacted_ffn_matches {
        return Err(NativeIdentityError::Adapter);
    }
    let residual_matches = match workers.residual_projection {
        Some(expected_sha) => {
            let format_matches = if workers.residual_projection_is_v2 {
                model.residual_projection_is_v2 == Some(true)
            } else {
                matches!(model.residual_projection_is_v2, None | Some(false))
            };
            model.supports_residual_projection == Some(true)
                && model.residual_projection_scale_range == Some([0, 2])
                && model.residual_projection_sha256.as_deref() == Some(expected_sha)
                && format_matches
        }
        None => {
            !workers.residual_projection_is_v2
                && model.supports_residual_projection.is_none()
                && model.residual_projection_scale_range.is_none()
                && model.residual_projection_sha256.is_none()
                && model.residual_projection_is_v2.is_none()
        }
    };
    if !residual_matches {
        return Err(NativeIdentityError::Adapter);
    }
    if !workers.allow_vulkan_residual_v2
        && workers.placement == crate::inference::Placement::Vulkan
        && workers.residual_projection_is_v2
    {
        return Err(NativeIdentityError::Placement);
    }
    if !cache_identity_matches(model, workers, is_nariq) {
        return Err(NativeIdentityError::KvCacheGraph);
    }
    let expected_prefill = workers
        .cpu_prefill
        .map_or((None, None), |(tokens, scratch)| {
            (Some(tokens), Some(scratch))
        });
    let expected_gdn = workers.cpu_prefill_gdn_wy_f32.then_some("wy-f32");
    if (model.cpu_prefill_tokens, model.cpu_prefill_scratch_bytes) != expected_prefill
        || model.cpu_prefill_gdn.as_deref() != expected_gdn
    {
        return Err(NativeIdentityError::CpuPrefill);
    }
    use crate::inference::SpeculativeMode;
    let expected_speculation = workers
        .cpu_speculation
        .map_or((None, None, None), |(tokens, scratch, checkpoint)| {
            (Some(tokens), Some(scratch), Some(checkpoint))
        });
    if (
        model.cpu_speculative_tokens,
        model.cpu_verification_scratch_bytes,
        model.cpu_speculative_checkpoint_bytes,
    ) != expected_speculation
    {
        return Err(NativeIdentityError::CpuSpeculation);
    }
    let spec_mode_matches = match workers.cpu_speculative_mode {
        SpeculativeMode::Mtp => {
            workers.cpu_speculation.is_some()
                && workers
                    .cpu_speculative_pre_head_bytes
                    .is_some_and(|bytes| bytes > 0)
                && model.cpu_speculative_mode.as_deref() == Some("mtp")
                && model.cpu_speculative_pre_head_bytes == workers.cpu_speculative_pre_head_bytes
        }
        SpeculativeMode::Suffix | SpeculativeMode::None => {
            // Preserve legacy suffix readiness callers that omit cpu_speculative_mode.
            let allow_suffix = workers.cpu_speculative_mode == SpeculativeMode::Suffix
                || workers.cpu_speculation.is_some();
            workers.cpu_speculative_pre_head_bytes.is_none()
                && model.cpu_speculative_pre_head_bytes.is_none()
                && if allow_suffix {
                    matches!(model.cpu_speculative_mode.as_deref(), None | Some("suffix"))
                } else {
                    model.cpu_speculative_mode.is_none()
                }
        }
    };
    if !spec_mode_matches {
        return Err(NativeIdentityError::CpuSpeculation);
    }
    let (expected_placement, expected_backend) = match workers.placement {
        crate::inference::Placement::Auto => (None, None),
        crate::inference::Placement::Cpu => (Some("cpu"), Some("cpu")),
        crate::inference::Placement::Vulkan => (Some("vulkan"), Some("adreno-vulkan")),
        crate::inference::Placement::Composite => {
            (Some("composite"), Some("composite-hexagon-vulkan"))
        }
    };
    if model.placement.as_deref() != expected_placement
        || model.projection_backend.as_deref() != expected_backend
        || (workers.placement == crate::inference::Placement::Vulkan
            && model.supports_cognitive_controls == Some(true))
        || (workers.placement != crate::inference::Placement::Vulkan
            && model.supports_compact_top_k_one == Some(true))
    {
        return Err(NativeIdentityError::Placement);
    }
    use crate::inference::AcceleratorTrial;
    let explicit_compact =
        workers.accelerator_trial == Some(AcceleratorTrial::VulkanCompactSampledTopK);
    let compact_matches = match (
        workers.placement,
        explicit_compact,
        model.vulkan_compact_sampled_top_k,
    ) {
        (crate::inference::Placement::Vulkan, true, Some(true)) => true,
        // Accept both legacy v0.1.62 (omitted) and default-on v0.1.63+ (`Some(true)`).
        (crate::inference::Placement::Vulkan, false, None | Some(true)) => true,
        (crate::inference::Placement::Vulkan, _, Some(false)) => false,
        (_, false, None) => true,
        _ => false,
    };
    let compact_active = model.vulkan_compact_sampled_top_k == Some(true);
    let expected_hybrid =
        (workers.accelerator_trial == Some(AcceleratorTrial::SerialHybridPrefill)).then_some(true);
    if !compact_matches
        || model.serial_hybrid_prefill != expected_hybrid
        || (compact_active
            && (workers.placement != crate::inference::Placement::Vulkan
                || model.supports_compact_top_k_one != Some(true)
                || !workers.extra_loras.is_empty()
                || workers.compacted_ffn))
        || (expected_hybrid.is_some()
            && (workers.placement != crate::inference::Placement::Composite
                || workers.cpu_prefill.is_none()
                || workers.cpu_prefill_gdn_wy_f32
                || workers.cpu_speculation.is_some()
                || workers.cpu_speculative_mode.is_enabled()
                || workers.vision))
    {
        return Err(NativeIdentityError::Placement);
    }
    let trial_opts = workers.accelerator_trial_options;
    let expected_full_residency = trial_opts.hexagon_full_residency.then_some(true);
    let expected_arena_count = trial_opts.hexagon_full_residency.then_some(16_u8);
    let expected_prefill_n_gt_1 = trial_opts.hexagon_prefill_n_gt_1.then_some(true);
    let expected_coopmat_prefill = trial_opts.vulkan_coopmat_prefill.then_some(true);
    let expected_chunkwise_gdn = trial_opts.vulkan_chunkwise_gdn.then_some(true);
    if model.hexagon_full_residency != expected_full_residency
        || model.hexagon_arena_count != expected_arena_count
        || model.hexagon_prefill_n_gt_1 != expected_prefill_n_gt_1
        || model.vulkan_coopmat_prefill != expected_coopmat_prefill
        || model.vulkan_chunkwise_gdn != expected_chunkwise_gdn
    {
        return Err(NativeIdentityError::Placement);
    }
    if trial_opts.hexagon_full_residency
        && (!matches!(
            workers.placement,
            crate::inference::Placement::Auto | crate::inference::Placement::Composite
        ) || workers.cpu_speculation.is_some()
            || workers.cpu_speculative_mode.is_enabled())
    {
        return Err(NativeIdentityError::Placement);
    }
    if trial_opts.hexagon_prefill_n_gt_1
        && (!matches!(
            workers.placement,
            crate::inference::Placement::Auto | crate::inference::Placement::Composite
        ) || workers.cpu_prefill.is_none()
            || workers.cpu_speculation.is_some()
            || workers.cpu_speculative_mode.is_enabled()
            || !model.startup_projection.as_ref().is_some_and(|sp| {
                matches!(
                    &*sp.effective,
                    "hexagon-native-q2"
                        | "hexagon-native-q2-partial"
                        | "hexagon-v81-full-residency"
                        | "composite-hexagon-vulkan"
                )
            }))
    {
        return Err(NativeIdentityError::Placement);
    }
    if trial_opts.vulkan_coopmat_prefill
        && (!matches!(
            workers.placement,
            crate::inference::Placement::Vulkan | crate::inference::Placement::Composite
        ) || model
            .startup_projection
            .as_ref()
            .and_then(|sp| sp.cooperative_matrix)
            != Some(true))
    {
        return Err(NativeIdentityError::Placement);
    }
    if trial_opts.vulkan_chunkwise_gdn
        && !matches!(
            workers.placement,
            crate::inference::Placement::Vulkan | crate::inference::Placement::Composite
        )
    {
        return Err(NativeIdentityError::Placement);
    }
    if !startup_projection_matches(model, workers, is_nariq) {
        return Err(NativeIdentityError::StartupProjection);
    }
    let vision_match = if is_nariq {
        !workers.vision
            && workers.mmproj_sha256.is_none()
            && !model.vision.unwrap_or(false)
            && model.mmproj_sha256.is_none()
            && model.image_max_tokens.is_none()
    } else if workers.vision {
        let expected_mmproj_sha256 = workers
            .mmproj_sha256
            .unwrap_or(crate::inference::MMPROJ_SHA256);
        model.vision == Some(true)
            && model.mmproj_sha256.as_deref() == Some(expected_mmproj_sha256)
            && model.image_max_tokens == Some(bonsai_cpu_policy::DEFAULT_IMAGE_MAX_TOKENS)
    } else {
        workers.mmproj_sha256.is_none()
            && !model.vision.unwrap_or(false)
            && model.mmproj_sha256.is_none()
            && model.image_max_tokens.is_none()
    };
    if !vision_match {
        return Err(NativeIdentityError::Vision);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{NativeIdentityError, WorkerReadiness};
    use bonsai_cpu_policy::Bonsai25Variant;

    fn validate_native_identity(
        bytes: &[u8],
        ptq1: bool,
        workers: WorkerReadiness<'_>,
    ) -> std::io::Result<()> {
        let variant = if ptq1 {
            Bonsai25Variant::Ptq1
        } else {
            Bonsai25Variant::Pq2
        };
        super::validate_native_identity_for_representation(
            bytes,
            super::super::WeightRepresentation::Bonsai25(variant),
            workers,
        )
        .map_err(|error| std::io::Error::other(error.reason()))
    }

    fn validate_native_identity_detailed(
        bytes: &[u8],
        ptq1: bool,
        workers: WorkerReadiness<'_>,
    ) -> Result<(), NativeIdentityError> {
        let variant = if ptq1 {
            Bonsai25Variant::Ptq1
        } else {
            Bonsai25Variant::Pq2
        };
        super::validate_native_identity_for_representation(
            bytes,
            super::super::WeightRepresentation::Bonsai25(variant),
            workers,
        )
    }

    fn kv_cache_model(ptq1: bool) -> (serde_json::Value, String) {
        use serde_json::json;
        let variant = if ptq1 {
            Bonsai25Variant::Ptq1
        } else {
            Bonsai25Variant::Pq2
        };
        let hash = variant.sha256();
        let graph = format!(
            "{hash}:qwen35-text-v1:nonflash-f16:kv-rsq4-d256-rht3-v1:gdn-f32:prism-arm64-fused-v1"
        );
        let model = json!({
            "id": variant.model_id(),
            "object": "model", "model_sha256": hash,
            "template_sha256": crate::inference::TEMPLATE_SHA256,
            "runtime": "prism-inference", "context_tokens": 8192, "seed": 42,
            "weight_representation": variant.representation_name(),
            "row_workers": 4, "prefill_row_workers": 4,
            "kv_cache": "rsq4", "startup_graph_identity": graph,
            "startup_projection": projection_startup("cpu"),
        });
        (model, graph)
    }

    fn model_response(model: &serde_json::Value) -> Result<Vec<u8>, serde_json::Error> {
        crate::test_util::http_models_response(model)
    }

    fn projection_startup(effective: &str) -> serde_json::Value {
        serde_json::json!({"schema_version":1,"requested":"auto","effective":effective,
            "identity": if effective == "hexagon-native-q2" {
                Some("hexagon-hvx-native-q2-resident-v1-experimental")
            } else { None },
            "resident_tensors": if effective == "hexagon-native-q2" {168} else {0},
            "resident_weight_bytes": if effective == "hexagon-native-q2" {2_888_663_040_u64} else {0},
            "host_metadata_bytes": if effective == "hexagon-native-q2" {4096} else {0}})
    }

    #[test]
    fn projection_startup_binds_completed_residency_and_requested_policy()
    -> Result<(), serde_json::Error> {
        use crate::inference::{KvCache, Placement};
        let (mut model, _) = kv_cache_model(false);
        let auto = WorkerReadiness {
            kv_cache: Some(KvCache::Rsq4),
            ..WorkerReadiness::new(4)
        };
        if let Some(object) = model.as_object_mut() {
            object.remove("startup_projection");
        }
        assert!(validate_native_identity(&model_response(&model)?, false, auto).is_err());
        for effective in ["cpu", "hexagon-native-q2"] {
            model["startup_projection"] = projection_startup(effective);
            assert!(validate_native_identity(&model_response(&model)?, false, auto).is_ok());
        }
        let cpu = WorkerReadiness {
            placement: Placement::Cpu,
            ..auto
        };
        model["placement"] = serde_json::json!("cpu");
        model["projection_backend"] = serde_json::json!("cpu");
        assert!(validate_native_identity(&model_response(&model)?, false, cpu).is_err());
        model["startup_projection"] = projection_startup("cpu");
        model["startup_projection"]["requested"] = serde_json::json!("cpu");
        assert!(validate_native_identity(&model_response(&model)?, false, cpu).is_ok());
        let (mut ptq1, _) = kv_cache_model(true);
        ptq1["startup_projection"] = projection_startup("hexagon-native-q2");
        assert!(validate_native_identity(&model_response(&ptq1)?, true, auto).is_ok());
        ptq1["startup_projection"] = projection_startup("cpu");
        assert!(validate_native_identity(&model_response(&ptq1)?, true, auto).is_ok());
        Ok(())
    }

    #[test]
    fn partial_hexagon_projection_startup_accepts_v73_and_v81_bounds()
    -> Result<(), serde_json::Error> {
        use crate::inference::{KvCache, Placement};
        use serde_json::json;

        let (mut model, _) = kv_cache_model(false);
        let (mut ptq1, _) = kv_cache_model(true);
        let auto = WorkerReadiness {
            kv_cache: Some(KvCache::Rsq4),
            ..WorkerReadiness::new(4)
        };
        for identity in [
            "hexagon-v73-hvx-native-q2-partial-v1-experimental",
            "hexagon-v81-hvx-native-q2-partial-v1-experimental",
        ] {
            model["startup_projection"] = json!({
                "schema_version": 1,
                "requested": "auto",
                "effective": "hexagon-native-q2-partial",
                "identity": identity,
                "resident_tensors": 144,
                "resident_weight_bytes": 1_800_000_000_u64,
                "host_metadata_bytes": 4096,
            });
            assert!(
                validate_native_identity(&model_response(&model)?, false, auto).is_ok(),
                "PQ2 {identity}"
            );
            ptq1["startup_projection"] = model["startup_projection"].clone();
            assert!(
                validate_native_identity(&model_response(&ptq1)?, true, auto).is_ok(),
                "PTQ1 {identity}"
            );
        }

        let cpu = WorkerReadiness {
            placement: Placement::Cpu,
            ..auto
        };
        let mut cpu_model = model.clone();
        cpu_model["placement"] = json!("cpu");
        cpu_model["projection_backend"] = json!("cpu");
        cpu_model["startup_projection"]["requested"] = json!("cpu");
        assert!(validate_native_identity(&model_response(&cpu_model)?, false, cpu).is_err());

        for (field, value) in [
            ("identity", json!(null)),
            (
                "identity",
                json!("hexagon-v73-hvx-native-q2-v1-experimental"),
            ),
            (
                "identity",
                json!("hexagon-hvx-native-q2-resident-v1-experimental"),
            ),
            ("resident_tensors", json!(0)),
            ("resident_tensors", json!(168)),
            ("resident_weight_bytes", json!(0)),
            ("resident_weight_bytes", json!(2_888_663_040_u64)),
            ("host_metadata_bytes", json!(0)),
            ("host_metadata_bytes", json!(524_289)),
        ] {
            for (fixture, is_ptq1) in [(&model, false), (&ptq1, true)] {
                let mut candidate = fixture.clone();
                candidate["startup_projection"][field] = value.clone();
                assert!(
                    validate_native_identity(&model_response(&candidate)?, is_ptq1, auto).is_err(),
                    "{field} (PTQ1={is_ptq1})"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn projection_startup_rejects_inconsistent_unknown_and_ambiguous_facts()
    -> Result<(), serde_json::Error> {
        use crate::inference::KvCache;
        use serde_json::json;
        let (model, _) = kv_cache_model(false);
        let auto = WorkerReadiness {
            kv_cache: Some(KvCache::Rsq4),
            ..WorkerReadiness::new(4)
        };
        for (field, value) in [
            ("schema_version", json!(2)),
            ("schema_version", json!(true)),
            ("requested", json!("cpu")),
            ("effective", json!("hexagon")),
            ("identity", json!(null)),
            ("identity", json!("changed")),
            ("resident_tensors", json!(167)),
            ("resident_tensors", json!(169)),
            ("resident_weight_bytes", json!(2_888_663_041_u64)),
            ("host_metadata_bytes", json!(0)),
            ("host_metadata_bytes", json!(524_289)),
            ("unreviewed_field", json!(true)),
        ] {
            let mut candidate = model.clone();
            candidate["startup_projection"] = projection_startup("hexagon-native-q2");
            candidate["startup_projection"][field] = value;
            assert!(
                validate_native_identity(&model_response(&candidate)?, false, auto).is_err(),
                "{field}"
            );
        }
        for invalid in [
            json!(null),
            json!({}),
            json!("cpu"),
            json!([]),
            json!([1, "auto", "cpu", null, 0, 0, 0]),
        ] {
            let mut candidate = model.clone();
            candidate["startup_projection"] = invalid;
            assert!(validate_native_identity(&model_response(&candidate)?, false, auto).is_err());
        }
        for field in [
            "schema_version",
            "requested",
            "effective",
            "identity",
            "resident_tensors",
            "resident_weight_bytes",
            "host_metadata_bytes",
        ] {
            let mut candidate = model.clone();
            candidate["startup_projection"] = projection_startup("cpu");
            if let Some(object) = candidate["startup_projection"].as_object_mut() {
                object.remove(field);
            }
            assert!(
                validate_native_identity(&model_response(&candidate)?, false, auto).is_err(),
                "missing {field}"
            );
        }
        let mut candidate = model;
        candidate["startup_projection"] = projection_startup("cpu");
        candidate["startup_projection"]["resident_weight_bytes"] = json!(1);
        assert!(validate_native_identity(&model_response(&candidate)?, false, auto).is_err());
        // Check duplicate names before a Value map could erase the ambiguity.
        candidate["startup_projection"] = projection_startup("cpu");
        let body = json!({"data":[candidate]}).to_string().replace(
            "\"schema_version\":1",
            "\"schema_version\":1,\"schema_version\":1",
        );
        let bytes = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .into_bytes();
        assert!(validate_native_identity(&bytes, false, auto).is_err());
        Ok(())
    }

    #[test]
    fn projection_startup_external_identity_never_asserts_residency()
    -> Result<(), serde_json::Error> {
        use crate::inference::KvCache;
        use serde_json::json;
        let (mut model, _) = kv_cache_model(false);
        let auto = WorkerReadiness {
            kv_cache: Some(KvCache::Rsq4),
            ..WorkerReadiness::new(4)
        };
        model["startup_projection"] = projection_startup("external");
        for identity in ["", " ", "bad\nidentity", &"x".repeat(257)] {
            model["startup_projection"]["identity"] = json!(identity);
            assert!(validate_native_identity(&model_response(&model)?, false, auto).is_err());
        }
        model["startup_projection"]["identity"] = json!("reviewed-external-executor-v1");
        assert!(validate_native_identity(&model_response(&model)?, false, auto).is_ok());
        model["startup_projection"]["resident_tensors"] = json!(168);
        assert!(validate_native_identity(&model_response(&model)?, false, auto).is_err());
        Ok(())
    }

    #[test]
    fn cpu_placement_readiness_requires_both_requested_and_effective_cpu()
    -> Result<(), serde_json::Error> {
        use crate::inference::{KvCache, Placement};
        use serde_json::json;

        for ptq1 in [false, true] {
            let (mut model, _) = kv_cache_model(ptq1);
            let auto = WorkerReadiness {
                kv_cache: Some(KvCache::Rsq4),
                ..WorkerReadiness::new(4)
            };
            let cpu = WorkerReadiness {
                placement: Placement::Cpu,
                ..auto
            };
            assert!(validate_native_identity(&model_response(&model)?, ptq1, auto).is_ok());
            assert!(validate_native_identity(&model_response(&model)?, ptq1, cpu).is_err());
            model["placement"] = json!("cpu");
            model["projection_backend"] = json!("cpu");
            model["startup_projection"]["requested"] = json!("cpu");
            let bytes = model_response(&model)?;
            assert!(validate_native_identity(&bytes, ptq1, cpu).is_ok());
            assert!(validate_native_identity(&bytes, ptq1, auto).is_err());
            for field in ["placement", "projection_backend"] {
                let mut missing = model.clone();
                if let Some(object) = missing.as_object_mut() {
                    object.remove(field);
                }
                assert!(validate_native_identity(&model_response(&missing)?, ptq1, cpu).is_err());
                for value in [
                    json!("auto"),
                    json!("CPU"),
                    json!("hexagon"),
                    json!(null),
                    json!(true),
                    json!(1),
                    json!([]),
                ] {
                    let mut changed = model.clone();
                    changed[field] = value;
                    assert!(
                        validate_native_identity(&model_response(&changed)?, ptq1, cpu).is_err()
                    );
                    assert!(
                        validate_native_identity(&model_response(&changed)?, ptq1, auto).is_err()
                    );
                }
            }
        }
        let cpu = WorkerReadiness {
            placement: Placement::Cpu,
            ..WorkerReadiness::new(4)
        };
        for extra in [
            "\"placement\":\"cpu\",\"projection_backend\":\"cpu\",\"placement\":\"cpu\"",
            "\"placement\":\"cpu\",\"projection_backend\":\"cpu\",\"projection_backend\":\"cpu\"",
        ] {
            assert!(
                validate_native_identity(&response(Some(&format!("4,{extra}"))), false, cpu)
                    .is_err()
            );
        }
        Ok(())
    }

    #[test]
    fn kv_cache_readiness_binds_profile_and_graph_identity() -> Result<(), serde_json::Error> {
        use crate::inference::KvCache;
        use serde_json::json;
        for policy in [KvCache::Rsq4, KvCache::Rsq4Kvf, KvCache::Rsq4K3v] {
            for ptq1 in [false, true] {
                let (mut model, graph) = kv_cache_model(ptq1);
                let graph = graph.replace("kv-rsq4-", &format!("kv-{}-", policy.as_str()));
                model["kv_cache"] = json!(policy.as_str());
                model["startup_graph_identity"] = json!(graph);
                let f16 = WorkerReadiness::new(4);
                let selected = WorkerReadiness {
                    kv_cache: Some(policy),
                    ..f16
                };
                let bytes = model_response(&model)?;
                assert!(validate_native_identity(&bytes, ptq1, selected).is_ok());
                assert!(validate_native_identity(&bytes, ptq1, f16).is_err());
                let other = if policy == KvCache::Rsq4 {
                    KvCache::Rsq4K3v
                } else {
                    KvCache::Rsq4
                };
                for (field, replacement) in [
                    ("kv_cache", json!("f16")),
                    ("kv_cache", json!(other.as_str())),
                    ("kv_cache", json!(null)),
                    ("startup_graph_identity", json!("wrong-model-or-codec")),
                    (
                        "startup_graph_identity",
                        json!(format!("{graph}:unexpected")),
                    ),
                    (
                        "startup_graph_identity",
                        json!(graph.replace(policy.as_str(), other.as_str())),
                    ),
                    ("startup_graph_identity", json!(null)),
                ] {
                    let mut changed = model.clone();
                    changed[field] = replacement;
                    assert!(
                        validate_native_identity(&model_response(&changed)?, ptq1, selected)
                            .is_err()
                    );
                }
                for field in ["kv_cache", "startup_graph_identity"] {
                    let mut changed = model.clone();
                    if let Some(object) = changed.as_object_mut() {
                        object.remove(field);
                    }
                    assert!(
                        validate_native_identity(&model_response(&changed)?, ptq1, selected)
                            .is_err()
                    );
                }
                if let Some(object) = model.as_object_mut() {
                    object.remove("kv_cache");
                    object.remove("startup_graph_identity");
                }
                let bytes = model_response(&model)?;
                assert!(validate_native_identity(&bytes, ptq1, f16).is_ok());
                assert!(validate_native_identity(&bytes, ptq1, selected).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn cpu_prefill_readiness_binds_tokens_scratch_projection_and_graph_identity()
    -> Result<(), serde_json::Error> {
        use crate::inference::KvCache;
        use serde_json::json;

        let scratch = 11_501_568_usize;
        for kv in [KvCache::F16, KvCache::Rsq4] {
            let (mut prefill_model, _) = kv_cache_model(false);
            prefill_model["startup_projection"] = projection_startup("cpu");
            prefill_model["cpu_prefill_tokens"] = json!(8);
            prefill_model["cpu_prefill_scratch_bytes"] = json!(scratch);
            let base_graph = prefill_model["startup_graph_identity"]
                .as_str()
                .map_or_else(String::new, ToOwned::to_owned);
            let updated_graph = if kv == KvCache::F16 {
                prefill_model.as_object_mut().map(|o| o.remove("kv_cache"));
                format!(
                    "{}:cpu-tiled-ffn-v1:8",
                    base_graph.replace("kv-rsq4-d256-rht3-v1", "kv-f16")
                )
            } else {
                format!("{base_graph}:cpu-tiled-ffn-v1:8")
            };
            prefill_model["startup_graph_identity"] = json!(updated_graph);
            let policy = WorkerReadiness {
                kv_cache: Some(kv),
                cpu_prefill: Some((8, scratch)),
                ..WorkerReadiness::new(4)
            };
            assert_eq!(
                validate_native_identity_detailed(&model_response(&prefill_model)?, false, policy),
                Ok(())
            );

            let mut wrong_scratch = prefill_model.clone();
            wrong_scratch["cpu_prefill_scratch_bytes"] = json!(scratch + 1);
            assert_eq!(
                validate_native_identity_detailed(&model_response(&wrong_scratch)?, false, policy),
                Err(NativeIdentityError::CpuPrefill)
            );

            // Mixed-phase Hexagon decode remains supported alongside CPU tiled prefill
            // whenever CPU speculation is disabled, while "external" stays excluded.
            let mut hex_active = prefill_model.clone();
            hex_active["startup_projection"] = projection_startup("hexagon-native-q2");
            assert_eq!(
                validate_native_identity_detailed(&model_response(&hex_active)?, false, policy),
                Ok(())
            );

            let mut external_active = prefill_model;
            external_active["startup_projection"] = projection_startup("external");
            assert_eq!(
                validate_native_identity_detailed(
                    &model_response(&external_active)?,
                    false,
                    policy,
                ),
                Err(NativeIdentityError::StartupProjection)
            );
        }
        Ok(())
    }

    #[test]
    fn branch_reuse_gdn_wy_f32_and_speculation_readiness_bind_all_fields()
    -> Result<(), serde_json::Error> {
        use crate::inference::{KvCache, PromptReuseMode};
        use serde_json::json;

        let prefill_scratch = 12_000_000_usize;
        let verify_scratch = 7_946_432_usize;
        let checkpoint_bytes = 1_073_741_824_usize;

        // Prompt-end-and-latest reuse with multi-branch checkpoints and chunkwise wy-f32 GDN prefill.
        let (mut gdn_model, _) = kv_cache_model(false);
        gdn_model.as_object_mut().map(|o| o.remove("kv_cache"));
        let base_f16 = gdn_model["startup_graph_identity"]
            .as_str()
            .map_or_else(String::new, ToOwned::to_owned)
            .replace("kv-rsq4-d256-rht3-v1", "kv-f16");
        gdn_model["startup_projection"] = projection_startup("hexagon-native-q2");
        gdn_model["prompt_reuse"] = json!("prompt-end-and-latest");
        gdn_model["prompt_reuse_checkpoints"] = json!(4);
        gdn_model["cpu_prefill_tokens"] = json!(16);
        gdn_model["cpu_prefill_scratch_bytes"] = json!(prefill_scratch);
        gdn_model["cpu_prefill_gdn"] = json!("wy-f32");
        gdn_model["startup_graph_identity"] =
            json!(format!("{base_f16}:cpu-tiled-ffn-v1:16:gdn-wy-f32-v1"));

        let gdn_policy = WorkerReadiness {
            kv_cache: Some(KvCache::F16),
            prompt_reuse: PromptReuseMode::PromptEndAndLatest,
            prompt_reuse_checkpoints: 4,
            cpu_prefill: Some((16, prefill_scratch)),
            cpu_prefill_gdn_wy_f32: true,
            ..WorkerReadiness::new(8)
        };
        let mut gdn_eight = gdn_model.clone();
        gdn_eight["row_workers"] = json!(8);
        gdn_eight["prefill_row_workers"] = json!(8);
        assert_eq!(
            validate_native_identity_detailed(&model_response(&gdn_eight)?, false, gdn_policy),
            Ok(())
        );

        let mut wrong_gdn = gdn_eight.clone();
        wrong_gdn
            .as_object_mut()
            .map(|o| o.remove("cpu_prefill_gdn"));
        assert_eq!(
            validate_native_identity_detailed(&model_response(&wrong_gdn)?, false, gdn_policy),
            Err(NativeIdentityError::CpuPrefill)
        );

        let mut wrong_ckpts = gdn_eight;
        wrong_ckpts["prompt_reuse_checkpoints"] = json!(2);
        assert_eq!(
            validate_native_identity_detailed(&model_response(&wrong_ckpts)?, false, gdn_policy),
            Err(NativeIdentityError::PromptReuse)
        );

        // Speculative decoding with K4/V4 cache requires CPU projection and :cpu-tiled-verify-v1.
        let (mut spec_model, base_rsq4) = kv_cache_model(false);
        spec_model["row_workers"] = json!(8);
        spec_model["prefill_row_workers"] = json!(8);
        spec_model["startup_projection"] = projection_startup("cpu");
        spec_model["cpu_prefill_tokens"] = json!(16);
        spec_model["cpu_prefill_scratch_bytes"] = json!(prefill_scratch);
        spec_model["cpu_speculative_tokens"] = json!(4);
        spec_model["cpu_verification_scratch_bytes"] = json!(verify_scratch);
        spec_model["cpu_speculative_checkpoint_bytes"] = json!(checkpoint_bytes);
        spec_model["startup_graph_identity"] = json!(format!(
            "{base_rsq4}:cpu-tiled-ffn-v1:16:cpu-tiled-verify-v1"
        ));

        let spec_policy = WorkerReadiness {
            kv_cache: Some(KvCache::Rsq4),
            cpu_prefill: Some((16, prefill_scratch)),
            cpu_speculation: Some((4, verify_scratch, checkpoint_bytes)),
            ..WorkerReadiness::new(8)
        };
        assert_eq!(
            validate_native_identity_detailed(&model_response(&spec_model)?, false, spec_policy),
            Ok(())
        );

        let mut wrong_spec = spec_model.clone();
        wrong_spec["cpu_speculative_tokens"] = json!(5);
        assert_eq!(
            validate_native_identity_detailed(&model_response(&wrong_spec)?, false, spec_policy),
            Err(NativeIdentityError::CpuSpeculation)
        );

        let mut hex_spec = spec_model;
        hex_spec["startup_projection"] = projection_startup("hexagon-native-q2");
        assert_eq!(
            validate_native_identity_detailed(&model_response(&hex_spec)?, false, spec_policy),
            Err(NativeIdentityError::StartupProjection)
        );

        Ok(())
    }

    fn response(workers: Option<&str>) -> Vec<u8> {
        let variant = Bonsai25Variant::Pq2;
        let extension =
            workers.map_or_else(String::new, |workers| format!(",\"row_workers\":{workers}"));
        let prefill_row_workers = workers
            .and_then(|value| value.split(',').next())
            .filter(|value| !value.is_empty())
            .unwrap_or("4");
        let body = format!(
            "{{\"data\":[{{\"id\":\"{}\",\"object\":\"model\",\"model_sha256\":\"{}\",\"template_sha256\":\"{}\",\"runtime\":\"prism-inference\",\"weight_representation\":\"{}\",\"context_tokens\":8192,\"seed\":42,\"prefill_row_workers\":{prefill_row_workers},\"startup_projection\":{{\"schema_version\":1,\"requested\":\"auto\",\"effective\":\"cpu\",\"identity\":null,\"resident_tensors\":0,\"resident_weight_bytes\":0,\"host_metadata_bytes\":0}}{extension}}}]}}",
            variant.model_id(),
            variant.sha256(),
            crate::inference::TEMPLATE_SHA256,
            variant.representation_name(),
        );
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .into_bytes()
    }

    #[test]
    fn worker_readiness_always_requires_matching_row_workers() {
        for expected in [1, 4, 8, 12] {
            let policy = WorkerReadiness::new(expected);
            assert!(validate_native_identity(&response(None), false, policy).is_err());
            assert!(
                validate_native_identity(&response(Some(&expected.to_string())), false, policy,)
                    .is_ok()
            );
            let other = if expected == 1 { "4" } else { "1" };
            assert!(validate_native_identity(&response(Some(other)), false, policy).is_err());
        }
    }

    #[test]
    fn prompt_reuse_readiness_must_match_the_explicit_request_exactly() {
        let reset = WorkerReadiness::new(4);
        let latest = WorkerReadiness {
            prompt_reuse: crate::inference::PromptReuseMode::Latest,
            ..reset
        };
        assert!(validate_native_identity(&response(Some("4")), false, reset).is_ok());
        assert!(validate_native_identity(&response(Some("4")), false, latest).is_err());
        for extension in [
            "\"latest\"",
            "\"disabled\"",
            "\"Latest\"",
            "null",
            "true",
            "0",
            "{}",
            "[]",
            "\"latest\",\"prompt_reuse\":\"latest\"",
        ] {
            let bytes = response(Some(&format!("4,\"prompt_reuse\":{extension}")));
            assert!(validate_native_identity(&bytes, false, reset).is_err());
            assert_eq!(
                validate_native_identity(&bytes, false, latest).is_ok(),
                extension == "\"latest\"",
                "{extension}"
            );
        }
    }

    #[test]
    fn current_release_requires_workers_for_every_representation_profile()
    -> Result<(), serde_json::Error> {
        use serde_json::json;

        for ptq1 in [false, true] {
            let variant = if ptq1 {
                Bonsai25Variant::Ptq1
            } else {
                Bonsai25Variant::Pq2
            };
            for expected in [1, 4] {
                let model = json!({
                    "id": variant.model_id(),
                    "object": "model",
                    "model_sha256": variant.sha256(),
                    "template_sha256": crate::inference::TEMPLATE_SHA256,
                    "runtime": "prism-inference", "context_tokens": 8192, "seed": 42,
                    "prefill_row_workers": expected,
                    "startup_projection": projection_startup("cpu"),
                    "weight_representation": variant.representation_name(),
                });
                for observed in [None, Some(1), Some(4)] {
                    let mut candidate = model.clone();
                    if let Some(workers) = observed {
                        candidate["row_workers"] = json!(workers);
                    }
                    let body = serde_json::to_string(&json!({"data": [candidate]}))?;
                    let framed = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                        body.len()
                    );
                    assert_eq!(
                        validate_native_identity(
                            framed.as_bytes(),
                            ptq1,
                            WorkerReadiness::new(expected)
                        )
                        .is_ok(),
                        observed == Some(expected),
                        "ptq1={ptq1}, expected={expected}, observed={observed:?}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn worker_readiness_rejects_coercion_unbounded_counts_and_duplicate_fields() {
        let policy = WorkerReadiness::new(4);
        for invalid in [
            "null",
            "\"4\"",
            "0",
            "2",
            "16",
            "17",
            "-1",
            "256",
            "18446744073709551616",
            "4.0",
            "true",
            "[]",
            "{}",
            "4,\"row_workers\":4",
            "4,\"row_workers\":null",
        ] {
            assert!(
                validate_native_identity(&response(Some(invalid)), false, policy).is_err(),
                "{invalid}"
            );
        }
        for expected in [0, 2, 16, 255] {
            let policy = WorkerReadiness::new(expected);
            assert!(validate_native_identity(&response(None), false, policy).is_err());
            assert!(
                validate_native_identity(&response(Some(&expected.to_string())), false, policy)
                    .is_err()
            );
        }
        for expected in [8, 12] {
            let policy = WorkerReadiness::new(expected);
            assert!(validate_native_identity(&response(None), false, policy).is_err());
            assert!(
                validate_native_identity(&response(Some(&expected.to_string())), false, policy)
                    .is_ok()
            );
        }
    }

    #[test]
    fn parallel_row_worker_readiness_accepts_eight_and_twelve() -> Result<(), serde_json::Error> {
        use crate::inference::KvCache;
        use serde_json::json;

        for expected in [4_u8, 8, 12] {
            let (mut model, _) = kv_cache_model(false);
            model["row_workers"] = json!(expected);
            model["prefill_row_workers"] = json!(expected);
            model["startup_projection"] = projection_startup("cpu");
            let policy = WorkerReadiness {
                kv_cache: Some(KvCache::Rsq4),
                ..WorkerReadiness::new(expected)
            };
            assert!(validate_native_identity(&model_response(&model)?, false, policy).is_ok());
            for other in [1_u8, 4, 8, 12] {
                if other != expected {
                    model["row_workers"] = json!(other);
                    assert!(
                        validate_native_identity(&model_response(&model)?, false, policy).is_err()
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn vulkan_and_composite_placements_verify_matching_startup_projection_and_reject_drift()
    -> Result<(), String> {
        use crate::inference::{KvCache, Placement};
        use serde_json::json;

        let (mut base, graph) = kv_cache_model(false);
        base["row_workers"] = json!(8);
        base["prefill_row_workers"] = json!(8);

        let mut vulkan_model = base.clone();
        let vulkan_obj = vulkan_model.as_object_mut().ok_or("Missing model object")?;
        vulkan_obj.remove("kv_cache");
        vulkan_obj.remove("startup_graph_identity");
        vulkan_model["placement"] = json!("vulkan");
        vulkan_model["projection_backend"] = json!("adreno-vulkan");
        vulkan_model["startup_projection"] = json!({
            "schema_version": 1,
            "requested": "vulkan",
            "effective": "adreno-vulkan",
            "identity": format!("adreno-vulkan-batched-v1:{}", "ab".repeat(32)),
            "resident_tensors": 256,
            "resident_weight_bytes": 4_000_000_000_u64,
            "host_metadata_bytes": 0,
        });
        let vulkan_policy = WorkerReadiness {
            kv_cache: Some(KvCache::F16),
            placement: Placement::Vulkan,
            ..WorkerReadiness::new(8)
        };
        let vulkan_wire = model_response(&vulkan_model).map_err(|e| e.to_string())?;
        assert_eq!(
            validate_native_identity_detailed(&vulkan_wire, false, vulkan_policy),
            Ok(())
        );
        assert_eq!(
            super::native_cognitive_controls(&vulkan_wire),
            crate::CognitiveControls::Fixed
        );
        let mut compact = vulkan_model.clone();
        compact["supports_compact_top_k_one"] = json!(true);
        let compact_wire = model_response(&compact).map_err(|e| e.to_string())?;
        assert_eq!(
            validate_native_identity_detailed(&compact_wire, false, vulkan_policy),
            Ok(())
        );
        assert_eq!(
            super::native_cognitive_controls(&compact_wire),
            crate::CognitiveControls::CompactTopKOne
        );
        let sampled_policy = WorkerReadiness {
            accelerator_trial: Some(crate::inference::AcceleratorTrial::VulkanCompactSampledTopK),
            ..vulkan_policy
        };
        assert_eq!(
            validate_native_identity_detailed(&compact_wire, false, sampled_policy),
            Err(NativeIdentityError::Placement)
        );
        let mut sampled = compact.clone();
        sampled["vulkan_compact_sampled_top_k"] = json!(true);
        let sampled_wire = model_response(&sampled).map_err(|e| e.to_string())?;
        assert_eq!(
            validate_native_identity_detailed(&sampled_wire, false, sampled_policy),
            Ok(())
        );
        // Default-enabled compact sampled top-k is also accepted without the explicit trial flag.
        assert_eq!(
            validate_native_identity_detailed(&sampled_wire, false, vulkan_policy),
            Ok(())
        );
        assert_eq!(
            super::native_cognitive_controls(&sampled_wire),
            crate::CognitiveControls::CompactSampledTopK
        );
        for bad in [json!(false), json!(null), json!("true")] {
            sampled["vulkan_compact_sampled_top_k"] = bad.clone();
            let bad_wire = model_response(&sampled).map_err(|e| e.to_string())?;
            assert!(validate_native_identity_detailed(&bad_wire, false, sampled_policy).is_err());
            if bad == json!(false) || bad == json!("true") {
                assert!(
                    validate_native_identity_detailed(&bad_wire, false, vulkan_policy).is_err()
                );
            }
        }
        sampled["vulkan_compact_sampled_top_k"] = json!(true);
        sampled["supports_compact_top_k_one"] = json!(false);
        let bad_compact_one = model_response(&sampled).map_err(|e| e.to_string())?;
        assert!(
            validate_native_identity_detailed(&bad_compact_one, false, sampled_policy).is_err()
        );
        assert!(validate_native_identity_detailed(&bad_compact_one, false, vulkan_policy).is_err());
        compact["supports_compact_top_k_one"] = json!(null);
        assert!(
            validate_native_identity_detailed(
                &model_response(&compact).map_err(|e| e.to_string())?,
                false,
                vulkan_policy,
            )
            .is_err()
        );
        for supports in [false, true] {
            let mut candidate = vulkan_model.clone();
            candidate["supports_cognitive_controls"] = json!(supports);
            assert_eq!(
                validate_native_identity_detailed(
                    &model_response(&candidate).map_err(|e| e.to_string())?,
                    false,
                    vulkan_policy,
                ),
                if supports {
                    Err(NativeIdentityError::Placement)
                } else {
                    Ok(())
                }
            );
        }
        for invalid_identity in [
            format!("adreno-vulkan-pq2-v1:{}", "ab".repeat(32)),
            format!("adreno-vulkan-batched-v1:{}", "AB".repeat(32)),
            format!("adreno-vulkan-batched-v1:{}", "a".repeat(63)),
        ] {
            let mut candidate = vulkan_model.clone();
            candidate["startup_projection"]["identity"] = json!(invalid_identity);
            assert_eq!(
                validate_native_identity_detailed(
                    &model_response(&candidate).map_err(|e| e.to_string())?,
                    false,
                    vulkan_policy,
                ),
                Err(NativeIdentityError::StartupProjection)
            );
        }
        let mut bad_vulkan_backend = vulkan_model.clone();
        bad_vulkan_backend["projection_backend"] = json!("cpu");
        assert_eq!(
            validate_native_identity_detailed(
                &model_response(&bad_vulkan_backend).map_err(|e| e.to_string())?,
                false,
                vulkan_policy,
            ),
            Err(NativeIdentityError::Placement)
        );
        let mut bad_vulkan_meta = vulkan_model.clone();
        bad_vulkan_meta["startup_projection"]["host_metadata_bytes"] = json!(1);
        assert_eq!(
            validate_native_identity_detailed(
                &model_response(&bad_vulkan_meta).map_err(|e| e.to_string())?,
                false,
                vulkan_policy,
            ),
            Err(NativeIdentityError::StartupProjection)
        );

        let mut composite_model = base;
        composite_model["placement"] = json!("composite");
        composite_model["projection_backend"] = json!("composite-hexagon-vulkan");
        composite_model["startup_projection"] = json!({
            "schema_version": 1,
            "requested": "composite",
            "effective": "composite-hexagon-vulkan",
            "identity": format!("composite-projection-v1:{}", "ab".repeat(32)),
            "resident_tensors": 400,
            "resident_weight_bytes": 6_000_000_000_u64,
            "host_metadata_bytes": 4096,
        });
        let composite_policy = WorkerReadiness {
            kv_cache: Some(KvCache::Rsq4),
            placement: Placement::Composite,
            ..WorkerReadiness::new(8)
        };
        let composite_wire = model_response(&composite_model).map_err(|e| e.to_string())?;
        assert_eq!(
            validate_native_identity_detailed(&composite_wire, false, composite_policy),
            Ok(())
        );
        let mut non_vulkan_compact = composite_model.clone();
        non_vulkan_compact["vulkan_compact_sampled_top_k"] = json!(true);
        assert_eq!(
            validate_native_identity_detailed(
                &model_response(&non_vulkan_compact).map_err(|e| e.to_string())?,
                false,
                composite_policy,
            ),
            Err(NativeIdentityError::Placement)
        );
        let hybrid_policy = WorkerReadiness {
            accelerator_trial: Some(crate::inference::AcceleratorTrial::SerialHybridPrefill),
            ..composite_policy
        };
        assert_eq!(
            validate_native_identity_detailed(&composite_wire, false, hybrid_policy),
            Err(NativeIdentityError::Placement)
        );
        let mut hybrid = composite_model.clone();
        hybrid["serial_hybrid_prefill"] = json!(true);
        // Even a matching trial flag cannot substitute for tiled CPU prefill.
        assert_eq!(
            validate_native_identity_detailed(
                &model_response(&hybrid).map_err(|e| e.to_string())?,
                false,
                hybrid_policy,
            ),
            Err(NativeIdentityError::Placement)
        );
        hybrid["startup_graph_identity"] = json!(format!("{graph}:cpu-tiled-ffn-v1:8"));
        hybrid["cpu_prefill_tokens"] = json!(8);
        hybrid["cpu_prefill_scratch_bytes"] = json!(11_501_568);
        let hybrid_policy = WorkerReadiness {
            cpu_prefill: Some((8, 11_501_568)),
            ..hybrid_policy
        };
        let hybrid_wire = model_response(&hybrid).map_err(|e| e.to_string())?;
        assert_eq!(
            validate_native_identity_detailed(&hybrid_wire, false, hybrid_policy),
            Ok(())
        );
        let denied = b"HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}";
        for (wire, policy) in [
            (&hybrid_wire, hybrid_policy),
            (&sampled_wire, sampled_policy),
        ] {
            super::super::validate_models_pair(denied, wire).map_err(|e| e.to_string())?;
            assert!(super::super::validate_models_pair(wire, wire).is_err());
            let ordinary = WorkerReadiness {
                accelerator_trial: None,
                ..policy
            };
            let expected = if policy.placement == crate::inference::Placement::Vulkan {
                Ok(())
            } else {
                Err(NativeIdentityError::Placement)
            };
            assert_eq!(
                validate_native_identity_detailed(wire, false, ordinary),
                expected
            );
        }
        for bad in [json!(false), json!(null), json!("true")] {
            hybrid["serial_hybrid_prefill"] = bad;
            assert!(
                validate_native_identity_detailed(
                    &model_response(&hybrid).map_err(|e| e.to_string())?,
                    false,
                    hybrid_policy
                )
                .is_err()
            );
        }
        hybrid["serial_hybrid_prefill"] = json!(true);
        hybrid["vulkan_compact_sampled_top_k"] = json!(true);
        assert!(
            validate_native_identity_detailed(
                &model_response(&hybrid).map_err(|e| e.to_string())?,
                false,
                hybrid_policy
            )
            .is_err()
        );
        for (model, policy) in [
            (&vulkan_model, vulkan_policy),
            (&composite_model, composite_policy),
        ] {
            let mut candidate = model.clone();
            candidate["startup_projection"] = projection_startup("cpu");
            candidate["startup_projection"]["requested"] = model["placement"].clone();
            assert_eq!(
                validate_native_identity_detailed(
                    &model_response(&candidate).map_err(|e| e.to_string())?,
                    false,
                    policy,
                ),
                Err(NativeIdentityError::StartupProjection)
            );
        }
        for (prefix, digest) in [
            ("adreno-vulkan-pq2-v1:", "ab".repeat(32)),
            ("composite-projection-v1:", "a".repeat(63)),
            ("composite-projection-v1:", "a".repeat(65)),
            ("composite-projection-v1:", "AB".repeat(32)),
            ("composite-projection-v1:", "ag".repeat(32)),
        ] {
            let mut candidate = composite_model.clone();
            candidate["startup_projection"]["identity"] = json!(format!("{prefix}{digest}"));
            assert_eq!(
                validate_native_identity_detailed(
                    &model_response(&candidate).map_err(|e| e.to_string())?,
                    false,
                    composite_policy,
                ),
                Err(NativeIdentityError::StartupProjection)
            );
        }
        let mut bad_composite_tensors = composite_model.clone();
        bad_composite_tensors["startup_projection"]["resident_tensors"] = json!(1);
        assert_eq!(
            validate_native_identity_detailed(
                &model_response(&bad_composite_tensors).map_err(|e| e.to_string())?,
                false,
                composite_policy,
            ),
            Err(NativeIdentityError::StartupProjection)
        );
        let mut bad_composite_meta = composite_model;
        bad_composite_meta["startup_projection"]["host_metadata_bytes"] = json!(0);
        assert_eq!(
            validate_native_identity_detailed(
                &model_response(&bad_composite_meta).map_err(|e| e.to_string())?,
                false,
                composite_policy,
            ),
            Err(NativeIdentityError::StartupProjection)
        );
        Ok(())
    }

    #[test]
    fn mtp_speculation_readiness_requires_exact_mode_and_pre_head_bytes() -> Result<(), String> {
        use crate::inference::{KvCache, SpeculativeMode};
        use serde_json::json;

        let variant = Bonsai25Variant::Pq2;
        let hash = variant.sha256();
        let verify_scratch = 7_946_432_usize;
        let checkpoint_bytes = 1_073_741_824_usize;
        let pre_head_bytes = 20_971_520_usize;
        let base_graph = format!(
            "{hash}:qwen35-text-v1:nonflash-f16:kv-rsq4-d256-rht3-v1:gdn-f32:prism-arm64-fused-v1"
        );
        let mtp_model = json!({
            "id": variant.model_id(),
            "object": "model",
            "model_sha256": hash,
            "template_sha256": crate::inference::TEMPLATE_SHA256,
            "runtime": "prism-inference",
            "context_tokens": 8192,
            "seed": 42,
            "weight_representation": variant.representation_name(),
            "row_workers": 8,
            "prefill_row_workers": 16,
            "kv_cache": "rsq4",
            "cpu_prefill_tokens": 16,
            "cpu_prefill_scratch_bytes": 12_000_000_usize,
            "cpu_speculative_mode": "mtp",
            "cpu_speculative_tokens": 4,
            "cpu_verification_scratch_bytes": verify_scratch,
            "cpu_speculative_checkpoint_bytes": checkpoint_bytes,
            "cpu_speculative_pre_head_bytes": pre_head_bytes,
            "startup_graph_identity": format!("{base_graph}:cpu-tiled-ffn-v1:16:cpu-mtp-verify-v1"),
            "startup_projection": {
                "schema_version": 1,
                "requested": "auto",
                "effective": "cpu",
                "identity": null,
                "resident_tensors": 0,
                "resident_weight_bytes": 0,
                "host_metadata_bytes": 0,
            },
        });
        let mtp_policy = WorkerReadiness {
            prefill_row_workers: 16,
            kv_cache: Some(KvCache::Rsq4),
            cpu_prefill: Some((16, 12_000_000)),
            cpu_speculation: Some((4, verify_scratch, checkpoint_bytes)),
            cpu_speculative_mode: SpeculativeMode::Mtp,
            cpu_speculative_pre_head_bytes: Some(pre_head_bytes),
            ..WorkerReadiness::new(8)
        };
        let wire =
            crate::test_util::http_models_response(&mtp_model).map_err(|err| format!("{err:?}"))?;
        assert_eq!(
            super::validate_native_identity_for_representation(
                &wire,
                super::super::WeightRepresentation::Bonsai25(variant),
                mtp_policy,
            ),
            Ok(())
        );

        // X1 (8/12) vs X2 (8/16) mismatch must fail closed on row workers.
        let mut x1_mismatch = mtp_model.clone();
        x1_mismatch["prefill_row_workers"] = json!(12);
        let x1_wire = crate::test_util::http_models_response(&x1_mismatch)
            .map_err(|err| format!("{err:?}"))?;
        assert_eq!(
            super::validate_native_identity_for_representation(
                &x1_wire,
                super::super::WeightRepresentation::Bonsai25(variant),
                mtp_policy,
            ),
            Err(NativeIdentityError::RowWorkers)
        );
        assert_eq!(
            super::validate_native_identity_for_representation(
                &x1_wire,
                super::super::WeightRepresentation::Bonsai25(variant),
                WorkerReadiness {
                    prefill_row_workers: 12,
                    ..mtp_policy
                },
            ),
            Ok(())
        );

        // Reject missing/wrong mode, wrong/missing pre-head bytes, or suffix graph tag.
        for (field, value, expected_err) in [
            (
                "cpu_speculative_mode",
                json!("suffix"),
                NativeIdentityError::CpuSpeculation,
            ),
            (
                "cpu_speculative_pre_head_bytes",
                json!(pre_head_bytes + 1),
                NativeIdentityError::CpuSpeculation,
            ),
            (
                "startup_graph_identity",
                json!(format!(
                    "{base_graph}:cpu-tiled-ffn-v1:16:cpu-tiled-verify-v1"
                )),
                NativeIdentityError::KvCacheGraph,
            ),
        ] {
            let mut candidate = mtp_model.clone();
            candidate[field] = value;
            let bad_wire = crate::test_util::http_models_response(&candidate)
                .map_err(|err| format!("{err:?}"))?;
            assert_eq!(
                super::validate_native_identity_for_representation(
                    &bad_wire,
                    super::super::WeightRepresentation::Bonsai25(variant),
                    mtp_policy,
                ),
                Err(expected_err),
                "{field}"
            );
        }

        for missing in ["cpu_speculative_mode", "cpu_speculative_pre_head_bytes"] {
            let mut candidate = mtp_model.clone();
            if let Some(obj) = candidate.as_object_mut() {
                obj.remove(missing);
            }
            let bad_wire = crate::test_util::http_models_response(&candidate)
                .map_err(|err| format!("{err:?}"))?;
            assert_eq!(
                super::validate_native_identity_for_representation(
                    &bad_wire,
                    super::super::WeightRepresentation::Bonsai25(variant),
                    mtp_policy,
                ),
                Err(NativeIdentityError::CpuSpeculation),
                "missing {missing}"
            );
        }

        // Zero pre-head reserve bytes must fail closed even if both sides report 0.
        let mut zero_pre_head = mtp_model.clone();
        zero_pre_head["cpu_speculative_pre_head_bytes"] = json!(0);
        let zero_wire = crate::test_util::http_models_response(&zero_pre_head)
            .map_err(|err| format!("{err:?}"))?;
        assert_eq!(
            super::validate_native_identity_for_representation(
                &zero_wire,
                super::super::WeightRepresentation::Bonsai25(variant),
                WorkerReadiness {
                    cpu_speculative_pre_head_bytes: Some(0),
                    ..mtp_policy
                },
            ),
            Err(NativeIdentityError::CpuSpeculation)
        );

        // When speculation is off, unexpected MTP graph suffix and MTP metadata both fail closed.
        let default_policy = WorkerReadiness {
            prefill_row_workers: 16,
            kv_cache: Some(KvCache::Rsq4),
            cpu_prefill: Some((16, 12_000_000)),
            ..WorkerReadiness::new(8)
        };
        assert_eq!(
            super::validate_native_identity_for_representation(
                &wire,
                super::super::WeightRepresentation::Bonsai25(variant),
                default_policy,
            ),
            Err(NativeIdentityError::KvCacheGraph)
        );
        let mut surprise_mtp = mtp_model.clone();
        surprise_mtp["startup_graph_identity"] = json!(format!("{base_graph}:cpu-tiled-ffn-v1:16"));
        let surprise_wire = crate::test_util::http_models_response(&surprise_mtp)
            .map_err(|err| format!("{err:?}"))?;
        assert_eq!(
            super::validate_native_identity_for_representation(
                &surprise_wire,
                super::super::WeightRepresentation::Bonsai25(variant),
                default_policy,
            ),
            Err(NativeIdentityError::CpuSpeculation)
        );

        // Explicit suffix mode keeps suffix working and rejects pre-head bytes or mtp mode.
        let mut suffix_model = mtp_model;
        suffix_model["cpu_speculative_mode"] = json!("suffix");
        suffix_model["startup_graph_identity"] = json!(format!(
            "{base_graph}:cpu-tiled-ffn-v1:16:cpu-tiled-verify-v1"
        ));
        if let Some(obj) = suffix_model.as_object_mut() {
            obj.remove("cpu_speculative_pre_head_bytes");
        }
        let suffix_policy = WorkerReadiness {
            cpu_speculative_mode: SpeculativeMode::Suffix,
            cpu_speculative_pre_head_bytes: None,
            ..mtp_policy
        };
        let suffix_wire = crate::test_util::http_models_response(&suffix_model)
            .map_err(|err| format!("{err:?}"))?;
        assert_eq!(
            super::validate_native_identity_for_representation(
                &suffix_wire,
                super::super::WeightRepresentation::Bonsai25(variant),
                suffix_policy,
            ),
            Ok(())
        );
        suffix_model["cpu_speculative_pre_head_bytes"] = json!(pre_head_bytes);
        let bad_suffix_wire = crate::test_util::http_models_response(&suffix_model)
            .map_err(|err| format!("{err:?}"))?;
        assert_eq!(
            super::validate_native_identity_for_representation(
                &bad_suffix_wire,
                super::super::WeightRepresentation::Bonsai25(variant),
                suffix_policy,
            ),
            Err(NativeIdentityError::CpuSpeculation)
        );
        Ok(())
    }

    #[test]
    fn opt_in_accelerator_trial_flags_authenticate_readiness_and_reject_unexpected_fields()
    -> Result<(), String> {
        use crate::inference::{AcceleratorTrialOptions, KvCache, Placement};
        use serde_json::json;

        let variant = Bonsai25Variant::Pq2;
        let hash = variant.sha256();
        let base_graph = format!(
            "{hash}:qwen35-text-v1:nonflash-f16:kv-rsq4-d256-rht3-v1:gdn-f32:prism-arm64-fused-v1"
        );

        // Hexagon 16-arena v81 full-model placement + N > 1 tiled prefill.
        let mut hex_model = json!({
            "id": variant.model_id(),
            "object": "model",
            "model_sha256": hash,
            "template_sha256": crate::inference::TEMPLATE_SHA256,
            "runtime": "prism-inference",
            "context_tokens": 8192,
            "seed": 42,
            "weight_representation": variant.representation_name(),
            "row_workers": 8,
            "prefill_row_workers": 16,
            "kv_cache": "rsq4",
            "cpu_prefill_tokens": 16,
            "cpu_prefill_scratch_bytes": 12_000_000_usize,
            "startup_graph_identity": format!("{base_graph}:cpu-tiled-ffn-v1:16"),
            "hexagon_full_residency": true,
            "hexagon_arena_count": 16,
            "hexagon_prefill_n_gt_1": true,
            "startup_projection": {
                "schema_version": 1,
                "requested": "auto",
                "effective": "hexagon-v81-full-residency",
                "identity": "hexagon-v81-hvx-full-residency-v1-experimental",
                "resident_tensors": 240,
                "resident_weight_bytes": 5_000_000_000_u64,
                "host_metadata_bytes": 16_384,
            },
        });
        let hex_opts = AcceleratorTrialOptions {
            hexagon_full_residency: true,
            hexagon_prefill_n_gt_1: true,
            ..AcceleratorTrialOptions::default()
        };
        let hex_policy = WorkerReadiness {
            prefill_row_workers: 16,
            kv_cache: Some(KvCache::Rsq4),
            cpu_prefill: Some((16, 12_000_000)),
            accelerator_trial_options: hex_opts,
            ..WorkerReadiness::new(8)
        };
        let hex_wire =
            crate::test_util::http_models_response(&hex_model).map_err(|err| format!("{err:?}"))?;
        assert_eq!(
            super::validate_native_identity_for_representation(
                &hex_wire,
                super::super::WeightRepresentation::Bonsai25(variant),
                hex_policy,
            ),
            Ok(())
        );
        // When opt-in flags are off, the exact same payload must fail closed.
        let default_hex_policy = WorkerReadiness {
            accelerator_trial_options: AcceleratorTrialOptions::default(),
            ..hex_policy
        };
        assert_eq!(
            super::validate_native_identity_for_representation(
                &hex_wire,
                super::super::WeightRepresentation::Bonsai25(variant),
                default_hex_policy,
            ),
            Err(NativeIdentityError::Placement)
        );
        // Wrong arena count, false flag, or under-sized residency must fail closed.
        for (field, value, expected_err) in [
            (
                "hexagon_arena_count",
                json!(6),
                NativeIdentityError::Placement,
            ),
            (
                "hexagon_arena_count",
                json!(15),
                NativeIdentityError::Placement,
            ),
            (
                "hexagon_full_residency",
                json!(false),
                NativeIdentityError::Placement,
            ),
            (
                "hexagon_prefill_n_gt_1",
                json!(false),
                NativeIdentityError::Placement,
            ),
        ] {
            let mut candidate = hex_model.clone();
            candidate[field] = value;
            let bad_wire = crate::test_util::http_models_response(&candidate)
                .map_err(|err| format!("{err:?}"))?;
            assert_eq!(
                super::validate_native_identity_for_representation(
                    &bad_wire,
                    super::super::WeightRepresentation::Bonsai25(variant),
                    hex_policy,
                ),
                Err(expected_err),
                "{field}"
            );
        }
        hex_model["startup_projection"]["resident_tensors"] = json!(168);
        let small_wire =
            crate::test_util::http_models_response(&hex_model).map_err(|err| format!("{err:?}"))?;
        assert_eq!(
            super::validate_native_identity_for_representation(
                &small_wire,
                super::super::WeightRepresentation::Bonsai25(variant),
                hex_policy,
            ),
            Err(NativeIdentityError::StartupProjection)
        );

        // Adreno Vulkan coopmat prefill + chunkwise GDN opt-in trial flags.
        let mut vulkan_model = json!({
            "id": variant.model_id(),
            "object": "model",
            "model_sha256": hash,
            "template_sha256": crate::inference::TEMPLATE_SHA256,
            "runtime": "prism-inference",
            "context_tokens": 8192,
            "seed": 42,
            "weight_representation": variant.representation_name(),
            "row_workers": 8,
            "prefill_row_workers": 12,
            "placement": "vulkan",
            "projection_backend": "adreno-vulkan",
            "vulkan_coopmat_prefill": true,
            "vulkan_chunkwise_gdn": true,
            "startup_projection": {
                "schema_version": 1,
                "requested": "vulkan",
                "effective": "adreno-vulkan",
                "identity": format!("adreno-vulkan-batched-v1:{}", "cd".repeat(32)),
                "resident_tensors": 256,
                "resident_weight_bytes": 4_000_000_000_u64,
                "host_metadata_bytes": 0,
                "cooperative_matrix": true,
            },
        });
        let vulkan_opts = AcceleratorTrialOptions {
            vulkan_coopmat_prefill: true,
            vulkan_chunkwise_gdn: true,
            ..AcceleratorTrialOptions::default()
        };
        let vulkan_policy = WorkerReadiness {
            prefill_row_workers: 12,
            kv_cache: Some(KvCache::F16),
            placement: Placement::Vulkan,
            accelerator_trial_options: vulkan_opts,
            ..WorkerReadiness::new(8)
        };
        let vulkan_wire = crate::test_util::http_models_response(&vulkan_model)
            .map_err(|err| format!("{err:?}"))?;
        assert_eq!(
            super::validate_native_identity_for_representation(
                &vulkan_wire,
                super::super::WeightRepresentation::Bonsai25(variant),
                vulkan_policy,
            ),
            Ok(())
        );
        // When opt-in flags are off, unexpected Vulkan trial fields must fail closed.
        assert_eq!(
            super::validate_native_identity_for_representation(
                &vulkan_wire,
                super::super::WeightRepresentation::Bonsai25(variant),
                WorkerReadiness {
                    accelerator_trial_options: AcceleratorTrialOptions::default(),
                    ..vulkan_policy
                },
            ),
            Err(NativeIdentityError::Placement)
        );
        // Coopmat prefill without cooperative_matrix: true in startup_projection must fail closed.
        vulkan_model["startup_projection"]["cooperative_matrix"] = json!(false);
        let no_coop_wire = crate::test_util::http_models_response(&vulkan_model)
            .map_err(|err| format!("{err:?}"))?;
        assert_eq!(
            super::validate_native_identity_for_representation(
                &no_coop_wire,
                super::super::WeightRepresentation::Bonsai25(variant),
                vulkan_policy,
            ),
            Err(NativeIdentityError::Placement)
        );
        Ok(())
    }
}

#[cfg(test)]
mod context_tests {
    use super::WorkerReadiness;
    use bonsai_cpu_policy::Bonsai25Variant;

    fn validate_native_identity(
        bytes: &[u8],
        ptq1: bool,
        workers: WorkerReadiness<'_>,
    ) -> std::io::Result<()> {
        let variant = if ptq1 {
            Bonsai25Variant::Ptq1
        } else {
            Bonsai25Variant::Pq2
        };
        super::validate_native_identity_for_representation(
            bytes,
            super::super::WeightRepresentation::Bonsai25(variant),
            workers,
        )
        .map_err(|error| std::io::Error::other(error.reason()))
    }

    #[test]
    fn readiness_rejects_any_context_other_than_the_selected_graph() {
        let variant = Bonsai25Variant::Pq2;
        let body = serde_json::json!({"data":[{
            "id":variant.model_id(), "object":"model",
            "model_sha256":variant.sha256(),
            "template_sha256":crate::inference::TEMPLATE_SHA256,
            "runtime":"prism-inference", "weight_representation":variant.representation_name(),
            "context_tokens":16384, "seed":42, "row_workers":1, "prefill_row_workers":1,
            "startup_projection": {
                "schema_version": 1, "requested": "auto", "effective": "cpu",
                "identity": null, "resident_tensors": 0,
                "resident_weight_bytes": 0, "host_metadata_bytes": 0,
            }
        }]})
        .to_string();
        let wire = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let selected = WorkerReadiness {
            context_tokens: 16384,
            ..WorkerReadiness::new(1)
        };
        assert!(validate_native_identity(wire.as_bytes(), false, selected).is_ok());
        let default_ctx = WorkerReadiness::new(1);
        assert!(validate_native_identity(wire.as_bytes(), false, default_ctx).is_err());
    }

    #[test]
    fn readiness_enforces_vision_projector_and_image_token_identity() -> Result<(), String> {
        let mmproj = bonsai_cpu_policy::bonsai25_mmproj_artifact(&std::env::temp_dir())?;
        assert_eq!(
            crate::inference::MMPROJ_SHA256,
            "6807ede61d570bb86ba34b756a0fa109edc33668604de867c6ea6d8f1d631903"
        );
        assert_eq!(crate::inference::MMPROJ_SHA256, mmproj.sha256);

        let variant = Bonsai25Variant::Pq2;
        let base_model = serde_json::json!({
            "id": variant.model_id(), "object": "model",
            "model_sha256": variant.sha256(),
            "template_sha256": crate::inference::TEMPLATE_SHA256,
            "runtime": "prism-inference",
            "weight_representation": variant.representation_name(),
            "context_tokens": 8192, "seed": 42, "row_workers": 1, "prefill_row_workers": 1,
            "startup_projection": {
                "schema_version": 1, "requested": "auto", "effective": "cpu",
                "identity": null, "resident_tensors": 0,
                "resident_weight_bytes": 0, "host_metadata_bytes": 0,
            }
        });
        let mut with_vision = base_model.clone();
        with_vision["vision"] = serde_json::json!(true);
        with_vision["mmproj_sha256"] = serde_json::json!(crate::inference::MMPROJ_SHA256);
        with_vision["image_max_tokens"] = serde_json::json!(1024);
        let vision_wire = crate::test_util::http_models_response(&with_vision)
            .map_err(|err| format!("{err:?}"))?;
        let expect_vision = WorkerReadiness {
            vision: true,
            ..WorkerReadiness::new(1)
        };
        let expect_text = WorkerReadiness::new(1);
        assert!(validate_native_identity(&vision_wire, false, expect_vision).is_ok());
        assert!(validate_native_identity(&vision_wire, false, expect_text).is_err());

        let mut mismatched_vision = with_vision;
        mismatched_vision["mmproj_sha256"] =
            serde_json::json!("28e6426fe933262e362bfbe3054f973d9deac116f49e7e342d1a7748b44c1904");
        let mismatched_wire = crate::test_util::http_models_response(&mismatched_vision)
            .map_err(|err| format!("{err:?}"))?;
        assert!(validate_native_identity(&mismatched_wire, false, expect_vision).is_err());

        let text_wire = crate::test_util::http_models_response(&base_model)
            .map_err(|err| format!("{err:?}"))?;
        assert!(validate_native_identity(&text_wire, false, expect_text).is_ok());
        assert!(validate_native_identity(&text_wire, false, expect_vision).is_err());

        // ZwZ2 vision projector readiness validates against the selected projector's SHA-256.
        let zwz2 = bonsai_cpu_policy::zwz2_mmproj_artifact(&std::env::temp_dir())?;
        let mut with_zwz2 = base_model;
        with_zwz2["vision"] = serde_json::json!(true);
        with_zwz2["mmproj_sha256"] = serde_json::json!(zwz2.sha256);
        with_zwz2["image_max_tokens"] = serde_json::json!(1024);
        let zwz2_wire =
            crate::test_util::http_models_response(&with_zwz2).map_err(|err| format!("{err:?}"))?;
        let expect_zwz2 = WorkerReadiness {
            vision: true,
            mmproj_sha256: Some(&zwz2.sha256),
            ..WorkerReadiness::new(1)
        };
        assert!(validate_native_identity(&zwz2_wire, false, expect_zwz2).is_ok());
        assert!(validate_native_identity(&zwz2_wire, false, expect_vision).is_err());
        assert!(validate_native_identity(&vision_wire, false, expect_zwz2).is_err());
        Ok(())
    }

    #[test]
    fn bundled_readiness_enforces_all_current_readiness_and_start_chat_combinations()
    -> Result<(), String> {
        use super::NativeIdentityError;
        use crate::inference::{KvCache, Placement};
        use serde_json::json;

        let base_policy = WorkerReadiness::new(4);
        assert_eq!(base_policy.prefill_row_workers, 4);

        let build_payload = |variant: Bonsai25Variant,
                             vision: bool,
                             kv_cache: KvCache,
                             placement: Placement,
                             row_workers: u8,
                             prompt_reuse: bool,
                             context_tokens: usize,
                             effective: &str| {
            let hash = variant.sha256();
            let requested = if placement == Placement::Cpu {
                "cpu"
            } else {
                "auto"
            };
            let startup_projection = match effective {
                "hexagon-native-q2" => json!({
                    "schema_version": 1,
                    "requested": requested,
                    "effective": "hexagon-native-q2",
                    "identity": "hexagon-hvx-native-q2-resident-v1-experimental",
                    "resident_tensors": 168,
                    "resident_weight_bytes": 2_888_663_040_u64,
                    "host_metadata_bytes": 4096,
                }),
                "hexagon-native-q2-partial" => json!({
                    "schema_version": 1,
                    "requested": requested,
                    "effective": "hexagon-native-q2-partial",
                    "identity": "hexagon-v73-hvx-native-q2-partial-v1-experimental",
                    "resident_tensors": 144,
                    "resident_weight_bytes": 1_800_000_000_u64,
                    "host_metadata_bytes": 4096,
                }),
                _ => json!({
                    "schema_version": 1,
                    "requested": requested,
                    "effective": "cpu",
                    "identity": null,
                    "resident_tensors": 0,
                    "resident_weight_bytes": 0,
                    "host_metadata_bytes": 0,
                }),
            };
            let mut model = json!({
                "id": variant.model_id(),
                "object": "model",
                "model_sha256": hash,
                "template_sha256": crate::inference::TEMPLATE_SHA256,
                "runtime": "prism-inference",
                "weight_representation": variant.representation_name(),
                "context_tokens": context_tokens,
                "seed": 42,
                "row_workers": row_workers,
                "prefill_row_workers": row_workers,
                "startup_projection": startup_projection,
            });
            if placement == Placement::Cpu {
                model["placement"] = json!("cpu");
                model["projection_backend"] = json!("cpu");
            }
            if vision {
                model["vision"] = json!(true);
                model["mmproj_sha256"] = json!(crate::inference::MMPROJ_SHA256);
                model["image_max_tokens"] = json!(bonsai_cpu_policy::DEFAULT_IMAGE_MAX_TOKENS);
            }
            if prompt_reuse {
                model["prompt_reuse"] = json!("latest");
            }
            if kv_cache != KvCache::F16 {
                let graph = format!(
                    "{hash}:qwen35-text-v1:nonflash-f16:kv-{}-d256-rht3-v1:gdn-f32:prism-arm64-fused-v1",
                    kv_cache.as_str()
                );
                model["kv_cache"] = json!(kv_cache.as_str());
                model["startup_graph_identity"] = json!(graph);
            }
            model
        };

        let wire = |model: &serde_json::Value| -> Result<Vec<u8>, String> {
            let body = serde_json::to_string(&json!({ "data": [model] }))
                .map_err(|error| error.to_string())?;
            Ok(format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .into_bytes())
        };

        for variant in [Bonsai25Variant::Pq2, Bonsai25Variant::Ptq1] {
            let repr = super::super::WeightRepresentation::Bonsai25(variant);
            for vision in [false, true] {
                for kv_cache in [KvCache::F16, KvCache::Rsq4] {
                    for placement in [Placement::Auto, Placement::Cpu] {
                        for row_workers in [1_u8, 4, 8, 12] {
                            for prompt_reuse in [false, true] {
                                for context_tokens in [8_192_usize, 32_768] {
                                    for effective in
                                        ["cpu", "hexagon-native-q2", "hexagon-native-q2-partial"]
                                    {
                                        if effective != "cpu" && placement == Placement::Cpu {
                                            continue;
                                        }
                                        let model = build_payload(
                                            variant,
                                            vision,
                                            kv_cache,
                                            placement,
                                            row_workers,
                                            prompt_reuse,
                                            context_tokens,
                                            effective,
                                        );
                                        let policy = WorkerReadiness {
                                            vision,
                                            kv_cache: Some(kv_cache),
                                            placement,
                                            prompt_reuse: if prompt_reuse {
                                                crate::inference::PromptReuseMode::Latest
                                            } else {
                                                crate::inference::PromptReuseMode::Disabled
                                            },
                                            context_tokens,
                                            ..WorkerReadiness::new(row_workers)
                                        };
                                        let bytes = wire(&model)?;
                                        assert_eq!(
                                            super::validate_native_identity_for_representation(
                                                &bytes, repr, policy,
                                            ),
                                            Ok(()),
                                            "variant={variant:?} vision={vision} kv={kv_cache:?} placement={placement:?} workers={row_workers} reuse={prompt_reuse} ctx={context_tokens} eff={effective}"
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let default_variant = Bonsai25Variant::Pq2;
        let default_repr = super::super::WeightRepresentation::Bonsai25(default_variant);
        let default_policy = WorkerReadiness {
            vision: true,
            kv_cache: Some(KvCache::Rsq4),
            context_tokens: 32_768,
            ..WorkerReadiness::new(4)
        };
        let default_model = build_payload(
            default_variant,
            true,
            KvCache::Rsq4,
            Placement::Auto,
            4,
            false,
            32_768,
            "hexagon-native-q2",
        );

        assert_eq!(
            super::validate_native_identity_for_representation(
                b"HTTP/1.1 500 Internal\r\n\r\n",
                default_repr,
                default_policy,
            ),
            Err(NativeIdentityError::Framing)
        );
        assert_eq!(
            super::validate_native_identity_for_representation(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}",
                default_repr,
                default_policy,
            ),
            Err(NativeIdentityError::Schema)
        );

        let mut wrong_model = default_model.clone();
        wrong_model["seed"] = json!(99);
        assert_eq!(
            super::validate_native_identity_for_representation(
                &wire(&wrong_model)?,
                default_repr,
                default_policy
            ),
            Err(NativeIdentityError::Model)
        );

        let mut wrong_context = default_model.clone();
        wrong_context["context_tokens"] = json!(8192);
        assert_eq!(
            super::validate_native_identity_for_representation(
                &wire(&wrong_context)?,
                default_repr,
                default_policy
            ),
            Err(NativeIdentityError::ContextTokens)
        );

        let mut wrong_workers = default_model.clone();
        wrong_workers["row_workers"] = json!(8);
        assert_eq!(
            super::validate_native_identity_for_representation(
                &wire(&wrong_workers)?,
                default_repr,
                default_policy
            ),
            Err(NativeIdentityError::RowWorkers)
        );

        let mut wrong_reuse = default_model.clone();
        wrong_reuse["prompt_reuse"] = json!("latest");
        assert_eq!(
            super::validate_native_identity_for_representation(
                &wire(&wrong_reuse)?,
                default_repr,
                default_policy
            ),
            Err(NativeIdentityError::PromptReuse)
        );

        let mut wrong_placement = default_model.clone();
        wrong_placement["placement"] = json!("cpu");
        assert_eq!(
            super::validate_native_identity_for_representation(
                &wire(&wrong_placement)?,
                default_repr,
                default_policy,
            ),
            Err(NativeIdentityError::Placement)
        );

        let mut wrong_projection = default_model.clone();
        if let Some(object) = wrong_projection.as_object_mut() {
            object.remove("startup_projection");
        }
        assert_eq!(
            super::validate_native_identity_for_representation(
                &wire(&wrong_projection)?,
                default_repr,
                default_policy,
            ),
            Err(NativeIdentityError::StartupProjection)
        );

        let assert_mutated_err = |model: &serde_json::Value,
                                  policy: WorkerReadiness<'_>,
                                  expected: NativeIdentityError|
         -> Result<(), String> {
            assert_eq!(
                super::validate_native_identity_for_representation(
                    &wire(model)?,
                    default_repr,
                    policy,
                ),
                Err(expected)
            );
            Ok(())
        };

        let mut wrong_vision = default_model.clone();
        wrong_vision["vision"] = json!(false);
        assert_mutated_err(&wrong_vision, default_policy, NativeIdentityError::Vision)?;

        let daisy_sha = "cd".repeat(32);
        let mut daisy_model = default_model.clone();
        daisy_model["supports_daisyrose_scale"] = json!(true);
        daisy_model["daisyrose_scale_range"] = json!([0, 2]);
        daisy_model["daisyrose_adapter_sha256"] = json!(daisy_sha.as_str());
        daisy_model["daisyrose_adapter_max_rank"] = json!(16);
        let base_identity = daisy_model["startup_graph_identity"]
            .as_str()
            .ok_or("missing startup_graph_identity")?
            .to_owned();
        let daisy_exec_sha = "ab".repeat(32);
        let daisy_identity =
            format!("{base_identity}:multi-rank-lora-v1:{daisy_exec_sha}:00000000");
        daisy_model["startup_graph_identity"] = json!(daisy_identity);
        let daisy_policy = WorkerReadiness {
            daisyrose: Some((daisy_sha.as_str(), 16)),
            ..default_policy
        };
        assert!(
            super::validate_native_identity_for_representation(
                &wire(&daisy_model)?,
                default_repr,
                daisy_policy
            )
            .is_ok()
        );
        assert_mutated_err(&daisy_model, default_policy, NativeIdentityError::Adapter)?;
        let mut wrong_rank = daisy_model.clone();
        wrong_rank["daisyrose_adapter_max_rank"] = json!(8);
        assert_mutated_err(&wrong_rank, daisy_policy, NativeIdentityError::Adapter)?;
        let mut wrong_scale_identity = daisy_model;
        wrong_scale_identity["startup_graph_identity"] = json!(
            wrong_scale_identity["startup_graph_identity"]
                .as_str()
                .ok_or("missing identity")?
                .replace(":00000000", ":3f000000")
        );
        assert_mutated_err(
            &wrong_scale_identity,
            daisy_policy,
            NativeIdentityError::KvCacheGraph,
        )?;

        assert_eq!(
            super::native_cognitive_controls(&wire(&default_model)?),
            crate::CognitiveControls::Fixed
        );
        let mut misplaced_compact = default_model.clone();
        misplaced_compact["supports_compact_top_k_one"] = json!(true);
        assert_eq!(
            super::native_cognitive_controls(&wire(&misplaced_compact)?),
            crate::CognitiveControls::Fixed
        );
        assert_mutated_err(
            &misplaced_compact,
            default_policy,
            NativeIdentityError::Placement,
        )?;
        let mut cognitive_off = default_model.clone();
        cognitive_off["supports_cognitive_controls"] = json!(false);
        assert_eq!(
            super::native_cognitive_controls(&wire(&cognitive_off)?),
            crate::CognitiveControls::Fixed
        );
        assert!(
            super::validate_native_identity_for_representation(
                &wire(&cognitive_off)?,
                default_repr,
                default_policy
            )
            .is_ok()
        );
        let mut cognitive_on = default_model;
        cognitive_on["supports_cognitive_controls"] = json!(true);
        assert_eq!(
            super::native_cognitive_controls(&wire(&cognitive_on)?),
            crate::CognitiveControls::Full
        );
        assert!(
            super::validate_native_identity_for_representation(
                &wire(&cognitive_on)?,
                default_repr,
                default_policy
            )
            .is_ok()
        );

        let mut cognitive_with_v2 = cognitive_on.clone();
        cognitive_with_v2["residual_projection_is_v2"] = json!(true);
        assert_eq!(
            super::native_cognitive_controls(&wire(&cognitive_with_v2)?),
            crate::CognitiveControls::Full
        );

        for prefill_workers in [12_u8, 16] {
            let mut split_model = cognitive_on.clone();
            split_model["row_workers"] = json!(8);
            split_model["prefill_row_workers"] = json!(prefill_workers);
            let split_wire = wire(&split_model)?;
            let split_policy = WorkerReadiness {
                prefill_row_workers: prefill_workers,
                vision: true,
                kv_cache: Some(KvCache::Rsq4),
                context_tokens: 32_768,
                ..WorkerReadiness::new(8)
            };
            assert_eq!(
                super::native_cognitive_controls(&split_wire),
                crate::CognitiveControls::Full
            );
            assert_eq!(
                super::validate_native_identity_for_representation(
                    &split_wire,
                    default_repr,
                    split_policy,
                ),
                Ok(())
            );
        }
        let mut wrong_prefill_workers = cognitive_on.clone();
        wrong_prefill_workers["prefill_row_workers"] = json!(8);
        assert_mutated_err(
            &wrong_prefill_workers,
            WorkerReadiness {
                prefill_row_workers: 16,
                ..default_policy
            },
            NativeIdentityError::RowWorkers,
        )?;
        let mut missing_prefill_workers = cognitive_on.clone();
        if let Some(object) = missing_prefill_workers.as_object_mut() {
            object.remove("prefill_row_workers");
        }
        assert_mutated_err(
            &missing_prefill_workers,
            default_policy,
            NativeIdentityError::RowWorkers,
        )?;
        let mut null_prefill_workers = cognitive_on;
        null_prefill_workers["prefill_row_workers"] = json!(null);
        assert_mutated_err(
            &null_prefill_workers,
            default_policy,
            NativeIdentityError::Schema,
        )?;

        Ok(())
    }

    #[test]
    fn nariq_identity_accepts_trellis_with_daisyrose_and_rejects_drift() -> Result<(), String> {
        use super::NativeIdentityError;
        use serde_json::json;
        let variant = bonsai_cpu_policy::NariqVariant::Bpw2_5;
        let daisy_sha = "cd".repeat(32);
        let daisy_exec_sha = "ab".repeat(32);
        let graph = format!(
            "{}:qwen35-text-v1:nonflash-f16:kv-rsq4-d256-rht3-v1:gdn-f32:prism-arm64-fused-v1:trellis-v1:multi-rank-lora-v1:{daisy_exec_sha}:00000000",
            variant.sha256()
        );
        let payload = json!({
            "id": variant.model_id(),
            "object": "model",
            "model_sha256": variant.sha256(),
            "template_sha256": crate::inference::TEMPLATE_SHA256,
            "runtime": "prism-inference",
            "context_tokens": 32_768,
            "seed": 42,
            "row_workers": 4,
            "prefill_row_workers": 4,
            "weight_representation": variant.representation_name(),
            "supports_daisyrose_scale": true,
            "daisyrose_scale_range": [0, 2],
            "daisyrose_adapter_sha256": daisy_sha,
            "daisyrose_adapter_max_rank": 16,
            "kv_cache": "rsq4",
            "startup_graph_identity": graph,
            "startup_projection": {
                "schema_version": 1,
                "requested": "auto",
                "effective": "cpu",
                "identity": null,
                "resident_tensors": 0,
                "resident_weight_bytes": 0,
                "host_metadata_bytes": 0,
            },
        });
        let wire =
            crate::test_util::http_models_response(&payload).map_err(|err| format!("{err:?}"))?;
        let policy = WorkerReadiness {
            kv_cache: Some(crate::inference::KvCache::Rsq4),
            context_tokens: 32_768,
            daisyrose: Some((daisy_sha.as_str(), 16)),
            ..WorkerReadiness::new(4)
        };
        let repr = super::super::WeightRepresentation::NariQ(variant);
        assert_eq!(
            super::validate_native_identity_for_representation(&wire, repr, policy),
            Ok(())
        );

        let mut missing_trellis = payload.clone();
        missing_trellis["startup_graph_identity"] = json!(graph.replace(":trellis-v1", ""));
        let missing_trellis_wire = crate::test_util::http_models_response(&missing_trellis)
            .map_err(|err| format!("{err:?}"))?;
        assert_eq!(
            super::validate_native_identity_for_representation(&missing_trellis_wire, repr, policy),
            Err(NativeIdentityError::KvCacheGraph)
        );

        let mut gpu_proj = payload.clone();
        gpu_proj["startup_projection"]["effective"] = json!("adreno-vulkan");
        gpu_proj["startup_projection"]["identity"] = json!("vulkan-test");
        gpu_proj["startup_projection"]["resident_tensors"] = json!(1);
        gpu_proj["startup_projection"]["resident_weight_bytes"] = json!(1024);
        let gpu_wire =
            crate::test_util::http_models_response(&gpu_proj).map_err(|err| format!("{err:?}"))?;
        assert_eq!(
            super::validate_native_identity_for_representation(&gpu_wire, repr, policy),
            Err(NativeIdentityError::StartupProjection)
        );

        let mut with_vision = payload;
        with_vision["vision"] = json!(true);
        let vision_wire = crate::test_util::http_models_response(&with_vision)
            .map_err(|err| format!("{err:?}"))?;
        assert_eq!(
            super::validate_native_identity_for_representation(&vision_wire, repr, policy),
            Err(NativeIdentityError::Vision)
        );
        Ok(())
    }

    #[test]
    fn bonsai25_identity_accepts_pq2_and_ptq1_with_daisyrose_hexagon_and_vision()
    -> Result<(), String> {
        use super::NativeIdentityError;
        use serde_json::json;
        let daisy_sha = "cd".repeat(32);
        let daisy_exec_sha = "ab".repeat(32);

        for variant in [Bonsai25Variant::Pq2, Bonsai25Variant::Ptq1] {
            let repr = super::super::WeightRepresentation::Bonsai25(variant);
            let graph = format!(
                "{}:qwen35-text-v1:nonflash-f16:kv-rsq4-d256-rht3-v1:gdn-f32:prism-arm64-fused-v1:multi-rank-lora-v1:{daisy_exec_sha}:00000000",
                variant.sha256()
            );
            let payload = json!({
                "id": variant.model_id(),
                "object": "model",
                "model_sha256": variant.sha256(),
                "template_sha256": crate::inference::TEMPLATE_SHA256,
                "runtime": "prism-inference",
                "context_tokens": 32_768,
                "seed": 42,
                "row_workers": 4,
                "prefill_row_workers": 4,
                "vision": true,
                "mmproj_sha256": crate::inference::MMPROJ_SHA256,
                "image_max_tokens": bonsai_cpu_policy::DEFAULT_IMAGE_MAX_TOKENS,
                "weight_representation": variant.representation_name(),
                "supports_daisyrose_scale": true,
                "daisyrose_scale_range": [0, 2],
                "daisyrose_adapter_sha256": daisy_sha,
                "daisyrose_adapter_max_rank": 16,
                "kv_cache": "rsq4",
                "startup_graph_identity": graph,
                "startup_projection": {
                    "schema_version": 1,
                    "requested": "auto",
                    "effective": "cpu",
                    "identity": null,
                    "resident_tensors": 0,
                    "resident_weight_bytes": 0,
                    "host_metadata_bytes": 0,
                },
            });
            let wire = crate::test_util::http_models_response(&payload)
                .map_err(|err| format!("{err:?}"))?;
            let policy = WorkerReadiness {
                kv_cache: Some(crate::inference::KvCache::Rsq4),
                context_tokens: 32_768,
                vision: true,
                daisyrose: Some((daisy_sha.as_str(), 16)),
                ..WorkerReadiness::new(4)
            };
            assert_eq!(
                super::validate_native_identity_for_representation(&wire, repr, policy),
                Ok(())
            );

            // Reject unexpected NariQ `:trellis-v1` tag on Bonsai 2.5.
            let mut bad_trellis = payload;
            bad_trellis["startup_graph_identity"] = json!(format!("{graph}:trellis-v1"));
            let bad_wire = crate::test_util::http_models_response(&bad_trellis)
                .map_err(|err| format!("{err:?}"))?;
            assert_eq!(
                super::validate_native_identity_for_representation(&bad_wire, repr, policy),
                Err(NativeIdentityError::KvCacheGraph)
            );
        }
        Ok(())
    }

    #[test]
    fn daisyrose_accepts_suffix_speculation_with_composite_placement() -> Result<(), String> {
        use super::NativeIdentityError;
        use serde_json::json;

        let variant = Bonsai25Variant::Pq2;
        let daisy_sha = "ef".repeat(32);
        let daisy_exec_sha = "12".repeat(32);
        let graph = format!(
            "{}:qwen35-text-v1:nonflash-f16:kv-rsq4-d256-rht3-v1:gdn-f32:prism-arm64-fused-v1:multi-rank-lora-v1:{daisy_exec_sha}:00000000:cpu-tiled-ffn-v1:16:cpu-tiled-verify-v1",
            variant.sha256()
        );

        let placement = crate::inference::Placement::Composite;
        let requested = "composite";
        let effective = "composite-hexagon-vulkan";
        let identity = format!("composite-projection-v1:{}", "ab".repeat(32));
        let payload = json!({
            "id": variant.model_id(),
            "object": "model",
            "model_sha256": variant.sha256(),
            "template_sha256": crate::inference::TEMPLATE_SHA256,
            "runtime": "prism-inference",
            "context_tokens": 32_768,
            "seed": 42,
            "row_workers": 4,
            "prefill_row_workers": 4,
            "weight_representation": variant.representation_name(),
            "supports_daisyrose_scale": true,
            "daisyrose_scale_range": [0, 2],
            "daisyrose_adapter_sha256": daisy_sha,
            "daisyrose_adapter_max_rank": 16,
            "kv_cache": "rsq4",
            "startup_graph_identity": graph,
            "cpu_prefill_tokens": 16,
            "cpu_prefill_scratch_bytes": 1,
            "cpu_speculative_tokens": 6,
            "cpu_verification_scratch_bytes": 1,
            "cpu_speculative_checkpoint_bytes": 1,
            "placement": requested,
            "projection_backend": effective,
            "startup_projection": {
                "schema_version": 1,
                "requested": requested,
                "effective": effective,
                "identity": identity,
                "resident_tensors": 2,
                "resident_weight_bytes": 1_048_576_u64,
                "host_metadata_bytes": 4096,
            },
        });
        let wire =
            crate::test_util::http_models_response(&payload).map_err(|err| format!("{err:?}"))?;
        let policy = WorkerReadiness {
            kv_cache: Some(crate::inference::KvCache::Rsq4),
            context_tokens: 32_768,
            cpu_prefill: Some((16, 1)),
            cpu_speculation: Some((6, 1, 1)),
            placement,
            daisyrose: Some((daisy_sha.as_str(), 16)),
            ..WorkerReadiness::new(4)
        };
        assert_eq!(
            super::validate_native_identity_for_representation(
                &wire,
                super::super::WeightRepresentation::Bonsai25(variant),
                policy,
            ),
            Ok(())
        );

        let mut missing_verify = payload;
        missing_verify["startup_graph_identity"] = json!(graph.replace(":cpu-tiled-verify-v1", ""));
        let bad_wire = crate::test_util::http_models_response(&missing_verify)
            .map_err(|err| format!("{err:?}"))?;
        assert_eq!(
            super::validate_native_identity_for_representation(
                &bad_wire,
                super::super::WeightRepresentation::Bonsai25(variant),
                policy,
            ),
            Err(NativeIdentityError::KvCacheGraph)
        );
        Ok(())
    }

    #[test]
    fn residual_projection_identity_validates_stacked_daisyrose_and_rejects_drift()
    -> Result<(), String> {
        use super::NativeIdentityError;
        use serde_json::json;
        let model_sha = Bonsai25Variant::Pq2.sha256();
        let daisy_sha = "cd".repeat(32);
        let rp_sha = "ef".repeat(32);
        let wire = |v: &serde_json::Value| {
            crate::test_util::http_models_response(v).map_err(|err| format!("{err:?}"))
        };
        let stacked_identity = format!(
            "{model_sha}:qwen35-text-v1:nonflash-f16:kv-rsq4-d256-rht3-v1:gdn-f32:prism-arm64-fused-v1:multi-rank-lora-v1:{}:00000000:residual-proj-v1:{}:00000000:0f:all:all:cpu-tiled-ffn-v1:16",
            "ab".repeat(32),
            "ef".repeat(32),
        );
        let payload = json!({
            "id": Bonsai25Variant::Pq2.model_id(),
            "object": "model",
            "model_sha256": model_sha,
            "template_sha256": crate::inference::TEMPLATE_SHA256,
            "runtime": "prism-inference",
            "context_tokens": 32_768,
            "seed": 42,
            "row_workers": 4,
            "prefill_row_workers": 4,
            "weight_representation": Bonsai25Variant::Pq2.representation_name(),
            "supports_daisyrose_scale": true,
            "daisyrose_scale_range": [0, 2],
            "daisyrose_adapter_sha256": daisy_sha,
            "daisyrose_adapter_max_rank": 16,
            "supports_residual_projection": true,
            "residual_projection_scale_range": [0, 2],
            "residual_projection_sha256": rp_sha,
            "kv_cache": "rsq4",
            "startup_graph_identity": stacked_identity,
            "cpu_prefill_tokens": 16,
            "cpu_prefill_scratch_bytes": 1,
            "placement": "cpu",
            "projection_backend": "cpu",
            "startup_projection": {
                "schema_version": 1,
                "requested": "cpu",
                "effective": "cpu",
                "identity": null,
                "resident_tensors": 0,
                "resident_weight_bytes": 0,
                "host_metadata_bytes": 0,
            },
        });
        let policy = WorkerReadiness {
            kv_cache: Some(crate::inference::KvCache::Rsq4),
            context_tokens: 32_768,
            cpu_prefill: Some((16, 1)),
            placement: crate::inference::Placement::Cpu,
            daisyrose: Some((daisy_sha.as_str(), 16)),
            residual_projection: Some(rp_sha.as_str()),
            ..WorkerReadiness::new(4)
        };
        assert_eq!(
            super::validate_native_identity_for_representation(
                &wire(&payload)?,
                super::super::WeightRepresentation::Bonsai25(Bonsai25Variant::Pq2),
                policy,
            ),
            Ok(())
        );

        let mut wrong_sha = payload.clone();
        wrong_sha["residual_projection_sha256"] = json!("01".repeat(32));
        assert_eq!(
            super::validate_native_identity_for_representation(
                &wire(&wrong_sha)?,
                super::super::WeightRepresentation::Bonsai25(Bonsai25Variant::Pq2),
                policy,
            ),
            Err(NativeIdentityError::Adapter)
        );
        assert_eq!(
            super::validate_native_identity_for_representation(
                &wire(&payload)?,
                super::super::WeightRepresentation::Bonsai25(Bonsai25Variant::Pq2),
                WorkerReadiness {
                    residual_projection: None,
                    ..policy
                },
            ),
            Err(NativeIdentityError::Adapter)
        );

        let mut v1_explicit = payload.clone();
        v1_explicit["residual_projection_is_v2"] = json!(false);
        assert_eq!(
            super::validate_native_identity_for_representation(
                &wire(&v1_explicit)?,
                super::super::WeightRepresentation::Bonsai25(Bonsai25Variant::Pq2),
                policy,
            ),
            Ok(())
        );

        let mut v1_with_true = payload.clone();
        v1_with_true["residual_projection_is_v2"] = json!(true);
        assert_eq!(
            super::validate_native_identity_for_representation(
                &wire(&v1_with_true)?,
                super::super::WeightRepresentation::Bonsai25(Bonsai25Variant::Pq2),
                policy,
            ),
            Err(NativeIdentityError::Adapter)
        );

        let mut disabled_with_format_flag = payload.clone();
        if let Some(object) = disabled_with_format_flag.as_object_mut() {
            object.remove("supports_residual_projection");
            object.remove("residual_projection_scale_range");
            object.remove("residual_projection_sha256");
            object.insert("residual_projection_is_v2".to_string(), json!(false));
        }
        assert_eq!(
            super::validate_native_identity_for_representation(
                &wire(&disabled_with_format_flag)?,
                super::super::WeightRepresentation::Bonsai25(Bonsai25Variant::Pq2),
                WorkerReadiness {
                    residual_projection: None,
                    ..policy
                },
            ),
            Err(NativeIdentityError::Adapter)
        );

        // v2 steering bundles require `:residual-proj-v2:` in startup_graph_identity and `residual_projection_is_v2: true`.
        let v2_identity = stacked_identity.replace(":residual-proj-v1:", ":residual-proj-v2:");
        let mut v2_payload = payload.clone();
        v2_payload["startup_graph_identity"] = json!(v2_identity);
        let mut v2_omitted_flag = v2_payload.clone();
        let mut v2_false_flag = v2_payload.clone();
        v2_false_flag["residual_projection_is_v2"] = json!(false);
        v2_payload["residual_projection_is_v2"] = json!(true);
        let v2_policy = WorkerReadiness {
            residual_projection_is_v2: true,
            ..policy
        };
        assert_eq!(
            super::validate_native_identity_for_representation(
                &wire(&v2_payload)?,
                super::super::WeightRepresentation::Bonsai25(Bonsai25Variant::Pq2),
                v2_policy,
            ),
            Ok(())
        );
        assert_eq!(
            super::validate_native_identity_for_representation(
                &wire(&v2_omitted_flag)?,
                super::super::WeightRepresentation::Bonsai25(Bonsai25Variant::Pq2),
                v2_policy,
            ),
            Err(NativeIdentityError::Adapter)
        );
        assert_eq!(
            super::validate_native_identity_for_representation(
                &wire(&v2_false_flag)?,
                super::super::WeightRepresentation::Bonsai25(Bonsai25Variant::Pq2),
                v2_policy,
            ),
            Err(NativeIdentityError::Adapter)
        );
        assert_eq!(
            super::validate_native_identity_for_representation(
                &wire(&payload)?,
                super::super::WeightRepresentation::Bonsai25(Bonsai25Variant::Pq2),
                v2_policy,
            ),
            Err(NativeIdentityError::Adapter)
        );
        assert_eq!(
            super::validate_native_identity_for_representation(
                &wire(&v2_payload)?,
                super::super::WeightRepresentation::Bonsai25(Bonsai25Variant::Pq2),
                policy,
            ),
            Err(NativeIdentityError::Adapter)
        );
        v2_omitted_flag["startup_graph_identity"] = json!(stacked_identity);
        assert_eq!(
            super::validate_native_identity_for_representation(
                &wire(&v2_omitted_flag)?,
                super::super::WeightRepresentation::Bonsai25(Bonsai25Variant::Pq2),
                policy,
            ),
            Ok(())
        );
        assert_eq!(
            super::validate_native_identity_for_representation(
                &wire(&v2_payload)?,
                super::super::WeightRepresentation::Bonsai25(Bonsai25Variant::Pq2),
                WorkerReadiness {
                    placement: crate::inference::Placement::Vulkan,
                    ..v2_policy
                },
            ),
            Err(NativeIdentityError::Placement)
        );
        Ok(())
    }

    #[test]
    fn startup_projection_accepts_optional_abi_and_coopmat_metadata() -> Result<(), String> {
        use super::NativeIdentityError;
        use serde_json::json;

        let variant = Bonsai25Variant::Pq2;
        let daisy_sha = "ef".repeat(32);
        let daisy_exec_sha = "12".repeat(32);
        let graph = format!(
            "{}:qwen35-text-v1:nonflash-f16:kv-rsq4-d256-rht3-v1:gdn-f32:prism-arm64-fused-v1:multi-rank-lora-v1:{daisy_exec_sha}:00000000:cpu-tiled-ffn-v1:16",
            variant.sha256()
        );
        let identity = format!("composite-projection-v1:{}", "ab".repeat(32));
        let base_payload = json!({
            "id": variant.model_id(),
            "object": "model",
            "model_sha256": variant.sha256(),
            "template_sha256": crate::inference::TEMPLATE_SHA256,
            "runtime": "prism-inference",
            "context_tokens": 32_768,
            "seed": 42,
            "row_workers": 4,
            "prefill_row_workers": 4,
            "weight_representation": variant.representation_name(),
            "supports_daisyrose_scale": true,
            "daisyrose_scale_range": [0, 2],
            "daisyrose_adapter_sha256": daisy_sha,
            "daisyrose_adapter_max_rank": 16,
            "kv_cache": "rsq4",
            "startup_graph_identity": graph,
            "cpu_prefill_tokens": 16,
            "cpu_prefill_scratch_bytes": 1,
            "placement": "composite",
            "projection_backend": "composite-hexagon-vulkan",
            "startup_projection": {
                "schema_version": 1,
                "requested": "composite",
                "effective": "composite-hexagon-vulkan",
                "identity": identity,
                "resident_tensors": 2,
                "resident_weight_bytes": 1_048_576_u64,
                "host_metadata_bytes": 4096,
            },
        });
        let policy = WorkerReadiness {
            kv_cache: Some(crate::inference::KvCache::Rsq4),
            context_tokens: 32_768,
            cpu_prefill: Some((16, 1)),
            placement: crate::inference::Placement::Composite,
            daisyrose: Some((daisy_sha.as_str(), 16)),
            ..WorkerReadiness::new(4)
        };

        for (abi, coop) in [
            (json!(null), json!(null)),
            (json!("v81-hvx-hmx-2.0"), json!(true)),
            (json!("v73-hvx-1.0"), json!(false)),
        ] {
            let mut payload = base_payload.clone();
            payload["startup_projection"]["htp_abi_version"] = abi;
            payload["startup_projection"]["cooperative_matrix"] = coop;
            let wire = crate::test_util::http_models_response(&payload)
                .map_err(|err| format!("{err:?}"))?;
            assert_eq!(
                super::validate_native_identity_for_representation(
                    &wire,
                    super::super::WeightRepresentation::Bonsai25(variant),
                    policy,
                ),
                Ok(())
            );
        }

        for bad_abi in [json!(""), json!("bad space"), json!("a".repeat(65))] {
            let mut payload = base_payload.clone();
            payload["startup_projection"]["htp_abi_version"] = bad_abi;
            let wire = crate::test_util::http_models_response(&payload)
                .map_err(|err| format!("{err:?}"))?;
            assert_eq!(
                super::validate_native_identity_for_representation(
                    &wire,
                    super::super::WeightRepresentation::Bonsai25(variant),
                    policy,
                ),
                Err(NativeIdentityError::StartupProjection)
            );
        }

        let mut bad_coop = base_payload.clone();
        bad_coop["startup_projection"]["cooperative_matrix"] = json!("yes");
        let wire =
            crate::test_util::http_models_response(&bad_coop).map_err(|err| format!("{err:?}"))?;
        assert_eq!(
            super::validate_native_identity_for_representation(
                &wire,
                super::super::WeightRepresentation::Bonsai25(variant),
                policy,
            ),
            Err(NativeIdentityError::Schema)
        );

        let mut cpu_coop = base_payload;
        cpu_coop["placement"] = json!("cpu");
        cpu_coop["projection_backend"] = json!("cpu");
        cpu_coop["startup_projection"] = json!({
            "schema_version": 1,
            "requested": "cpu",
            "effective": "cpu",
            "identity": null,
            "resident_tensors": 0,
            "resident_weight_bytes": 0,
            "host_metadata_bytes": 0,
            "cooperative_matrix": true,
        });
        let wire =
            crate::test_util::http_models_response(&cpu_coop).map_err(|err| format!("{err:?}"))?;
        assert_eq!(
            super::validate_native_identity_for_representation(
                &wire,
                super::super::WeightRepresentation::Bonsai25(variant),
                WorkerReadiness {
                    placement: crate::inference::Placement::Cpu,
                    ..policy
                },
            ),
            Err(NativeIdentityError::StartupProjection)
        );
        Ok(())
    }
}
