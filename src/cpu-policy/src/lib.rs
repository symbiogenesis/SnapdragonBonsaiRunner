//! Reviewed CPU completion policy shared by maintenance and qualification tools.
//!
//! Planning never reads artifact bytes, queries memory, or starts a process.
//! Callers retain responsibility for external storage validation, artifact
//! verification, memory admission, and bounded native process supervision.
#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Shared fixed server arguments and nonlaunching reference preflight policy.
pub mod server;

/// Versioned discovery and profile evidence contracts; no automatic selection.
pub mod hardware;

/// Pure power-observation formatting and endpoint comparison; never queries or changes settings.
pub mod power;

/// Conservative memory-aware context sizing for owned interactive Swift launches.
pub mod context;

mod daisyrose;
pub use daisyrose::{
    DaisyRoseLoraArtifact, DaisyRoseLoraLock, DaisyRoseLoraSource,
    daisyrose_lora_artifact_from_lock, parse_daisyrose_lora_lock, pinned_daisyrose_lora_artifact,
};
mod residual_projection;
pub use residual_projection::{
    RESIDUAL_DIRECTION_BYTES, ResidualProjectionArtifact, ResidualProjectionComparison,
    ResidualProjectionDirection, ResidualProjectionLock, ResidualProjectionRuntimePolicy,
    parse_residual_projection_lock, pinned_residual_projection_artifact,
};
mod nariq;
pub use nariq::{
    NARIQ_LOCK, NARIQ_TRELLIS_SCRATCH_HEADROOM_BYTES, NariqModelArtifact, NariqVariant,
    nariq_model_artifact,
};
mod bonsai25;
pub use bonsai25::{
    BONSAI_2_5_LOCK, BONSAI25_PTQ1_AUTO_TOTAL_PHYSICAL_MAX_BYTES, Bonsai25CachedVariants,
    Bonsai25MemorySnapshot, Bonsai25ModelArtifact, Bonsai25Variant, bonsai25_model_artifact,
    is_super_memory_constrained_for_pq2, select_default_bonsai25_variant,
};

const REFERENCE_LOCK: &str = include_str!("../../../config/runtime.lock.json");
pub(crate) const SWIFT_LOCK: &str = include_str!("../../../config/swift-assessment.lock.json");
const ADAPTER_LOCK: &str = include_str!("../../../config/swift-lora.lock.json");
const PTQ1_EVIDENCE: &str = include_str!("../../../config/swift.ptq1-export.json");
const REFERENCE_PROFILE: &str = include_str!("../../../config/profiles/reference-cpu.json");
const PHYSICAL_RESERVE_BYTES: u64 = 4 * 1024 * 1024 * 1024;
const SWIFT_WEIGHT_BYTES: u64 = 7_206_168_928;
const PTQ1_WEIGHT_BYTES: u64 = 5_946_648_928;
const ADAPTER_BYTES: u64 = 9_682_464;
/// Conservative retained weight budget per rank for `NpuFriendly` `F16` DaisyRose adapters (~4 MiB/rank).
pub const DAISYROSE_NPU_FRIENDLY_BYTES_PER_RANK_F16: u64 = 4_194_304;
/// Conservative runtime execution scratch reserve (`16 MiB`) budgeted for an active multi-rank adapter.
pub const DAISYROSE_SCRATCH_HEADROOM_BYTES: u64 = 16 * 1024 * 1024;
/// Embedded pinned Swift vision projector (`mmproj`) lock document.
pub const MMPROJ_LOCK: &str = include_str!("../../../config/swift-mmproj.lock.json");
/// Exact byte length of the pinned Swift vision projector (`Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf`).
pub const MMPROJ_BYTES: u64 = 629_246_976;
/// Conservative process memory reserve (`768 MiB`) budgeted when vision is enabled.
pub const MMPROJ_RESERVE_BYTES: u64 = 768 * 1024 * 1024;
/// Default maximum visual tokens encoded per image (`--image-max-tokens`).
pub const DEFAULT_IMAGE_MAX_TOKENS: usize = 1_024;
/// Minimum fixed chunk byte length (`4 MiB`) eligible for parallel mapped SHA-256 verification.
///
/// Matches `bonsai_windows_credentials::MIN_MAPPED_HASH_BYTES`.
pub const MIN_MAPPED_HASH_BYTES: u64 = 4 * 1024 * 1024;
/// Validated optional chunk manifest `(chunk_bytes, chunk_sha256s)`.
pub type ChunkManifest = (usize, Vec<String>);
const MMPROJ_REPOSITORY: &str = "prism-ml/Ternary-Bonsai-2-27B-gguf";
const MMPROJ_REVISION: &str = "6ed5e12bf84b7a63069882c91dd9e9218647d17b";
const MMPROJ_FILENAME: &str = "Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf";
const MMPROJ_SHA256: &str = "6807ede61d570bb86ba34b756a0fa109edc33668604de867c6ea6d8f1d631903";
const PTQ1_FILENAME: &str = "Swift-Bonsai-2-current-repacked-PTQ1_0.gguf";
const PTQ1_SHA256: &str = "e658f0f0736a03a4549535a439f9b07254ebf8ab88ae27cbe6e52d098ca5d1f5";
const PTQ1_TOKENIZER_SHA256: &str =
    "4ac520292c253d0f559aa3a22de4784dee3eefec14cc0d62e2507c47063c1fe5";
const ESTIMATE_SCOPE: &str = "Whole file plus persistent caches/transforms; temporary construction, tokenizer, graph/scratch and allocation overhead use remaining allowance. Source arithmetic, not measured peak.";

/// Fixed reference process memory ceiling: 18 GiB.
pub const MEMORY_LIMIT_BYTES: usize = 19_327_352_832;
/// Reference physical admission threshold, including a separate 4 GiB host reserve.
pub const REQUIRED_AVAILABLE_BYTES: u64 = 23_622_320_128;

/// Reviewed development CPU profiles; neither selection qualifies daily use.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum Profile {
    /// Default Qwen reference, with an 18 GiB process allowance.
    #[default]
    ReferenceCpu,
    /// Explicit Swift assessment, with an 11.5 GiB process allowance.
    SwiftPq2Assessment,
}

impl Profile {
    /// Exact serialized and command-line name of this compiled selection.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::ReferenceCpu => "reference-cpu",
            Self::SwiftPq2Assessment => "swift-pq2-assessment",
        }
    }

    /// Job-wide committed-memory ceiling; the host reserve is additional.
    #[must_use]
    pub const fn memory_limit_bytes(self) -> usize {
        match self {
            Self::ReferenceCpu => MEMORY_LIMIT_BYTES,
            Self::SwiftPq2Assessment => 46 * 256 * 1024 * 1024,
        }
    }

    /// Physical admission threshold including a separate 4 GiB host reserve.
    #[must_use]
    pub const fn required_available_bytes(self) -> u64 {
        match self {
            Self::ReferenceCpu => REQUIRED_AVAILABLE_BYTES,
            Self::SwiftPq2Assessment => 62 * 256 * 1024 * 1024,
        }
    }

    /// Reviewed prompt batch size shared by server and completion policies.
    #[must_use]
    pub const fn batch_tokens(self) -> u32 {
        match self {
            Self::ReferenceCpu => 256,
            Self::SwiftPq2Assessment => 128,
        }
    }

    /// Reviewed prompt microbatch size shared by server and completion policies.
    #[must_use]
    pub const fn microbatch_tokens(self) -> u32 {
        match self {
            Self::ReferenceCpu => 128,
            Self::SwiftPq2Assessment => 64,
        }
    }
}

impl std::str::FromStr for Profile {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        match name {
            "reference-cpu" => Ok(Self::ReferenceCpu),
            "swift-pq2-assessment" => Ok(Self::SwiftPq2Assessment),
            _ => Err("Unsupported CPU profile.".into()),
        }
    }
}

pub(crate) fn require(condition: bool, message: &str) -> Result<(), String> {
    condition.ok_or_else(|| message.into())
}

pub(crate) fn parse(input: &str) -> Result<Value, String> {
    serde_json::from_str(input).map_err(|_| "Invalid compiled CPU configuration.".into())
}

pub(crate) fn hex(value: &str, length: usize) -> bool {
    value.len() == length
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct OptionalChunkFields {
    #[serde(default)]
    chunk_bytes: Option<usize>,
    #[serde(default)]
    chunk_sha256s: Option<Vec<String>>,
}

/// Validate optional fixed-chunk SHA-256 manifest fields against an artifact byte length.
///
/// Enforces fail-closed schema validation:
/// - `chunk_bytes` and `chunk_sha256s` must either both be `None` or both be `Some`,
/// - `bytes` must be nonzero when a chunk manifest is provided,
/// - `chunk_bytes >= MIN_MAPPED_HASH_BYTES` (`4 MiB`),
/// - `chunk_sha256s.len() == usize::try_from(bytes.div_ceil(u64::try_from(chunk_bytes)?))?`,
/// - every entry in `chunk_sha256s` is valid 64 lowercase hexadecimal characters.
///
/// # Errors
/// Rejects one-sided chunk manifests, zero byte lengths, sub-4 MiB chunk sizes,
/// mismatched chunk digest counts, and non-64-lowercase-hex digests.
pub fn validate_chunk_manifest(
    bytes: u64,
    chunk_bytes: Option<usize>,
    chunk_sha256s: Option<Vec<String>>,
) -> Result<Option<ChunkManifest>, String> {
    match (chunk_bytes, chunk_sha256s) {
        (None, None) => Ok(None),
        (Some(chunk_bytes), Some(chunk_sha256s)) => {
            validate_chunk_manifest_ref(bytes, Some(chunk_bytes), Some(&chunk_sha256s))?;
            Ok(Some((chunk_bytes, chunk_sha256s)))
        }
        (Some(_), None) | (None, Some(_)) => {
            Err("chunkBytes and chunkSha256s must both be present or both omitted.".into())
        }
    }
}

/// Validate optional borrowed chunk manifest slices against an artifact byte length.
///
/// # Errors
/// Rejects one-sided chunk manifests, zero byte lengths, sub-4 MiB chunk sizes,
/// mismatched chunk digest counts, and non-64-lowercase-hex digests.
pub fn validate_chunk_manifest_ref(
    bytes: u64,
    chunk_bytes: Option<usize>,
    chunk_sha256s: Option<&[String]>,
) -> Result<(), String> {
    match (chunk_bytes, chunk_sha256s) {
        (None, None) => Ok(()),
        (Some(chunk_bytes), Some(chunk_sha256s)) => {
            require(bytes > 0, "Chunked artifact byte length must be nonzero.")?;
            let chunk_bytes_u64 =
                u64::try_from(chunk_bytes).map_err(|_| "Chunk byte length exceeds u64 range.")?;
            require(
                chunk_bytes_u64 >= MIN_MAPPED_HASH_BYTES,
                "Chunk byte length must be at least MIN_MAPPED_HASH_BYTES.",
            )?;
            let expected_chunks = usize::try_from(bytes.div_ceil(chunk_bytes_u64))
                .map_err(|_| "Chunk count exceeds usize range.")?;
            require(
                expected_chunks > 0 && chunk_sha256s.len() == expected_chunks,
                "Chunk SHA-256 count differs from bytes.div_ceil(chunkBytes).",
            )?;
            require(
                chunk_sha256s.iter().all(|digest| hex(digest, 64)),
                "Chunk SHA-256 digests must be 64 lowercase hexadecimal characters.",
            )
        }
        (Some(_), None) | (None, Some(_)) => {
            Err("chunkBytes and chunkSha256s must both be present or both omitted.".into())
        }
    }
}

fn validate_options(
    profile: Profile,
    use_abliterate_lora: bool,
    use_repacked_ptq1: bool,
) -> Result<(), String> {
    require(
        !use_abliterate_lora || profile == Profile::SwiftPq2Assessment,
        "The pinned adapter assessment requires the Swift profile.",
    )?;
    require(
        !use_repacked_ptq1 || profile == Profile::SwiftPq2Assessment,
        "The current-weight PTQ1 export requires the Swift profile.",
    )
}

/// Return the complete fixed policy and source-based memory accounting.
///
/// # Errors
/// Rejects Swift-only adapter or derived-weight options on the reference profile.
pub fn policy(
    profile: Profile,
    use_abliterate_lora: bool,
    use_repacked_ptq1: bool,
) -> Result<Value, String> {
    validate_options(profile, use_abliterate_lora, use_repacked_ptq1)?;
    let swift = profile == Profile::SwiftPq2Assessment;
    let ceiling = profile.required_available_bytes() - PHYSICAL_RESERVE_BYTES;
    let weights = if use_repacked_ptq1 {
        PTQ1_WEIGHT_BYTES
    } else if swift {
        SWIFT_WEIGHT_BYTES
    } else {
        13_146_393_504
    };
    let kv = 8192_u64 * 16 * 4 * 256 * 2 * 2;
    let recurrent = 48_u64 * 4 * (128 * 6144 + 3 * (6144 + 2 * 16 * 128));
    let transforms = if swift {
        // Shared F32 rotation and sign vectors plus retained int32 metadata.
        4_u64 * 1024 * 1024 + 8 * (5120 + 6144 + 17408)
    } else {
        0
    };
    let adapter = if use_abliterate_lora {
        ADAPTER_BYTES
    } else {
        0
    };
    let known = weights + kv + recurrent + transforms + adapter;
    Ok(json!({
        "Name": profile.name(),
        "LockRelativePath": if swift { "../config/swift-assessment.lock.json" } else { "../config/runtime.lock.json" },
        "ServiceCeilingBytes": ceiling,
        "AvailableMemoryFloorBytes": PHYSICAL_RESERVE_BYTES,
        "RequiredAvailableBytes": profile.required_available_bytes(),
        "ContextTokens": 8192,
        "BatchTokens": profile.batch_tokens(),
        "MicrobatchTokens": profile.microbatch_tokens(),
        "TokenLimit": 16,
        "TimeoutSeconds": 180,
        "EstimatedWeightBytes": weights,
        "EstimatedKvBytes": kv,
        "EstimatedRecurrentBytes": recurrent,
        "EstimatedTransformBytes": transforms,
        "EstimatedAdapterBytes": adapter,
        "WeightRepresentation": if use_repacked_ptq1 { "current-repacked-PTQ1_0" } else if swift { "PQ2_0" } else { "reference-mixed" },
        "EstimatedTransformConstructionTemporaryBytes": if swift { 4 * 1024 * 1024 } else { 0 },
        "EstimatedKnownSubtotalBytes": known,
        "EstimatedRuntimeHeadroomBytes": ceiling - known,
        "EstimateScope": ESTIMATE_SCOPE,
    }))
}

/// Build the common CPU-only completion prefix without selecting a sampler.
///
/// # Errors
/// Rejects empty model paths and embedded NULs. Filesystem verification belongs
/// to the caller; shell metacharacters remain part of one ordinary argument.
pub fn completion_arguments(model_path: &str, profile: Profile) -> Result<Vec<String>, String> {
    require(
        !model_path.trim().is_empty() && !model_path.contains('\0'),
        "A model path is required.",
    )?;
    let mut arguments: Vec<String> = [
        "--model",
        model_path,
        "--ctx-size",
        "8192",
        "--parallel",
        "1",
        "--cache-type-k",
        "f16",
        "--cache-type-v",
        "f16",
        "--gpu-layers",
        "0",
        "--device",
        "none",
        "--no-kv-offload",
        "--no-op-offload",
        "--fit",
        "off",
        "--threads",
        "4",
        "--threads-batch",
        "4",
        "--poll",
        "0",
        "--poll-batch",
        "0",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    arguments.extend([
        "--batch-size".into(),
        profile.batch_tokens().to_string(),
        "--ubatch-size".into(),
        profile.microbatch_tokens().to_string(),
    ]);
    arguments.extend(
        [
            "--load-mode",
            "mmap",
            "--no-repack",
            "--no-context-shift",
            "--offline",
            "--no-warmup",
        ]
        .map(str::to_owned),
    );
    Ok(arguments)
}

/// Speculative decoding mode forwarded to the native inference backend.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum SpeculationPolicy {
    /// Disable speculative decoding (`--spec-type none`).
    #[default]
    None,
    /// Enable prompt-suffix speculative drafting (`--spec-type suffix --draft-max <1..=8>`).
    Suffix {
        /// Maximum candidate draft tokens per step (`1..=8`).
        draft_max: u8,
    },
}

/// Build fixed CPU completion arguments tuned for a Snapdragon processor family and speculation policy.
///
/// Updates `--threads` and `--threads-batch` from [`hardware::SnapdragonFamily::default_thread_budget`]
/// and appends `--spec-type` (plus `--draft-max` when [`SpeculationPolicy::Suffix`] is selected).
///
/// # Errors
/// Rejects empty or NUL-containing model paths, missing thread controls, or `draft_max` outside `1..=8`.
pub fn completion_arguments_for_family(
    model_path: &str,
    profile: Profile,
    family: hardware::SnapdragonFamily,
    speculation: SpeculationPolicy,
) -> Result<Vec<String>, String> {
    let mut arguments = completion_arguments(model_path, profile)?;
    let (decode_threads, prefill_threads) = family.default_thread_budget();
    for (flag, value) in [
        ("--threads", decode_threads),
        ("--threads-batch", prefill_threads),
    ] {
        let index = arguments
            .iter()
            .position(|argument| argument == flag)
            .ok_or_else(|| "Common CPU prefix is missing a thread control.".to_owned())?;
        let slot = arguments
            .get_mut(index + 1)
            .ok_or_else(|| "Incomplete CPU thread control.".to_owned())?;
        *slot = value.to_string();
    }
    match speculation {
        SpeculationPolicy::None => {
            arguments.extend(["--spec-type".into(), "none".into()]);
        }
        SpeculationPolicy::Suffix { draft_max } => {
            require(
                (1..=8).contains(&draft_max),
                "Speculative draft bound must be 1..=8.",
            )?;
            arguments.extend([
                "--spec-type".into(),
                "suffix".into(),
                "--draft-max".into(),
                draft_max.to_string(),
            ]);
        }
    }
    Ok(arguments)
}

fn check_arguments(
    model_path: &str,
    profile: Profile,
    use_abliterate_lora: bool,
    adapter_path: Option<&str>,
) -> Result<Vec<String>, String> {
    validate_options(profile, use_abliterate_lora, false)?;
    require(
        use_abliterate_lora == adapter_path.is_some()
            && adapter_path.is_none_or(|path| !path.trim().is_empty() && !path.contains('\0')),
        "Adapter arguments require the explicit switch and verified adapter path together.",
    )?;
    let verbosity = if profile == Profile::SwiftPq2Assessment {
        "3"
    } else {
        "2"
    };
    let mut arguments = completion_arguments(model_path, profile)?;
    arguments.extend(
        [
            "--no-perf",
            "--log-verbosity",
            verbosity,
            "--color",
            "off",
            "--simple-io",
            "--no-display-prompt",
            "--conversation",
            "--jinja",
            "--single-turn",
            "--n-predict",
            "16",
            "--reasoning",
            "on",
            "--reasoning-effort",
            "xhigh",
            "--reasoning-budget",
            "-1",
            "--temp",
            "1.0",
            "--top-p",
            "0.95",
            "--top-k",
            "20",
            "--min-p",
            "0.0",
            "--repeat-penalty",
            "1.0",
            "--presence-penalty",
            "0.0",
            "--frequency-penalty",
            "0.0",
        ]
        .map(str::to_owned),
    );
    if let Some(adapter) = adapter_path {
        arguments.extend(["--lora".into(), adapter.into()]);
    }
    // Swift rejects system-only messages; preserve the publisher user template.
    // Paired qualification deliberately supplies separate immutable controls.
    arguments.extend(["--prompt".into(), "Reply with the word ready.".into()]);
    Ok(arguments)
}

const fn expected_source_identity(profile: Profile) -> [(&'static str, &'static str); 9] {
    match profile {
        Profile::SwiftPq2Assessment => [
            ("/model/repository", "ukisai/Swift-Bonsai-2-GGUF"),
            (
                "/model/revision",
                "a3bdac086bbb6b04d87d0108d18943b5f63868f7",
            ),
            ("/model/filename", "Swift-Bonsai-2-PQ2_0.gguf"),
            (
                "/model/sha256",
                "5912bb739217cf25b4283a098c7b893d9baff36bdf2e72d3dbf4cb999d5633d5",
            ),
            (
                "/runtime/repository",
                "https://github.com/PrismML-Eng/llama.cpp.git",
            ),
            (
                "/runtime/commit",
                "73bfe6cc485554822f80c473a3c0c4f25e80f41b",
            ),
            ("/runtime/release", "prism-b10787-73bfe6c"),
            (
                "/runtime/asset/filename",
                "llama-prism-b10787-73bfe6c-bin-win-cpu-arm64.zip",
            ),
            (
                "/runtime/asset/sha256",
                "cc808b33d35c72a3bd5c69a0d609d422426feb9dce23868e77992b6c33b8ddb3",
            ),
        ],
        Profile::ReferenceCpu => [
            ("/model/repository", "unsloth/Qwen3.8-27B-GGUF"),
            (
                "/model/revision",
                "4ca720788d1e01f1bff70c033e0d0028fd02e502",
            ),
            ("/model/filename", "Qwen3.8-27B-UD-Q3_K_XL.gguf"),
            (
                "/model/sha256",
                "8c2a45ff85e7674ca185ec8eb6cdeab0e617ed9d8018caed0b64380eb2a67a5e",
            ),
            (
                "/runtime/repository",
                "https://github.com/ggml-org/llama.cpp.git",
            ),
            (
                "/runtime/commit",
                "36e36e63a54fc8f85b95e9c499a022b597e478dd",
            ),
            ("/runtime/release", "b11840"),
            (
                "/runtime/asset/filename",
                "llama-b11840-bin-win-cpu-arm64.zip",
            ),
            (
                "/runtime/asset/sha256",
                "9bfdb90329cd190c8286e5e53ed74391f8455c7cf7a6370725817440dd7ff085",
            ),
        ],
    }
}

fn validate_source(lock: &Value, profile: Profile) -> Result<Option<ChunkManifest>, String> {
    require(
        lock.is_object() && lock["schemaVersion"].as_u64() == Some(1),
        "Invalid compiled model/runtime identity.",
    )?;
    for (pointer, value) in expected_source_identity(profile) {
        require(
            lock.pointer(pointer).and_then(Value::as_str) == Some(value),
            "Unreviewed compiled model/runtime identity.",
        )?;
    }
    let swift = profile == Profile::SwiftPq2Assessment;
    let model_bytes = if swift {
        SWIFT_WEIGHT_BYTES
    } else {
        13_146_393_504
    };
    let runtime_bytes = if swift { 12_412_126 } else { 12_781_980 };
    let repository = lock["runtime"]["repository"]
        .as_str()
        .ok_or("Invalid runtime repository.")?;
    let release = lock["runtime"]["release"]
        .as_str()
        .ok_or("Invalid runtime release.")?;
    let filename = lock["runtime"]["asset"]["filename"]
        .as_str()
        .ok_or("Invalid runtime filename.")?;
    let expected_url = format!(
        "{}/releases/download/{release}/{filename}",
        repository.trim_end_matches(".git")
    );
    require(
        lock["model"].is_object()
            && lock["model"]["bytes"].as_u64() == Some(model_bytes)
            && lock["runtime"]["asset"]["bytes"].as_u64() == Some(runtime_bytes)
            && lock["runtime"]["asset"]["url"].as_str() == Some(expected_url.as_str()),
        "Invalid compiled artifact size or runtime download URL.",
    )?;
    let chunk_fields = OptionalChunkFields::deserialize(&lock["model"])
        .map_err(|_| "Invalid model chunk manifest fields.")?;
    validate_chunk_manifest(
        model_bytes,
        chunk_fields.chunk_bytes,
        chunk_fields.chunk_sha256s,
    )
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase", deny_unknown_fields)]
struct Derived<'a> {
    schema_version: u8,
    codec_commit: &'a str,
    source_bytes: u64,
    output_bytes: u64,
    output_sha256: &'a str,
    converted_tensor_count: u32,
    converted_blocks: u64,
    exact_pq2_reconstruction_verified: bool,
    non_pq2_tensor_bytes_copied_verbatim: bool,
    metadata_changes: &'a str,
    working_buffer_bytes: u64,
    qualification: &'a str,
    source_sha256: &'a str,
    source_revision: &'a str,
    tokenizer_metadata_sha256: &'a str,
    output_filename: &'a str,
    source_filename: &'a str,
    source_repository: &'a str,
    saving_bytes: u64,
    model_process_started: bool,
    #[serde(default, rename = "chunkBytes")]
    chunk_bytes: Option<usize>,
    #[serde(default, rename = "chunkSha256s")]
    chunk_sha256s: Option<Vec<String>>,
}

/// Select the pinned source or verified PTQ1 identity without reading model bytes.
///
/// # Errors
/// Rejects unreviewed locks, malformed or mismatched PTQ1 evidence, implicit
/// derived-weight selection, and any discrepancy with the fixed weight estimate.
pub fn select_artifact(
    lock: &Value,
    profile: Profile,
    use_repacked_ptq1: bool,
    derived: Option<&Value>,
) -> Result<Value, String> {
    validate_options(profile, false, use_repacked_ptq1)?;
    let source_chunks = validate_source(lock, profile)?;
    if !use_repacked_ptq1 {
        require(
            derived.is_none(),
            "Derived weights require the explicit PTQ1 policy.",
        )?;
        let mut artifact = json!({
            "Filename": lock["model"]["filename"],
            "Bytes": lock["model"]["bytes"],
            "Sha256": lock["model"]["sha256"],
        });
        if let Some((chunk_bytes, chunk_sha256s)) = source_chunks {
            artifact["ChunkBytes"] = json!(chunk_bytes);
            artifact["ChunkSha256s"] = json!(chunk_sha256s);
        }
        return Ok(artifact);
    }
    let evidence = derived
        .filter(|value| value.is_object())
        .ok_or("Derived PTQ1 evidence is required.")?;
    let evidence =
        Derived::deserialize(evidence).map_err(|_| "Invalid derived PTQ1 evidence shape.")?;
    require(
        evidence.schema_version == 1
            && Some(evidence.source_revision) == lock["model"]["revision"].as_str()
            && Some(evidence.source_sha256) == lock["model"]["sha256"].as_str()
            && Some(evidence.source_bytes) == lock["model"]["bytes"].as_u64()
            && Some(evidence.codec_commit) == lock["runtime"]["commit"].as_str()
            && Some(evidence.source_filename) == lock["model"]["filename"].as_str()
            && Some(evidence.source_repository) == lock["model"]["repository"].as_str()
            && evidence.output_filename == PTQ1_FILENAME
            && evidence.output_sha256 == PTQ1_SHA256
            && evidence.tokenizer_metadata_sha256 == PTQ1_TOKENIZER_SHA256
            && evidence.exact_pq2_reconstruction_verified
            && evidence.non_pq2_tensor_bytes_copied_verbatim
            && evidence.converted_tensor_count == 402
            && evidence.converted_blocks == 209_920_000
            && evidence.working_buffer_bytes == 258_720
            && evidence.metadata_changes
                == "general.file_type UINT32 -> 143; PQ2 tensor type/offset fields; alignment padding normalized"
            && evidence.qualification
                == "weight-symbol-and-scale parity only; PTQ1 native activation quantization, logits, quality and performance unqualified"
            && !evidence.model_process_started,
        "Derived PTQ1 evidence differs from its pinned source/runtime.",
    )?;
    require(
        evidence.output_bytes == PTQ1_WEIGHT_BYTES
            && evidence.source_bytes.checked_sub(evidence.output_bytes)
                == Some(evidence.saving_bytes),
        "Review this check before changing the assessment weight estimate.",
    )?;
    let derived_chunks = validate_chunk_manifest(
        evidence.output_bytes,
        evidence.chunk_bytes,
        evidence.chunk_sha256s,
    )?;
    let mut artifact = json!({
        "Filename": evidence.output_filename,
        "Bytes": evidence.output_bytes,
        "Sha256": evidence.output_sha256,
    });
    if let Some((chunk_bytes, chunk_sha256s)) = derived_chunks {
        artifact["ChunkBytes"] = json!(chunk_bytes);
        artifact["ChunkSha256s"] = json!(chunk_sha256s);
    }
    Ok(artifact)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AdapterEntry {
    repository: String,
    revision: String,
    path: String,
    filename: String,
    bytes: u64,
    sha256: String,
    git_blob_sha1: String,
    url: String,
    digest_source: String,
    license: String,
    #[serde(default)]
    chunk_bytes: Option<usize>,
    #[serde(default)]
    chunk_sha256s: Option<Vec<String>>,
}

fn validate_adapter_with_chunks(
    adapter: &Value,
    lock: &Value,
) -> Result<(AdapterEntry, Option<ChunkManifest>), String> {
    require(
        adapter.is_object()
            && adapter["schemaVersion"].as_u64() == Some(1)
            && adapter["adapter"].is_object()
            && adapter["compatibility"].is_object(),
        "Review adapter compatibility and memory accounting for the pinned model/runtime.",
    )?;
    let entry = AdapterEntry::deserialize(&adapter["adapter"])
        .map_err(|_| "Invalid compiled adapter lock entry.")?;
    require(
        entry.repository == "Continuum-AI-Corp/OrcaBonsai-27B-Uncensored"
            && entry.revision == "703028bb7fba03496e796b144839b161cf0f5409"
            && entry.path == "gguf/bonsai-abliterate-lora.gguf"
            && entry.filename == "bonsai-abliterate-lora.gguf"
            && entry.bytes > 0
            && entry.bytes == ADAPTER_BYTES
            && hex(&entry.sha256, 64)
            && entry.sha256 == "f1669534803d340a496015f5c45125f3437b4d13ec764f40e34488ce83967f42"
            && !entry.git_blob_sha1.is_empty()
            && !entry.digest_source.is_empty()
            && !entry.license.is_empty()
            && entry.url
                == "https://raw.githubusercontent.com/Continuum-AI-Corp/OrcaBonsai-27B-Uncensored/703028bb7fba03496e796b144839b161cf0f5409/gguf/bonsai-abliterate-lora.gguf"
            && adapter["compatibility"]["modelRepository"] == lock["model"]["repository"]
            && adapter["compatibility"]["modelRevision"] == lock["model"]["revision"]
            && adapter["compatibility"]["runtimeCommit"] == lock["runtime"]["commit"],
        "Review adapter compatibility and memory accounting for the pinned model/runtime.",
    )?;
    let chunks =
        validate_chunk_manifest(entry.bytes, entry.chunk_bytes, entry.chunk_sha256s.clone())?;
    Ok((entry, chunks))
}

fn validate_adapter(adapter: &Value, lock: &Value) -> Result<(), String> {
    let _ = validate_adapter_with_chunks(adapter, lock)?;
    Ok(())
}

/// The sole reviewed pretrained adapter, resolved under an external data directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AbliterateLoraArtifact {
    /// Whole-file path; callers must verify and retain it before model launch.
    pub path: PathBuf,
    /// Required whole-file byte length.
    pub bytes: u64,
    /// Required lowercase whole-file SHA-256.
    pub sha256: String,
    /// Optional fixed chunk size (`>= 4 MiB`) for parallel mapped SHA-256 verification.
    pub chunk_bytes: Option<usize>,
    /// Optional ordered lowercase 64-hex SHA-256 digests covering `0..bytes`.
    pub chunk_sha256s: Option<Vec<String>>,
}

/// Resolve the pinned adapter from explicit adapter and Swift lock JSON documents.
///
/// # Errors
/// Rejects unexpanded/nonabsolute paths or inconsistent/malformed lock documents.
pub fn abliterate_lora_artifact_from_locks(
    data: &Path,
    adapter_lock_json: &str,
    swift_lock_json: &str,
) -> Result<AbliterateLoraArtifact, String> {
    require(
        data.is_absolute()
            && data
                .to_str()
                .is_some_and(|path| !path.contains('\0') && !unexpanded_variable(path)),
        "An expanded absolute data directory is required.",
    )?;
    let adapter = parse(adapter_lock_json)?;
    let swift_lock = parse(swift_lock_json)?;
    let (entry, chunks) = validate_adapter_with_chunks(&adapter, &swift_lock)?;
    let (chunk_bytes, chunk_sha256s) = chunks.map_or((None, None), |(cb, cs)| (Some(cb), Some(cs)));
    Ok(AbliterateLoraArtifact {
        path: artifact_path(data, "adapters", &adapter["adapter"], &entry.filename)?.into(),
        bytes: entry.bytes,
        sha256: entry.sha256,
        chunk_bytes,
        chunk_sha256s,
    })
}

/// Resolve the pinned adapter after validating its Swift model/runtime compatibility.
/// This performs no filesystem access, download or model loading.
///
/// # Errors
/// Rejects unexpanded/nonabsolute paths or inconsistent compiled adapter pins.
pub fn abliterate_lora_artifact(data: &Path) -> Result<AbliterateLoraArtifact, String> {
    abliterate_lora_artifact_from_locks(data, ADAPTER_LOCK, SWIFT_LOCK)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Request {
    operation: String,
    data_directory: String,
    profile: Profile,
    use_abliterate_lora: bool,
    use_repacked_ptq1: bool,
}

fn artifact_path(
    data: &Path,
    category: &str,
    pin: &Value,
    filename: &str,
) -> Result<String, String> {
    let revision = pin["revision"]
        .as_str()
        .ok_or("Invalid compiled artifact revision.")?;
    data.join(category)
        .join(revision)
        .join(filename)
        .into_os_string()
        .into_string()
        .map_err(|_| "Artifact paths must be Unicode.".into())
}

pub(crate) fn unexpanded_variable(path: &str) -> bool {
    let mut previous = None;
    for (index, _) in path.match_indices('%') {
        if previous.is_some_and(|start| index > start + 1) {
            return true;
        }
        previous = Some(index);
    }
    false
}

/// Verified identity and installation path of the pinned Swift vision projector (`mmproj`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SwiftMmprojArtifact {
    /// Lexical target file path inside `data/mmproj/<revision>/<filename>`.
    pub path: PathBuf,
    /// Pinned exact byte length.
    pub bytes: u64,
    /// Pinned lowercase hexadecimal SHA-256 digest.
    pub sha256: String,
    /// Source repository identifier.
    pub repository: String,
    /// Pinned commit revision.
    pub revision: String,
    /// Pinned GGUF filename.
    pub filename: String,
    /// Pinned immutable download URL.
    pub url: String,
    /// Optional fixed chunk size (`>= 4 MiB`) for parallel mapped SHA-256 verification.
    pub chunk_bytes: Option<usize>,
    /// Optional ordered lowercase 64-hex SHA-256 digests covering `0..bytes`.
    pub chunk_sha256s: Option<Vec<String>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct MmprojEntry {
    repository: String,
    revision: String,
    filename: String,
    bytes: u64,
    sha256: String,
    url: String,
    license: String,
    #[serde(default)]
    chunk_bytes: Option<usize>,
    #[serde(default)]
    chunk_sha256s: Option<Vec<String>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct MmprojCompatibility {
    model_repository: String,
    model_revision: String,
    architecture: String,
    default_image_max_tokens: u64,
    memory_reserve_bytes: u64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct MmprojLock {
    schema_version: u8,
    mmproj: MmprojEntry,
    compatibility: MmprojCompatibility,
}

fn validate_mmproj(
    mmproj_lock: &Value,
    swift_lock: &Value,
) -> Result<(MmprojLock, Option<ChunkManifest>), String> {
    require(
        mmproj_lock.is_object(),
        "Invalid or incompatible Swift mmproj artifact configuration.",
    )?;
    let parsed = MmprojLock::deserialize(mmproj_lock)
        .map_err(|_| "Invalid or incompatible Swift mmproj artifact configuration.")?;
    let entry = &parsed.mmproj;
    let compatibility = &parsed.compatibility;
    let expected_url = format!(
        "https://huggingface.co/{}/resolve/{}/{}",
        entry.repository, entry.revision, entry.filename
    );
    let default_tokens =
        u64::try_from(DEFAULT_IMAGE_MAX_TOKENS).map_err(|_| "Invalid default image tokens.")?;
    require(
        parsed.schema_version == 1
            && entry.repository == MMPROJ_REPOSITORY
            && entry.revision == MMPROJ_REVISION
            && hex(&entry.revision, 40)
            && entry.filename == MMPROJ_FILENAME
            && entry.bytes > 0
            && entry.bytes == MMPROJ_BYTES
            && hex(&entry.sha256, 64)
            && entry.sha256 == MMPROJ_SHA256
            && entry.url == expected_url
            && !entry.license.is_empty()
            && Some(compatibility.model_repository.as_str())
                == swift_lock["model"]["repository"].as_str()
            && Some(compatibility.model_revision.as_str())
                == swift_lock["model"]["revision"].as_str()
            && Some(compatibility.architecture.as_str())
                == swift_lock["model"]["architecture"].as_str()
            && compatibility.default_image_max_tokens == default_tokens
            && compatibility.memory_reserve_bytes == MMPROJ_RESERVE_BYTES,
        "Invalid or incompatible Swift mmproj artifact configuration.",
    )?;
    let chunks =
        validate_chunk_manifest(entry.bytes, entry.chunk_bytes, entry.chunk_sha256s.clone())?;
    Ok((parsed, chunks))
}

/// Resolve the pinned Swift Qwen3-VL vision projector (`mmproj`) from explicit lock JSON documents.
///
/// # Errors
/// Rejects invalid data directories and malformed or inconsistent mmproj lock metadata.
pub fn swift_mmproj_artifact_from_locks(
    data: &Path,
    mmproj_lock_json: &str,
    swift_lock_json: &str,
) -> Result<SwiftMmprojArtifact, String> {
    let data_text = data.to_str().ok_or("Invalid data directory.")?;
    require(
        data.is_absolute() && !data_text.contains('\0') && !unexpanded_variable(data_text),
        "An expanded absolute data directory is required.",
    )?;
    let mmproj_lock = parse(mmproj_lock_json)?;
    let swift_lock = parse(swift_lock_json)?;
    let (parsed, chunks) = validate_mmproj(&mmproj_lock, &swift_lock)?;
    let entry = &mmproj_lock["mmproj"];
    let path_string = artifact_path(data, "mmproj", entry, &parsed.mmproj.filename)?;
    let (chunk_bytes, chunk_sha256s) = chunks.map_or((None, None), |(cb, cs)| (Some(cb), Some(cs)));
    Ok(SwiftMmprojArtifact {
        path: PathBuf::from(path_string),
        bytes: MMPROJ_BYTES,
        sha256: MMPROJ_SHA256.to_owned(),
        repository: MMPROJ_REPOSITORY.to_owned(),
        revision: MMPROJ_REVISION.to_owned(),
        filename: MMPROJ_FILENAME.to_owned(),
        url: parsed.mmproj.url,
        chunk_bytes,
        chunk_sha256s,
    })
}

/// Resolve the pinned Swift Qwen3-VL vision projector (`mmproj`) path and digest under `data`.
///
/// # Errors
/// Rejects non-absolute, NUL-containing, or unexpanded data directories, and rejects
/// malformed or inconsistent compiled mmproj lock metadata.
pub fn swift_mmproj_artifact(data: &Path) -> Result<SwiftMmprojArtifact, String> {
    swift_mmproj_artifact_from_locks(data, MMPROJ_LOCK, SWIFT_LOCK)
}

/// Build the fixed completion plan for one explicit profile and option selection.
///
/// The request object contains exactly `operation: "plan"`, `dataDirectory`,
/// `profile`, `useAbliterateLora`, and `useRepackedPtq1`. Paths are constructed
/// lexically. No artifact or operating-system state is consulted.
///
/// # Errors
/// Rejects malformed requests, unsupported options, nonabsolute data paths, and
/// inconsistent compiled model, adapter, runtime, or derived-weight evidence.
pub fn run(request: Value) -> Result<Value, String> {
    require(request.is_object(), "CPU planning requires a JSON object.")?;
    let request: Request =
        serde_json::from_value(request).map_err(|_| "Invalid CPU planning request.")?;
    require(
        request.operation == "plan",
        "Unsupported CPU policy operation.",
    )?;
    let data = Path::new(&request.data_directory);
    require(
        data.is_absolute()
            && !request.data_directory.contains('\0')
            && !unexpanded_variable(&request.data_directory),
        "An expanded absolute data directory is required.",
    )?;
    let selected_policy = policy(
        request.profile,
        request.use_abliterate_lora,
        request.use_repacked_ptq1,
    )?;
    let lock = parse(if request.profile == Profile::ReferenceCpu {
        REFERENCE_LOCK
    } else {
        SWIFT_LOCK
    })?;
    if request.profile == Profile::ReferenceCpu {
        require(
            parse(REFERENCE_PROFILE)?["serviceCeilingBytes"]
                == selected_policy["ServiceCeilingBytes"],
            "Review this check before changing the reference service allowance.",
        )?;
    }
    let derived = if request.use_repacked_ptq1 {
        Some(parse(PTQ1_EVIDENCE)?)
    } else {
        None
    };
    let artifact = select_artifact(
        &lock,
        request.profile,
        request.use_repacked_ptq1,
        derived.as_ref(),
    )?;
    let adapter_lock = if request.use_abliterate_lora {
        let adapter = parse(ADAPTER_LOCK)?;
        validate_adapter(&adapter, &lock)?;
        Some(adapter)
    } else {
        None
    };
    let model_filename = artifact["Filename"]
        .as_str()
        .ok_or("Invalid selected artifact filename.")?;
    let model_path = artifact_path(data, "models", &lock["model"], model_filename)?;
    let adapter_path = adapter_lock
        .as_ref()
        .map(|adapter| {
            let filename = adapter["adapter"]["filename"]
                .as_str()
                .ok_or("Invalid adapter filename.")?;
            artifact_path(data, "adapters", &adapter["adapter"], filename)
        })
        .transpose()?;
    let arguments = check_arguments(
        &model_path,
        request.profile,
        request.use_abliterate_lora,
        adapter_path.as_deref(),
    )?;
    Ok(json!({
        "Policy": selected_policy,
        "Artifact": artifact,
        "Lock": lock,
        "AdapterLock": adapter_lock,
        "ModelPath": model_path,
        "AdapterPath": adapter_path,
        "Arguments": arguments,
    }))
}

#[cfg(test)]
mod tests;
