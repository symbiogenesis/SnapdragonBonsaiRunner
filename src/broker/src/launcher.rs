//! Explicit Windows development launch of a compiled, pinned CPU backend.
//!
//! This owns lifetime, credentials, artifact handles and resource monitoring.
//! The native sandbox is required unless the direct development caller explicitly
//! selects the unisolated backend. Same-user interference remains unqualified.

mod identity;
mod startup;
mod weight_edits;

use identity::{NativeIdentityError, WorkerReadiness};
use startup::StartupTimer;

pub use startup::{StartupPhase, StartupProgress};

use crate::{
    artifacts::{ArtifactError, VerifiedArtifacts},
    launch_policy::{LaunchPlan, LaunchProfile},
    runtime::{BackendResources, RunExit, RunReport, run},
    scheduler::MAX_WAITING,
    service::{LocalChatService, bound_loopback_socket},
    supervisor::BackendConnector,
};
use bonsai_cpu_policy::chat_startup::validate_prefill_options_with_coexistence;
use bonsai_windows_credentials::{PrivateCredentials, validate_external_path};
use bonsai_windows_process::{
    MAX_WORKER_PRIVATE_STORAGE_BYTES, MAX_WORKER_PRIVATE_STORAGE_ENTRIES, OwnedProcess,
    ProcessMemory, ProcessSpec, SandboxPolicy, available_memory_bytes, listener_process_id,
    native_sandbox_available, native_sandbox_offline_available, validate_sandbox_environment,
};
use std::{
    cell::Cell,
    ffi::OsString,
    future::poll_fn,
    io,
    net::{Ipv4Addr, SocketAddrV4},
    path::PathBuf,
    pin::pin,
    sync::atomic::{AtomicBool, Ordering},
    task::Poll,
    time::Duration,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
    time::{Instant, interval, sleep, timeout, timeout_at},
};

/// Explicit containment selection is required even though the backend is owned.
pub const LAUNCH_USAGE: &str = concat!(
    "Windows CPU development launcher (daily isolation unqualified).\n",
    "bonsai-broker --launch-development\n",
    "  <--require-native-sandbox|--allow-unisolated-backend> [--require-broker-pipe]\n",
    "  --data-directory <existing-external-directory>\n",
    "  --evidence-parent <existing-external-directory>\n",
    "  --frontend-port <0-or-1024..65535> [--backend-port <1024..65535>]\n",
    "  [--profile <reference-cpu|native-chat>]\n",
    "  [--native-engine|--publisher-engine] (optional profile-specific engine confirmation)\n",
    "  [--native-row-workers 1|4|8|12] (8 on Snapdragon X1/X2 or 4 otherwise; reference-cpu uses 1)\n",
    "  [--prompt-reuse disabled|latest|prompt-end-and-latest] (native-chat only)\n",
    "  [--prompt-reuse-checkpoints 1..=8] [--prompt-reuse-checkpoint-bytes <bytes>] (native-chat only; requires --prompt-reuse)\n",
    "  [--kv-cache f16|rsq4|rsq4kvf|rsq4k3v] (native-chat only; rsq4kvf default, rsq4/f16 supported)\n",
    "  [--cpu-prefill-tokens 8|16|32|64] (native-chat only; enables layer-major CPU FFN tile prefill)\n",
    "  [--cpu-prefill-gdn sequential|wy-f32] (native-chat only; requires --cpu-prefill-tokens; wy-f32 requires >= 0.1.50 to coexist with suffix)\n",
    "  [--spec-type none|suffix|mtp] [--draft-max 1..=8] (native-chat only; suffix/mtp require --cpu-prefill-tokens; mtp is B25-2 opt-in)\n",
    "  [--cpu-family x1|x2] (native-chat only; overrides detected Snapdragon X1/X2 family)\n",
    "  [--placement auto|cpu|vulkan|composite] (native-chat only; vulkan uses f16 KV and text-only graph execution)\n",
    "  [--serial-hybrid-prefill|--vulkan-compact-sampled-top-k|--hexagon-full-residency|--hexagon-prefill-n-gt-1|--vulkan-coopmat-prefill|--vulkan-chunkwise-gdn] (development trials; require a separately reviewed released runtime pin)\n",
    "  [--hexagon-arena-cache <abs-dir>] (native-chat only; requires --allow-unisolated-backend and auto or composite placement)\n",
    "  [--hexagon-poll-ms <0..=500>] (native-chat only; requires auto or composite placement; >= 0.1.49)\n",
    "  [--reset-on-cancel] (native-chat only; reset live state in place on client cancel)\n",
    "  [--no-mmproj] (disable multimodal vision projector; native-chat only)\n",
    "  [--vision-projector <bonsai|zwz2>] (select vision projector; native-chat only, zwz2 requires >= 0.1.55)\n",
    "  [--daisyrose-lora <absolute-gguf>] (verified NpuFriendly primary LoRA; custom edits start at scale 1.0, request range 0..2)\n",
    "  [--no-daisyrose-lora] (disable any default-enabled DaisyRose adapter; native-chat only)\n",
    "  [--extra-lora <absolute-gguf>] (up to 3 stacked NpuFriendly LoRAs at scale 1.0, slots 1..=3; native-chat >= 0.1.50)\n",
    "  [--compacted-ffn-plan <absolute-json>] (compacted FFN pruning plan JSON; native-chat >= 0.1.50 only)\n",
    "  [--ffn-compensation <absolute-json>] (compacted FFN compensation JSON; native-chat >= 0.1.50 only)\n",
    "  Extra LoRAs and compacted FFN require explicit --daisyrose-lora or --no-daisyrose-lora.\n",
    "  [--residual-direction <absolute-bin>] (Orca runtime residual output-projection direction; native-chat v0.1.42+ only; request residual_projection.scale 0..2)\n",
    "  [--no-residual-direction] (disable automatic Orca residual output projection; native-chat only)\n",
    "  [--nariq 2.5bpw|3.0bpw|2.0bpw|--bonsai-2-5 pq2|ptq1] (mutually exclusive weight selections; native-chat only)\n",
    "  [--max-waiting <0..8>] [--check-only]\n",
    "Default: reference-cpu. Only compiled model/runtime pins and fixed CPU policies are accepted.\n",
    "The native-chat profile uses the pinned Rust runtime and Bonsai 2.5 PQ2/PTQ1, with verified local DaisyRose for PQ2 when present. NariQ is an explicit native selection. --require-broker-pipe omits --backend-port. Full daily-use qualification remains pending.\n",
    "Creates fresh protected credentials; prints paths, never key values.\n",
);

const PHYSICAL_RESERVE: u64 = 4 * 1024 * 1024 * 1024;
const STARTUP_TIMEOUT: Duration = Duration::from_mins(10);
const STOP_TIMEOUT: Duration = Duration::from_secs(10);
const HEALTH_LIMIT: usize = 20 * 1024;

/// Value-free launcher failure, suitable for technical status without secrets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaunchError {
    /// Missing acknowledgement, repeated or unknown option, or invalid port.
    Arguments,
    /// Original Swift publisher chat was explicitly requested after retirement.
    RetiredPublisher,
    /// Storage is not an existing external local directory without redirection.
    Path,
    /// The fixed launch policy or inherited environment is invalid.
    Policy,
    /// Locked model/runtime verification failed.
    Artifacts,
    /// The selected native Rust runtime is missing, changed or unsafe to open.
    NativeRuntime,
    /// The selected adapter is missing, altered or unsafe to open.
    Adapter,
    /// Protected credential provisioning failed.
    Credentials,
    /// Physical memory admission or a running resource guard failed.
    Memory,
    /// The requested backend port is occupied by another process.
    Port,
    /// Atomic Job-owned process creation failed.
    Process,
    /// The required native containment and loopback capabilities are unavailable.
    SandboxUnavailable,
    /// The parent environment carries credentials unsuitable for a model worker.
    SandboxEnvironment,
    /// The required sandbox policy could not be applied; no unisolated retry occurs.
    Sandbox,
    /// The owned backend exited, failed readiness, or lost its listener identity.
    Backend,
    /// Console cancellation occurred before readiness.
    Cancelled,
    /// Frontend policy validation or listener binding failed.
    Service,
    /// Termination did not confirm an empty owned Job within the cleanup limit.
    Stop,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WeightRepresentation {
    Source,
    NariQ(bonsai_cpu_policy::NariqVariant),
    Bonsai25(bonsai_cpu_policy::Bonsai25Variant),
}

enum BackendContainment {
    NativeSandbox,
    ExplicitUnisolated,
}

/// Parsed explicit development launch; paths and credentials have no Debug output.
#[expect(
    clippy::struct_excessive_bools,
    reason = "Explicit check, runtime, adapter and reuse policies are independent."
)]
pub struct LaunchConfig {
    data: PathBuf,
    evidence_parent: PathBuf,
    frontend_port: u16,
    backend_port: u16,
    max_waiting: usize,
    check_only: bool,
    containment: BackendContainment,
    require_broker_pipe: bool,
    profile: LaunchProfile,
    native_row_workers: u8,
    prefill_row_workers: Option<u8>,
    prompt_reuse: crate::inference::PromptReuseMode,
    prompt_reuse_checkpoints: Option<u8>,
    prompt_reuse_checkpoint_bytes: Option<usize>,
    kv_cache: Option<crate::inference::KvCache>,
    cpu_prefill_tokens: Option<u8>,
    cpu_prefill_gdn: Option<crate::inference::CpuPrefillGdn>,
    spec_type: Option<crate::inference::SpeculativeMode>,
    draft_max: Option<u8>,
    cpu_family: Option<crate::inference::CpuFamily>,
    placement: crate::inference::Placement,
    accelerator_trial: Option<crate::inference::AcceleratorTrial>,
    accelerator_trial_options: crate::inference::AcceleratorTrialOptions,
    hexagon_arena_cache: Option<PathBuf>,
    hexagon_poll_ms: Option<u32>,
    reset_on_cancel: bool,
    no_mmproj: bool,
    vision_projector: bonsai_cpu_policy::VisionProjector,
    explicit_vision_projector: bool,
    zwz2_mmproj_supported: bool,
    daisyrose_lora: Option<PathBuf>,
    no_daisyrose_lora: bool,
    extra_loras: Vec<PathBuf>,
    compacted_ffn_plan: Option<PathBuf>,
    ffn_compensation: Option<PathBuf>,
    v0_1_50_supported: bool,
    residual_direction: Option<PathBuf>,
    no_residual_direction: bool,
    installed_edits: Option<bonsai_cpu_policy::chat_startup::weight_edits::Stack>,
    weight_representation: WeightRepresentation,
}

/// Offline verification result; checking never creates credentials or a process.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaunchCheck {
    /// Whether the current physical-memory observation meets launch admission.
    pub memory_admitted: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum DaisyRoseSelection {
    Generated {
        candidate: Box<bonsai_cpu_policy::DaisyRoseLoraArtifact>,
        original: Box<bonsai_cpu_policy::DaisyRoseLoraArtifact>,
    },
    Explicit {
        path: PathBuf,
        base_sha256: &'static str,
    },
    Pinned {
        artifact: Box<bonsai_cpu_policy::DaisyRoseLoraArtifact>,
        explicitly_passed: bool,
    },
}

struct VerifiedDaisyRose {
    guard: bonsai_artifacts::VerifiedMultiRankAdapter,
    default_scale_tenths: u8,
    sheddable: bool,
}

impl VerifiedDaisyRose {
    fn reserve_bytes(&self) -> u64 {
        bonsai_cpu_policy::context::MultiRankAdapterBudget::from_verified_bytes(self.guard.bytes())
            .and_then(|budget| budget.total_bytes())
            .unwrap_or(0)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum ResidualProjectionSelection {
    Explicit {
        path: PathBuf,
        default_enabled: bool,
        default_scale_tenths: u8,
        default_norm_preserving: bool,
    },
    Pinned {
        artifact: Box<bonsai_cpu_policy::ResidualProjectionArtifact>,
        default_enabled: bool,
        explicitly_passed: bool,
    },
}

struct VerifiedResidualProjection {
    guard: bonsai_artifacts::VerifiedFile,
    bytes: u64,
    sha256: String,
    is_v2: bool,
    default_enabled: bool,
    default_scale_tenths: u8,
    default_norm_preserving: bool,
}

struct VerifiedLaunchGuards {
    native_executable: Option<(PathBuf, bonsai_artifacts::VerifiedFile)>,
    artifacts: VerifiedArtifacts,
    daisyrose: Option<VerifiedDaisyRose>,
    extra_loras: Vec<VerifiedDaisyRose>,
    compacted_ffn_plan: Option<(PathBuf, bonsai_artifacts::VerifiedFile)>,
    ffn_compensation: Option<(PathBuf, bonsai_artifacts::VerifiedFile)>,
    residual_projection: Option<VerifiedResidualProjection>,
    mmproj: Option<(
        bonsai_cpu_policy::MmprojArtifact,
        bonsai_artifacts::VerifiedFile,
    )>,
}

fn is_ordinary_file(path: &std::path::Path) -> bool {
    std::fs::symlink_metadata(path)
        .ok()
        .is_some_and(|metadata| metadata.is_file() && !bonsai_artifacts::is_redirect(&metadata))
}

fn cached_bonsai25_variants(data: &std::path::Path) -> bonsai_cpu_policy::Bonsai25CachedVariants {
    let has_variant = |variant| {
        bonsai_cpu_policy::bonsai25_model_artifact(data, variant)
            .ok()
            .is_some_and(|artifact| is_ordinary_file(&artifact.path))
    };
    bonsai_cpu_policy::Bonsai25CachedVariants {
        pq2_present: has_variant(bonsai_cpu_policy::Bonsai25Variant::Pq2),
        ptq1_present: has_variant(bonsai_cpu_policy::Bonsai25Variant::Ptq1),
    }
}

impl LaunchConfig {
    /// Parse the launcher arguments, including an explicit containment selection.
    ///
    /// # Errors
    /// Rejects unknown/repeated options, nondecimal ports and missing opt-ins.
    pub fn parse(args: impl IntoIterator<Item = OsString>) -> Result<Self, LaunchError> {
        Self::parse_for_family(args, None)
    }

    /// Parse the launcher arguments using the observed Windows ARM64 host family
    /// and physical RAM snapshot when `--native-row-workers` or `--bonsai-2-5`
    /// is omitted.
    ///
    /// # Errors
    /// Rejects unknown/repeated options, nondecimal ports and missing opt-ins.
    pub fn parse_host(args: impl IntoIterator<Item = OsString>) -> Result<Self, LaunchError> {
        let family = std::thread::available_parallelism()
            .ok()
            .is_some_and(|cores| cores.get() >= 8)
            .then(|| bonsai_windows_process::native_build_host().ok())
            .flatten()
            .and_then(|host| {
                bonsai_cpu_policy::hardware::SnapdragonFamily::from_processor_name(
                    &host.processor_name,
                )
            });
        let memory = bonsai_windows_process::memory_status().ok().map(|status| {
            bonsai_cpu_policy::Bonsai25MemorySnapshot {
                total_physical_bytes: status.total_physical_bytes,
                available_physical_bytes: status.available_physical_bytes,
            }
        });
        Self::parse_for_host(args, family, memory)
    }

    /// Parse the launcher arguments using an explicit Snapdragon host family for
    /// default `--native-row-workers` selection.
    ///
    /// # Errors
    /// Rejects unknown/repeated options, nondecimal ports and missing opt-ins.
    pub fn parse_for_family(
        args: impl IntoIterator<Item = OsString>,
        family: Option<bonsai_cpu_policy::hardware::SnapdragonFamily>,
    ) -> Result<Self, LaunchError> {
        Self::parse_for_host(args, family, None)
    }

    /// Parse the launcher arguments using an explicit Snapdragon host family
    /// and host physical RAM snapshot for default worker and Bonsai 2.5 variant
    /// selection.
    ///
    /// # Errors
    /// Rejects unknown/repeated options, nondecimal ports and missing opt-ins.
    pub fn parse_for_host(
        args: impl IntoIterator<Item = OsString>,
        family: Option<bonsai_cpu_policy::hardware::SnapdragonFamily>,
        memory: Option<bonsai_cpu_policy::Bonsai25MemorySnapshot>,
    ) -> Result<Self, LaunchError> {
        Self::parse_for_host_with_all_capabilities(
            args,
            family,
            memory,
            crate::inference::supports_residual_projection_cli(),
            crate::inference::supports_hexagon_poll_ms_cli(),
            crate::inference::supports_v0_1_50_features(),
            crate::inference::supports_accelerator_trial_cli(),
        )
    }

    #[cfg(test)]
    fn parse_with_capabilities(
        args: impl IntoIterator<Item = OsString>,
        residual_cli_supported: bool,
        hexagon_poll_cli_supported: bool,
    ) -> Result<Self, LaunchError> {
        Self::parse_for_host_with_all_capabilities(
            args,
            None,
            None,
            residual_cli_supported,
            hexagon_poll_cli_supported,
            false,
            false,
        )
    }

    #[cfg(test)]
    fn parse_with_v0_1_50_capabilities(
        args: impl IntoIterator<Item = OsString>,
        v0_1_50_supported: bool,
    ) -> Result<Self, LaunchError> {
        Self::parse_for_host_with_all_capabilities(
            args,
            None,
            None,
            true,
            true,
            v0_1_50_supported,
            false,
        )
    }

    #[cfg(test)]
    fn parse_with_zwz2_mmproj_capabilities(
        args: impl IntoIterator<Item = OsString>,
        zwz2_mmproj_supported: bool,
    ) -> Result<Self, LaunchError> {
        Self::parse_for_host_with_vision_capabilities(
            args,
            None,
            None,
            true,
            true,
            true,
            false,
            zwz2_mmproj_supported,
        )
    }

    #[cfg(test)]
    fn parse_with_default_vision_projector_and_capabilities(
        args: impl IntoIterator<Item = OsString>,
        default_vision_projector: bonsai_cpu_policy::VisionProjector,
        zwz2_mmproj_supported: bool,
    ) -> Result<Self, LaunchError> {
        Self::parse_for_host_with_vision_default(
            args,
            None,
            None,
            true,
            true,
            true,
            false,
            zwz2_mmproj_supported,
            Some(default_vision_projector),
        )
    }

    fn parse_for_host_with_all_capabilities(
        args: impl IntoIterator<Item = OsString>,
        family: Option<bonsai_cpu_policy::hardware::SnapdragonFamily>,
        memory: Option<bonsai_cpu_policy::Bonsai25MemorySnapshot>,
        residual_cli_supported: bool,
        hexagon_poll_cli_supported: bool,
        v0_1_50_supported: bool,
        accelerator_trial_supported: bool,
    ) -> Result<Self, LaunchError> {
        Self::parse_for_host_with_vision_capabilities(
            args,
            family,
            memory,
            residual_cli_supported,
            hexagon_poll_cli_supported,
            v0_1_50_supported,
            accelerator_trial_supported,
            crate::inference::supports_zwz2_mmproj(),
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Allows deterministic capability gating across unit tests without altering release pins."
    )]
    fn parse_for_host_with_vision_capabilities(
        args: impl IntoIterator<Item = OsString>,
        family: Option<bonsai_cpu_policy::hardware::SnapdragonFamily>,
        memory: Option<bonsai_cpu_policy::Bonsai25MemorySnapshot>,
        residual_cli_supported: bool,
        hexagon_poll_cli_supported: bool,
        v0_1_50_supported: bool,
        accelerator_trial_supported: bool,
        zwz2_mmproj_supported: bool,
    ) -> Result<Self, LaunchError> {
        Self::parse_for_host_with_vision_default(
            args,
            family,
            memory,
            residual_cli_supported,
            hexagon_poll_cli_supported,
            v0_1_50_supported,
            accelerator_trial_supported,
            zwz2_mmproj_supported,
            None,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Allows deterministic capability and default-projector gating across unit tests."
    )]
    fn parse_for_host_with_vision_default(
        args: impl IntoIterator<Item = OsString>,
        family: Option<bonsai_cpu_policy::hardware::SnapdragonFamily>,
        memory: Option<bonsai_cpu_policy::Bonsai25MemorySnapshot>,
        residual_cli_supported: bool,
        hexagon_poll_cli_supported: bool,
        v0_1_50_supported: bool,
        accelerator_trial_supported: bool,
        zwz2_mmproj_supported: bool,
        default_vision_projector_override: Option<bonsai_cpu_policy::VisionProjector>,
    ) -> Result<Self, LaunchError> {
        fn set_flag(slot: &mut bool) -> Result<(), LaunchError> {
            if *slot {
                Err(LaunchError::Arguments)
            } else {
                *slot = true;
                Ok(())
            }
        }
        fn set_once<T>(slot: &mut Option<T>, value: T) -> Result<(), LaunchError> {
            if slot.is_some() {
                Err(LaunchError::Arguments)
            } else {
                *slot = Some(value);
                Ok(())
            }
        }
        fn take_once<T>(
            slot: &mut Option<T>,
            args: &mut (impl Iterator<Item = OsString> + ?Sized),
            parse: impl FnOnce(Option<OsString>) -> Result<T, LaunchError>,
        ) -> Result<(), LaunchError> {
            if slot.is_some() {
                return Err(LaunchError::Arguments);
            }
            *slot = Some(parse(args.next())?);
            Ok(())
        }
        let mut args = args.into_iter();
        let (mut launch, mut unisolated, mut require_native_sandbox, mut require_broker_pipe) =
            (false, false, false, false);
        let mut check_only = false;
        let mut native_engine = None;
        let (mut native_row_workers, mut prefill_row_workers, mut prompt_reuse) =
            (None, None, None);
        let (mut prompt_reuse_checkpoints, mut prompt_reuse_checkpoint_bytes) = (None, None);
        let (mut kv_cache, mut cpu_prefill_tokens, mut cpu_prefill_gdn, mut placement) =
            (None, None, None, None);
        let (mut spec_type, mut draft_max, mut cpu_family, mut hexagon_arena_cache) =
            (None, None, None, None);
        let mut hexagon_poll_ms = None;
        let mut accelerator_trial = None;
        let mut accelerator_trial_options = crate::inference::AcceleratorTrialOptions::default();
        let (mut reset_on_cancel, mut no_mmproj, mut no_daisyrose_lora, mut no_residual_direction) =
            (false, false, false, false);
        let mut vision_projector: Option<bonsai_cpu_policy::VisionProjector> = None;
        let (
            mut daisyrose_lora,
            mut compacted_ffn_plan,
            mut ffn_compensation,
            mut residual_direction,
            mut nariq_variant,
            mut bonsai25_variant,
            mut profile,
        ) = (None, None, None, None, None, None, None);
        let mut extra_loras = Vec::new();
        let (mut data, mut evidence_parent) = (None, None);
        let (mut frontend_port, mut backend_port, mut max_waiting) = (None, None, None);
        let take_path = |v: Option<OsString>| v.map(PathBuf::from).ok_or(LaunchError::Arguments);
        while let Some(argument) = args.next() {
            match argument.to_str() {
                Some("--launch-development") => set_flag(&mut launch)?,
                Some("--allow-unisolated-backend") => set_flag(&mut unisolated)?,
                Some("--require-native-sandbox") => set_flag(&mut require_native_sandbox)?,
                Some("--require-broker-pipe") => set_flag(&mut require_broker_pipe)?,
                Some("--check-only") => set_flag(&mut check_only)?,
                Some("--native-engine" | "--publisher-engine") => {
                    set_once(&mut native_engine, argument == "--native-engine")?;
                }
                Some("--native-row-workers") => {
                    take_once(&mut native_row_workers, &mut args, |v| {
                        row_workers(v.as_deref())
                    })?;
                }
                Some("--prefill-row-workers") => {
                    take_once(&mut prefill_row_workers, &mut args, |v| {
                        crate::inference::parse_prefill_row_workers(v.as_deref())
                    })?;
                }
                Some("--prompt-reuse") => take_once(&mut prompt_reuse, &mut args, |v| {
                    crate::inference::parse_startup_choice(
                        v.as_deref(),
                        crate::inference::PromptReuseMode::from_cli,
                    )
                })?,
                Some("--prompt-reuse-checkpoints") => {
                    take_once(&mut prompt_reuse_checkpoints, &mut args, |v| {
                        decimal_range_u8(v, 1..=8)
                    })?;
                }
                Some("--prompt-reuse-checkpoint-bytes") => {
                    take_once(
                        &mut prompt_reuse_checkpoint_bytes,
                        &mut args,
                        positive_decimal_usize,
                    )?;
                }
                Some("--kv-cache") => take_once(&mut kv_cache, &mut args, |v| {
                    crate::inference::parse_startup_choice(
                        v.as_deref(),
                        crate::inference::KvCache::from_cli,
                    )
                })?,
                Some("--cpu-prefill-tokens") => {
                    take_once(&mut cpu_prefill_tokens, &mut args, |v| {
                        crate::inference::parse_cpu_prefill_tokens(v.as_deref())
                    })?;
                }
                Some("--cpu-prefill-gdn") => take_once(&mut cpu_prefill_gdn, &mut args, |v| {
                    crate::inference::parse_startup_choice(
                        v.as_deref(),
                        crate::inference::CpuPrefillGdn::from_cli,
                    )
                })?,
                Some("--spec-type") => take_once(&mut spec_type, &mut args, |v| {
                    crate::inference::parse_startup_choice(
                        v.as_deref(),
                        crate::inference::SpeculativeMode::from_cli,
                    )
                })?,
                Some("--draft-max") => {
                    take_once(&mut draft_max, &mut args, |v| decimal_range_u8(v, 1..=8))?;
                }
                Some("--cpu-family") => take_once(&mut cpu_family, &mut args, |v| {
                    crate::inference::parse_startup_choice(
                        v.as_deref(),
                        crate::inference::CpuFamily::from_cli,
                    )
                })?,
                Some("--placement") => take_once(&mut placement, &mut args, |v| {
                    crate::inference::parse_startup_choice(
                        v.as_deref(),
                        crate::inference::Placement::from_cli,
                    )
                })?,
                Some("--serial-hybrid-prefill") => set_once(
                    &mut accelerator_trial,
                    crate::inference::AcceleratorTrial::SerialHybridPrefill,
                )?,
                Some("--vulkan-compact-sampled-top-k") => set_once(
                    &mut accelerator_trial,
                    crate::inference::AcceleratorTrial::VulkanCompactSampledTopK,
                )?,
                Some("--hexagon-full-residency") => {
                    set_flag(&mut accelerator_trial_options.hexagon_full_residency)?;
                }
                Some("--hexagon-prefill-n-gt-1") => {
                    set_flag(&mut accelerator_trial_options.hexagon_prefill_n_gt_1)?;
                }
                Some("--vulkan-coopmat-prefill") => {
                    set_flag(&mut accelerator_trial_options.vulkan_coopmat_prefill)?;
                }
                Some("--vulkan-chunkwise-gdn") => {
                    set_flag(&mut accelerator_trial_options.vulkan_chunkwise_gdn)?;
                }
                Some("--hexagon-arena-cache") => {
                    take_once(&mut hexagon_arena_cache, &mut args, take_path)?;
                }
                Some("--hexagon-poll-ms") => {
                    take_once(&mut hexagon_poll_ms, &mut args, |v| {
                        decimal_range_u32(
                            v,
                            0..=bonsai_cpu_policy::chat_startup::MAX_HEXAGON_POLL_MS,
                        )
                    })?;
                }
                Some("--reset-on-cancel") => set_flag(&mut reset_on_cancel)?,
                Some("--no-mmproj") => set_flag(&mut no_mmproj)?,
                Some("--vision-projector") => take_once(&mut vision_projector, &mut args, |v| {
                    v.and_then(|s| s.into_string().ok())
                        .and_then(|s| s.parse::<bonsai_cpu_policy::VisionProjector>().ok())
                        .ok_or(LaunchError::Arguments)
                })?,
                Some("--daisyrose-lora") => take_once(&mut daisyrose_lora, &mut args, take_path)?,
                Some("--no-daisyrose-lora") => set_flag(&mut no_daisyrose_lora)?,
                Some("--extra-lora") => {
                    if extra_loras.len() >= bonsai_cpu_policy::chat_startup::MAX_EXTRA_LORAS {
                        return Err(LaunchError::Arguments);
                    }
                    extra_loras.push(take_path(args.next())?);
                }
                Some("--compacted-ffn-plan") => {
                    take_once(&mut compacted_ffn_plan, &mut args, take_path)?;
                }
                Some("--ffn-compensation") => {
                    take_once(&mut ffn_compensation, &mut args, take_path)?;
                }
                Some("--residual-direction") => {
                    take_once(&mut residual_direction, &mut args, take_path)?;
                }
                Some("--no-residual-direction") => set_flag(&mut no_residual_direction)?,
                Some("--nariq") => take_once(&mut nariq_variant, &mut args, |v| {
                    v.and_then(|s| s.into_string().ok())
                        .and_then(|s| s.parse::<bonsai_cpu_policy::NariqVariant>().ok())
                        .ok_or(LaunchError::Arguments)
                })?,
                Some("--bonsai-2-5") => take_once(&mut bonsai25_variant, &mut args, |v| {
                    v.and_then(|s| s.into_string().ok())
                        .and_then(|s| s.parse::<bonsai_cpu_policy::Bonsai25Variant>().ok())
                        .ok_or(LaunchError::Arguments)
                })?,
                Some("--profile") => {
                    take_once(&mut profile, &mut args, |v| launch_profile(v.as_deref()))?;
                }
                Some("--data-directory") => take_once(&mut data, &mut args, take_path)?,
                Some("--evidence-parent") => {
                    take_once(&mut evidence_parent, &mut args, take_path)?;
                }
                Some("--frontend-port") => {
                    take_once(&mut frontend_port, &mut args, parse_u16_argument)?
                }
                Some("--backend-port") => {
                    take_once(&mut backend_port, &mut args, parse_u16_argument)?
                }
                Some("--max-waiting") => {
                    take_once(&mut max_waiting, &mut args, |v| {
                        parse_u16_argument(v).map(usize::from)
                    })?;
                }
                _ => return Err(LaunchError::Arguments),
            }
        }
        let explicit_variants =
            usize::from(nariq_variant.is_some()) + usize::from(bonsai25_variant.is_some());
        if explicit_variants > 1 {
            return Err(LaunchError::Arguments);
        }
        let frontend_port = frontend_port.ok_or(LaunchError::Arguments)?;
        let backend_port = match backend_port {
            Some(port) => port,
            None if require_broker_pipe => {
                if frontend_port == 8081 {
                    8082
                } else {
                    8081
                }
            }
            None => return Err(LaunchError::Arguments),
        };
        let max_waiting = max_waiting.unwrap_or(2);
        let profile = profile.unwrap_or_default();
        let native_chat = profile == LaunchProfile::NativeChat;
        if native_engine == Some(false) && native_chat {
            return Err(LaunchError::RetiredPublisher);
        }
        if native_engine == Some(true) && !native_chat {
            return Err(LaunchError::Arguments);
        }
        let native_row_workers = native_row_workers.unwrap_or(if native_chat {
            if let Some(explicit_family) = cpu_family {
                explicit_family.default_native_row_workers()
            } else {
                bonsai_cpu_policy::hardware::SnapdragonFamily::default_native_row_workers(family)
            }
        } else {
            1
        });
        let prompt_reuse = prompt_reuse.unwrap_or_default();
        if (cpu_prefill_tokens.is_some()
            || prefill_row_workers.is_some()
            || cpu_prefill_gdn.is_some()
            || spec_type.is_some()
            || draft_max.is_some()
            || cpu_family.is_some()
            || placement.is_some()
            || accelerator_trial.is_some()
            || accelerator_trial_options.any_enabled()
            || hexagon_arena_cache.is_some()
            || hexagon_poll_ms.is_some())
            && !native_chat
        {
            return Err(LaunchError::Arguments);
        }
        let cpu_prefill_tokens =
            crate::inference::select_cpu_prefill_tokens(native_chat, cpu_prefill_tokens)?;
        let prefill_row_workers = crate::inference::select_prefill_row_workers(
            native_chat,
            prefill_row_workers,
            family,
            cpu_family,
        )?;
        let placement = crate::inference::select_placement(native_chat, placement)?;
        let kv_cache = crate::inference::select_kv_cache(native_chat, kv_cache, placement)?;
        let explicit_vision_projector = vision_projector.is_some();
        let vision_projector = match vision_projector.or(default_vision_projector_override) {
            Some(selected) => selected,
            None => {
                bonsai_cpu_policy::default_vision_projector().map_err(|_| LaunchError::Policy)?
            }
        };
        let mut configuration = Self {
            data: data.ok_or(LaunchError::Arguments)?,
            evidence_parent: evidence_parent.ok_or(LaunchError::Arguments)?,
            frontend_port,
            backend_port,
            max_waiting,
            check_only,
            containment: containment(launch, unisolated, require_native_sandbox)?,
            require_broker_pipe,
            profile,
            native_row_workers,
            prefill_row_workers,
            prompt_reuse,
            prompt_reuse_checkpoints,
            prompt_reuse_checkpoint_bytes,
            kv_cache,
            cpu_prefill_tokens,
            cpu_prefill_gdn,
            spec_type,
            draft_max,
            cpu_family,
            placement,
            accelerator_trial,
            accelerator_trial_options,
            hexagon_arena_cache,
            hexagon_poll_ms,
            reset_on_cancel,
            no_mmproj,
            vision_projector,
            explicit_vision_projector,
            zwz2_mmproj_supported,
            daisyrose_lora,
            no_daisyrose_lora,
            extra_loras,
            compacted_ffn_plan,
            ffn_compensation,
            v0_1_50_supported,
            residual_direction,
            no_residual_direction,
            installed_edits: None,
            weight_representation: if let Some(variant) = nariq_variant {
                WeightRepresentation::NariQ(variant)
            } else if let Some(variant) = bonsai25_variant {
                WeightRepresentation::Bonsai25(variant)
            } else if !native_chat {
                WeightRepresentation::Source
            } else {
                WeightRepresentation::Bonsai25(bonsai_cpu_policy::Bonsai25Variant::Pq2)
            },
        };
        configuration
            .validate_selection_with_flags(residual_cli_supported, hexagon_poll_cli_supported)?;
        configuration.validate_accelerator_trial(accelerator_trial_supported)?;
        configuration.validate_accelerator_trial_options(accelerator_trial_supported)?;
        if nariq_variant.is_none() && bonsai25_variant.is_none() && native_chat {
            let resolved = configuration.resolve_default_bonsai25_variant(memory);
            configuration.weight_representation = WeightRepresentation::Bonsai25(resolved);
        }
        if configuration.select_installed_edits()? {
            configuration.validate_selection_with_flags(
                residual_cli_supported,
                hexagon_poll_cli_supported,
            )?;
            // The installed stack can add LoRAs or a compacted FFN plan after CLI admission.
            configuration.validate_accelerator_trial(accelerator_trial_supported)?;
            configuration.validate_accelerator_trial_options(accelerator_trial_supported)?;
        }
        if let Some(cache_dir) = &configuration.hexagon_arena_cache {
            validate_hexagon_arena_cache_dir(cache_dir)?;
        }
        Ok(configuration)
    }

    fn validate_accelerator_trial(&self, supported: bool) -> Result<(), LaunchError> {
        use crate::inference::{AcceleratorTrial, Placement};
        let Some(trial) = self.accelerator_trial else {
            return Ok(());
        };
        let compatible = self.uses_native_engine()
            && self.bonsai25_variant().is_some()
            && match trial {
                AcceleratorTrial::SerialHybridPrefill => {
                    self.placement == Placement::Composite
                        && self.cpu_prefill_tokens.is_some()
                        && !self
                            .cpu_prefill_gdn
                            .is_some_and(crate::inference::CpuPrefillGdn::is_wy_f32)
                        && self.effective_speculation_tokens().is_none()
                        && self.no_mmproj
                }
                AcceleratorTrial::VulkanCompactSampledTopK => {
                    self.placement == Placement::Vulkan
                        && self.extra_loras.is_empty()
                        && self.compacted_ffn_plan.is_none()
                }
            };
        if !compatible {
            return Err(LaunchError::Arguments);
        }
        if !supported {
            return Err(LaunchError::NativeRuntime);
        }
        Ok(())
    }

    fn validate_accelerator_trial_options(&self, supported: bool) -> Result<(), LaunchError> {
        use crate::inference::Placement;
        let opts = self.accelerator_trial_options;
        if !opts.any_enabled() {
            return Ok(());
        }
        let spec_active = self.effective_speculation_tokens().is_some();
        let hexagon_placement = matches!(self.placement, Placement::Auto | Placement::Composite);
        let vulkan_placement = matches!(self.placement, Placement::Vulkan | Placement::Composite);
        let compatible = self.uses_native_engine()
            && self.bonsai25_variant().is_some()
            && (!opts.hexagon_full_residency || (hexagon_placement && !spec_active))
            && (!opts.hexagon_prefill_n_gt_1
                || (hexagon_placement && self.cpu_prefill_tokens.is_some() && !spec_active))
            && (!opts.vulkan_coopmat_prefill || vulkan_placement)
            && (!opts.vulkan_chunkwise_gdn || vulkan_placement);
        if !compatible {
            return Err(LaunchError::Arguments);
        }
        if !supported {
            return Err(LaunchError::NativeRuntime);
        }
        Ok(())
    }

    const fn speculation_for_prefill_validation(
        spec_type: Option<crate::inference::SpeculativeMode>,
    ) -> Option<crate::inference::SpeculationType> {
        match spec_type {
            Some(
                crate::inference::SpeculativeMode::Suffix | crate::inference::SpeculativeMode::Mtp,
            ) => Some(crate::inference::SpeculationType::Suffix),
            Some(crate::inference::SpeculativeMode::None) => {
                Some(crate::inference::SpeculationType::None)
            }
            None => None,
        }
    }

    const fn effective_speculation_tokens(&self) -> Option<u8> {
        match self.spec_type {
            Some(
                crate::inference::SpeculativeMode::Suffix | crate::inference::SpeculativeMode::Mtp,
            ) => Some(match self.draft_max {
                Some(tokens) => tokens,
                None => 4,
            }),
            Some(crate::inference::SpeculativeMode::None) | None => None,
        }
    }

    const fn nariq_variant(&self) -> Option<bonsai_cpu_policy::NariqVariant> {
        match self.weight_representation {
            WeightRepresentation::NariQ(variant) => Some(variant),
            WeightRepresentation::Source | WeightRepresentation::Bonsai25(_) => None,
        }
    }

    const fn bonsai25_variant(&self) -> Option<bonsai_cpu_policy::Bonsai25Variant> {
        match self.weight_representation {
            WeightRepresentation::Bonsai25(variant) => Some(variant),
            WeightRepresentation::Source | WeightRepresentation::NariQ(_) => None,
        }
    }

    fn build_launch_plan(
        &self,
        backend_port: u16,
        key_file: &std::path::Path,
    ) -> Result<LaunchPlan, crate::launch_policy::PolicyError> {
        if let Some(variant) = self.nariq_variant() {
            LaunchPlan::for_nariq(&self.data, backend_port, key_file, variant)
        } else if let Some(variant) = self.bonsai25_variant() {
            LaunchPlan::for_bonsai25(&self.data, backend_port, key_file, variant)
        } else if !self.uses_native_engine() {
            LaunchPlan::reference(&self.data, backend_port, key_file)
        } else {
            Err(crate::launch_policy::PolicyError::Configuration)
        }
    }

    #[cfg(test)]
    fn validate_selection_with(&self, cli_supported: bool) -> Result<(), LaunchError> {
        self.validate_selection_with_flags(
            cli_supported,
            crate::inference::supports_hexagon_poll_ms_cli(),
        )
    }

    fn validate_selection_with_flags(
        &self,
        residual_cli_supported: bool,
        hexagon_poll_cli_supported: bool,
    ) -> Result<(), LaunchError> {
        let native_chat = self.uses_native_engine();
        let is_nariq = self.nariq_variant().is_some();
        let is_bonsai25 = self.bonsai25_variant().is_some();
        if (self.frontend_port != 0 && self.frontend_port < 1024)
            || self.backend_port < 1024
            || self.backend_port == self.frontend_port
            || self.max_waiting > MAX_WAITING
            || (self.require_broker_pipe && (!self.requires_native_sandbox() || !native_chat))
            || (self.native_row_workers != 1 && !native_chat)
            || (self.prefill_row_workers.is_some() && !native_chat)
            || (self.prompt_reuse.enabled() && !native_chat)
            || !self.prompt_reuse.permits_checkpoints(
                self.prompt_reuse_checkpoints,
                self.prompt_reuse_checkpoint_bytes,
            )
            || ((self.cpu_prefill_tokens.is_some()
                || self.cpu_prefill_gdn.is_some()
                || self.spec_type.is_some()
                || self.draft_max.is_some()
                || self.cpu_family.is_some())
                && !native_chat)
            || (self.cpu_prefill_gdn == Some(crate::inference::CpuPrefillGdn::WyF32)
                && self.kv_cache.is_none())
            || validate_prefill_options_with_coexistence(
                self.cpu_prefill_tokens,
                self.cpu_prefill_gdn,
                Self::speculation_for_prefill_validation(self.spec_type),
                self.draft_max,
                self.v0_1_50_supported,
            )
            .is_err()
            || (self.spec_type == Some(crate::inference::SpeculativeMode::Mtp) && !is_bonsai25)
            || (self.placement == crate::inference::Placement::Vulkan
                && (self.explicit_vision_projector
                    || self.cpu_prefill_tokens.is_some()
                    || self
                        .spec_type
                        .is_some_and(crate::inference::SpeculativeMode::is_enabled)))
            || (self.reset_on_cancel && !native_chat)
            || (self.no_mmproj && !native_chat)
            || (self.explicit_vision_projector && (!native_chat || self.no_mmproj || is_nariq))
            || (self.daisyrose_lora.is_some() && !native_chat)
            || (self.no_daisyrose_lora && (!native_chat || self.daisyrose_lora.is_some()))
            || (!self.extra_loras.is_empty() && !native_chat)
            || (self.compacted_ffn_plan.is_some() && !native_chat)
            || (self.ffn_compensation.is_some()
                && (!native_chat || self.compacted_ffn_plan.is_none()))
            || (self.residual_direction.is_some() && !native_chat)
            || (self.no_residual_direction && (!native_chat || self.residual_direction.is_some()))
            || (self.hexagon_arena_cache.is_some()
                && (!native_chat
                    || is_nariq
                    || matches!(
                        self.placement,
                        crate::inference::Placement::Cpu | crate::inference::Placement::Vulkan
                    )
                    || self.requires_native_sandbox()))
            || (self.hexagon_poll_ms.is_some()
                && (!native_chat
                    || is_nariq
                    || matches!(
                        self.placement,
                        crate::inference::Placement::Cpu | crate::inference::Placement::Vulkan
                    )))
            || (is_nariq
                && (!native_chat
                    || matches!(
                        self.placement,
                        crate::inference::Placement::Vulkan
                            | crate::inference::Placement::Composite
                    )))
            || (is_bonsai25 && !native_chat)
        {
            return Err(LaunchError::Arguments);
        }
        if self.residual_direction.is_some() && !residual_cli_supported {
            return Err(LaunchError::NativeRuntime);
        }
        if self.hexagon_poll_ms.is_some() && !hexagon_poll_cli_supported {
            return Err(LaunchError::NativeRuntime);
        }
        if (!self.extra_loras.is_empty()
            || self.compacted_ffn_plan.is_some()
            || self.ffn_compensation.is_some())
            && !self.v0_1_50_supported
        {
            return Err(LaunchError::NativeRuntime);
        }
        // Text-only profiles never load the default projector. Explicit requests still
        // require runtime support, even when legacy suffix speculation suppresses vision.
        if (self.explicit_vision_projector || self.runtime_supports_vision())
            && self.vision_projector == bonsai_cpu_policy::VisionProjector::Zwz2
            && !self.zwz2_mmproj_supported
        {
            return Err(if self.explicit_vision_projector {
                LaunchError::NativeRuntime
            } else {
                LaunchError::Policy
            });
        }
        // An explicitly edited graph must not silently change its primary adapter
        // with cache availability or on a memory retry.
        if !bonsai_cpu_policy::chat_startup::edited_graph_primary_is_explicit(
            &self.extra_loras,
            self.compacted_ffn_plan.as_deref(),
            self.daisyrose_lora.as_deref(),
            self.no_daisyrose_lora,
        ) {
            return Err(LaunchError::Arguments);
        }
        Ok(())
    }

    /// Whether the command requests offline checks without credential creation or launch.
    #[must_use]
    pub const fn is_check_only(&self) -> bool {
        self.check_only
    }

    /// Whether launch requires native containment rather than the explicit development opt-out.
    #[must_use]
    pub const fn requires_native_sandbox(&self) -> bool {
        matches!(self.containment, BackendContainment::NativeSandbox)
    }

    /// Compiled profile selected by the exact CLI name, defaulting to the reference.
    #[must_use]
    pub const fn profile(&self) -> LaunchProfile {
        self.profile
    }

    /// Whether the selected child uses the pinned native Rust runtime.
    #[must_use]
    pub const fn uses_native_engine(&self) -> bool {
        matches!(self.profile, LaunchProfile::NativeChat)
    }

    /// Whether the selected configuration uses offline broker-pipe containment.
    #[must_use]
    pub const fn uses_broker_pipe_transport(&self) -> bool {
        self.requires_native_sandbox() && self.uses_native_engine()
    }

    /// Whether the selected runtime has the memory-context protocol.
    #[must_use]
    pub const fn memory_context_supported(&self) -> bool {
        self.uses_native_engine()
    }

    const fn runtime_supports_vision(&self) -> bool {
        self.memory_context_supported()
            && !self.no_mmproj
            && !matches!(self.placement, crate::inference::Placement::Vulkan)
            && self.nariq_variant().is_none()
            && (self.v0_1_50_supported || self.effective_speculation_tokens().is_none())
    }

    const fn native_context_profile(&self) -> bonsai_cpu_policy::context::BonsaiContextProfile {
        use bonsai_cpu_policy::context::BonsaiContextProfile;
        match self.kv_cache {
            Some(crate::inference::KvCache::Rsq4 | crate::inference::KvCache::Rsq4Kvf) => {
                BonsaiContextProfile::NativeRsq4Full
            }
            Some(crate::inference::KvCache::Rsq4K3v) => BonsaiContextProfile::NativeRsq4K3v,
            Some(crate::inference::KvCache::F16) | None => BonsaiContextProfile::NativeF16,
        }
    }

    #[cfg(test)]
    fn calibrated_context_plan(
        &self,
        available_bytes: u64,
        request_vision: bool,
    ) -> Result<bonsai_cpu_policy::context::BonsaiCalibratedPlan, LaunchError> {
        self.calibrated_context_plan_with_daisyrose(available_bytes, request_vision, 0)
    }

    fn calibrated_context_options(
        &self,
        weight_packing: bonsai_cpu_policy::context::BonsaiWeightPacking,
        request_vision: bool,
    ) -> bonsai_cpu_policy::context::BonsaiCalibratedOptions {
        use bonsai_cpu_policy::context::{BonsaiCalibratedOptions, BonsaiCalibratedReuse};

        let checkpoints = self.prompt_reuse_checkpoints.unwrap_or(1);
        let checkpoint_bytes = self.prompt_reuse_checkpoint_bytes;
        let prompt_reuse = match self.prompt_reuse {
            crate::inference::PromptReuseMode::Disabled => BonsaiCalibratedReuse::Disabled,
            crate::inference::PromptReuseMode::Latest => BonsaiCalibratedReuse::Latest {
                checkpoints,
                checkpoint_bytes,
            },
            crate::inference::PromptReuseMode::PromptEndAndLatest => {
                BonsaiCalibratedReuse::PromptEndAndLatest {
                    checkpoints,
                    checkpoint_bytes,
                }
            }
        };
        BonsaiCalibratedOptions {
            weight_packing,
            request_vision,
            prefill_tokens: self.cpu_prefill_tokens.map(usize::from),
            chunkwise_gdn_wy_f32: self
                .cpu_prefill_gdn
                .is_some_and(crate::inference::CpuPrefillGdn::is_wy_f32),
            speculation_tokens: self.effective_speculation_tokens(),
            prompt_reuse,
        }
    }

    fn resolve_default_bonsai25_variant(
        &self,
        memory: Option<bonsai_cpu_policy::Bonsai25MemorySnapshot>,
    ) -> bonsai_cpu_policy::Bonsai25Variant {
        let cached = cached_bonsai25_variants(&self.data);
        let profile = self.native_context_profile();
        let options = self.calibrated_context_options(
            bonsai_cpu_policy::context::BonsaiWeightPacking::Bonsai25Pq2,
            !self.no_mmproj && self.placement != crate::inference::Placement::Vulkan,
        );
        bonsai_cpu_policy::select_default_bonsai25_variant_with_coexistence(
            memory,
            cached,
            profile,
            options,
            self.v0_1_50_supported,
        )
    }

    fn calibrated_context_plan_with_daisyrose(
        &self,
        available_bytes: u64,
        request_vision: bool,
        daisyrose_reserve_bytes: u64,
    ) -> Result<bonsai_cpu_policy::context::BonsaiCalibratedPlan, LaunchError> {
        use bonsai_cpu_policy::context::{BonsaiContextPlan, BonsaiWeightPacking};
        let weight_packing = match self.weight_representation {
            WeightRepresentation::Source => return Err(LaunchError::Policy),
            WeightRepresentation::NariQ(variant) => BonsaiWeightPacking::from_nariq(variant),
            WeightRepresentation::Bonsai25(variant) => BonsaiWeightPacking::from_bonsai25(variant),
        };
        BonsaiContextPlan::for_calibrated_execution_with_adapter_reserve_and_coexistence(
            available_bytes,
            self.native_context_profile(),
            self.calibrated_context_options(weight_packing, request_vision),
            daisyrose_reserve_bytes,
            self.v0_1_50_supported,
        )
        .map_err(|_| LaunchError::Memory)
    }

    fn resolve_calibrated_adapter_admission(
        &self,
        available_bytes: u64,
        request_vision: bool,
        mandatory_extra_reserve_bytes: u64,
        daisyrose_reserve_bytes: u64,
        daisyrose_sheddable: bool,
    ) -> Result<(bonsai_cpu_policy::context::BonsaiCalibratedPlan, bool), LaunchError> {
        let combined = mandatory_extra_reserve_bytes.saturating_add(daisyrose_reserve_bytes);
        match self.calibrated_context_plan_with_daisyrose(available_bytes, request_vision, combined)
        {
            Ok(plan) => Ok((plan, daisyrose_reserve_bytes > 0)),
            Err(LaunchError::Memory) if daisyrose_sheddable && daisyrose_reserve_bytes > 0 => self
                .calibrated_context_plan_with_daisyrose(
                    available_bytes,
                    request_vision,
                    mandatory_extra_reserve_bytes,
                )
                .map(|plan| (plan, false)),
            Err(error) => Err(error),
        }
    }

    #[cfg(test)]
    fn resolve_calibrated_daisyrose_admission(
        &self,
        available_bytes: u64,
        request_vision: bool,
        daisyrose_reserve_bytes: u64,
        daisyrose_sheddable: bool,
    ) -> Result<(bonsai_cpu_policy::context::BonsaiCalibratedPlan, bool), LaunchError> {
        self.resolve_calibrated_adapter_admission(
            available_bytes,
            request_vision,
            0,
            daisyrose_reserve_bytes,
            daisyrose_sheddable,
        )
    }

    // Call only after the exact released runtime's context and cache-accounting
    // contract is admitted. Cache selection remains immutable through retry.
    #[cfg(test)]
    fn native_context_plan(
        &self,
        available_bytes: u64,
    ) -> Result<bonsai_cpu_policy::context::BonsaiContextPlan, LaunchError> {
        self.native_context_plan_with_daisyrose(available_bytes, 0)
    }

    fn native_context_plan_with_daisyrose(
        &self,
        available_bytes: u64,
        daisyrose_reserve_bytes: u64,
    ) -> Result<bonsai_cpu_policy::context::BonsaiContextPlan, LaunchError> {
        self.calibrated_context_plan_with_daisyrose(available_bytes, false, daisyrose_reserve_bytes)
            .map(|calibrated| calibrated.context_plan)
    }

    fn initial_memory_admission(&self, plan: &LaunchPlan) -> Result<(), LaunchError> {
        if self.memory_context_supported() {
            self.native_context_plan_with_daisyrose(
                available_memory_bytes().map_err(|_| LaunchError::Memory)?,
                0,
            )?;
            Ok(())
        } else {
            admit(plan.required_available_bytes)
        }
    }

    /// Verify the fixed policy and complete artifacts without creating state.
    ///
    /// # Errors
    /// Returns path, policy or artifact failures; low available memory is reported
    /// in the result rather than preventing this read-only verification.
    pub fn check(&self) -> Result<LaunchCheck, LaunchError> {
        self.check_sandbox_support()?;
        self.validate_paths()?;
        let plan = self
            .build_launch_plan(
                self.backend_port,
                &self.evidence_parent.join("not-created.key"),
            )
            .map_err(|_| LaunchError::Policy)?;
        let guards = self.verify_launch_artifacts(&plan)?;
        let extra_lora_reserve: u64 = guards.extra_loras.iter().fold(0_u64, |acc, extra| {
            acc.saturating_add(extra.reserve_bytes())
        });
        let daisyrose_reserve = guards
            .daisyrose
            .as_ref()
            .map_or(0, VerifiedDaisyRose::reserve_bytes);
        let daisyrose_sheddable = guards.daisyrose.as_ref().is_some_and(|d| d.sheddable);
        let available = available_memory_bytes().map_err(|_| LaunchError::Memory)?;
        let memory_admitted = if self.memory_context_supported() {
            self.resolve_calibrated_adapter_admission(
                available,
                false,
                extra_lora_reserve,
                daisyrose_reserve,
                daisyrose_sheddable,
            )
            .is_ok()
        } else {
            available >= plan.required_available_bytes
        };
        Ok(LaunchCheck { memory_admitted })
    }

    fn check_sandbox_support(&self) -> Result<(), LaunchError> {
        if self.uses_broker_pipe_transport() {
            native_sandbox_offline_available()
                .map_err(|error| Self::sandbox_support_error(error.kind()))?;
        } else if self.requires_native_sandbox() {
            native_sandbox_available()
                .map_err(|error| Self::sandbox_support_error(error.kind()))?;
        }
        Ok(())
    }

    fn check_launch_environment(&self) -> Result<(), LaunchError> {
        if self.requires_native_sandbox() && !self.uses_broker_pipe_transport() {
            // Real launch admits the complete V1 loopback policy without a throwaway PSEC.
            validate_sandbox_environment()
                .map_err(|error| Self::sandbox_support_error(error.kind()))?;
        }
        Ok(())
    }

    const fn sandbox_support_error(kind: io::ErrorKind) -> LaunchError {
        if matches!(kind, io::ErrorKind::InvalidInput) {
            LaunchError::SandboxEnvironment
        } else {
            LaunchError::SandboxUnavailable
        }
    }

    fn classify_sandbox_start_error(error: &io::Error) -> LaunchError {
        if bonsai_windows_process::process_start_cleanup_unconfirmed(error) {
            return LaunchError::Sandbox;
        }
        match error.kind() {
            io::ErrorKind::Unsupported => LaunchError::SandboxUnavailable,
            io::ErrorKind::InvalidInput
                if error
                    .to_string()
                    .contains("inherited credential environment variables") =>
            {
                LaunchError::SandboxEnvironment
            }
            _ => LaunchError::Sandbox,
        }
    }

    const fn active_base_sha256(&self) -> Option<&'static str> {
        match self.weight_representation {
            WeightRepresentation::Source => None,
            WeightRepresentation::NariQ(variant) => Some(variant.sha256()),
            WeightRepresentation::Bonsai25(variant) => Some(variant.sha256()),
        }
    }

    fn resolve_daisyrose_selection(&self) -> Result<Option<DaisyRoseSelection>, LaunchError> {
        let Some(base_sha256) = self.active_base_sha256() else {
            return Ok(None);
        };
        let pinned = bonsai_cpu_policy::DaisyRoseLoraArtifact::pinned_for_base_sha256(
            &self.data,
            base_sha256,
        )
        .map_err(|_| LaunchError::Policy)?;
        let selection = self.resolve_daisyrose_selection_with(pinned);
        if let Some(DaisyRoseSelection::Pinned {
            artifact,
            explicitly_passed: false,
        }) = &selection
            && let Some(candidate) = self.automatic_daisyrose(artifact)
        {
            return Ok(Some(DaisyRoseSelection::Generated {
                candidate: Box::new(candidate),
                original: artifact.clone(),
            }));
        }
        Ok(selection)
    }

    fn resolve_daisyrose_selection_with(
        &self,
        pinned: Option<bonsai_cpu_policy::DaisyRoseLoraArtifact>,
    ) -> Option<DaisyRoseSelection> {
        if self.no_daisyrose_lora || !self.uses_native_engine() {
            return None;
        }
        // Only auto-attach a compiled lock when its baseModelSha256 matches the active weights.
        let expected_base_sha256 = self.active_base_sha256()?;
        let pinned = pinned.filter(|artifact| artifact.base_model_sha256 == expected_base_sha256);
        if let Some(explicit) = &self.daisyrose_lora {
            if let Some(mut artifact) = pinned {
                if let Some(alternate) = artifact
                    .alternate_pinned_cache_path(&self.data)
                    .filter(|path| paths_match(explicit, path))
                {
                    artifact.path = alternate;
                }
                if paths_match(explicit, &artifact.path) {
                    return Some(DaisyRoseSelection::Pinned {
                        artifact: Box::new(artifact),
                        explicitly_passed: true,
                    });
                }
            }
            return Some(DaisyRoseSelection::Explicit {
                path: explicit.clone(),
                base_sha256: expected_base_sha256,
            });
        }
        pinned
            .filter(|artifact| artifact.default_enabled)
            .map(|artifact| DaisyRoseSelection::Pinned {
                artifact: Box::new(artifact),
                explicitly_passed: false,
            })
    }

    fn verify_explicit_multi_rank_adapter(
        path: &std::path::Path,
        default_scale_tenths: u8,
        sheddable: bool,
    ) -> Result<VerifiedDaisyRose, LaunchError> {
        validate_external_path(path).map_err(|_| LaunchError::Path)?;
        if !path.is_file() {
            return Err(LaunchError::Adapter);
        }
        let guard = bonsai_artifacts::verify_explicit_chat_lora_gguf(path)
            .map_err(|_| LaunchError::Adapter)?;
        Ok(VerifiedDaisyRose {
            guard,
            default_scale_tenths,
            sheddable,
        })
    }

    fn verify_compacted_ffn_json_file(
        path: &std::path::Path,
        limit: u64,
    ) -> Result<(PathBuf, bonsai_artifacts::VerifiedFile), LaunchError> {
        use std::io::Read as _;
        validate_external_path(path).map_err(|_| LaunchError::Path)?;
        let metadata = std::fs::symlink_metadata(path).map_err(|_| LaunchError::Adapter)?;
        if metadata.file_type().is_symlink()
            || !metadata.is_file()
            || bonsai_artifacts::is_redirect(&metadata)
            || metadata.len() == 0
            || metadata.len() > limit
        {
            return Err(LaunchError::Adapter);
        }
        let mut bytes = Vec::with_capacity(
            usize::try_from(metadata.len() + 1).map_err(|_| LaunchError::Adapter)?,
        );
        std::fs::File::open(path)
            .map_err(|_| LaunchError::Adapter)?
            .take(metadata.len() + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| LaunchError::Adapter)?;
        let actual_len = u64::try_from(bytes.len()).map_err(|_| LaunchError::Adapter)?;
        if actual_len != metadata.len() {
            return Err(LaunchError::Adapter);
        }
        if limit == bonsai_artifacts::MAX_FFN_RECOVERY_SET_BYTES {
            let set = bonsai_artifacts::ffn_recovery::classify(&bytes)
                .map_err(|_| LaunchError::Adapter)?;
            if set.is_some()
                && !bonsai_cpu_policy::chat_startup::pinned_prism_version_supports_v0_1_55()
            {
                return Err(LaunchError::NativeRuntime);
            }
        } else {
            serde_json::from_slice::<&serde_json::value::RawValue>(&bytes)
                .map_err(|_| LaunchError::Adapter)?;
        }
        let digest = bonsai_windows_credentials::Sha256::digest_bytes(&bytes)
            .map_err(|_| LaunchError::Adapter)?;
        let mut sha256 = String::with_capacity(64);
        for byte in digest {
            use std::fmt::Write as _;
            let _ = write!(sha256, "{byte:02x}");
        }
        let guard = bonsai_artifacts::VerifiedFile::verify(path, actual_len, &sha256)
            .map_err(|_| LaunchError::Adapter)?;
        Ok((path.to_path_buf(), guard))
    }

    fn verify_daisyrose_selection(
        selection: &DaisyRoseSelection,
    ) -> Result<Option<VerifiedDaisyRose>, LaunchError> {
        match selection {
            DaisyRoseSelection::Generated {
                candidate,
                original,
            } => match Self::verify_pinned_daisyrose(candidate, false) {
                Ok(adapter) => Ok(Some(adapter)),
                Err(LaunchError::Adapter | LaunchError::Path) => {
                    Self::verify_daisyrose_selection(&DaisyRoseSelection::Pinned {
                        artifact: original.clone(),
                        explicitly_passed: false,
                    })
                }
                Err(error) => Err(error),
            },
            DaisyRoseSelection::Explicit { path, base_sha256 } => {
                let mut verified = Self::verify_explicit_multi_rank_adapter(path, 0, false)?;
                let lock = bonsai_cpu_policy::DaisyRoseLoraLock::compiled()
                    .map_err(|_| LaunchError::Policy)?;
                verified.default_scale_tenths = if verified.guard.sha256() == lock.sha256 {
                    lock.verified_copy_scale_tenths(base_sha256, verified.guard.sha256())
                } else {
                    10
                };
                Ok(Some(verified))
            }
            DaisyRoseSelection::Pinned {
                artifact,
                explicitly_passed,
            } => match Self::verify_pinned_daisyrose(artifact, *explicitly_passed) {
                Err(LaunchError::Adapter | LaunchError::Path)
                    if !explicitly_passed && !artifact.has_remote_source() =>
                {
                    Ok(None)
                }
                result => result.map(Some),
            },
        }
    }

    fn verify_pinned_daisyrose(
        artifact: &bonsai_cpu_policy::DaisyRoseLoraArtifact,
        explicitly_passed: bool,
    ) -> Result<VerifiedDaisyRose, LaunchError> {
        validate_external_path(&artifact.path).map_err(|_| LaunchError::Path)?;
        let metadata =
            std::fs::symlink_metadata(&artifact.path).map_err(|_| LaunchError::Adapter)?;
        if metadata.file_type().is_symlink() || !metadata.is_file() {
            return Err(LaunchError::Adapter);
        }
        if artifact.envelope != "npu-friendly" {
            return Err(LaunchError::Policy);
        }
        let guard = bonsai_artifacts::verify_multi_rank_lora_gguf(
            &artifact.path,
            artifact.max_rank,
            artifact.bytes,
            bonsai_artifacts::MultiRankEnvelope::NpuFriendly,
        )
        .map_err(|_| LaunchError::Adapter)?;
        if guard.bytes() != artifact.bytes
            || guard.sha256() != artifact.sha256
            || guard.max_rank() != artifact.max_rank
            || guard.target_count() != artifact.target_count
            || guard.uniform_factor_dtype() != Some(artifact.dtype.as_str())
        {
            return Err(LaunchError::Adapter);
        }
        Ok(VerifiedDaisyRose {
            guard,
            default_scale_tenths: artifact.effective_default_scale_tenths(),
            sheddable: !explicitly_passed,
        })
    }

    fn resolve_residual_projection_selection(
        &self,
    ) -> Result<Option<ResidualProjectionSelection>, LaunchError> {
        let pinned = bonsai_cpu_policy::pinned_residual_projection_artifact(&self.data)
            .map_err(|_| LaunchError::Policy)?;
        Ok(self.resolve_residual_projection_selection_with(
            Some(pinned),
            crate::inference::supports_residual_projection_cli(),
        ))
    }

    fn resolve_residual_projection_selection_with(
        &self,
        pinned: Option<bonsai_cpu_policy::ResidualProjectionArtifact>,
        cli_supported: bool,
    ) -> Option<ResidualProjectionSelection> {
        if !cli_supported || self.no_residual_direction || !self.uses_native_engine() {
            return None;
        }
        let is_nariq = self.nariq_variant().is_some();
        let default_enabled_for = |artifact: &bonsai_cpu_policy::ResidualProjectionArtifact| {
            if is_nariq {
                artifact.default_enabled_for_nariq()
            } else {
                artifact.default_enabled
            }
        };
        if let Some(explicit) = &self.residual_direction {
            return Some(match pinned {
                Some(artifact) if paths_match(explicit, &artifact.path) => {
                    let default_enabled = default_enabled_for(&artifact);
                    ResidualProjectionSelection::Pinned {
                        artifact: Box::new(artifact),
                        default_enabled,
                        explicitly_passed: true,
                    }
                }
                other => ResidualProjectionSelection::Explicit {
                    path: explicit.clone(),
                    default_enabled: false,
                    default_scale_tenths: other
                        .as_ref()
                        .map_or(10, |artifact| artifact.default_scale_tenths),
                    default_norm_preserving: other
                        .as_ref()
                        .is_none_or(|artifact| artifact.default_norm_preserving),
                },
            });
        }
        pinned.map(|artifact| {
            let default_enabled = default_enabled_for(&artifact);
            ResidualProjectionSelection::Pinned {
                artifact: Box::new(artifact),
                default_enabled,
                explicitly_passed: false,
            }
        })
    }

    #[cfg(test)]
    fn verify_residual_projection_selection(
        selection: &ResidualProjectionSelection,
    ) -> Result<Option<VerifiedResidualProjection>, LaunchError> {
        Self::verify_residual_projection_selection_with(
            selection,
            crate::inference::Placement::Auto,
            crate::inference::supports_residual_steering_v2(),
        )
    }

    #[cfg(test)]
    fn verify_residual_projection_selection_with(
        selection: &ResidualProjectionSelection,
        placement: crate::inference::Placement,
        supports_v2: bool,
    ) -> Result<Option<VerifiedResidualProjection>, LaunchError> {
        Self::verify_residual_projection_selection_with_flags(
            selection,
            placement,
            supports_v2,
            false,
        )
    }

    fn verify_residual_projection_selection_with_flags(
        selection: &ResidualProjectionSelection,
        placement: crate::inference::Placement,
        supports_v2: bool,
        allow_vulkan_v2: bool,
    ) -> Result<Option<VerifiedResidualProjection>, LaunchError> {
        fn sha256_hex_bytes(bytes: &[u8]) -> Result<String, LaunchError> {
            let digest = bonsai_windows_credentials::Sha256::digest_bytes(bytes)
                .map_err(|_| LaunchError::Adapter)?;
            let mut sha256 = String::with_capacity(64);
            for byte in digest {
                use std::fmt::Write as _;
                let _ = write!(sha256, "{byte:02x}");
            }
            Ok(sha256)
        }

        fn read_bounded_residual_bytes(path: &std::path::Path) -> Result<Vec<u8>, LaunchError> {
            use std::io::Read as _;
            let max_bytes = bonsai_cpu_policy::residual_projection::MAX_SB2STR02_BYTES;
            let metadata = std::fs::symlink_metadata(path).map_err(|_| LaunchError::Adapter)?;
            if metadata.file_type().is_symlink()
                || bonsai_artifacts::is_redirect(&metadata)
                || !metadata.is_file()
                || metadata.len() > max_bytes
            {
                return Err(LaunchError::Adapter);
            }
            let file = std::fs::File::open(path).map_err(|_| LaunchError::Adapter)?;
            let mut bytes = Vec::new();
            let mut limited = file.take(max_bytes.saturating_add(1));
            limited
                .read_to_end(&mut bytes)
                .map_err(|_| LaunchError::Adapter)?;
            if u64::try_from(bytes.len())
                .ok()
                .is_none_or(|len| len > max_bytes)
            {
                return Err(LaunchError::Adapter);
            }
            Ok(bytes)
        }

        fn verify_raw_direction_bytes(bytes: &[u8]) -> Result<String, LaunchError> {
            if u64::try_from(bytes.len()).ok() != Some(bonsai_cpu_policy::RESIDUAL_DIRECTION_BYTES)
            {
                return Err(LaunchError::Adapter);
            }
            let (chunks, remainder) = bytes.as_chunks::<4>();
            if !remainder.is_empty() || chunks.len() != 5_120 {
                return Err(LaunchError::Adapter);
            }
            let mut norm_sq = 0.0_f64;
            for &word in chunks {
                let value = f32::from_le_bytes(word);
                if !value.is_finite() {
                    return Err(LaunchError::Adapter);
                }
                let val_f64 = f64::from(value);
                norm_sq += val_f64 * val_f64;
            }
            if !norm_sq.is_finite() || (norm_sq.sqrt() - 1.0).abs() > 1e-3 {
                return Err(LaunchError::Adapter);
            }
            sha256_hex_bytes(bytes)
        }

        match selection {
            ResidualProjectionSelection::Explicit {
                path,
                default_enabled,
                default_scale_tenths,
                default_norm_preserving,
            } => {
                validate_external_path(path).map_err(|_| LaunchError::Path)?;
                let bytes = read_bounded_residual_bytes(path)?;
                let kind =
                    bonsai_cpu_policy::residual_projection::detect_residual_artifact_kind(&bytes)
                        .map_err(|_| LaunchError::Adapter)?;
                match kind {
                    bonsai_cpu_policy::residual_projection::ResidualArtifactKind::V1SingleVector => {
                        let sha256 = verify_raw_direction_bytes(&bytes)?;
                        let guard = bonsai_artifacts::VerifiedFile::verify(
                            path,
                            bonsai_cpu_policy::RESIDUAL_DIRECTION_BYTES,
                            &sha256,
                        )
                        .map_err(|_| LaunchError::Adapter)?;
                        Ok(Some(VerifiedResidualProjection {
                            guard,
                            bytes: bonsai_cpu_policy::RESIDUAL_DIRECTION_BYTES,
                            sha256,
                            is_v2: false,
                            default_enabled: *default_enabled,
                            default_scale_tenths: *default_scale_tenths,
                            default_norm_preserving: *default_norm_preserving,
                        }))
                    }
                    bonsai_cpu_policy::residual_projection::ResidualArtifactKind::V2Bundle => {
                        if !supports_v2 {
                            return Err(LaunchError::NativeRuntime);
                        }
                        if !allow_vulkan_v2 && placement == crate::inference::Placement::Vulkan {
                            return Err(LaunchError::Adapter);
                        }
                        let summary =
                            bonsai_cpu_policy::residual_projection::validate_sb2str02_bytes(&bytes)
                                .map_err(|_| LaunchError::Adapter)?;
                        let sha256 = sha256_hex_bytes(&bytes)?;
                        let actual_len = summary.total_bytes;
                        let guard = bonsai_artifacts::VerifiedFile::verify(
                            path,
                            actual_len,
                            &sha256,
                        )
                        .map_err(|_| LaunchError::Adapter)?;
                        Ok(Some(VerifiedResidualProjection {
                            guard,
                            bytes: actual_len,
                            sha256,
                            is_v2: true,
                            default_enabled: true,
                            default_scale_tenths: *default_scale_tenths,
                            default_norm_preserving: summary.default_norm_preserving,
                        }))
                    }
                }
            }
            ResidualProjectionSelection::Pinned {
                artifact,
                default_enabled,
                explicitly_passed,
            } => {
                if *explicitly_passed {
                    validate_external_path(&artifact.path)
                } else {
                    bonsai_windows_credentials::validate_external_path_creatable(&artifact.path)
                }
                .map_err(|_| LaunchError::Path)?;
                match std::fs::symlink_metadata(&artifact.path) {
                    Err(error) if error.kind() == io::ErrorKind::NotFound && !explicitly_passed => {
                        return Ok(None);
                    }
                    Err(_) => return Err(LaunchError::Adapter),
                    Ok(metadata) if metadata.file_type().is_symlink() || !metadata.is_file() => {
                        return Err(LaunchError::Adapter);
                    }
                    Ok(_) => {}
                }
                let guard = bonsai_artifacts::VerifiedFile::verify(
                    &artifact.path,
                    artifact.bytes,
                    &artifact.sha256,
                )
                .map_err(|_| LaunchError::Adapter)?;
                Ok(Some(VerifiedResidualProjection {
                    guard,
                    bytes: artifact.bytes,
                    sha256: artifact.sha256.clone(),
                    is_v2: false,
                    default_enabled: *default_enabled,
                    default_scale_tenths: artifact.default_scale_tenths,
                    default_norm_preserving: artifact.default_norm_preserving,
                }))
            }
        }
    }

    fn mmproj_guard(
        &self,
        workers: usize,
    ) -> Result<
        Option<(
            bonsai_cpu_policy::MmprojArtifact,
            bonsai_artifacts::VerifiedFile,
        )>,
        LaunchError,
    > {
        if !self.runtime_supports_vision() {
            return Ok(None);
        }
        let artifact =
            bonsai_cpu_policy::vision_projector_artifact(&self.data, self.vision_projector)
                .map_err(|_| LaunchError::Policy)?;
        bonsai_artifacts::validate_external_path(&artifact.path).map_err(|_| LaunchError::Path)?;
        match std::fs::symlink_metadata(&artifact.path) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(_) => return Err(LaunchError::Artifacts),
            Ok(metadata) if metadata.file_type().is_symlink() || !metadata.is_file() => {
                return Err(LaunchError::Artifacts);
            }
            Ok(_) => {}
        }
        let guard = crate::artifacts::verify_file_with_optional_chunks(
            &artifact.path,
            artifact.bytes,
            &artifact.sha256,
            artifact.chunk_bytes,
            artifact.chunk_sha256s.as_deref(),
            workers,
            &AtomicBool::new(false),
        )
        .map_err(|_| LaunchError::Artifacts)?;
        Ok(Some((artifact, guard)))
    }

    fn verify_artifacts(
        &self,
        plan: &LaunchPlan,
        workers: usize,
        cancel_model: &AtomicBool,
    ) -> Result<VerifiedArtifacts, LaunchError> {
        if self.uses_native_engine() {
            let mut model_trace = crate::trace::TraceScope::new("model-verification");
            let verified = if let Some(variant) = self.nariq_variant() {
                VerifiedArtifacts::verify_nariq_model(&self.data, variant, workers, cancel_model)
            } else if let Some(variant) = self.bonsai25_variant() {
                VerifiedArtifacts::verify_bonsai25_model(&self.data, variant, workers, cancel_model)
            } else {
                Err(ArtifactError::Configuration)
            };
            model_trace.finish(verified.is_ok());
            let artifacts = verified.map_err(|error| match error {
                ArtifactError::Cancelled => LaunchError::Cancelled,
                _ => LaunchError::Artifacts,
            })?;
            if artifacts.model() != plan.model_path {
                return Err(LaunchError::Artifacts);
            }
            return Ok(artifacts);
        }
        let reference = plan.reference_backend.as_ref().ok_or(LaunchError::Policy)?;
        let artifacts =
            VerifiedArtifacts::verify(&self.data).map_err(|_| LaunchError::Artifacts)?;
        if artifacts.executable() != reference.executable
            || artifacts.model() != plan.model_path
            || artifacts.runtime_directory() != reference.runtime_directory
            || artifacts.archive_path() != reference.archive_path
        {
            return Err(LaunchError::Artifacts);
        }
        Ok(artifacts)
    }

    fn join_guard_handle<T>(
        handle: Option<
            Result<std::thread::ScopedJoinHandle<'_, Result<Option<T>, LaunchError>>, LaunchError>,
        >,
        panic_error: LaunchError,
    ) -> Result<Option<T>, LaunchError> {
        match handle {
            None => Ok(None),
            Some(Err(err)) => Err(err),
            Some(Ok(h)) => h.join().map_err(|_| panic_error)?,
        }
    }

    fn verify_launch_artifacts(
        &self,
        plan: &LaunchPlan,
    ) -> Result<VerifiedLaunchGuards, LaunchError> {
        let verify_vision = self.runtime_supports_vision();
        let daisyrose_selection = self.resolve_daisyrose_selection()?;
        let residual_selection = self.resolve_residual_projection_selection()?;
        let total_workers = crate::artifacts::default_chunk_workers();
        let exe_workers = usize::from(self.uses_native_engine());
        let lora_workers = if daisyrose_selection.is_some() { 2 } else { 0 };
        let remaining = total_workers
            .saturating_sub(exe_workers + lora_workers)
            .max(1);
        let mmproj_workers = if verify_vision {
            (remaining / 4).max(1)
        } else {
            0
        };
        let model_workers = remaining.saturating_sub(mmproj_workers).max(1);
        let residual_projection = residual_selection
            .as_ref()
            .map(|selection| {
                Self::verify_residual_projection_selection_with_flags(
                    selection,
                    self.placement,
                    crate::inference::supports_residual_steering_v2(),
                    self.v0_1_50_supported,
                )
            })
            .transpose()?
            .flatten();
        let mut extra_loras = Vec::with_capacity(self.extra_loras.len());
        for path in &self.extra_loras {
            extra_loras.push(Self::verify_explicit_multi_rank_adapter(path, 0, false)?);
        }
        let compacted_ffn_plan = self
            .compacted_ffn_plan
            .as_deref()
            .map(|path| {
                Self::verify_compacted_ffn_json_file(
                    path,
                    bonsai_artifacts::MAX_COMPACTED_FFN_PLAN_BYTES,
                )
            })
            .transpose()?;
        let ffn_compensation = self
            .ffn_compensation
            .as_deref()
            .map(|path| {
                Self::verify_compacted_ffn_json_file(
                    path,
                    bonsai_artifacts::MAX_FFN_RECOVERY_SET_BYTES,
                )
            })
            .transpose()?;
        let cancel_model = AtomicBool::new(false);
        let signal_peer_failure = |_: &LaunchError| cancel_model.store(true, Ordering::Release);
        std::thread::scope(|scope| {
            let native_handle = self.uses_native_engine().then(|| {
                std::thread::Builder::new()
                    .spawn_scoped(scope, || {
                        self.native_executable_guard()
                            .inspect_err(signal_peer_failure)
                    })
                    .map_err(|_| LaunchError::NativeRuntime)
                    .inspect_err(signal_peer_failure)
            });
            let daisyrose_handle = daisyrose_selection.as_ref().map(|selection| {
                std::thread::Builder::new()
                    .spawn_scoped(scope, || {
                        Self::verify_daisyrose_selection(selection).inspect_err(signal_peer_failure)
                    })
                    .map_err(|_| LaunchError::Adapter)
                    .inspect_err(signal_peer_failure)
            });
            let mmproj_handle = verify_vision.then(|| {
                std::thread::Builder::new()
                    .spawn_scoped(scope, || {
                        self.mmproj_guard(mmproj_workers)
                            .inspect_err(signal_peer_failure)
                    })
                    .map_err(|_| LaunchError::Artifacts)
                    .inspect_err(signal_peer_failure)
            });

            let artifacts_result = self.verify_artifacts(plan, model_workers, &cancel_model);
            let native_executable =
                Self::join_guard_handle(native_handle, LaunchError::NativeRuntime);
            let daisyrose = Self::join_guard_handle(daisyrose_handle, LaunchError::Adapter);
            let mmproj = Self::join_guard_handle(mmproj_handle, LaunchError::Artifacts);
            let native_executable = native_executable?;
            // A cancelled model verifier has no independent verdict. Return the
            // peer failure that stopped it instead of reporting a console Stop.
            if matches!(artifacts_result, Err(LaunchError::Cancelled)) {
                return Err(daisyrose
                    .err()
                    .or_else(|| mmproj.err())
                    .unwrap_or(LaunchError::Artifacts));
            }
            let guards = VerifiedLaunchGuards {
                native_executable,
                artifacts: artifacts_result?,
                daisyrose: daisyrose?,
                extra_loras,
                compacted_ffn_plan,
                ffn_compensation,
                residual_projection,
                mmproj: mmproj?,
            };
            if let Some(stack) = &self.installed_edits {
                guards.confirm_installed_edits(stack)?;
            }
            Ok(guards)
        })
    }

    fn validate_paths(&self) -> Result<(), LaunchError> {
        for path in [&self.data, &self.evidence_parent] {
            validate_external_path(path).map_err(|_| LaunchError::Path)?;
            if !path.is_dir() {
                return Err(LaunchError::Path);
            }
        }
        if let Some(path) = &self.daisyrose_lora {
            validate_external_path(path).map_err(|_| LaunchError::Path)?;
            if !path.is_file() {
                return Err(LaunchError::Adapter);
            }
        }
        for path in &self.extra_loras {
            validate_external_path(path).map_err(|_| LaunchError::Path)?;
            if !path.is_file() {
                return Err(LaunchError::Adapter);
            }
        }
        for path in [&self.compacted_ffn_plan, &self.ffn_compensation]
            .into_iter()
            .flatten()
        {
            validate_external_path(path).map_err(|_| LaunchError::Path)?;
            if !path.is_file() {
                return Err(LaunchError::Adapter);
            }
        }
        if let Some(path) = &self.residual_direction {
            validate_external_path(path).map_err(|_| LaunchError::Path)?;
            if !path.is_file() {
                return Err(LaunchError::Adapter);
            }
        }
        if let Some(path) = &self.hexagon_arena_cache {
            validate_hexagon_arena_cache_dir(path)?;
        }
        Ok(())
    }

    fn native_executable_guard(
        &self,
    ) -> Result<Option<(PathBuf, bonsai_artifacts::VerifiedFile)>, LaunchError> {
        if self.uses_native_engine() {
            crate::inference::verify(&self.data, self.native_row_workers)
                .map(Some)
                .map_err(|_| LaunchError::NativeRuntime)
        } else {
            Ok(None)
        }
    }

    fn native_arguments(
        &self,
        plan: &LaunchPlan,
        key_path: Option<&std::path::Path>,
    ) -> Vec<OsString> {
        fn push_arg(args: &mut Vec<OsString>, flag: &str, value: impl Into<OsString>) {
            args.push(OsString::from(flag));
            args.push(value.into());
        }
        fn push_num(args: &mut Vec<OsString>, flag: &str, value: impl std::fmt::Display) {
            push_arg(args, flag, value.to_string());
        }
        let mut arguments = Vec::new();
        arguments.push(OsString::from("--native-engine-child"));
        push_arg(&mut arguments, "--model", plan.model_path.as_os_str());
        if let Some(key_path) = key_path {
            push_num(&mut arguments, "--port", self.backend_port);
            push_arg(&mut arguments, "--key-file", key_path.as_os_str());
        } else {
            let verified_sections = 1_usize
                + usize::from(plan.daisyrose_lora.is_some())
                + plan.extra_loras.len()
                + usize::from(plan.mmproj.is_some());
            arguments.push(OsString::from("--broker-pipe"));
            push_num(&mut arguments, "--verified-sections", verified_sections);
        }
        push_arg(&mut arguments, "--seed", "42");
        push_num(&mut arguments, "--context-tokens", plan.context_tokens);
        push_num(
            &mut arguments,
            "--memory-limit-bytes",
            plan.native_child_memory_limit_bytes(),
        );
        push_arg(&mut arguments, "--admission-policy", "calibrated-cow");
        // A child with an explicit CPU family uses its family default unless
        // the broker supplies a row worker count, including a serial override.
        if self.native_row_workers > 1 || self.cpu_family.is_some() {
            push_num(&mut arguments, "--row-workers", self.native_row_workers);
        }
        if let Some(workers) = self.prefill_row_workers {
            push_num(&mut arguments, "--prefill-row-workers", workers);
        }
        if let Some(family) = self.cpu_family {
            push_arg(&mut arguments, "--cpu-family", family.as_str());
        }
        if self.prompt_reuse.enabled() {
            push_arg(&mut arguments, "--prompt-reuse", self.prompt_reuse.as_str());
        }
        if let Some(checkpoints) = self.prompt_reuse_checkpoints {
            push_num(&mut arguments, "--prompt-reuse-checkpoints", checkpoints);
        }
        if let Some(bytes) = self.prompt_reuse_checkpoint_bytes {
            push_num(&mut arguments, "--prompt-reuse-checkpoint-bytes", bytes);
        }
        if let Some(policy) = self.kv_cache {
            push_arg(&mut arguments, "--kv-cache", policy.as_str());
        }
        if let Some((tokens, scratch_bytes)) = plan.cpu_prefill {
            push_num(&mut arguments, "--cpu-prefill-tokens", tokens);
            push_num(&mut arguments, "--cpu-prefill-scratch-bytes", scratch_bytes);
            if let Some(gdn) = self.cpu_prefill_gdn {
                push_arg(&mut arguments, "--cpu-prefill-gdn", gdn.as_str());
            }
        }
        if let Some((draft_max, verification_scratch, checkpoint_bytes)) = plan.cpu_speculation {
            let spec_mode = match self.spec_type {
                Some(crate::inference::SpeculativeMode::Mtp) => "mtp",
                _ => "suffix",
            };
            push_arg(&mut arguments, "--spec-type", spec_mode);
            push_num(&mut arguments, "--draft-max", draft_max);
            push_num(
                &mut arguments,
                "--cpu-verification-scratch-bytes",
                verification_scratch,
            );
            push_num(
                &mut arguments,
                "--cpu-speculative-checkpoint-bytes",
                checkpoint_bytes,
            );
        } else if let Some(spec_type) = self.spec_type {
            push_arg(&mut arguments, "--spec-type", spec_type.as_str());
        }
        if self.placement != crate::inference::Placement::Auto {
            push_arg(&mut arguments, "--placement", self.placement.as_str());
        }
        if let Some(trial) = self.accelerator_trial {
            arguments.push(trial.flag().into());
        }
        if self.accelerator_trial_options.hexagon_full_residency {
            arguments.push("--hexagon-full-residency".into());
        }
        if self.accelerator_trial_options.hexagon_prefill_n_gt_1 {
            arguments.push("--hexagon-prefill-n-gt-1".into());
        }
        if self.accelerator_trial_options.vulkan_coopmat_prefill {
            arguments.push("--vulkan-coopmat-prefill".into());
        }
        if self.accelerator_trial_options.vulkan_chunkwise_gdn {
            arguments.push("--vulkan-chunkwise-gdn".into());
        }
        if let Some(cache_dir) = &self.hexagon_arena_cache {
            push_arg(
                &mut arguments,
                "--hexagon-arena-cache",
                cache_dir.as_os_str(),
            );
        }
        if let Some(poll_ms) = self.hexagon_poll_ms {
            push_num(&mut arguments, "--hexagon-poll-ms", poll_ms);
        }
        if let Some(variant) = self.nariq_variant() {
            push_arg(&mut arguments, "--nariq", variant.as_str());
        } else if let Some(variant) = self.bonsai25_variant() {
            push_arg(&mut arguments, "--bonsai-2-5", variant.as_str());
        }
        if let Some(daisyrose) = &plan.daisyrose_lora {
            push_arg(
                &mut arguments,
                "--daisyrose-lora",
                daisyrose.path.as_os_str(),
            );
            push_num(&mut arguments, "--daisyrose-lora-bytes", daisyrose.bytes);
            push_arg(
                &mut arguments,
                "--daisyrose-lora-sha256",
                daisyrose.sha256.as_str(),
            );
        }
        for extra in &plan.extra_loras {
            push_arg(&mut arguments, "--extra-lora", extra.path.as_os_str());
            push_num(&mut arguments, "--extra-lora-bytes", extra.bytes);
            push_arg(&mut arguments, "--extra-lora-sha256", extra.sha256.as_str());
        }
        if let Some(ffn_plan) = &plan.compacted_ffn_plan {
            push_arg(&mut arguments, "--compacted-ffn-plan", ffn_plan.as_os_str());
        }
        if let Some(ffn_comp) = &plan.ffn_compensation {
            push_arg(&mut arguments, "--ffn-compensation", ffn_comp.as_os_str());
        }
        if let Some(residual) = &plan.residual_projection {
            push_arg(
                &mut arguments,
                "--residual-direction",
                residual.path.as_os_str(),
            );
            push_num(&mut arguments, "--residual-direction-bytes", residual.bytes);
            push_arg(
                &mut arguments,
                "--residual-direction-sha256",
                residual.sha256.as_str(),
            );
        }
        if let Some(mmproj) = &plan.mmproj {
            push_arg(&mut arguments, "--mmproj", mmproj.path.as_os_str());
            push_num(
                &mut arguments,
                "--image-max-tokens",
                bonsai_cpu_policy::DEFAULT_IMAGE_MAX_TOKENS,
            );
        }
        arguments
    }

    fn specification(
        &self,
        plan: LaunchPlan,
        credentials: &PrivateCredentials,
        native_executable: Option<&std::path::Path>,
        broker_pipe: bool,
    ) -> Result<ProcessSpec, LaunchError> {
        if self.requires_native_sandbox() && self.hexagon_arena_cache.is_some() {
            return Err(LaunchError::Sandbox);
        }
        // The worker may write only this child, never the sibling keys or logs.
        // Its parent already has the credential owner's protected inheritable ACL.
        let working_directory = credentials.directory().join("worker");
        std::fs::create_dir(&working_directory).map_err(|_| LaunchError::Path)?;
        validate_external_path(&working_directory).map_err(|_| LaunchError::Path)?;
        let (executable, arguments) = if let Some(executable) = native_executable {
            let key_path = (!broker_pipe).then(|| credentials.backend_path());
            let arguments = self.native_arguments(&plan, key_path);
            (executable.to_path_buf(), arguments)
        } else {
            let reference = plan.reference_backend.ok_or(LaunchError::Policy)?;
            (reference.executable, reference.arguments)
        };
        Ok(ProcessSpec {
            executable,
            arguments,
            working_directory,
            stdout: credentials.directory().join("backend.stdout"),
            stderr: credentials.directory().join("backend.stderr"),
            memory_limit_bytes: plan.memory_limit_bytes,
            active_process_limit: 1,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Collects every verified read-only path required by the sandboxed worker."
    )]
    fn sandbox_readonly_paths(
        &self,
        executable: &std::path::Path,
        artifacts: &VerifiedArtifacts,
        daisyrose: Option<&bonsai_artifacts::VerifiedMultiRankAdapter>,
        extra_loras: &[&bonsai_artifacts::VerifiedMultiRankAdapter],
        compacted_ffn_plan: Option<&std::path::Path>,
        ffn_compensation: Option<&std::path::Path>,
        residual_projection: Option<&bonsai_artifacts::VerifiedFile>,
        mmproj: Option<&bonsai_artifacts::VerifiedFile>,
        credentials: &PrivateCredentials,
        broker_pipe: bool,
    ) -> Vec<PathBuf> {
        let mut readonly_paths = artifacts.runtime_files();
        readonly_paths.extend([executable.to_path_buf(), artifacts.model().to_owned()]);
        if self.uses_native_engine()
            && matches!(
                self.placement,
                crate::inference::Placement::Auto | crate::inference::Placement::Composite
            )
        {
            readonly_paths.extend(hexagon_runtime_readonly_paths(&self.data));
        }
        if !broker_pipe && credentials.has_backend_file() {
            readonly_paths.push(credentials.backend_path().to_owned());
        }
        readonly_paths.extend(daisyrose.map(|file| file.path().to_owned()));
        readonly_paths.extend(extra_loras.iter().map(|file| file.path().to_owned()));
        readonly_paths.extend(compacted_ffn_plan.map(std::path::Path::to_path_buf));
        readonly_paths.extend(ffn_compensation.map(std::path::Path::to_path_buf));
        readonly_paths.extend(residual_projection.map(|file| file.path().to_owned()));
        readonly_paths.extend(mmproj.map(|file| file.path().to_owned()));
        readonly_paths.sort();
        readonly_paths.dedup();
        readonly_paths
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Starts the owned worker with every verified artifact handle and pipe section."
    )]
    fn start_process(
        &self,
        specification: &ProcessSpec,
        artifacts: &VerifiedArtifacts,
        daisyrose: Option<&bonsai_artifacts::VerifiedMultiRankAdapter>,
        extra_loras: &[&bonsai_artifacts::VerifiedMultiRankAdapter],
        compacted_ffn_plan: Option<&std::path::Path>,
        ffn_compensation: Option<&std::path::Path>,
        residual_projection: Option<&bonsai_artifacts::VerifiedFile>,
        mmproj: Option<(&bonsai_artifacts::VerifiedFile, &str)>,
        credentials: &PrivateCredentials,
        broker_pipe: bool,
    ) -> Result<
        (
            OwnedProcess,
            Option<(
                std::fs::File,
                std::fs::File,
                Vec<crate::pipe_transport::VerifiedSectionAttestation>,
            )>,
        ),
        LaunchError,
    > {
        if !self.requires_native_sandbox() {
            return OwnedProcess::start(specification)
                .map(|process| (process, None))
                .map_err(|_| LaunchError::Process);
        }
        if self.hexagon_arena_cache.is_some() {
            return Err(LaunchError::Sandbox);
        }
        let readonly_paths = self.sandbox_readonly_paths(
            &specification.executable,
            artifacts,
            daisyrose,
            extra_loras,
            compacted_ffn_plan,
            ffn_compensation,
            residual_projection,
            mmproj.map(|(file, _)| file),
            credentials,
            broker_pipe,
        );
        let policy = SandboxPolicy {
            readonly_paths,
            writable_directory: specification.working_directory.clone(),
        };
        let map_sandbox_error = |error: &io::Error| {
            // The native boundary emits fixed validation reasons or Windows API
            // errors, never arguments, file contents or credential values. Keep
            // that technical cause in the broker's retained stderr while the UI
            // continues to receive only the value-free launch classification.
            let _result = write_sandbox_failure(&mut io::stderr().lock(), error);
            Self::classify_sandbox_start_error(error)
        };
        if broker_pipe {
            let mut section_files: Vec<&std::fs::File> = Vec::with_capacity(3 + extra_loras.len());
            let mut section_digests: Vec<[u8; 32]> = Vec::with_capacity(3 + extra_loras.len());
            let model_hash = if let Some(variant) = self.nariq_variant() {
                variant.sha256()
            } else if let Some(variant) = self.bonsai25_variant() {
                variant.sha256()
            } else {
                return Err(LaunchError::Policy);
            };
            section_files.push(artifacts.model_file().ok_or(LaunchError::Artifacts)?);
            section_digests.push(decode_sha256_hex(model_hash)?);
            if let Some(daisyrose_file) = daisyrose {
                section_files.push(daisyrose_file.file().ok_or(LaunchError::Adapter)?);
                section_digests.push(decode_sha256_hex(daisyrose_file.sha256())?);
            }
            for extra_file in extra_loras {
                section_files.push(extra_file.file().ok_or(LaunchError::Adapter)?);
                section_digests.push(decode_sha256_hex(extra_file.sha256())?);
            }
            if let Some((mmproj_file, mmproj_sha256)) = mmproj {
                section_files.push(mmproj_file.file().ok_or(LaunchError::Artifacts)?);
                section_digests.push(decode_sha256_hex(mmproj_sha256)?);
            }
            let (process, child_in, child_out, grants) =
                OwnedProcess::start_sandboxed_broker_pipe_with_sections(
                    specification,
                    &policy,
                    &section_files,
                )
                .map_err(|error| map_sandbox_error(&error))?;
            let Ok(attestations) = validate_section_grants(grants, section_digests) else {
                process.stop(STOP_TIMEOUT).map_err(|_| LaunchError::Stop)?;
                return Err(LaunchError::Process);
            };
            Ok((process, Some((child_in, child_out, attestations))))
        } else {
            OwnedProcess::start_sandboxed(specification, &policy)
                .map(|process| (process, None))
                .map_err(|error| map_sandbox_error(&error))
        }
    }

    /// Verify pinned artifacts, create credentials, launch and await authenticated readiness.
    ///
    /// The caller supplies cancellation from before startup through serving. No
    /// frontend listener is created until readiness and PID checks pass. On any
    /// startup error or future drop the owned Job is killed. The old daily
    /// profile remains launch-disabled; this is a distinct development opt-in.
    ///
    /// # Errors
    /// Returns a value-free error; technical stdout/stderr remains in the new
    /// protected evidence directory. Failed evidence is retained for inspection.
    pub async fn start(
        self,
        shutdown: impl Future<Output = io::Result<()>>,
    ) -> Result<LaunchedService, LaunchError> {
        self.start_with_progress(shutdown, |_| {}).await
    }

    /// Start with fixed credential-free observations of broker startup brackets.
    ///
    /// The observer receives only fixed phases and elapsed times. It runs at
    /// operation boundaries and should record in memory without blocking. A
    /// started phase remains unfinished on cancellation or error. Readiness
    /// includes unobserved backend verification/loading and health polling;
    /// these observations cannot attribute backend kernel or loader timings.
    /// Synchronous artifact verification remains unpreemptible by async timers.
    ///
    /// # Errors
    /// Returns the same value-free failures and preserves the same ownership,
    /// verification, cancellation and containment behavior as [`Self::start`].
    pub async fn start_with_progress(
        self,
        shutdown: impl Future<Output = io::Result<()>>,
        observe: impl FnMut(StartupProgress),
    ) -> Result<LaunchedService, LaunchError> {
        const MAX_MEMORY_STARTUP_ATTEMPTS: usize = 3;
        // Register cancellation before synchronous policy/artifact work. The CLI
        // retains this same future across startup and serving, so a signal in
        // the readiness-to-serving handoff remains observable.
        let mut shutdown = pin!(shutdown);
        if poll_fn(|cx| Poll::Ready(shutdown.as_mut().poll(cx).is_ready())).await {
            return Err(LaunchError::Cancelled);
        }
        let mut startup_timing = StartupTimer::new(observe);
        startup_timing.phase(StartupPhase::PolicyAndAdmission);
        if self.check_only {
            return Err(LaunchError::Arguments);
        }
        let broker_pipe = self.uses_broker_pipe_transport();
        self.check_launch_environment()?;
        self.validate_paths()?;
        // Resolve policy before creating secrets or loading any native code.
        let pending_key = self.evidence_parent.join("not-created.key");
        let preliminary = self
            .build_launch_plan(self.backend_port, &pending_key)
            .map_err(|_| LaunchError::Policy)?;
        self.initial_memory_admission(&preliminary)?;
        startup_timing.phase(StartupPhase::LaunchArtifactVerification);
        let VerifiedLaunchGuards {
            native_executable,
            artifacts,
            daisyrose,
            extra_loras,
            compacted_ffn_plan,
            ffn_compensation,
            residual_projection,
            mmproj,
        } = self.verify_launch_artifacts(&preliminary)?;
        startup_timing.finish();
        let extra_lora_reserve_bytes: u64 = extra_loras.iter().fold(0_u64, |acc, extra| {
            acc.saturating_add(extra.reserve_bytes())
        });
        let daisyrose_reserve_bytes = daisyrose
            .as_ref()
            .map_or(0, VerifiedDaisyRose::reserve_bytes);
        let daisyrose_sheddable = daisyrose.as_ref().is_some_and(|d| d.sheddable);
        if poll_fn(|cx| Poll::Ready(shutdown.as_mut().poll(cx).is_ready())).await {
            return Err(LaunchError::Cancelled);
        }
        startup_timing.phase(StartupPhase::CredentialsAndRuntime);
        let credentials = if broker_pipe {
            PrivateCredentials::create_frontend_only(&self.evidence_parent)
        } else {
            PrivateCredentials::create(&self.evidence_parent)
        }
        .map_err(|_| LaunchError::Credentials)?;
        let (native_executable_path, native_executable) = match native_executable {
            Some((path, guard)) => (Some(path), Some(guard)),
            None => (None, None),
        };
        let (mmproj_artifact, mmproj_file) = match mmproj {
            Some((artifact, guard)) => (Some(artifact), Some(guard)),
            None => (None, None),
        };
        let storage_budget = self.requires_native_sandbox().then_some((
            MAX_WORKER_PRIVATE_STORAGE_BYTES,
            MAX_WORKER_PRIVATE_STORAGE_ENTRIES,
        ));
        let memory_context_supported = self.memory_context_supported();
        let max_attempts = if memory_context_supported {
            MAX_MEMORY_STARTUP_ATTEMPTS
        } else {
            1
        };
        let mut frontend_reservation: Option<tokio::net::TcpSocket> = None;
        let readiness_deadline = Instant::now() + STARTUP_TIMEOUT;

        for attempt in 0..max_attempts {
            if Instant::now() >= readiness_deadline {
                return Err(LaunchError::Backend);
            }
            if attempt > 0 {
                if poll_fn(|cx| Poll::Ready(shutdown.as_mut().poll(cx).is_ready())).await {
                    return Err(LaunchError::Cancelled);
                }
                reset_worker_attempt_files(credentials.directory())?;
            }
            let mut plan = self
                .build_launch_plan(self.backend_port, credentials.backend_path())
                .map_err(|_| LaunchError::Policy)?;
            // Reserve as a collision check in TCP modes before sampling free RAM so
            // socket binding cannot widen the window between context sizing and admission.
            let reservation = if broker_pipe {
                None
            } else {
                Some(bound_loopback_socket(self.backend_port).map_err(|_| LaunchError::Port)?)
            };
            if attempt == 0 {
                frontend_reservation = reserve_frontend_port(self.frontend_port)?;
            }
            let mut active_mmproj = mmproj_artifact.as_ref();
            fn try_with_retry_margin<T>(
                attempt: usize,
                raw_available: u64,
                mut try_fn: impl FnMut(u64) -> Result<T, LaunchError>,
            ) -> Result<T, LaunchError> {
                let retry_margin = u64::try_from(attempt)
                    .unwrap_or(0)
                    .saturating_mul(bonsai_cpu_policy::context::STARTUP_RESERVE_BYTES);
                match try_fn(raw_available.saturating_sub(retry_margin)) {
                    Ok(result) => Ok(result),
                    Err(_) if attempt > 0 => try_fn(raw_available),
                    Err(_) => Err(LaunchError::Memory),
                }
            }
            let daisyrose_admitted = if memory_context_supported {
                let raw_available = available_memory_bytes().map_err(|_| LaunchError::Memory)?;
                let (calibrated, admitted) =
                    try_with_retry_margin(attempt, raw_available, |budget| {
                        self.resolve_calibrated_adapter_admission(
                            budget,
                            active_mmproj.is_some(),
                            extra_lora_reserve_bytes,
                            daisyrose_reserve_bytes,
                            daisyrose_sheddable,
                        )
                    })?;
                if !calibrated.vision_admitted {
                    active_mmproj = None;
                }
                plan.apply_calibrated_context_plan(&calibrated);
                plan.cpu_prefill = self
                    .cpu_prefill_tokens
                    .zip(calibrated.prefill_scratch_bytes);
                plan.cpu_speculation = self
                    .effective_speculation_tokens()
                    .zip(calibrated.speculation_reserves)
                    .map(|(tokens, (verify, checkpoint))| (tokens, verify, checkpoint));
                daisyrose.is_some() && admitted
            } else {
                daisyrose.is_some()
            };
            let active_daisyrose = daisyrose_admitted.then(|| daisyrose.as_ref()).flatten();
            if let Some(d) = active_daisyrose {
                plan.enable_daisyrose_lora(crate::launch_policy::DaisyRoseLoraPlan {
                    path: d.guard.path().to_path_buf(),
                    bytes: d.guard.bytes(),
                    sha256: d.guard.sha256().to_owned(),
                    max_rank: d.guard.max_rank(),
                })
                .map_err(|_| LaunchError::Policy)?;
            }
            for extra in &extra_loras {
                plan.enable_extra_lora(crate::launch_policy::DaisyRoseLoraPlan {
                    path: extra.guard.path().to_path_buf(),
                    bytes: extra.guard.bytes(),
                    sha256: extra.guard.sha256().to_owned(),
                    max_rank: extra.guard.max_rank(),
                })
                .map_err(|_| LaunchError::Policy)?;
            }
            if let Some((path, _guard)) = &compacted_ffn_plan {
                plan.enable_compacted_ffn_plan(path.clone())
                    .map_err(|_| LaunchError::Policy)?;
            }
            if let Some((path, _guard)) = &ffn_compensation {
                plan.enable_ffn_compensation(path.clone())
                    .map_err(|_| LaunchError::Policy)?;
            }
            if let Some(rp) = &residual_projection {
                plan.enable_residual_projection(crate::launch_policy::ResidualProjectionPlan {
                    path: rp.guard.path().to_path_buf(),
                    bytes: rp.bytes,
                    sha256: rp.sha256.clone(),
                    default_enabled: rp.default_enabled,
                    default_scale_tenths: rp.default_scale_tenths,
                    default_norm_preserving: rp.default_norm_preserving,
                })
                .map_err(|_| LaunchError::Policy)?;
            }
            if let Some(artifact) = active_mmproj {
                plan.enable_vision_projector(artifact.clone())
                    .map_err(|_| LaunchError::Policy)?;
            }
            let vision_enabled = active_mmproj.is_some();
            let active_mmproj_guard = active_mmproj.and_then(|artifact| {
                mmproj_file
                    .as_ref()
                    .map(|guard| (guard, artifact.sha256.as_str()))
            });
            let context_tokens = plan.context_tokens;
            let cpu_prefill = plan.cpu_prefill;
            let cpu_speculation = plan.cpu_speculation;
            let working_set_limit_bytes = plan.working_set_limit_bytes;
            let required_available_bytes = plan.required_available_bytes;
            if let Err(error) = admit(required_available_bytes) {
                drop(reservation);
                if error == LaunchError::Memory && attempt + 1 < max_attempts {
                    continue;
                }
                return Err(error);
            }
            let specification = self.specification(
                plan,
                &credentials,
                native_executable_path.as_deref(),
                broker_pipe,
            )?;
            validate_external_path(&specification.executable).map_err(|_| LaunchError::Path)?;
            if attempt == 0 {
                startup_timing.phase(StartupPhase::ProcessCreation);
            }
            // Synchronous admission can complete after Stop was requested.
            // Recheck the same signal and deadline before any process exists.
            run_startup_with_timeout(
                readiness_deadline,
                shutdown.as_mut(),
                std::future::ready(Ok(())),
            )
            .await?;
            drop(reservation);
            let extra_lora_guards: Vec<&bonsai_artifacts::VerifiedMultiRankAdapter> =
                extra_loras.iter().map(|extra| &extra.guard).collect();
            let (process, pipe_handles) = self.start_process(
                &specification,
                &artifacts,
                active_daisyrose.map(|d| &d.guard),
                &extra_lora_guards,
                compacted_ffn_plan.as_ref().map(|(path, _)| path.as_path()),
                ffn_compensation.as_ref().map(|(path, _)| path.as_path()),
                residual_projection.as_ref().map(|rp| &rp.guard),
                active_mmproj_guard,
                &credentials,
                broker_pipe,
            )?;
            // Sandboxed `OwnedProcess` instances already include `specification.working_directory`
            // (`worker_root`) in their private roots, so skip a duplicate walk here.
            let process_guard = ProcessGuard {
                process: &process,
                private_limit: specification.memory_limit_bytes,
                working_set_limit: working_set_limit_bytes,
                storage_budget,
                worker_root: None,
            };
            if let Err(guard_error) = process_guard.check() {
                // Keep sandbox storage rejections distinct if the check tripped right after spawn,
                // without discarding Memory or Sandbox errors returned by guard itself.
                let storage_error = check_storage_budget(&process, storage_budget, None).err();
                let err = classify_initial_guard_error(guard_error, storage_error);
                handle_startup_attempt_error(
                    &process,
                    err,
                    &specification.stderr,
                    attempt,
                    max_attempts,
                    false,
                )?;
                continue;
            }
            if attempt == 0 {
                startup_timing.phase(StartupPhase::AuthenticatedReadiness);
            }
            let mut active_pipe_backend =
                if let Some((child_stdin, child_stdout, attestations)) = pipe_handles {
                    match crate::pipe_transport::PipeBackend::connect_stdio_with_sections(
                        child_stdin,
                        child_stdout,
                        credentials.backend_key(),
                        &attestations,
                    ) {
                        Ok(pipe_backend) => Some(pipe_backend),
                        Err(_) => {
                            handle_startup_attempt_error(
                                &process,
                                LaunchError::Backend,
                                &specification.stderr,
                                attempt,
                                max_attempts,
                                true,
                            )?;
                            continue;
                        }
                    }
                } else {
                    None
                };
            let models_result = if let Some(pipe_backend) = active_pipe_backend.as_ref() {
                wait_ready_models_pipe(
                    process_guard,
                    pipe_backend,
                    credentials.backend_key(),
                    readiness_deadline,
                    shutdown.as_mut(),
                )
                .await
            } else {
                wait_ready_models(
                    process_guard,
                    self.backend_port,
                    credentials.backend_key(),
                    readiness_deadline,
                    shutdown.as_mut(),
                )
                .await
            };
            let models = match models_result {
                Ok(models) => models,
                Err(error) => {
                    let result = handle_startup_attempt_error(
                        &process,
                        error,
                        &specification.stderr,
                        attempt,
                        max_attempts,
                        true,
                    );
                    drop(active_pipe_backend.take());
                    result?;
                    continue;
                }
            };
            let pipe_backend = active_pipe_backend.take();
            if self.uses_native_engine() {
                startup_timing.phase(StartupPhase::NativeIdentity);
                let extra_lora_pairs: Vec<(&str, u16)> = extra_loras
                    .iter()
                    .map(|extra| (extra.guard.sha256(), extra.guard.max_rank()))
                    .collect();
                self.confirm_native_identity(
                    &process,
                    &models,
                    context_tokens,
                    active_mmproj.map(|artifact| artifact.sha256.as_str()),
                    active_daisyrose.map(|d| (d.guard.sha256(), d.guard.max_rank())),
                    &extra_lora_pairs,
                    compacted_ffn_plan.is_some(),
                    residual_projection.as_ref().map(|rp| rp.sha256.as_str()),
                    residual_projection.as_ref().is_some_and(|rp| rp.is_v2),
                    cpu_prefill,
                    cpu_speculation,
                )?;
            }
            let cognitive_controls = if self.uses_native_engine() {
                identity::native_cognitive_controls(&models)
            } else {
                crate::CognitiveControls::Full
            };
            startup_timing.phase(StartupPhase::FrontendBinding);
            let daisyrose_default_scale_tenths = active_daisyrose.map(|d| d.default_scale_tenths);
            let extra_lora_count =
                u8::try_from(extra_loras.len()).map_err(|_| LaunchError::Policy)?;
            let compacted_ffn_active = compacted_ffn_plan.is_some();
            let residual_defaults = residual_projection.as_ref().map(|rp| {
                (
                    rp.default_enabled,
                    rp.default_scale_tenths,
                    rp.default_norm_preserving,
                    rp.is_v2,
                )
            });
            let (residual_guard, residual_sha256) = match residual_projection {
                Some(rp) => (Some(rp.guard), Some(rp.sha256)),
                None => (None, None),
            };
            let mut service = self
                .bind_frontend(
                    &process,
                    &credentials,
                    frontend_reservation.take(),
                    pipe_backend,
                    daisyrose_default_scale_tenths,
                    extra_lora_count,
                    compacted_ffn_active,
                    residual_defaults,
                    context_tokens,
                    vision_enabled,
                    cognitive_controls,
                )
                .await?;
            if self.uses_native_engine()
                && cpu_speculation.is_some()
                && self.spec_type != Some(crate::inference::SpeculativeMode::Mtp)
            {
                service.enable_suffix_speculation_requests();
            }
            startup_timing.finish_startup();
            return Ok(LaunchedService {
                process,
                service,
                credentials,
                _artifacts: artifacts,
                _daisyrose: if daisyrose_admitted {
                    daisyrose.map(|d| d.guard)
                } else {
                    None
                },
                extra_loras: extra_loras.into_iter().map(|extra| extra.guard).collect(),
                _compacted_ffn_plan: compacted_ffn_plan.map(|(_, guard)| guard),
                _ffn_compensation: ffn_compensation.map(|(_, guard)| guard),
                _residual_projection: residual_guard,
                residual_projection_sha256: residual_sha256,
                mmproj: active_mmproj
                    .map(|_| self.vision_projector)
                    .zip(mmproj_file),
                _native_executable: native_executable,
                memory_limit_bytes: specification.memory_limit_bytes,
                working_set_limit_bytes,
                required_available_bytes,
                backend_port: if broker_pipe { 0 } else { self.backend_port },
                storage_budget,
                worker_root_covered_by_process: true,
            });
        }
        Err(LaunchError::Memory)
    }

    #[expect(
        clippy::unused_async,
        reason = "Keep async signature aligned with startup progression."
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "Passes reserved frontend socket, optional pipe backend, and launch capabilities directly."
    )]
    async fn bind_frontend(
        &self,
        process: &OwnedProcess,
        credentials: &PrivateCredentials,
        reserved_socket: Option<tokio::net::TcpSocket>,
        pipe_backend: Option<crate::pipe_transport::PipeBackend>,
        daisyrose_default_scale_tenths: Option<u8>,
        extra_lora_count: u8,
        compacted_ffn_active: bool,
        residual_defaults: Option<(bool, u8, bool, bool)>,
        context_tokens: usize,
        vision_enabled: bool,
        cognitive_controls: crate::CognitiveControls,
    ) -> Result<LocalChatService, LaunchError> {
        let pipe_teardown = pipe_backend
            .as_ref()
            .map(crate::pipe_transport::PipeBackend::retain_teardown);
        let bound = if let Some(pipe_backend) = pipe_backend {
            LocalChatService::bind_pipe_with_socket(
                self.frontend_port,
                reserved_socket,
                credentials.frontend_key(),
                credentials.backend_key(),
                pipe_backend,
                self.max_waiting,
            )
        } else {
            LocalChatService::bind_with_socket(
                self.frontend_port,
                reserved_socket,
                credentials.frontend_key(),
                self.backend_port,
                credentials.backend_key(),
                self.max_waiting,
            )
        };
        let configure = || -> Result<LocalChatService, LaunchError> {
            let mut service = bound.map_err(|_| LaunchError::Service)?;
            if service.select_context_tokens(context_tokens).is_err() {
                return Err(LaunchError::Service);
            }
            service.require_backend_process(process.id());
            if let Some(default_scale_tenths) = daisyrose_default_scale_tenths
                && service.enable_daisyrose_lora(default_scale_tenths).is_err()
            {
                return Err(LaunchError::Service);
            }
            if extra_lora_count > 0 && service.enable_extra_loras(extra_lora_count).is_err() {
                return Err(LaunchError::Service);
            }
            if compacted_ffn_active {
                service.enable_compacted_ffn();
            }
            if let Some((default_enabled, default_scale_tenths, default_norm_preserving, is_v2)) =
                residual_defaults
                && service
                    .enable_residual_projection(
                        default_enabled,
                        default_scale_tenths,
                        default_norm_preserving,
                        is_v2,
                        self.placement == crate::inference::Placement::Vulkan,
                    )
                    .is_err()
            {
                return Err(LaunchError::Service);
            }
            if vision_enabled {
                service.enable_vision();
            }
            service.set_cognitive_controls(cognitive_controls);
            if self.reset_on_cancel {
                service.enable_reset_on_cancel();
            }
            Ok(service)
        };
        finish_frontend_setup(configure(), || process.stop(STOP_TIMEOUT), pipe_teardown)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Compares every immutable startup capability against native /v1/models readiness."
    )]
    fn confirm_native_identity(
        &self,
        process: &OwnedProcess,
        models: &[u8],
        context_tokens: usize,
        vision_mmproj_sha256: Option<&str>,
        daisyrose: Option<(&str, u16)>,
        extra_loras: &[(&str, u16)],
        compacted_ffn: bool,
        residual_projection: Option<&str>,
        residual_projection_is_v2: bool,
        cpu_prefill: Option<(u8, usize)>,
        cpu_speculation: Option<(u8, usize, usize)>,
    ) -> Result<(), LaunchError> {
        let base = WorkerReadiness::new(self.native_row_workers);
        let verification = identity::validate_native_identity_for_representation(
            models,
            self.weight_representation,
            WorkerReadiness {
                prefill_row_workers: self.prefill_row_workers.unwrap_or(base.prefill_row_workers),
                prompt_reuse: self.prompt_reuse,
                prompt_reuse_checkpoints: self.prompt_reuse_checkpoints.unwrap_or(1),
                vision: vision_mmproj_sha256.is_some(),
                mmproj_sha256: vision_mmproj_sha256,
                daisyrose,
                extra_loras,
                compacted_ffn,
                residual_projection,
                residual_projection_is_v2,
                allow_vulkan_residual_v2: self.v0_1_50_supported,
                kv_cache: self.kv_cache,
                cpu_prefill,
                cpu_prefill_gdn_wy_f32: self
                    .cpu_prefill_gdn
                    .is_some_and(crate::inference::CpuPrefillGdn::is_wy_f32),
                cpu_speculation,
                cpu_speculative_mode: self
                    .spec_type
                    .unwrap_or(crate::inference::SpeculativeMode::None),
                cpu_speculative_pre_head_bytes: None,
                placement: self.placement,
                accelerator_trial: self.accelerator_trial,
                accelerator_trial_options: self.accelerator_trial_options,
                context_tokens,
                ..base
            },
        );
        if let Err(mismatch) = verification {
            note_startup_failure(StartupStage::NativeIdentity, LaunchError::Backend, process);
            let _result = write_native_identity_failure(&mut io::stderr().lock(), mismatch);
            process.stop(STOP_TIMEOUT).map_err(|_| LaunchError::Stop)?;
            return Err(LaunchError::Backend);
        }
        Ok(())
    }
}

fn paths_match(a: &std::path::Path, b: &std::path::Path) -> bool {
    if a == b {
        return true;
    }
    #[cfg(windows)]
    if let (Some(a_str), Some(b_str)) = (a.to_str(), b.to_str()) {
        fn normalize(text: &str) -> impl Iterator<Item = u8> {
            text.bytes().map(|byte| {
                if byte == b'/' {
                    b'\\'
                } else {
                    byte.to_ascii_lowercase()
                }
            })
        }
        return normalize(a_str).eq(normalize(b_str));
    }
    false
}

fn reserve_frontend_port(port: u16) -> Result<Option<tokio::net::TcpSocket>, LaunchError> {
    if port == 0 {
        Ok(None)
    } else {
        bound_loopback_socket(port)
            .map(Some)
            .map_err(|_| LaunchError::Service)
    }
}

fn finish_frontend_setup<T, G>(
    result: Result<T, LaunchError>,
    stop_op: impl FnOnce() -> io::Result<()>,
    _pipe_teardown: Option<G>,
) -> Result<T, LaunchError> {
    // A failed bind or configuration can already have dropped the service.
    // Keep its pipe threads owned until the attempt to stop the worker returns.
    if result.is_err() {
        stop_op().map_err(|_| LaunchError::Stop)?;
    }
    result
}

#[cfg(test)]
fn preflight_frontend_port(port: u16) -> Result<(), LaunchError> {
    reserve_frontend_port(port).map(|_| ())
}

const fn classify_initial_guard_error(
    guard_error: LaunchError,
    storage_error: Option<LaunchError>,
) -> LaunchError {
    if matches!(guard_error, LaunchError::Backend)
        && let Some(storage_error) = storage_error
    {
        storage_error
    } else {
        guard_error
    }
}

#[derive(Clone, Copy)]
enum StartupStage {
    AuthenticatedReadiness,
    NativeIdentity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChildStartupStage {
    Arguments,
    Environment,
    Memory,
    Key,
    Model,
    Runtime,
    Listener,
    Backend,
    Unknown,
}

impl ChildStartupStage {
    const fn launch_error(self) -> LaunchError {
        match self {
            Self::Memory => LaunchError::Memory,
            Self::Environment => LaunchError::Policy,
            Self::Key => LaunchError::Credentials,
            Self::Listener => LaunchError::Port,
            Self::Arguments | Self::Model | Self::Runtime | Self::Backend | Self::Unknown => {
                LaunchError::Backend
            }
        }
    }
}

const MAX_CHILD_STDERR_CLASSIFY_BYTES: u64 = 65_536;

fn parse_child_startup_failure(stderr: &[u8]) -> Option<ChildStartupStage> {
    let mut observed = None;
    for line in stderr.split_inclusive(|&byte| byte == b'\n') {
        // Unrelated logs can be arbitrary bytes. A malformed or truncated
        // failure record invalidates the diagnosis even alongside a valid one.
        let Some(record) = line.strip_prefix(b"private-inference-startup-failed ") else {
            continue;
        };
        let record = record.strip_suffix(b"\n")?;
        let record = record.strip_suffix(b"\r").unwrap_or(record);
        let rest = std::str::from_utf8(record).ok()?.strip_prefix("stage=")?;
        let (stage, rest) = rest.split_once(" errorKind=")?;
        let (kind, os_code) = rest.split_once(" osCode=")?;
        if kind.is_empty()
            || !kind.bytes().all(|byte| byte.is_ascii_alphanumeric())
            || (os_code != "none" && (os_code.starts_with('+') || os_code.parse::<i32>().is_err()))
        {
            return None;
        }
        let parsed = match stage {
            "arguments" => ChildStartupStage::Arguments,
            "environment" => ChildStartupStage::Environment,
            "memory" => ChildStartupStage::Memory,
            "key" => ChildStartupStage::Key,
            "model" => ChildStartupStage::Model,
            "runtime" => ChildStartupStage::Runtime,
            "listener" => ChildStartupStage::Listener,
            "backend" => ChildStartupStage::Backend,
            "unknown" => ChildStartupStage::Unknown,
            _ => return None,
        };
        if observed.replace(parsed).is_some() {
            return None;
        }
    }
    observed
}

fn classify_child_startup_stderr(stderr_path: &std::path::Path) -> Option<ChildStartupStage> {
    use std::io::Read as _;
    let file = std::fs::File::open(stderr_path).ok()?;
    let mut bytes = Vec::with_capacity(256);
    file.take(MAX_CHILD_STDERR_CLASSIFY_BYTES + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    if u64::try_from(bytes.len()).ok()? > MAX_CHILD_STDERR_CLASSIFY_BYTES {
        return None;
    }
    parse_child_startup_failure(&bytes)
}

fn refine_backend_startup_error(
    error: LaunchError,
    stderr_path: &std::path::Path,
) -> (LaunchError, Option<ChildStartupStage>) {
    if error != LaunchError::Backend {
        return (error, None);
    }
    if let Some(stage) = classify_child_startup_stderr(stderr_path) {
        (stage.launch_error(), Some(stage))
    } else {
        (error, None)
    }
}

fn wait_briefly_for_exit(process: &OwnedProcess, error: LaunchError) -> io::Result<Option<u32>> {
    let status = process.try_wait();
    if error == LaunchError::Backend && matches!(status, Ok(None)) {
        return process.wait_for_exit(Duration::from_millis(50));
    }
    status
}

const MAX_WORKER_CLEANUP_DEPTH: usize = 32;

fn is_transient_remove_error(error: &io::Error) -> bool {
    if error.kind() == io::ErrorKind::PermissionDenied {
        return true;
    }
    #[cfg(windows)]
    {
        matches!(error.raw_os_error(), Some(5 | 32 | 33 | 145))
    }
    #[cfg(not(windows))]
    {
        false
    }
}

fn retry_transient_remove(mut op: impl FnMut() -> io::Result<()>) -> io::Result<()> {
    const DELAYS_MS: [u64; 4] = if cfg!(test) {
        [1, 1, 1, 1]
    } else {
        [10, 20, 40, 80]
    };
    for delay_ms in DELAYS_MS {
        match op() {
            Ok(()) => return Ok(()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(error) if is_transient_remove_error(&error) => {
                std::thread::sleep(Duration::from_millis(delay_ms));
            }
            Err(error) => return Err(error),
        }
    }
    match op() {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

fn reset_worker_attempt_files(credentials_directory: &std::path::Path) -> Result<(), LaunchError> {
    validate_external_path(credentials_directory).map_err(|_| LaunchError::Path)?;
    for file in ["backend.stdout", "backend.stderr"] {
        let path = credentials_directory.join(file);
        retry_transient_remove(|| std::fs::remove_file(&path)).map_err(|_| LaunchError::Path)?;
    }
    remove_worker_directory(&credentials_directory.join("worker"))
}

fn remove_worker_directory(root: &std::path::Path) -> Result<(), LaunchError> {
    validate_external_path(root).map_err(|_| LaunchError::Path)?;
    let root_meta = match std::fs::symlink_metadata(root) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(_) => return Err(LaunchError::Path),
    };
    if bonsai_artifacts::is_redirect(&root_meta) || !root_meta.is_dir() {
        return Err(LaunchError::Path);
    }

    let mut stack: Vec<(PathBuf, usize, bool)> = vec![(root.to_path_buf(), 0, false)];
    while let Some((dir, depth, expanded)) = stack.pop() {
        if expanded {
            retry_transient_remove(|| std::fs::remove_dir(&dir)).map_err(|_| LaunchError::Path)?;
            continue;
        }
        if depth >= MAX_WORKER_CLEANUP_DEPTH {
            return Err(LaunchError::Path);
        }
        let entries = std::fs::read_dir(&dir).map_err(|_| LaunchError::Path)?;
        stack.push((dir, depth, true));
        for entry in entries {
            let entry = entry.map_err(|_| LaunchError::Path)?;
            let child = entry.path();
            validate_external_path(&child).map_err(|_| LaunchError::Path)?;
            let child_meta = std::fs::symlink_metadata(&child).map_err(|_| LaunchError::Path)?;
            if bonsai_artifacts::is_redirect(&child_meta) {
                return Err(LaunchError::Path);
            }
            if child_meta.is_dir() {
                if depth + 1 > MAX_WORKER_CLEANUP_DEPTH {
                    return Err(LaunchError::Path);
                }
                stack.push((child, depth + 1, false));
            } else {
                retry_transient_remove(|| std::fs::remove_file(&child))
                    .map_err(|_| LaunchError::Path)?;
            }
        }
    }
    Ok(())
}

fn note_startup_failure(stage: StartupStage, error: LaunchError, process: &OwnedProcess) {
    let _result =
        write_startup_failure(&mut io::stderr().lock(), stage, error, &process.try_wait());
}

fn write_startup_failure(
    output: &mut (impl io::Write + ?Sized),
    stage: StartupStage,
    error: LaunchError,
    status: &io::Result<Option<u32>>,
) -> io::Result<()> {
    let stage = match stage {
        StartupStage::AuthenticatedReadiness => "authenticated-readiness",
        StartupStage::NativeIdentity => "native-identity",
    };
    let marker_error = match error {
        LaunchError::Memory | LaunchError::Cancelled => error,
        _ => LaunchError::Backend,
    };
    write!(
        output,
        "Native backend startup failure: stage={stage}, error={marker_error:?}, process="
    )?;
    match status {
        Ok(Some(code)) => writeln!(output, "exited-0x{code:08X}"),
        Ok(None) => writeln!(output, "running"),
        Err(_) => writeln!(output, "status-unavailable"),
    }
}

fn write_native_identity_failure(
    output: &mut (impl io::Write + ?Sized),
    error: NativeIdentityError,
) -> io::Result<()> {
    writeln!(
        output,
        "Native identity verification failed: reason={}.",
        error.reason()
    )
}

fn write_sandbox_failure(
    output: &mut (impl io::Write + ?Sized),
    error: &io::Error,
) -> io::Result<()> {
    writeln!(
        output,
        "Native sandbox launch failed (kind={:?}, os={:?}): {error}",
        error.kind(),
        error.raw_os_error()
    )
}

/// Canonical readiness declaration value for the active vision projector line.
#[must_use]
pub const fn vision_projector_declaration(
    vision_projector: Option<bonsai_cpu_policy::VisionProjector>,
) -> &'static str {
    match vision_projector {
        Some(projector) => projector.as_str(),
        None => "none",
    }
}

/// One ready development backend with retained artifact and credential handles.
pub struct LaunchedService {
    // Keep `process` before `service` so dropping without `run()` stops the backend
    // before `PipeBackend` and frontend listener teardown runs.
    process: OwnedProcess,
    service: LocalChatService,
    credentials: PrivateCredentials,
    _artifacts: VerifiedArtifacts,
    _daisyrose: Option<bonsai_artifacts::VerifiedMultiRankAdapter>,
    extra_loras: Vec<bonsai_artifacts::VerifiedMultiRankAdapter>,
    _compacted_ffn_plan: Option<bonsai_artifacts::VerifiedFile>,
    _ffn_compensation: Option<bonsai_artifacts::VerifiedFile>,
    _residual_projection: Option<bonsai_artifacts::VerifiedFile>,
    residual_projection_sha256: Option<String>,
    mmproj: Option<(
        bonsai_cpu_policy::VisionProjector,
        bonsai_artifacts::VerifiedFile,
    )>,
    _native_executable: Option<bonsai_artifacts::VerifiedFile>,
    memory_limit_bytes: usize,
    working_set_limit_bytes: usize,
    required_available_bytes: u64,
    backend_port: u16,
    storage_budget: Option<(u64, usize)>,
    worker_root_covered_by_process: bool,
}

/// Admission limits and observations for a ready backend before serving.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadyBackendMemory {
    /// Selected Job commit ceiling, including the admitted model components.
    pub job_commit_limit_bytes: usize,
    /// Selected root working-set guard limit, including mapped residency.
    pub root_working_set_limit_bytes: usize,
    /// Pre-spawn physical admission threshold, including the host reserve.
    pub required_available_physical_bytes: u64,
    /// OS Job commit high-water mark through this observation, including descendants.
    pub peak_job_commit_bytes: Option<usize>,
    /// Current root commitment and residency, if the native query succeeded.
    pub root_memory: Option<ProcessMemory>,
    /// Current system available physical bytes, if the native query succeeded.
    pub available_physical_bytes: Option<u64>,
}

impl LaunchedService {
    /// Bound frontend port, available only after the owned backend is ready.
    pub const fn port(&self) -> u16 {
        self.service.port()
    }

    /// Actual immutable context shared by runtime, exact admission and UI guidance.
    pub const fn context_tokens(&self) -> usize {
        self.service.context_tokens()
    }

    /// Capture the ready boundary for comparison with the later serving report.
    ///
    /// The OS queries describe distinct scopes and happen sequentially. Job
    /// peak commitment at teardown still includes the load phase.
    #[must_use]
    pub fn ready_backend_memory(&self) -> ReadyBackendMemory {
        ReadyBackendMemory {
            job_commit_limit_bytes: self.memory_limit_bytes,
            root_working_set_limit_bytes: self.working_set_limit_bytes,
            required_available_physical_bytes: self.required_available_bytes,
            peak_job_commit_bytes: self.process.peak_job_memory_bytes().ok(),
            root_memory: self.process.memory_usage().ok(),
            available_physical_bytes: available_memory_bytes().ok(),
        }
    }

    /// Whether the active supervised backend admits multimodal image context.
    pub const fn vision_enabled(&self) -> bool {
        self.service.vision_enabled()
    }

    /// Active pinned vision projector (`bonsai` or `zwz2`) when multimodal vision is enabled.
    #[must_use]
    pub fn vision_projector(&self) -> Option<bonsai_cpu_policy::VisionProjector> {
        self.mmproj.as_ref().map(|(projector, _)| *projector)
    }

    /// Whether the stackable DaisyRose multi-rank `LoRA` adapter is active.
    pub const fn daisyrose_enabled(&self) -> bool {
        self.service.daisyrose_enabled()
    }

    /// Default DaisyRose `LoRA` scale in tenths (`0..=20`), or `0` when unavailable.
    pub const fn daisyrose_default_scale_tenths(&self) -> u8 {
        self.service.daisyrose_default_scale_tenths()
    }

    /// Verified maximum rank (`1..=64`) of the active DaisyRose adapter, if loaded.
    #[must_use]
    pub fn daisyrose_max_rank(&self) -> Option<u16> {
        self.service
            .daisyrose_enabled()
            .then(|| {
                self._daisyrose
                    .as_ref()
                    .map(bonsai_artifacts::VerifiedMultiRankAdapter::max_rank)
            })
            .flatten()
    }

    /// Verified lowercase 64-hex `SHA-256` digest of the active DaisyRose adapter, if loaded.
    #[must_use]
    pub fn daisyrose_sha256(&self) -> Option<&str> {
        self.service
            .daisyrose_enabled()
            .then(|| {
                self._daisyrose
                    .as_ref()
                    .map(bonsai_artifacts::VerifiedMultiRankAdapter::sha256)
            })
            .flatten()
    }

    /// Active extra stacked `MultiRankLora` adapters (`(slot_id, max_rank, sha256)`), slots `1..=3`.
    #[must_use]
    pub fn extra_lora_adapters(&self) -> Vec<(u8, u16, &str)> {
        self.extra_loras
            .iter()
            .take(usize::from(self.service.extra_lora_slots()))
            .enumerate()
            .filter_map(|(index, adapter)| {
                u8::try_from(index + 1)
                    .ok()
                    .map(|slot_id| (slot_id, adapter.max_rank(), adapter.sha256()))
            })
            .collect()
    }

    /// Whether compacted FFN pruning is active on the running worker.
    #[must_use]
    pub const fn compacted_ffn_active(&self) -> bool {
        self.service.compacted_ffn_active()
    }

    /// Whether the Orca residual output-projection direction is active.
    pub const fn residual_projection_enabled(&self) -> bool {
        self.service.residual_projection_enabled()
    }

    /// Whether Orca residual projection defaults to active on omitted request config.
    pub const fn residual_projection_default_enabled(&self) -> bool {
        self.service.residual_projection_default_enabled()
    }

    /// Default Orca residual projection scale in tenths (`0..=20`), or `0` when unavailable.
    pub const fn residual_projection_default_scale_tenths(&self) -> u8 {
        self.service.residual_projection_default_scale_tenths()
    }

    /// Whether Orca residual projection defaults to exact L2 norm preservation.
    pub const fn residual_projection_default_norm_preserving(&self) -> bool {
        self.service.residual_projection_default_norm_preserving()
    }

    /// Whether the loaded residual steering artifact is an `SB2STR02` v2 bundle.
    pub const fn residual_projection_is_v2(&self) -> bool {
        self.service.residual_projection_is_v2()
    }

    /// Whether the active runtime supports v2 residual steering `threshold` (`>= v0.1.49`).
    pub const fn residual_projection_threshold_supported(&self) -> bool {
        self.service.residual_projection_threshold_supported()
    }

    /// Verified lowercase 64-hex `SHA-256` digest of the active Orca residual direction, if loaded.
    #[must_use]
    pub fn residual_projection_sha256(&self) -> Option<&str> {
        self.service
            .residual_projection_enabled()
            .then_some(self.residual_projection_sha256.as_deref())
            .flatten()
    }

    /// Whether per-request cognitive, sampling, DRY, budget, and logprob controls are active.
    pub const fn cognitive_controls_enabled(&self) -> bool {
        self.service.cognitive_controls_enabled()
    }

    /// Protected evidence directory; contains credentials, so share only selected logs.
    pub fn evidence_directory(&self) -> &std::path::Path {
        self.credentials.directory()
    }

    /// Serve while observing process exit, listener PID and physical/process memory.
    ///
    /// Every exit closes admission, drains owned sockets, terminates the complete
    /// Job and confirms it is empty. Interrupted generation ends this instance
    /// unless `--reset-on-cancel` was selected and the owned native backend
    /// acknowledged `POST /reset`.
    ///
    /// # Errors
    /// Returns resource/backend/cleanup failure after shutting down the service.
    pub async fn run(
        self,
        shutdown: impl Future<Output = io::Result<()>>,
    ) -> Result<RunReport, LaunchError> {
        let failure = Cell::new(None);
        let resources = Cell::new(BackendResources::default());
        let mut shutdown = pin!(shutdown);
        let worker_root = (!self.worker_root_covered_by_process)
            .then(|| self.credentials.directory().join("worker"));
        let monitoring = async {
            let process_guard = ProcessGuard {
                process: &self.process,
                private_limit: self.memory_limit_bytes,
                working_set_limit: self.working_set_limit_bytes,
                storage_budget: self.storage_budget,
                worker_root: worker_root.as_deref(),
            };
            let mut tick = interval(Duration::from_millis(250));
            loop {
                tick.tick().await;
                let status = process_guard.check().and_then(|(memory, available)| {
                    resources.set(resource_sample(resources.get(), memory, available));
                    if self.backend_port == 0 {
                        Ok(())
                    } else {
                        owner(&self.process, self.backend_port)
                    }
                });
                if let Err(error) = status {
                    failure.set(Some(error));
                    return Err(io::Error::other("Owned backend guard failed."));
                }
            }
        };
        let mut monitoring = pin!(monitoring);
        let monitor = poll_fn(|cx| {
            if let Poll::Ready(result) = shutdown.as_mut().poll(cx) {
                return Poll::Ready(result);
            }
            monitoring.as_mut().poll(cx)
        });
        let mut report = run(&self.service, monitor).await;
        // Query before stopping the process. The OS Job peak includes startup
        // and descendants; root working-set residency has a different scope.
        // An unavailable observation never bypasses or delays owned cleanup.
        let mut observed = resources.get();
        observed.os_peak_job_commit_bytes = self.process.peak_job_memory_bytes().ok();
        observed.os_peak_root_working_set_bytes = self
            .process
            .memory_usage()
            .ok()
            .map(|memory| memory.peak_working_set_bytes);
        let mut trace = crate::trace::TraceScope::new("owned-process-stop");
        let stopped = self.process.stop(STOP_TIMEOUT);
        trace.finish(stopped.is_ok());
        stopped.map_err(|_| LaunchError::Stop)?;
        if let Some(error) = failure.get() {
            return Err(error);
        }
        if report.exit == RunExit::ShutdownFailure {
            return Err(LaunchError::Cancelled);
        }
        report.backend_resources = Some(observed);
        Ok(report)
    }
}

fn row_workers(value: Option<&std::ffi::OsStr>) -> Result<u8, LaunchError> {
    match value.and_then(std::ffi::OsStr::to_str) {
        Some("1") => Ok(1),
        Some("4") => Ok(4),
        Some("8") => Ok(8),
        Some("12") => Ok(12),
        _ => Err(LaunchError::Arguments),
    }
}

fn canonical_decimal_str(value: Option<OsString>) -> Result<String, LaunchError> {
    let text = value
        .and_then(|raw| raw.into_string().ok())
        .ok_or(LaunchError::Arguments)?;
    if text.is_empty()
        || (text.len() > 1 && text.starts_with('0'))
        || !text.bytes().all(|byte| byte.is_ascii_digit())
    {
        return Err(LaunchError::Arguments);
    }
    Ok(text)
}

fn decimal_range_u8(
    value: Option<OsString>,
    range: std::ops::RangeInclusive<u8>,
) -> Result<u8, LaunchError> {
    let parsed = canonical_decimal_str(value)?
        .parse::<u8>()
        .map_err(|_| LaunchError::Arguments)?;
    if !range.contains(&parsed) {
        return Err(LaunchError::Arguments);
    }
    Ok(parsed)
}

fn decimal_range_u32(
    value: Option<OsString>,
    range: std::ops::RangeInclusive<u32>,
) -> Result<u32, LaunchError> {
    let parsed = canonical_decimal_str(value)?
        .parse::<u32>()
        .map_err(|_| LaunchError::Arguments)?;
    if !range.contains(&parsed) {
        return Err(LaunchError::Arguments);
    }
    Ok(parsed)
}

fn positive_decimal_usize(value: Option<OsString>) -> Result<usize, LaunchError> {
    let parsed = canonical_decimal_str(value)?
        .parse::<usize>()
        .map_err(|_| LaunchError::Arguments)?;
    if parsed == 0 {
        return Err(LaunchError::Arguments);
    }
    Ok(parsed)
}

fn launch_profile(value: Option<&std::ffi::OsStr>) -> Result<LaunchProfile, LaunchError> {
    value
        .and_then(std::ffi::OsStr::to_str)
        .and_then(|name| name.parse().ok())
        .ok_or(LaunchError::Arguments)
}

const fn containment(
    launch: bool,
    unisolated: bool,
    sandboxed: bool,
) -> Result<BackendContainment, LaunchError> {
    if !launch || unisolated == sandboxed {
        return Err(LaunchError::Arguments);
    }
    Ok(if sandboxed {
        BackendContainment::NativeSandbox
    } else {
        BackendContainment::ExplicitUnisolated
    })
}

fn parse_u16_argument(value: Option<OsString>) -> Result<u16, LaunchError> {
    crate::configuration::parse_decimal_u16(value).ok_or(LaunchError::Arguments)
}

fn validate_section_grants(
    grants: Vec<bonsai_windows_process::InheritedSectionGrant>,
    section_digests: Vec<[u8; 32]>,
) -> Result<Vec<crate::pipe_transport::VerifiedSectionAttestation>, LaunchError> {
    if grants.len() != section_digests.len() {
        return Err(LaunchError::Process);
    }
    let mut attestations = Vec::with_capacity(grants.len());
    for (index, (grant, sha256)) in grants.into_iter().zip(section_digests).enumerate() {
        let expected_slot = u32::try_from(index).map_err(|_| LaunchError::Process)?;
        if grant.slot != expected_slot || grant.child_handle == 0 || grant.bytes == 0 {
            return Err(LaunchError::Process);
        }
        attestations.push(crate::pipe_transport::VerifiedSectionAttestation {
            slot: grant.slot,
            child_handle: grant.child_handle,
            bytes: grant.bytes,
            sha256,
        });
    }
    Ok(attestations)
}

fn decode_sha256_hex(hex: &str) -> Result<[u8; 32], LaunchError> {
    let bytes = hex.as_bytes();
    if bytes.len() != 64 {
        return Err(LaunchError::Artifacts);
    }
    let mut digest = [0_u8; 32];
    for (index, pair) in bytes.as_chunks::<2>().0.iter().enumerate() {
        let nibble = |byte: u8| -> Result<u8, LaunchError> {
            match byte {
                b'0'..=b'9' => Ok(byte - b'0'),
                b'a'..=b'f' => Ok(byte - b'a' + 10),
                _ => Err(LaunchError::Artifacts),
            }
        };
        let slot = digest.get_mut(index).ok_or(LaunchError::Artifacts)?;
        *slot = (nibble(pair[0])? << 4) | nibble(pair[1])?;
    }
    Ok(digest)
}

fn validate_hexagon_arena_cache_dir(dir: &std::path::Path) -> Result<(), LaunchError> {
    bonsai_artifacts::validate_external_path(dir).map_err(|_| LaunchError::Path)?;
    match std::fs::symlink_metadata(dir) {
        Ok(metadata)
            if metadata.file_type().is_symlink()
                || bonsai_artifacts::is_redirect(&metadata)
                || !metadata.is_dir() =>
        {
            Err(LaunchError::Path)
        }
        Ok(_) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(_) => Err(LaunchError::Path),
    }
}

fn hexagon_runtime_readonly_paths(data: &std::path::Path) -> Vec<PathBuf> {
    const HEXAGON_RUNTIME_FILES: [&str; 3] = [
        "libggml-htp-v81.so",
        "libggml-htp-v73.so",
        "hexagon-runtime.receipt.json",
    ];
    let runtime_dir = data.join("hexagon").join("runtime");
    HEXAGON_RUNTIME_FILES
        .into_iter()
        .map(|name| runtime_dir.join(name))
        .filter(|path| path.is_file())
        .collect()
}

fn admit(required: u64) -> Result<(), LaunchError> {
    if available_memory_bytes().map_err(|_| LaunchError::Memory)? < required {
        return Err(LaunchError::Memory);
    }
    Ok(())
}

fn check_storage_budget(
    process: &OwnedProcess,
    storage_budget: Option<(u64, usize)>,
    worker_root: Option<&std::path::Path>,
) -> Result<(), LaunchError> {
    if let Some((max_bytes, max_entries)) = storage_budget {
        process
            .check_private_storage_budget(max_bytes, max_entries)
            .map_err(|_| LaunchError::Sandbox)?;
        if let Some(worker_root) = worker_root {
            let roots = [worker_root.to_path_buf()];
            bonsai_windows_process::check_private_storage_roots(&roots, max_bytes, max_entries)
                .map_err(|_| LaunchError::Sandbox)?;
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct ProcessGuard<'a> {
    process: &'a OwnedProcess,
    private_limit: usize,
    working_set_limit: usize,
    storage_budget: Option<(u64, usize)>,
    worker_root: Option<&'a std::path::Path>,
}

impl ProcessGuard<'_> {
    fn check(self) -> Result<(ProcessMemory, u64), LaunchError> {
        if self
            .process
            .try_wait()
            .map_err(|_| LaunchError::Backend)?
            .is_some()
        {
            return Err(LaunchError::Backend);
        }
        let memory = self
            .process
            .memory_usage()
            .map_err(|_| LaunchError::Memory)?;
        if memory.private_bytes > self.private_limit
            || memory.working_set_bytes > self.working_set_limit
        {
            return Err(LaunchError::Memory);
        }
        check_storage_budget(self.process, self.storage_budget, self.worker_root)?;
        let available = available_memory_bytes().map_err(|_| LaunchError::Memory)?;
        if available < PHYSICAL_RESERVE {
            return Err(LaunchError::Memory);
        }
        Ok((memory, available))
    }

    fn check_or_backend(self) -> LaunchError {
        self.check().err().unwrap_or(LaunchError::Backend)
    }
}

fn handle_startup_attempt_error(
    process: &OwnedProcess,
    err: LaunchError,
    stderr: &std::path::Path,
    attempt: usize,
    max_attempts: usize,
    emit_sandbox_failure: bool,
) -> Result<(), LaunchError> {
    let status = wait_briefly_for_exit(process, err);
    process.stop(STOP_TIMEOUT).map_err(|_| LaunchError::Stop)?;
    let (refined, child_stage) = refine_backend_startup_error(err, stderr);
    if (refined == LaunchError::Memory || child_stage == Some(ChildStartupStage::Memory))
        && attempt + 1 < max_attempts
    {
        return Ok(());
    }
    if emit_sandbox_failure || refined != LaunchError::Sandbox {
        let _result = write_startup_failure(
            &mut io::stderr().lock(),
            StartupStage::AuthenticatedReadiness,
            refined,
            &status,
        );
    }
    Err(refined)
}

fn resource_sample(
    mut observed: BackendResources,
    memory: ProcessMemory,
    available_physical_bytes: u64,
) -> BackendResources {
    observed.sample_count = observed.sample_count.saturating_add(1);
    observed.sampled_peak_root_private_bytes = observed
        .sampled_peak_root_private_bytes
        .max(memory.private_bytes);
    observed.sampled_peak_root_working_set_bytes = observed
        .sampled_peak_root_working_set_bytes
        .max(memory.working_set_bytes);
    observed.sampled_min_available_physical_bytes = Some(
        observed
            .sampled_min_available_physical_bytes
            .map_or(available_physical_bytes, |previous| {
                previous.min(available_physical_bytes)
            }),
    );
    observed
}

fn owner(process: &OwnedProcess, port: u16) -> Result<(), LaunchError> {
    if listener_process_id(port).map_err(|_| LaunchError::Backend)? != Some(process.id()) {
        return Err(LaunchError::Backend);
    }
    Ok(())
}

async fn run_startup_with_timeout<T, F: Future<Output = Result<T, LaunchError>>>(
    deadline: Instant,
    shutdown: impl Future<Output = io::Result<()>>,
    startup: F,
) -> Result<T, LaunchError> {
    let mut shutdown = pin!(shutdown);
    let mut startup = pin!(timeout_at(deadline, startup));
    poll_fn(|cx| {
        if shutdown.as_mut().poll(cx).is_ready() {
            return Poll::Ready(Err(LaunchError::Cancelled));
        }
        if Instant::now() >= deadline {
            return Poll::Ready(Err(LaunchError::Backend));
        }
        let result = startup.as_mut().poll(cx);
        if result.is_ready() && shutdown.as_mut().poll(cx).is_ready() {
            return Poll::Ready(Err(LaunchError::Cancelled));
        }
        if Instant::now() >= deadline {
            return Poll::Ready(Err(LaunchError::Backend));
        }
        result.map(|result| result.map_err(|_| LaunchError::Backend)?)
    })
    .await
}

async fn wait_ready_models(
    guard: ProcessGuard<'_>,
    port: u16,
    key: &str,
    deadline: Instant,
    shutdown: impl Future<Output = io::Result<()>>,
) -> Result<Vec<u8>, LaunchError> {
    run_startup_with_timeout(deadline, shutdown, async {
        #[cfg(not(test))]
        const READINESS_POLL_BACKOFF_MS: [u64; 4] = [5, 10, 20, 50];
        #[cfg(test)]
        const READINESS_POLL_BACKOFF_MS: [u64; 4] = [1, 2, 5, 10];
        let mut poll_step = 0_usize;
        loop {
            guard.check()?;
            match listener_process_id(port).map_err(|_| LaunchError::Backend)? {
                Some(pid) if pid != guard.process.id() => return Err(LaunchError::Backend),
                Some(_) if healthy(port, key, guard.process.id()).await => {
                    if let Some(models) = authenticated_models(port, key, guard.process.id()).await
                    {
                        owner(guard.process, port)?;
                        guard.check()?;
                        return Ok(models);
                    }
                }
                _ => {}
            }
            sleep(Duration::from_millis(READINESS_POLL_BACKOFF_MS[poll_step])).await;
            poll_step = (poll_step + 1).min(READINESS_POLL_BACKOFF_MS.len() - 1);
        }
    })
    .await
}

async fn wait_ready_models_pipe(
    guard: ProcessGuard<'_>,
    backend: &crate::pipe_transport::PipeBackend,
    key: &str,
    deadline: Instant,
    shutdown: impl Future<Output = io::Result<()>>,
) -> Result<Vec<u8>, LaunchError> {
    run_startup_with_timeout(deadline, shutdown, async move {
        guard.check()?;
        {
            let mut ready = pin!(backend.wait_server_ready(deadline));
            let mut tick = interval(Duration::from_millis(250));
            poll_fn(|cx| {
                if let Poll::Ready(result) = ready.as_mut().poll(cx) {
                    return Poll::Ready(match result {
                        Ok(()) => Ok(()),
                        Err(_) => Err(guard.check_or_backend()),
                    });
                }
                while tick.poll_tick(cx).is_ready() {
                    if let Err(error) = guard.check() {
                        return Poll::Ready(Err(error));
                    }
                }
                Poll::Pending
            })
            .await?;
        }
        guard.check()?;
        let health = pipe_exchange(backend, "/health", Some(key), deadline)
            .await
            .and_then(|bytes| validate_health(&bytes))
            .is_ok();
        if !health {
            return Err(guard.check_or_backend());
        }
        let models = pipe_authenticated_models(backend, key, deadline)
            .await
            .ok_or_else(|| guard.check_or_backend())?;
        guard.check()?;
        // A final response may already be queued when the pipe fails. Do
        // not publish readiness if the worker has since revoked it.
        backend
            .wait_server_ready(deadline)
            .await
            .map_err(|_| guard.check_or_backend())?;
        Ok(models)
    })
    .await
}

#[cfg(test)]
async fn wait_ready(
    process: &OwnedProcess,
    port: u16,
    key: &str,
    limit: usize,
    shutdown: impl Future<Output = io::Result<()>>,
) -> Result<(), LaunchError> {
    wait_ready_models(
        ProcessGuard {
            process,
            private_limit: limit,
            working_set_limit: limit,
            storage_budget: None,
            worker_root: None,
        },
        port,
        key,
        Instant::now() + STARTUP_TIMEOUT,
        shutdown,
    )
    .await
    .map(|_| ())
}

async fn healthy(port: u16, key: &str, process_id: u32) -> bool {
    timeout(
        Duration::from_secs(1),
        health_exchange(port, key, process_id),
    )
    .await
    .is_ok_and(|result| result.is_ok())
}

async fn health_exchange(port: u16, key: &str, process_id: u32) -> io::Result<()> {
    // The native Bonsai worker requires the bearer credential on every route,
    // including /health; the retired publisher engine ignored it on public /health.
    validate_health(&exchange(port, "/health", Some(key), process_id).await?)
}

fn validate_models_pair(denied: &[u8], allowed: &[u8]) -> io::Result<()> {
    #[derive(serde::Deserialize)]
    struct Models {
        #[serde(rename = "data")]
        _data: Vec<serde_json::Value>,
    }

    validate_response(denied, 401)?;
    let body = validate_response(allowed, 200)?;
    let _: crate::Object<Models> = serde_json::from_slice(body).map_err(io::Error::other)?;
    Ok(())
}

async fn authenticated_models(port: u16, key: &str, process_id: u32) -> Option<Vec<u8>> {
    timeout(Duration::from_secs(2), async {
        // Publisher /health is public while native /health requires the key.
        // Either way, /v1/models must reject missing credentials and accept
        // this newly generated key.
        let denied = exchange(port, "/v1/models", None, process_id).await?;
        let allowed = exchange(port, "/v1/models", Some(key), process_id).await?;
        validate_models_pair(&denied, &allowed)?;
        Ok::<Vec<u8>, io::Error>(allowed)
    })
    .await
    .ok()
    .and_then(Result::ok)
}

async fn pipe_authenticated_models(
    backend: &crate::pipe_transport::PipeBackend,
    key: &str,
    deadline: Instant,
) -> Option<Vec<u8>> {
    let denied = pipe_exchange(backend, "/v1/models", None, deadline)
        .await
        .ok()?;
    let allowed = pipe_exchange(backend, "/v1/models", Some(key), deadline)
        .await
        .ok()?;
    validate_models_pair(&denied, &allowed).ok()?;
    Some(allowed)
}

#[cfg(test)]
async fn authenticated(port: u16, key: &str, process_id: u32) -> bool {
    authenticated_models(port, key, process_id).await.is_some()
}

async fn pipe_exchange(
    backend: &crate::pipe_transport::PipeBackend,
    path: &str,
    key: Option<&str>,
    startup_deadline: Instant,
) -> io::Result<Vec<u8>> {
    let deadline = startup_deadline.min(Instant::now() + Duration::from_secs(2));
    let timed_out = || io::Error::new(io::ErrorKind::TimedOut, "Broker-pipe readiness timed out.");
    let result = timeout_at(deadline, async {
        let stream = backend
            .connect(deadline)
            .await
            .map_err(|_| io::Error::other("Broker-pipe connect failed."))?;
        exchange_http(
            stream,
            crate::pipe_transport::BROKER_PIPE_HOST_PORT,
            path,
            key,
        )
        .await
    })
    .await;
    if Instant::now() >= deadline {
        return Err(timed_out());
    }
    result.map_err(|_| timed_out())?
}

struct ScrubBytes(Vec<u8>);

#[cfg(test)]
std::thread_local! {
    static LAST_SCRUB_ALL_ZERO: Cell<Option<bool>> = const { Cell::new(None) };
}

impl Drop for ScrubBytes {
    fn drop(&mut self) {
        crate::scrub_bytes(&mut self.0);
        #[cfg(test)]
        LAST_SCRUB_ALL_ZERO.with(|cell| {
            cell.set(Some(self.0.iter().all(|&byte| byte == 0)));
        });
    }
}

async fn exchange_http<S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin>(
    mut stream: S,
    port: u16,
    path: &str,
    key: Option<&str>,
) -> io::Result<Vec<u8>> {
    let key_bytes = key.map_or(0, |secret| {
        "Authorization: Bearer \r\n".len() + secret.len()
    });
    let mut request = String::with_capacity(64 + path.len() + key_bytes);
    let _ = std::fmt::Write::write_fmt(
        &mut request,
        format_args!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"),
    );
    if let Some(key) = key {
        request.push_str("Authorization: Bearer ");
        request.push_str(key);
        request.push_str("\r\n");
    }
    request.push_str("Connection: close\r\n\r\n");
    let request = ScrubBytes(request.into_bytes());
    let write_result = stream.write_all(&request.0).await;
    drop(request);
    write_result?;
    stream.flush().await?;
    let mut bytes = Vec::with_capacity(1024);
    stream
        .take(u64::try_from(HEALTH_LIMIT + 1).map_err(io::Error::other)?)
        .read_to_end(&mut bytes)
        .await?;
    Ok(bytes)
}

async fn exchange(
    port: u16,
    path: &str,
    key: Option<&str>,
    process_id: u32,
) -> io::Result<Vec<u8>> {
    let check_owner = || {
        if listener_process_id(port)? != Some(process_id) {
            return Err(io::Error::other("Readiness listener owner changed."));
        }
        Ok(())
    };
    check_owner()?;
    let stream = TcpStream::connect(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port)).await?;
    stream.set_nodelay(true)?;
    check_owner()?;
    exchange_http(stream, port, path, key).await
}

fn validate_health(bytes: &[u8]) -> io::Result<()> {
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Health<'a> {
        #[serde(borrow)]
        status: std::borrow::Cow<'a, str>,
    }
    let body = validate_response(bytes, 200)?;
    let crate::Object(value): crate::Object<Health<'_>> =
        serde_json::from_slice(body).map_err(io::Error::other)?;
    if value.status != "ok" {
        return Err(io::Error::other("Backend is not ready."));
    }
    Ok(())
}

fn validate_response(bytes: &[u8], status: u16) -> io::Result<&[u8]> {
    let invalid = || io::Error::other("Backend is not ready.");
    if bytes.len() > HEALTH_LIMIT {
        return Err(invalid());
    }
    let mut headers = [httparse::EMPTY_HEADER; crate::MAX_HEADERS];
    let mut response = httparse::Response::new(&mut headers);
    let httparse::Status::Complete(head) = response.parse(bytes).map_err(|_| invalid())? else {
        return Err(invalid());
    };
    if head > crate::MAX_HEADER_BYTES
        || response.code != Some(status)
        || response.version != Some(1)
    {
        return Err(invalid());
    }
    let headers = &*response.headers;
    if crate::wire::has_header(headers, "transfer-encoding") {
        return Err(invalid());
    }
    let length = crate::wire::singleton_slice(headers, "content-length")
        .map_err(|_| invalid())?
        .map(crate::wire::content_length)
        .transpose()
        .map_err(|_| invalid())?;
    let content_type =
        crate::wire::singleton_slice(headers, "content-type").map_err(|_| invalid())?;
    let body = &bytes[head..];
    if body.len() > 4096
        || length != Some(body.len())
        || content_type.is_none_or(|value| {
            value != b"application/json" && value != b"application/json; charset=utf-8"
        })
    {
        return Err(invalid());
    }
    Ok(body)
}

#[cfg(test)]
#[path = "launcher_tests.rs"]
mod lifecycle_tests;

#[cfg(test)]
mod tests;
